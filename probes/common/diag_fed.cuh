// probes/common/diag_fed.cuh -- GROUP 9, THE PRODUCER'S FOLLOW-UP (docs/specs/probes/diagnostics.md#the-groups-sm_100a), sm_100a's
// alone: what binds the fed M128 N256 K16 bf16 SS step (`diag_producer.cuh`'s `pd_fed`), its small-hidden resident forms, a
// weight stage used twice, the weights multicast from HBM to a CTA pair, and the values' store staged token-major. Same operands
// and values as `pd_fed` (A(r, k) = a(r) u(k), B(r, k) = b(r) v(k), small integers: every accumulator word of the last tile exact),
// warp 0 the issuer (one lane elected once), warp 1's first lane the producer, every wait bounded.
//
// `pd_fed2<N, DEPTH, KB, FORM, H>`: FORM
//   RESIDENT: A resident (H 256: 64 KiB; H 512: 128 KiB, its K-64 chunks of 16 KiB), B streamed in stages of K KB (64: a 128-byte
//     swizzled box of N rows; 128: two such boxes), DEPTH stages in flight, a tile K H;
//   TWO_A: two resident A blocks (two token blocks of a head, 2 x 64 KiB), one stream of B (K-64 stages), each stage's four steps
//     issued for both blocks into two accumulators (columns 0 and N); BESIDE (N128 alone): 4 solver warps sweeping the other 256
//     columns with the three-instruction sweep at x32 (`g9.sweep.three.n32`'s) until the issuer ends;
//   STREAM: A and B both streamed in stages of K KB (32: a 64-byte box, SWIZZLE_64B; 64 and 128: 128-byte boxes, SWIZZLE_128B), K
//     4,096 a tile, A from the 512 MiB table, B from the 16 MiB one (`pd_fed`'s `stream.l2` at another stage size);
//   STREAM_A2: each K-64 stage of A used for two B stages (two column tiles, B rows b and b + N, two accumulators);
//   CLUSTER: a cluster of two CTAs on two token blocks of one head, A a CTA's own, each B stage loaded once a pair: each CTA loads
//     half its rows multicast to both (`.multicast::cluster`, mask 0b11), each stage freed by both CTAs' commits (multicast to
//     both empty barriers, two arrivals), B from the 512 MiB table past the L2 or the 16 MiB one (the L2's); each CTA's step is
//     `tcgen05.mma.cta_group::1` M128 N256 K16 on its own shared memory's A and B (no `cta_group::2` step);
//   RESIDENT_CLUSTER: the cluster with each CTA's A resident (hidden 256, 64 KiB) and only B multicast, in K-64 stages;
//   PORT: THE PORT ALONE: the static chain (A 16 KiB and B 32 KiB resident, never reloaded, a K-64 stage's four steps over and
//     over) beside tile loads into shared memory the chain does not read (KB the tile's KiB: 32 = 256 rows x 128 bytes, 64 = 128
//     rows x 512 bytes, no swizzle, from the 2 MiB table, two in flight, each waited by the producer before its stage is loaded
//     again) until the chain ends.
// `pd_store_token`: THE VALUES' STORE staged token-major: 4 warps, a lane a token (128 tokens a 16 KiB block, 128 bytes a token),
// 8 `st.shared.v4` a lane into the block at its token's row, the proxy fence, the 4 warps' named barrier, one bulk store of the
// block from the first thread, its read waited before the block is staged again.
#pragma once
#include <string>

#include "diag_producer.cuh"

namespace probes {

enum PdFedForm : int { kFedResident = 0, kFedTwoA = 1, kFedTwoABeside = 2, kFedStream = 3, kFedStreamA2 = 4, kFedCluster = 5, kFedPort = 6, kFedResidentCluster = 7 };
constexpr const char* kFedFormNames[] = {"resident", "two_a", "two_a.beside_sweep", "stream", "stream_a2", "cluster", "port", "cluster_resident"};

//: a K-major SWIZZLE_64B descriptor: 8-row atoms of 512 bytes (SBO), the layout mode 4 at bits 61 to 63
__device__ __forceinline__ uint64_t pd_sw64(uint32_t addr) {
  return (static_cast<uint64_t>(addr >> 4) & 0x3FFF) | (1ull << 16) | (static_cast<uint64_t>(512 >> 4) << 32) | (1ull << 46) | (4ull << 61);
}
//: an operand's K16 step j of a stage of K KB: its box (64 elements a box, KB 32 one 32-element box) and its 32 bytes in it
template <int KB>
__device__ __forceinline__ uint64_t fed_desc(uint32_t stage, int rows, int j) {
  if constexpr (KB == 32) return pd_sw64(stage) + 2 * j;
  else return pd_sw128(stage + (j / 4) * rows * 128) + 2 * (j % 4);
}

//: the stage's bytes of an operand of `rows` rows
__host__ __device__ constexpr int fed_op(int rows, int kb) { return rows * kb * 2; }
//: the resident bytes, a stage's bytes, a tile's K
__host__ __device__ constexpr int fed_resident(int form, int h, int n) {
  return form == kFedResident || form == kFedResidentCluster ? 128 * h * 2 : form == kFedTwoA || form == kFedTwoABeside ? 2 * 128 * 256 * 2 : form == kFedPort ? 16384 + n * 128 : 0;
}
__host__ __device__ constexpr int fed_slot(int form, int n, int kb) {
  return form == kFedPort ? kb * 1024
       : form == kFedResident || form == kFedResidentCluster || form == kFedTwoA || form == kFedTwoABeside ? fed_op(n, kb)
       : form == kFedStreamA2 ? fed_op(128, kb) + 2 * fed_op(n, kb)
                               : fed_op(128, kb) + fed_op(n, kb);
}
__host__ __device__ constexpr int fed_k(int form, int h) { return form == kFedResident || form == kFedResidentCluster ? h : form == kFedTwoA || form == kFedTwoABeside ? 256 : form == kFedPort ? 64 : 4096; }
//: the steps a stage issues (both blocks' or both tiles' where two)
__host__ __device__ constexpr int fed_steps(int form, int kb) {
  return (form == kFedTwoA || form == kFedTwoABeside || form == kFedStreamA2 ? 2 : 1) * (kb / 16);
}

struct PdFed2Args {
  int tiles, chain_steps;
  uint32_t b_mask, b_spread, a_mask;
};

//: THE FED STEP'S FOLLOW-UP KERNEL. Stamps (ns): word 0 the producer's last load issued, 1 the issuer's end, 2 the solvers' end
template <int N, int DEPTH, int KB, int FORM, int H>
__global__ void __launch_bounds__(kPdThreads, 1) pd_fed2(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap,
                                                         const __grid_constant__ CUtensorMap cmap, PdFed2Args q, uint32_t* dump, uint32_t* chk, unsigned long long* counts,
                                                         unsigned long long* st, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t full[DEPTH], empty[DEPTH], a_bar, done;
  __shared__ volatile int flag;
  constexpr bool cluster = FORM == kFedCluster || FORM == kFedResidentCluster, port = FORM == kFedPort, two = FORM == kFedTwoA || FORM == kFedTwoABeside;
  constexpr int resident = fed_resident(FORM, H, N), slot = fed_slot(FORM, N, KB), K = fed_k(FORM, H);
  constexpr int a_stage = FORM == kFedStream || FORM == kFedStreamA2 || FORM == kFedCluster ? fed_op(128, KB) : 0;
  constexpr int KS = port ? 1 : K / KB;
  uint32_t rank = 0;
  if constexpr (cluster) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < DEPTH; ++i) {
      bar_init(smem_of(&full[i]), 1);
      bar_init(smem_of(&empty[i]), cluster ? 2 : 1);
    }
    bar_init(smem_of(&a_bar), 1);
    bar_init(smem_of(&done), 1);
    flag = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  if constexpr (cluster) asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  const uint32_t base = base_s;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  if constexpr (FORM == kFedTwoABeside)
    tm_fill(base, 256, 256, [](uint32_t l, int col) { return pd_logit_bits(static_cast<int>(l), col + 256); });
  //: THE RESIDENT OPERANDS, before the span: A's chunks (two blocks' where TWO_A); PORT's A chunk and B stage
  if (resident && threadIdx.x == 32) {
    const uint32_t bar = smem_of(&a_bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(resident) : "memory");
    if constexpr (port) {
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(smem_of(dyn)), "l"(&amap), "r"(0), "r"(0), "r"(bar) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(smem_of(dyn + 16384)), "l"(&bmap), "r"(0), "r"(0), "r"(bar) : "memory");
    } else {
#pragma unroll 1
      for (int c = 0; c < resident / 16384; ++c)
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     ::"r"(smem_of(dyn + c * 16384)), "l"(&amap), "r"((c % (two ? 4 : H / 64)) * 64), "r"(two ? (c / 4) * 128 : 0), "r"(bar)
                     : "memory");
    }
  }
  if (resident) dwait(smem_of(&a_bar), 0, err);
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int stages = q.tiles * KS;
  const uint32_t slots = smem_of(dyn + resident);
  unsigned long long loaded = 0;
  if (threadIdx.x == 32) {
    //: THE PRODUCER
#pragma unroll 1
    for (int g = 0; port ? !flag : g < stages; ++g) {
      const int sl = g % DEPTH, n = g / DEPTH, t = g / KS, kq = g % KS;
      const uint32_t bar = smem_of(&full[sl]), at = slots + sl * slot;
      if (n > 0) dwait(smem_of(port ? &full[sl] : &empty[sl]), (n - 1) & 1, err);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(cluster ? a_stage + fed_op(N, KB) : slot) : "memory");
      if constexpr (port) {
        const uint32_t rows = KB == 32 ? 256 : 128, row = (static_cast<uint32_t>(g) * rows + blockIdx.x * 64) & 4095;
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     ::"r"(at), "l"(&cmap), "r"(0), "r"(row & ~(rows - 1)), "r"(bar) : "memory");
        ++loaded;
      } else {
        const uint32_t brow = pd_fed_brow(PdFedArgs{q.tiles, q.b_mask, q.b_spread, q.a_mask}, two || FORM == kFedStreamA2 ? 2 * N : N,
                                          cluster ? blockIdx.x / 2 : blockIdx.x, t, cluster ? gridDim.x / 2 : gridDim.x);
        const uint32_t arow = pd_fed_arow(PdFedArgs{q.tiles, q.b_mask, q.b_spread, q.a_mask}, blockIdx.x, t, gridDim.x);
        constexpr int boxes = KB == 128 ? 2 : 1, ncopy = FORM == kFedStreamA2 ? 2 : 1;
#pragma unroll
        for (int b = 0; b < boxes; ++b) {
          const int kc = KB * kq + 64 * b;
          if constexpr (cluster) {
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
                         ::"r"(at + a_stage + rank * (fed_op(N, KB) / 2)), "l"(&bmap), "r"(kc), "r"(brow + rank * (N / 2)), "r"(bar),
                           "h"(static_cast<uint16_t>(3)) : "memory");
          } else {
#pragma unroll
            for (int c = 0; c < ncopy; ++c)
              asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                           ::"r"(at + a_stage + c * fed_op(N, KB) + b * N * 128), "l"(&bmap), "r"(kc), "r"(brow + c * N), "r"(bar) : "memory");
          }
          if constexpr (a_stage > 0)
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                         ::"r"(at + b * 128 * 128), "l"(&amap), "r"(kc), "r"(arow), "r"(bar) : "memory");
        }
      }
    }
    stamp_ns(st, 0, s);
    if (port) {
      //: the last loads landed before the CTA ends (at most two in flight)
      for (int g = loaded > 2 ? static_cast<int>(loaded) - 2 : 0; g < static_cast<int>(loaded); ++g)
        dwait(smem_of(&full[g % DEPTH]), (g / DEPTH) & 1, err);
      counts[blockIdx.x] = loaded;
    }
  } else if (w == 0) {
    //: THE ISSUER
    const uint32_t d = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    constexpr uint32_t id = idesc_f16(128, N);
    if constexpr (port) {
      const uint64_t ad = pd_sw128(smem_of(dyn)), bd = pd_sw128(smem_of(dyn + 16384));
#pragma unroll 1
      for (int g = 0; g < q.chain_steps / 8; ++g) {
#pragma unroll
        for (int j = 0; j < 8; ++j) dmma_warp_ss(d, ad + 2 * (j % 4), bd + 2 * (j % 4), id, (g | j) != 0, one);
        tc_commit_warp(smem_of(&empty[g & 1]), one);
        if (g >= 1) dwait(smem_of(&empty[(g - 1) & 1]), ((g - 1) >> 1) & 1, err);
      }
    } else {
#pragma unroll 1
      for (int g = 0; g < stages; ++g) {
        const int sl = g % DEPTH, n = g / DEPTH, kq = g % KS;
        dwait(smem_of(&full[sl]), n & 1, err);
        asm volatile("tcgen05.fence::after_thread_sync;");
        const uint32_t at = slots + sl * slot;
#pragma unroll
        for (int j = 0; j < KB / 16; ++j) {
          const uint32_t accumulate = (kq > 0 || j > 0) ? 1u : 0u;
          if constexpr (FORM == kFedResident || FORM == kFedResidentCluster) {
            const int c = (kq * KB + 16 * j) / 64;
            dmma_warp_ss(d, pd_sw128(smem_of(dyn + c * 16384)) + 2 * (((kq * KB) / 16 + j) % 4), fed_desc<KB>(at, N, j), id, accumulate, one);
          } else if constexpr (two) {
            const int c = (kq * KB + 16 * j) / 64;
#pragma unroll
            for (int blk = 0; blk < 2; ++blk)
              dmma_warp_ss(d + blk * N, pd_sw128(smem_of(dyn + blk * 65536 + c * 16384)) + 2 * (j % 4), fed_desc<KB>(at, N, j), id,
                           accumulate, one);
          } else {
            const uint64_t ad = fed_desc<KB>(at, 128, j);
#pragma unroll
            for (int c = 0; c < (FORM == kFedStreamA2 ? 2 : 1); ++c)
              dmma_warp_ss(d + c * N, ad, fed_desc<KB>(at + a_stage + c * fed_op(N, KB), N, j), id, accumulate, one);
          }
        }
        if constexpr (cluster)
          asm volatile("{.reg .pred e; setp.ne.b32 e, %2, 0;\n"
                       "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;}"
                       ::"r"(smem_of(&empty[sl])), "h"(static_cast<uint16_t>(3)), "r"(one) : "memory");
        else
          tc_commit_warp(smem_of(&empty[sl]), one);
      }
    }
    tc_commit_warp(smem_of(&done), one);
    dwait(smem_of(&done), 0, err);
    if (lane == 0) {
      stamp_ns(st, 1, s);
      flag = 1;
    }
  } else if (FORM == kFedTwoABeside && w >= 4 && w < 8) {
    //: THE SWEEP BESIDE: each warp its quarter's 32 rows x columns 256 to 511 at x32, the next chunk's load in flight
    const uint32_t at = base + ((32u * (w % 4)) << 16) + 256u;
    uint32_t buf[2][32], check = 0;
    int sweeps = 0;
    pd_ld<kPd32x32b, 32>(at, buf[0]);
#pragma unroll 1
    for (; !flag; ++sweeps) {
      float m = __uint_as_float(0xFF800000u), sum = 0.0f, scaled = 0.0f;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        wait_ld();
        pd_ld<kPd32x32b, 32>(at + static_cast<uint32_t>(((c + 1) % 8) * 32), buf[(c + 1) & 1]);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
          const float v = __uint_as_float(buf[c & 1][j]);
          asm volatile("max.f32 %0, %0, %1;" : "+f"(m) : "f"(v));
          asm volatile("add.f32 %0, %0, %1;" : "+f"(sum) : "f"(v));
          asm volatile("fma.rn.f32 %0, %1, 0f3F000000, %0;" : "+f"(scaled) : "f"(v));
        }
      }
      check += __float_as_uint(m) + 3u * __float_as_uint(sum) + 5u * __float_as_uint(scaled);
    }
    wait_ld();
    chk[blockIdx.x * kPdThreads + threadIdx.x] = check;
    if (lane == 0) {
      counts[gridDim.x + blockIdx.x * 4 + (w - 4)] = static_cast<unsigned long long>(sweeps);
      stamp_ns(st, 2, s);
    }
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, FORM == kFedTwoABeside ? 256 : two || FORM == kFedStreamA2 ? 2 * N : N, dump);
  if constexpr (cluster) asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  tm_free(base);
#endif
}

using PdFed2Kernel = void (*)(const CUtensorMap, const CUtensorMap, const CUtensorMap, PdFed2Args, uint32_t*, uint32_t*, unsigned long long*,
                              unsigned long long*, uint32_t*, Span*);

//: the kernels the cases run: p = {form, N, depth, KB, H, B past the L2}
inline PdFed2Kernel pd_fed2_of(int form, int n, int depth, int kb, int h) {
  switch (form) {
    case kFedResident:
      if (h == 512) return depth == 2 ? pd_fed2<256, 2, 64, kFedResident, 512> : pd_fed2<256, 3, 64, kFedResident, 512>;
      if (kb == 128) return pd_fed2<256, 2, 128, kFedResident, 256>;
      return depth == 3 ? pd_fed2<256, 3, 64, kFedResident, 256> : pd_fed2<256, 4, 64, kFedResident, 256>;
    case kFedTwoA: return n == 256 ? pd_fed2<256, 2, 64, kFedTwoA, 256> : pd_fed2<128, 2, 64, kFedTwoA, 256>;
    case kFedTwoABeside: return pd_fed2<128, 2, 64, kFedTwoABeside, 256>;
    case kFedStream:
      if (kb == 128) return pd_fed2<256, 2, 128, kFedStream, 0>;
      return depth == 4 ? pd_fed2<256, 4, 32, kFedStream, 0> : pd_fed2<256, 8, 32, kFedStream, 0>;
    case kFedStreamA2: return pd_fed2<256, 2, 64, kFedStreamA2, 0>;
    case kFedCluster: return depth == 2 ? pd_fed2<256, 2, 64, kFedCluster, 0> : pd_fed2<256, 4, 64, kFedCluster, 0>;
    case kFedResidentCluster: return depth == 2 ? pd_fed2<256, 2, 64, kFedResidentCluster, 256> : pd_fed2<256, 3, 64, kFedResidentCluster, 256>;
    default: return kb == 32 ? pd_fed2<256, 2, 32, kFedPort, 0> : pd_fed2<256, 2, 64, kFedPort, 0>;
  }
}

//: THE FOLLOW-UP'S OWN TABLES, made once a process: A at hidden 512 (128 rows x K 512), two A blocks (256 rows x K 256), B at
//: hidden 512 (4,096 rows x K 512)
struct PdTables2 {
  uint16_t *a512 = nullptr, *a2 = nullptr, *b512 = nullptr;
};

inline PdTables2& pd_tables2() {
  static PdTables2 t;
  if (!t.a512) {
    CK(cudaMalloc(&t.a512, 128ull * 512 * 2));
    CK(cudaMalloc(&t.a2, 256ull * 256 * 2));
    CK(cudaMalloc(&t.b512, 4096ull * 512 * 2));
    pd_fill<<<128, 256>>>(t.a512, 128, 9, 0);
    pd_fill<<<256, 256>>>(t.a2, 256, 8, 0);
    pd_fill<<<4096, 256>>>(t.b512, 4096, 9, 1);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
  }
  return t;
}

//: a SWIZZLE_64B map (the K-32 stages: a 64-byte box)
inline CUtensorMap fed_map64(void* base, uint64_t cols, uint64_t rows, uint32_t box_rows) {
  void* entry = nullptr;
  cudaDriverEntryPointQueryResult found{};
  CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &found));
  CUtensorMap map{};
  const cuuint64_t dims[2] = {cols, rows}, strides[1] = {cols * 2};
  const cuuint32_t box[2] = {32, box_rows}, element[2] = {1, 1};
  const CUresult r = reinterpret_cast<EncodeTiled>(entry)(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, element,
                                                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                                                            CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    std::fprintf(stderr, "fed_map64: cuTensorMapEncodeTiled refused the map (%d)\n", static_cast<int>(r));
    std::exit(2);
  }
  return map;
}

//: A FOLLOW-UP FED CASE: p = {form, N, depth, KB, H, B past the L2}. The last tile's accumulators held word for word; PORT's chain
//: at its steps; the sweep's every row's max and sums at its sweeps
inline void pd_fed2_case(Diag& x, const DiagCase& c) {
  const int form = static_cast<int>(c.p[0]), n = static_cast<int>(c.p[1]), depth = static_cast<int>(c.p[2]), kb = static_cast<int>(c.p[3]),
            h = static_cast<int>(c.p[4]), big = static_cast<int>(c.p[5]);
  const bool cluster = form == kFedCluster || form == kFedResidentCluster, port = form == kFedPort,
             two = form == kFedTwoA || form == kFedTwoABeside;
  const bool resident_a = form == kFedResident || form == kFedResidentCluster || two;
  PdTables& tb = pd_tables();
  PdTables2& t2 = pd_tables2();
  const int K = fed_k(form, h), cols = two || form == kFedStreamA2 ? 2 * n : n;
  //: the B table: the resident forms' (K 256, or 512 at hidden 512), the streamed forms' (16 MiB or the 512 MiB one)
  uint16_t* btab = form == kFedResident && h == 512 ? t2.b512 : resident_a || port ? tb.b_res : big ? tb.b_big : tb.b_l2;
  const uint64_t bk = form == kFedResident && h == 512 ? 512 : resident_a || port ? 256 : 4096, brows = resident_a || port ? 4096 : big ? 65536 : 2048;
  PdFed2Args q{};
  q.tiles = x.quick ? 1 : port ? 1 : resident_a ? 1024 : 8;
  q.chain_steps = x.quick ? 64 : 65536;
  q.b_mask = static_cast<uint32_t>(brows / (two || form == kFedStreamA2 ? 2 * n : n) - 1);
  q.b_spread = resident_a ? 0 : static_cast<uint32_t>(big);
  q.a_mask = resident_a ? 0 : 511;
  CUtensorMap amap, bmap;
  if (port) {
    amap = pd_map(tb.a_res, 256, 128, 64, 128, true);
    bmap = pd_map(tb.b_res, 256, 4096, kb == 32 ? 64 : 256, kb == 32 ? 256 : 128, false);
  } else if (form == kFedResident || form == kFedResidentCluster) {
    amap = h == 512 ? pd_map(t2.a512, 512, 128, 64, 128, true) : pd_map(tb.a_res, 256, 128, 64, 128, true);
    bmap = pd_map(btab, bk, brows, 64, static_cast<uint32_t>(cluster ? n / 2 : n), true);
  } else if (two) {
    amap = pd_map(t2.a2, 256, 256, 64, 128, true);
    bmap = pd_map(btab, bk, brows, 64, static_cast<uint32_t>(n), true);
  } else if (kb == 32) {
    amap = fed_map64(tb.a_big, 4096, 65536, 128);
    bmap = fed_map64(btab, 4096, brows, static_cast<uint32_t>(n));
  } else {
    amap = pd_map(tb.a_big, 4096, 65536, 64, 128, true);
    bmap = pd_map(btab, 4096, brows, 64, static_cast<uint32_t>(cluster ? n / 2 : n), true);
  }
  //: the PORT's B map is its loads' (from the 2 MiB table, no swizzle); its resident B stage is the table's first 256 rows of K 64
  const CUtensorMap pbmap = port ? pd_map(tb.b_res, 256, 4096, 64, 256, true) : bmap;
  PdFed2Kernel k = pd_fed2_of(form, n, depth, kb, h);
  const int dynamic = std::max(kDiagOccupy, fed_resident(form, h, n) + depth * fed_slot(form, n, kb));
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
  cudaLaunchConfig_t config{};
  config.blockDim = dim3(kPdThreads);
  config.dynamicSmemBytes = dynamic;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = cluster ? 2 : 1;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  config.attrs = &attr;
  config.numAttrs = 1;
  int S = x.d.sms;
  if (cluster) {
    config.gridDim = dim3(x.d.sms / 2 * 2);
    int clusters = 0;
    CK(cudaOccupancyMaxActiveClusters(&clusters, k, &config));
    S = 2 * std::min(x.d.sms / 2, clusters);
  }
  config.gridDim = dim3(S);
  uint32_t* chk = x.d.sums;
  unsigned long long* counts = reinterpret_cast<unsigned long long*>(x.scratch + (size_t{14} << 20));
  Result r;
  r.c = &c;
  //: PORT's maps: A and its B stage resident (`pbmap`, before the span), its loads (`bmap`, no swizzle); the others' loads `bmap`
  std::vector<Sample> t = timed(x, S, [&] {
    CK(cudaLaunchKernelEx(&config, k, amap, port ? pbmap : bmap, bmap, q, x.scratch, chk, counts, x.stamps, x.err, x.d.spans));
  }, kDiagRepeats, true);
  long long uv = 0;
  for (int kk = 0; kk < K; ++kk) uv += static_cast<long long>(pd_u(kk)) * pd_v(kk);
  std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * (form == kFedTwoABeside ? 256 : cols));
  CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
  const int dc = form == kFedTwoABeside ? 256 : cols;
  long long wrong = 0, checked = 0;
  const PdFedArgs pq{q.tiles, q.b_mask, q.b_spread, q.a_mask};
  for (int cta = 0; cta < S; ++cta) {
    const uint32_t arow = resident_a || port ? 0 : pd_fed_arow(pq, cta, q.tiles - 1, S);
    const uint32_t brow = port ? 0 : pd_fed_brow(pq, two || form == kFedStreamA2 ? 2 * n : n, cluster ? cta / 2 : cta, q.tiles - 1,
                                                  cluster ? S / 2 : S);
    for (int l = 0; l < 128; ++l)
      for (int col = 0; col < cols; ++col, ++checked) {
        const int blk = col / n, cc = col % n;
        const uint32_t ar = arow + (two ? 128 * blk : 0) + l, br = brow + (form == kFedStreamA2 ? n * blk : 0) + cc;
        const long long times = port ? q.chain_steps / 4 : 1;
        const long long want = static_cast<long long>(pd_a_row(ar)) * pd_b_row(br) * uv * times;
        wrong += d[(static_cast<size_t>(cta) * 128 + l) * dc + col] != pd_bits(static_cast<float>(want));
      }
  }
  r.check(counted(wrong, checked, "the last tile's accumulator words (a(row) b(row) x the sum of u v over K; the port's chain x its K-64 rounds)"));
  if (form == kFedTwoABeside) {
    std::vector<unsigned long long> sw(static_cast<size_t>(S) * 4);
    CK(cudaMemcpy(sw.data(), counts + S, sw.size() * 8, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> got(static_cast<size_t>(S) * kPdThreads);
    CK(cudaMemcpy(got.data(), chk, got.size() * 4, cudaMemcpyDeviceToHost));
    long long bad = 0;
    for (int cta = 0; cta < S; ++cta)
      for (int th = 128; th < 256; ++th) {
        const int row = 32 * ((th / 32) % 4) + th % 32;
        float m = -INFINITY, sum = 0, scaled = 0;
        for (int col = 256; col < 512; ++col) {
          const float v = static_cast<float>(pd_logit(row, col));
          m = std::max(m, v);
          sum += v;
          scaled += v * 0.5f;
        }
        const uint32_t one = pd_bits(m) + 3u * pd_bits(sum) + 5u * pd_bits(scaled);
        bad += got[static_cast<size_t>(cta) * kPdThreads + th] != one * static_cast<uint32_t>(sw[cta * 4 + (th / 32 - 4)]);
      }
    r.check(counted(bad, static_cast<long long>(S) * 128, "solver threads' checksums of their rows' max and sums (x their sweeps)"));
    double sweeps = 0;
    for (unsigned long long v : sw) sweeps += static_cast<double>(v) / sw.size();
    std::vector<double> lpc;
    for (const Sample& a : t) lpc.push_back(sweeps * 128 * 256 / (a.stamps[2] * card_ghz(x)));
    r.add("sweep_logits_per_cycle", "the solvers' logits a cycle an SM (their sweeps of 128 x 256 over their end)", lpc);
  }
  r.check(waits_check(x, S));
  const double ghz = card_ghz(x);
  const double steps = port ? q.chain_steps : static_cast<double>(q.tiles) * (K / kb) * fed_steps(form, kb);
  std::vector<double> spc, cps;
  for (const Sample& a : t) {
    spc.push_back(steps / (a.stamps[1] * ghz));
    cps.push_back(a.stamps[1] * ghz / steps);
  }
  r.add("steps_per_cycle", "M128 N" + std::to_string(n) + " K16 steps a cycle an SM, to the issuer's end (the static row: 0.00778 at N256)", spc);
  r.add("cycles_per_step", "cycles a step an SM", cps);
  if (port) {
    std::vector<unsigned long long> ld(S);
    CK(cudaMemcpy(ld.data(), counts, S * 8, cudaMemcpyDeviceToHost));
    double loads = 0;
    for (unsigned long long v : ld) loads += static_cast<double>(v) / S;
    std::vector<double> bpc;
    for (const Sample& a : t) bpc.push_back(loads * kb * 1024 / (a.stamps[0] * ghz));
    r.add("load_bytes_per_cycle", "the loads' bytes a cycle an SM (the producer's loads over its end; alone: g9.tile." + std::to_string(kb) + "k.none.s2.shared)", bpc);
  } else {
    //: the operand bytes read from the L2 or HBM: A a CTA's own (none where resident), B a CTA's, or a pair's once (CLUSTER)
    const double a_bytes = resident_a ? 0 : static_cast<double>(S) * q.tiles * (K / kb) * fed_op(128, kb);
    const double b_bytes = static_cast<double>(cluster ? S / 2 : S) * q.tiles * (K / kb) * fed_op(n, kb) * (form == kFedStreamA2 ? 2 : 1);
    std::vector<double> bw;
    for (const Sample& a : t) bw.push_back((a_bytes + b_bytes) / a.span_ns);
    r.add("bytes_per_ns", "the operands' bytes read a nanosecond, every SM at once (B once a CTA pair where multicast)", bw);
  }
  r.member("ctas", std::to_string(S));
  write_result(x, r);
}

//: THE MULTICAST LOAD ALONE: a cluster of two CTAs, each its tile-mode loads of one tile a stage (2 stages, no swizzle, from the 2
//: MiB table every CTA reads, the pair's two CTAs the same tile), a consumer warp reading a word a lane of each landed tile.
//: MC false: each CTA loads the whole tile itself; MC true: each CTA loads half its rows multicast to both (`.multicast::cluster`,
//: mask 0b11, both halves completing each CTA's full barrier), a stage freed by both CTAs' consumers (each arrives on both empty
//: barriers, two arrivals). The same launch and the same tiles either way: only the multicast differs.
template <bool MC>
__global__ void __launch_bounds__(kPdThreads, 1) pd_mc(const __grid_constant__ CUtensorMap map, PdTileArgs q, uint32_t* sums, uint32_t* err,
                                                       Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ __align__(8) uint64_t full[2], empty[2];
  const int bytes = 1 << (q.rows_log + q.row_bytes_log);
  uint32_t rank = 0;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  if (threadIdx.x == 0) {
    for (int i = 0; i < 2; ++i) {
      bar_init(smem_of(&full[i]), 1);
      bar_init(smem_of(&empty[i]), MC ? 2 : 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  span_begin(s);
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  uint32_t sum = 0;
  if (threadIdx.x == 0) {
#pragma unroll 1
    for (int t = 0; t < q.tiles; ++t) {
      const int st = t % 2, n = t / 2;
      if (n > 0) dwait(smem_of(&empty[st]), (n - 1) & 1, err);
      const uint32_t bar = smem_of(&full[st]), dst = smem_of(dyn + st * bytes), row = pd_tile_row(q, blockIdx.x / 2, t, gridDim.x / 2);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
      if constexpr (MC) {
        const uint32_t half_rows = (1u << q.rows_log) / 2;
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
                     ::"r"(dst + rank * (bytes / 2)), "l"(&map), "r"(0), "r"(row + rank * half_rows), "r"(bar), "h"(static_cast<uint16_t>(3))
                     : "memory");
      } else {
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     ::"r"(dst), "l"(&map), "r"(0), "r"(row), "r"(bar) : "memory");
      }
    }
  } else if (w == 1) {
#pragma unroll 1
    for (int t = 0; t < q.tiles; ++t) {
      const int st = t % 2, n = t / 2;
      dwait(smem_of(&full[st]), n & 1, err);
      uint32_t row, b;
      pd_tile_probe(q, t, lane, row, b);
      sum += *reinterpret_cast<const volatile uint32_t*>(dyn + st * bytes + pd_tile_place(q, row, b));
      __syncwarp();
      if constexpr (MC) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
          asm volatile("{.reg .pred p; .reg .b32 ra; setp.eq.u32 p, %1, 0; mapa.shared::cluster.u32 ra, %0, %2;\n\t"
                       "@p mbarrier.arrive.release.cluster.shared::cluster.b64 _, [ra];}"
                       ::"r"(smem_of(&empty[st])), "r"(threadIdx.x % 32), "r"(static_cast<uint32_t>(r)) : "memory");
      } else {
        bar_arrive_first(smem_of(&empty[st]));
      }
    }
  }
  span_end(s);
  sums[blockIdx.x * kPdThreads + threadIdx.x] = sum;
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}

//: A MULTICAST-LOAD CASE: p = {tile bytes, multicast}. The consumer lanes' sums held to the table's words at the places they read
//: (each CTA's whole tile, the peer's half included), every wait completed; cycles a ready tile and bytes landed a cycle an SM
inline void pd_mc_case(Diag& x, const DiagCase& c) {
  const int bytes = static_cast<int>(c.p[0]), mc = static_cast<int>(c.p[1]);
  const int rows = bytes == 32768 ? 256 : 128, row_bytes = bytes / rows, table = 2 << 20;
  const auto lg = [](int v) { return 31 - __builtin_clz(static_cast<unsigned>(v)); };
  PdTileArgs q{x.quick ? 4 : 2048, lg(rows), lg(row_bytes), 0, 0, lg(table / row_bytes), 0};
  const CUtensorMap map = pd_map(x.d.src, row_bytes / 2, static_cast<uint64_t>(table / row_bytes), static_cast<uint32_t>(row_bytes / 2),
                                 static_cast<uint32_t>(mc ? rows / 2 : rows), false);
  void (*k)(const CUtensorMap, PdTileArgs, uint32_t*, uint32_t*, Span*) = mc ? pd_mc<true> : pd_mc<false>;
  const int dynamic = std::max(kDiagOccupy, 2 * bytes);
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
  cudaLaunchConfig_t config{};
  config.blockDim = dim3(kPdThreads);
  config.dynamicSmemBytes = dynamic;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = 2;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  config.attrs = &attr;
  config.numAttrs = 1;
  config.gridDim = dim3(x.d.sms / 2 * 2);
  int clusters = 0;
  CK(cudaOccupancyMaxActiveClusters(&clusters, k, &config));
  const int S = 2 * std::min(x.d.sms / 2, clusters);
  config.gridDim = dim3(S);
  Result r;
  r.c = &c;
  std::vector<Sample> t = timed(x, S, [&] { CK(cudaLaunchKernelEx(&config, k, map, q, x.d.sums, x.err, x.d.spans)); });
  std::vector<uint32_t> got(static_cast<size_t>(S) * kPdThreads);
  CK(cudaMemcpy(got.data(), x.d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int lane = 0; lane < 32; ++lane, ++checked) {
      uint32_t want = 0;
      for (int tt = 0; tt < q.tiles; ++tt) {
        uint32_t row, b;
        pd_tile_probe(q, tt, lane, row, b);
        want += word_of((static_cast<uint64_t>(pd_tile_row(q, cta / 2, tt, S / 2)) + row) * (row_bytes / 4) + b / 4);
      }
      wrong += got[static_cast<size_t>(cta) * kPdThreads + 32 + lane] != want;
    }
  r.check(counted(wrong, checked, "consumer lanes' sums of the landed tiles' words (the whole tile in each CTA, the peer's half included)"));
  r.check(waits_check(x, S));
  const double total = static_cast<double>(S) * q.tiles * bytes;
  std::vector<double> bw, bpc;
  for (const Sample& a : t) bw.push_back(total / a.span_ns);
  const std::vector<double> cpt = span_cycles(x, t, q.tiles);
  for (double v : cpt) bpc.push_back(bytes / v);
  r.add("bytes_per_ns", "the tiles' bytes landed a nanosecond, every SM at once (a CTA's whole tile counted at each CTA)", bw);
  r.add("cycles_per_tile", "cycles a consumer-ready tile an SM (the card's clock)", cpt);
  r.add("bytes_per_cycle", "the tile's bytes landed a cycle an SM", bpc);
  r.member("ctas", std::to_string(S));
  write_result(x, r);
}

//: THE VALUES' STORE STAGED TOKEN-MAJOR: 4 warps, the CTA's `blocks` blocks: a lane its token (32 w + lane), 8 `st.shared.v4` of
//: its 128 bytes at its token's row, the proxy fence, the 4 warps' named barrier, the first thread's one bulk store of 16 KiB
__global__ void __launch_bounds__(kPdThreads, 1) pd_store_token(uint32_t* dst, int blocks, uint32_t salt, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  span_begin(s);
  const int w = __shfl_sync(0xFFFFFFFFu, static_cast<int>(threadIdx.x / 32), 0), lane = threadIdx.x % 32;
  const uint64_t cw = static_cast<uint64_t>(blockIdx.x) * blocks * kPdBlockWords;
  const uint32_t buf = smem_of(dyn);
  if (__all_sync(0xFFFFFFFFu, w < 4)) {
    const int tok = 32 * w + lane;
#pragma unroll 1
    for (int u = 0; u < blocks; ++u) {
      //: the block's last bulk store has read the buffer before it is staged again (the first thread's), and every warp waits
      asm volatile("{.reg .pred p; setp.eq.u32 p, %0, 0; @p cp.async.bulk.wait_group.read 0;}" ::"r"(threadIdx.x) : "memory");
      asm volatile("bar.sync 1, 128;" ::: "memory");
      const uint64_t at = cw + static_cast<uint64_t>(u) * kPdBlockWords + tok * 32;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(buf + tok * 128 + i * 16), "r"(pd_word(at + 4 * i, salt)),
                     "r"(pd_word(at + 4 * i + 1, salt)), "r"(pd_word(at + 4 * i + 2, salt)), "r"(pd_word(at + 4 * i + 3, salt)) : "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync 1, 128;" ::: "memory");
      asm volatile("{.reg .pred p; setp.eq.u32 p, %2, 0;\n\t@p cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %3;\n\t"
                   "@p cp.async.bulk.commit_group;}" ::"l"(dst + cw + static_cast<uint64_t>(u) * kPdBlockWords), "r"(buf),
                   "r"(threadIdx.x), "n"(kPdBlock) : "memory");
    }
    asm volatile("{.reg .pred p; setp.eq.u32 p, %0, 0; @p cp.async.bulk.wait_group 0;}" ::"r"(threadIdx.x) : "memory");
  }
  span_end(s);
#endif
}

//: THE TOKEN-MAJOR STORE CASE: every word of every CTA's range held after the last launch (its salt)
inline void pd_store_token_case(Diag& x, const DiagCase& c) {
  const int S = x.d.sms, blocks = x.quick ? 8 : static_cast<int>((kUnits * 16 / static_cast<uint64_t>(S)) / kPdBlock);
  const int dynamic = std::max(kDiagOccupy, kPdBlock);
  CK(cudaFuncSetAttribute(pd_store_token, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
  uint32_t salt = 0x7F4A7C15u;
  Result r;
  r.c = &c;
  std::vector<Sample> t = timed(x, S, [&] {
    ++salt;
    pd_store_token<<<S, kPdThreads, dynamic>>>(reinterpret_cast<uint32_t*>(x.d.dst), blocks, salt, x.d.spans);
  });
  unsigned long long* wrong_d = reinterpret_cast<unsigned long long*>(x.scratch + (size_t{1} << 23));
  CK(cudaMemset(wrong_d, 0, 8));
  const uint64_t words = static_cast<uint64_t>(S) * blocks * kPdBlockWords;
  pd_store_check<<<S * 4, 256>>>(reinterpret_cast<const uint32_t*>(x.d.dst), words, salt, wrong_d);
  CK(cudaDeviceSynchronize());
  unsigned long long wrong = 0;
  CK(cudaMemcpy(&wrong, wrong_d, 8, cudaMemcpyDeviceToHost));
  r.check(counted(static_cast<long long>(wrong), static_cast<long long>(words), "stored words of every CTA's range (index xor the last launch's salt)"));
  const double bytes = static_cast<double>(S) * blocks * kPdBlock;
  std::vector<double> bw;
  for (const Sample& a : t) bw.push_back(bytes / a.span_ns);
  r.add("bytes_per_ns", "the stored bytes a nanosecond, every SM at once", bw);
  r.add("cycles_per_block", "cycles a 16 KiB block of 128 tokens (staged and stored) an SM", span_cycles(x, t, blocks));
  r.member("bytes_a_launch", json_number(bytes));
  write_result(x, r);
}

}  // namespace probes
