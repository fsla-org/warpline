// probes/common/diag_pair.cuh -- GROUP 9, THE PRODUCER'S CTA-PAIR STEP (docs/specs/probes/diagnostics.md#the-groups-sm_100a), sm_100a's
// alone: the true `tcgen05.mma.cta_group::2` M256 N256 K16 bf16 SS step, a cluster of 2 CTAs on two token blocks of one head, ONE
// thread of the even CTA issuing it, and the weights multicast in clusters of 4 and 2 x 2 without the paired step.
//
// THE OPERANDS OF A PAIR STEP. A is split by M: each CTA holds its own 128 rows (K-64 stages of 16 KiB, the 128B swizzle), and the
// step's D rows 128 r to 128 r + 127 land in CTA r's tensor memory. B is split by N: each CTA stages only ITS HALF of the columns
// (128 rows of K 64, 16 KiB a stage, rows brow + 128 r), so B is fetched once a pair and no multicast load is made. Every
// descriptor of the step is a CTA-RELATIVE shared-memory offset (the A descriptor's and the B descriptor's start addresses are the
// even CTA's `smem_of(...)`, and the instruction carries no CTA id): the same offset names each CTA's own tile in the other CTA, so
// the step reads A's rows of CTA r and B's half r from CTA r's shared memory at that offset, which is the placement the PTX ISA
// states for cta_group::2 and the one the case's layout check observes (below). Each CTA's own full barrier takes its own loads; the
// odd CTA's first lane of warp 2 waits its barrier and arrives on the even CTA's `peer` barrier (`mapa`, a release at cluster scope),
// and the issuer waits both before a stage's four steps; the step's commit is multicast to both CTAs' empty barriers, and after
// the last stage one more to a `done` barrier both CTAs wait for.
//
// `pd_pair_layout<MODE>`: THE LAYOUT, one K16 step: A a lane's tag (`pd_a_row` of its global row, every K), B tagged (row n holds
// `b_value(1, n)` = 1 + n % 32, every K), MODE 0: each CTA's shared memory holds only its half (CTA r: rows 0 to 127 the tags of
// columns 128 r to 128 r + 127, rows 128 to 255 the sentinel 63), MODE 1: a full B in CTA 0 alone (rows 0 to 255 the tags of columns
// 0 to 255) and CTA 1's tile the sentinel. D's every cell is held against the two readings (each CTA's own half from its own
// shared memory; the issuing CTA's shared memory alone for all 256 columns); the result states which reading each CTA's D proves,
// column half by column half.
// `pd_pair<DEPTH, RESIDENT, BESIDE>`: THE FED PAIR: K-64 stages of A (16 KiB, from a 32 MiB table warmed into the L2 or the 512 MiB
// one; RESIDENT: hidden 256, 64 KiB loaded before the span) and of B's half (16 KiB, from the 16 MiB table or the 512 MiB one), DEPTH
// stages in flight, K 4,096 a tile (8 tiles) or, RESIDENT, K 256 (1,024 tiles); BESIDE: 8 solver warps a CTA (warps 4 to 11) sweeping
// tensor memory's other 256 columns with the three-instruction sweep at x32 (`g9.sweep.three.n32`'s) until the pair ends. Stamps
// (ns): word 0 the producer's last load issued, 1 the issuer's end.
//
// `pd_clu<CX, CY, DEPTH>`: A CLUSTER OF CX x CY CTAs, every CTA its own `cta_group::1` M128 N256 K16 SS chain: CX token blocks of
// one head share B (each CTA of a head loads N / CX rows of the stage, multicast to the CX CTAs of the head) and CY heads of a token
// block share A (each CTA loads 128 / CY rows, multicast to the CY CTAs of the token block); CY 1 is a cluster of CX on token
// blocks of one head with A each CTA's own. A stage is freed when every CTA that takes a load from this one has committed it (the
// commit multicast to the CTAs of the row and the column, CX + CY - 1 arrivals).
#pragma once
#include "diag_fed.cuh"

namespace probes {

constexpr int kPairColumns = 512;

//: tensor memory of a CTA pair: warp 0 of each CTA allocates (`cta_group::2`) its columns and frees them after the cluster has
__device__ __forceinline__ void tm_alloc2(uint32_t* base) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  if (threadIdx.x < 32) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(smem_of(base)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  }
#endif
}

__device__ __forceinline__ void tm_free2(uint32_t base) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (threadIdx.x < 32) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" ::"r"(base));
#endif
}

//: one `cta_group::2` step of kind::f16, A and B shared descriptors, issued by a converged warp and predicated on `one`
__device__ __forceinline__ void pair_mma(uint32_t d, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t acc, uint32_t one) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("{.reg .pred p, e; setp.ne.b32 p, %4, 0; setp.ne.b32 e, %5, 0;\n"
               "@e tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;}" ::"r"(d), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(acc),
               "r"(one));
#endif
}

__device__ __forceinline__ void pair_commit_both(uint32_t bar, uint32_t one) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("{.reg .pred e; setp.ne.b32 e, %2, 0;\n"
               "@e tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;}"
               ::"r"(bar), "h"(static_cast<uint16_t>(3)), "r"(one) : "memory");
#endif
}

//: an arrival on the same barrier of the CTA of cluster rank `rank`
__device__ __forceinline__ void arrive_remote(uint32_t bar, uint32_t rank) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("{.reg .b32 ra;\n mapa.shared::cluster.u32 ra, %0, %1;\n mbarrier.arrive.release.cluster.shared::cluster.b64 _, [ra];}"
               ::"r"(bar), "r"(rank) : "memory");
#endif
}

// ---- the layout

constexpr uint32_t kPairSentinel = 63;
//: a K-major no-swizzle tile's byte of row r, K element k (bf16): core matrices of 8 rows x 16 bytes, 128 bytes apart along K and 256 along rows
__host__ __device__ constexpr int pair_tile_byte(int r, int k) { return (r / 8) * 256 + (k / 8) * 128 + (r % 8) * 16 + (k % 8) * 2; }

template <int MODE>
__global__ void __launch_bounds__(128, 1) pd_pair_layout(uint32_t* dump, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint8_t a_tile[4096];
  __shared__ __align__(1024) uint8_t b_tile[8192];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t done;
  uint32_t rank = 0;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  for (int i = threadIdx.x; i < 128 * 16; i += blockDim.x) {
    const int r = i / 16, k = i % 16, v = static_cast<int>(bf16_of(static_cast<float>(pd_a_row(128 * rank + r))));
    *reinterpret_cast<uint16_t*>(a_tile + pair_tile_byte(r, k)) = static_cast<uint16_t>(v);
  }
  for (int i = threadIdx.x; i < 256 * 16; i += blockDim.x) {
    const int r = i / 16, k = i % 16;
    int v = kPairSentinel;
    if (MODE == 0 && r < 128) v = b_value(1, 128 * rank + r);
    if (MODE == 1 && rank == 0) v = b_value(1, r);
    *reinterpret_cast<uint16_t*>(b_tile + pair_tile_byte(r, k)) = static_cast<uint16_t>(bf16_of(static_cast<float>(v)));
  }
  tc_tiles_done();
  tm_alloc2(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&done), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  const uint32_t base = base_s;
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  if (threadIdx.x < 32 && rank == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    pair_mma(t, tc_desc(smem_of(a_tile)), tc_desc(smem_of(b_tile)), idesc_f16(256, 256), 0, one);
    pair_commit_both(smem_of(&done), one);
  }
  dwait(smem_of(&done), 0, err);
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 256, dump);
  tm_free2(base);
#endif
}

//: the host's reading of a cell: the value B has at column n under each reading, MODE 0 / 1
__host__ inline int pair_b_each(int mode, int n) { return mode == 0 ? b_value(1, n) : (n < 128 ? b_value(1, n) : static_cast<int>(kPairSentinel)); }
__host__ inline int pair_b_issuer(int mode, int n) { return mode == 0 ? (n < 128 ? b_value(1, n) : static_cast<int>(kPairSentinel)) : b_value(1, n); }

inline void pd_pair_layout_case(Diag& x, const DiagCase& c) {
  const int mode = static_cast<int>(c.p[0]);
  cudaLaunchConfig_t config{};
  config.blockDim = dim3(128);
  config.dynamicSmemBytes = 0;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = 2;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  config.attrs = &attr;
  config.numAttrs = 1;
  const auto k = mode == 0 ? pd_pair_layout<0> : pd_pair_layout<1>;
  config.gridDim = dim3(x.d.sms / 2 * 2);
  int clusters = 0;
  CK(cudaOccupancyMaxActiveClusters(&clusters, k, &config));
  const int S = 2 * std::min(x.d.sms / 2, clusters);
  config.gridDim = dim3(S);
  Result r;
  r.c = &c;
  std::vector<Sample> t = timed(x, S, [&] { CK(cudaLaunchKernelEx(&config, k, x.scratch, x.err, x.d.spans)); }, kDiagRepeats, true);
  std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * 256);
  CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
  //: per CTA parity and column half: the cells that match each reading (a cell where the two readings agree matches both)
  long long each[2][2] = {}, issuer[2][2] = {}, total[2][2] = {}, neither = 0, cells = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int l = 0; l < 128; ++l)
      for (int n = 0; n < 256; ++n, ++cells) {
        const int rank = cta % 2, half = n / 128, a = pd_a_row(128 * rank + l);
        const uint32_t got = d[(static_cast<size_t>(cta) * 128 + l) * 256 + n];
        const bool e = got == pd_bits(16.0f * a * pair_b_each(mode, n)), i = got == pd_bits(16.0f * a * pair_b_issuer(mode, n));
        each[rank][half] += e;
        issuer[rank][half] += i;
        ++total[rank][half];
        neither += !e && !i;
      }
  r.check(counted(neither, cells, "cells of D matching neither reading (each CTA's own half from its own shared memory; the issuing CTA's alone)"));
  r.check(waits_check(x, S));
  const auto verdict = [&](int rank, int half) {
    const bool e = each[rank][half] == total[rank][half], i = issuer[rank][half] == total[rank][half];
    return std::string(e && i ? "both readings (the two agree here)" : e ? "each CTA's own half from its own shared memory"
                                                                 : i ? "the issuing CTA's shared memory alone" : "neither reading");
  };
  std::string words = "{";
  for (int rank = 0; rank < 2; ++rank)
    for (int half = 0; half < 2; ++half)
      words += std::string(rank + half ? ", " : "") + "\"cta" + std::to_string(rank) + "_columns_" + (half ? "128_255" : "0_127") + "\": \"" +
               verdict(rank, half) + "\"";
  r.member("d_proves_it_read", words + "}");
  r.member("operand_placement", "\"the step's A and B descriptors are CTA-relative offsets (the even CTA's smem_of; the instruction names no CTA): the PTX ISA's cta_group::2 reads A's rows and B's half r from CTA r's shared memory at that offset; this case's D states what the card did\"");
  r.add("span_cycles", "the launch's span (one step, its commit and the wait) in cycles", span_cycles(x, t, 1));
  write_result(x, r);
}

// ---- the fed pair

//: the warmed 32 MiB A table (4,096 rows x K 4,096)
inline uint16_t* pd_a32() {
  static uint16_t* t = nullptr;
  if (!t) {
    CK(cudaMalloc(&t, 4096ull * 4096 * 2));
    pd_fill<<<4096, 256>>>(t, 4096, 12, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
  }
  return t;
}

template <int DEPTH, bool RESIDENT, bool BESIDE>
__global__ void __launch_bounds__(BESIDE ? 384 : 128, 1)
    pd_pair(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, PdFed2Args q, uint32_t* dump, uint32_t* chk,
            unsigned long long* counts, unsigned long long* st, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t full[DEPTH], peer[DEPTH], empty[DEPTH], a_bar, done;
  __shared__ volatile int flag;
  constexpr int a_stage = RESIDENT ? 0 : 16384, b_stage = 16384, slot = a_stage + b_stage, resident = RESIDENT ? 65536 : 0;
  constexpr int KS = RESIDENT ? 4 : 64;
  uint32_t rank = 0;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  tm_alloc2(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < DEPTH; ++i) {
      bar_init(smem_of(&full[i]), 1);
      bar_init(smem_of(&peer[i]), 1);
      bar_init(smem_of(&empty[i]), 1);
    }
    bar_init(smem_of(&a_bar), 1);
    bar_init(smem_of(&done), 1);
    flag = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  const uint32_t base = base_s;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  if constexpr (BESIDE) tm_fill(base, 256, 256, [](uint32_t l, int col) { return pd_logit_bits(static_cast<int>(l), col + 256); });
  if (RESIDENT && threadIdx.x == 32) {
    const uint32_t bar = smem_of(&a_bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(resident) : "memory");
#pragma unroll 1
    for (int c = 0; c < 4; ++c)
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(smem_of(dyn + c * 16384)), "l"(&amap), "r"(c * 64), "r"(0), "r"(bar) : "memory");
  }
  if (RESIDENT) dwait(smem_of(&a_bar), 0, err);
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int stages = q.tiles * KS;
  const uint32_t slots = smem_of(dyn + resident);
  const PdFedArgs pq{q.tiles, q.b_mask, q.b_spread, q.a_mask};
  if (threadIdx.x == 32) {
    //: THE PRODUCER: this CTA's A rows and its half of B's columns
#pragma unroll 1
    for (int g = 0; g < stages; ++g) {
      const int sl = g % DEPTH, n = g / DEPTH, t = g / KS, kq = g % KS;
      if (n > 0) dwait(smem_of(&empty[sl]), (n - 1) & 1, err);
      const uint32_t bar = smem_of(&full[sl]), at = slots + sl * slot;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(slot) : "memory");
      const uint32_t brow = pd_fed_brow(pq, 256, blockIdx.x / 2, t, gridDim.x / 2) + 128 * rank;
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(at + a_stage), "l"(&bmap), "r"(64 * kq), "r"(brow), "r"(bar) : "memory");
      if constexpr (!RESIDENT)
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     ::"r"(at), "l"(&amap), "r"(64 * kq), "r"(pd_fed_arow(pq, blockIdx.x, t, gridDim.x)), "r"(bar) : "memory");
    }
    stamp_ns(st, 0, s);
  } else if (threadIdx.x == 64 && rank == 1) {
    //: THE RELAY: the odd CTA's stage landed, told to the even CTA's issuer
#pragma unroll 1
    for (int g = 0; g < stages; ++g) {
      dwait(smem_of(&full[g % DEPTH]), (g / DEPTH) & 1, err);
      arrive_remote(smem_of(&peer[g % DEPTH]), 0);
    }
  } else if (w == 0) {
    const uint32_t d = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    constexpr uint32_t id = idesc_f16(256, 256);
    if (rank == 0) {
#pragma unroll 1
      for (int g = 0; g < stages; ++g) {
        const int sl = g % DEPTH, n = g / DEPTH, kq = g % KS;
        dwait(smem_of(&full[sl]), n & 1, err);
        dwait(smem_of(&peer[sl]), n & 1, err);
        asm volatile("tcgen05.fence::after_thread_sync;");
        const uint32_t at = slots + sl * slot;
        const uint64_t ad = RESIDENT ? pd_sw128(smem_of(dyn + kq * 16384)) : pd_sw128(at), bd = pd_sw128(at + a_stage);
#pragma unroll
        for (int j = 0; j < 4; ++j) pair_mma(d, ad + 2 * j, bd + 2 * j, id, (kq > 0 || j > 0) ? 1u : 0u, one);
        pair_commit_both(smem_of(&empty[sl]), one);
      }
      pair_commit_both(smem_of(&done), one);
    }
    dwait(smem_of(&done), 0, err);
    if (lane == 0) {
      if (rank == 0) stamp_ns(st, 1, s);
      flag = 1;
    }
  } else if (BESIDE && w >= 4 && w < 12) {
    //: THE SWEEP BESIDE: each warp its lane quarter's 32 rows x 128 of columns 256 to 511, x32 chunks, the next chunk's load in flight
    const uint32_t at = base + ((32u * (w % 4)) << 16) + 256u + 128u * ((w - 4) / 4);
    uint32_t buf[2][32], check = 0;
    int sweeps = 0;
    pd_ld<kPd32x32b, 32>(at, buf[0]);
#pragma unroll 1
    for (; !flag; ++sweeps) {
      float m = __uint_as_float(0xFF800000u), sum = 0.0f, scaled = 0.0f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        wait_ld();
        pd_ld<kPd32x32b, 32>(at + static_cast<uint32_t>(((c + 1) % 4) * 32), buf[(c + 1) & 1]);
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
    chk[blockIdx.x * 384 + threadIdx.x] = check;
    if (lane == 0) {
      counts[gridDim.x + blockIdx.x * 8 + (w - 4)] = static_cast<unsigned long long>(sweeps);
      stamp_ns(st, 2, s);
    }
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 256, dump);
  tm_free2(base);
#endif
}

using PdPairKernel = void (*)(const CUtensorMap, const CUtensorMap, PdFed2Args, uint32_t*, uint32_t*, unsigned long long*, unsigned long long*,
                              uint32_t*, Span*);

inline PdPairKernel pd_pair_of(bool resident, int depth, bool beside) {
  if (beside) return resident ? pd_pair<3, true, true> : pd_pair<4, false, true>;
  if (resident) return depth == 2 ? pd_pair<2, true, false> : pd_pair<3, true, false>;
  return depth == 2 ? pd_pair<2, false, false> : depth == 3 ? pd_pair<3, false, false> : pd_pair<4, false, false>;
}

//: A FED-PAIR CASE: p = {resident, depth, B past the L2, A from the 512 MiB table, beside}
inline void pd_pair_case(Diag& x, const DiagCase& c) {
  const bool resident = c.p[0] != 0, bbig = c.p[2] != 0, abig = c.p[3] != 0, beside = c.p[4] != 0;
  const int depth = static_cast<int>(c.p[1]);
  PdTables& tb = pd_tables();
  const int K = resident ? 256 : 4096;
  PdFed2Args q{};
  q.tiles = x.quick ? 1 : resident ? 1024 : 8;
  q.chain_steps = 0;
  const uint64_t brows = resident ? 4096 : bbig ? 65536 : 2048;
  q.b_mask = static_cast<uint32_t>(brows / 256 - 1);
  q.b_spread = resident ? 0 : static_cast<uint32_t>(bbig);
  q.a_mask = resident ? 0 : abig ? 511 : 31;
  const CUtensorMap amap = resident ? pd_map(tb.a_res, 256, 128, 64, 128, true)
                                    : pd_map(abig ? tb.a_big : pd_a32(), 4096, abig ? 65536 : 4096, 64, 128, true);
  uint16_t* btab = resident ? tb.b_res : bbig ? tb.b_big : tb.b_l2;
  const CUtensorMap bmap = pd_map(btab, K, brows, 64, 128, true);
  PdPairKernel k = pd_pair_of(resident, depth, beside);
  const int slot = (resident ? 0 : 16384) + 16384, nd = beside ? (resident ? 3 : 4) : depth;
  const int dynamic = std::max(kDiagOccupy, (resident ? 65536 : 0) + nd * slot);
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
  cudaLaunchConfig_t config{};
  config.blockDim = dim3(beside ? 384 : 128);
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
  uint32_t* chk = x.d.sums;
  unsigned long long* counts = reinterpret_cast<unsigned long long*>(x.scratch + (size_t{14} << 20));
  Result r;
  r.c = &c;
  std::vector<Sample> t = timed(x, S, [&] {
    CK(cudaLaunchKernelEx(&config, k, amap, bmap, q, x.scratch, chk, counts, x.stamps, x.err, x.d.spans));
  }, kDiagRepeats, true);
  long long uv = 0;
  for (int kk = 0; kk < K; ++kk) uv += static_cast<long long>(pd_u(kk)) * pd_v(kk);
  std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * 256);
  CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  const PdFedArgs pq{q.tiles, q.b_mask, q.b_spread, q.a_mask};
  for (int cta = 0; cta < S; ++cta) {
    const uint32_t arow = resident ? 0 : pd_fed_arow(pq, cta, q.tiles - 1, S);
    const uint32_t brow = pd_fed_brow(pq, 256, cta / 2, q.tiles - 1, S / 2);
    for (int l = 0; l < 128; ++l)
      for (int col = 0; col < 256; ++col, ++checked) {
        const long long want = static_cast<long long>(pd_a_row(arow + l)) * pd_b_row(brow + col) * uv;
        wrong += d[(static_cast<size_t>(cta) * 128 + l) * 256 + col] != pd_bits(static_cast<float>(want));
      }
  }
  r.check(counted(wrong, checked, "the last tile's accumulator words of both CTAs (a(row) b(row) x the sum of u v over K)"));
  if (beside) {
    std::vector<unsigned long long> sw(static_cast<size_t>(S) * 8);
    CK(cudaMemcpy(sw.data(), counts + S, sw.size() * 8, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> got(static_cast<size_t>(S) * 384);
    CK(cudaMemcpy(got.data(), chk, got.size() * 4, cudaMemcpyDeviceToHost));
    long long bad = 0;
    for (int cta = 0; cta < S; ++cta)
      for (int th = 128; th < 384; ++th) {
        const int w = th / 32, row = 32 * (w % 4) + th % 32, half = (w - 4) / 4;
        float m = -INFINITY, sum = 0, scaled = 0;
        for (int col = 256 + 128 * half; col < 384 + 128 * half; ++col) {
          const float v = static_cast<float>(pd_logit(row, col));
          m = std::max(m, v);
          sum += v;
          scaled += v * 0.5f;
        }
        const uint32_t one = pd_bits(m) + 3u * pd_bits(sum) + 5u * pd_bits(scaled);
        bad += got[static_cast<size_t>(cta) * 384 + th] != one * static_cast<uint32_t>(sw[cta * 8 + (w - 4)]);
      }
    r.check(counted(bad, static_cast<long long>(S) * 256, "solver threads' checksums of their rows' max and sums (x their sweeps)"));
    double sweeps = 0;
    for (unsigned long long v : sw) sweeps += static_cast<double>(v) / sw.size();
    std::vector<double> lpc;
    for (const Sample& a : t) lpc.push_back(sweeps * 128 * 128 * 2 / (a.stamps[2] * card_ghz(x)));
    r.add("sweep_logits_per_cycle", "the solvers' logits a cycle an SM (their sweeps of 128 rows x 256 columns over their end)", lpc);
  }
  r.check(waits_check(x, S));
  const double ghz = card_ghz(x), steps = static_cast<double>(q.tiles) * (resident ? 4 : 64) * 4;
  std::vector<double> spc, cps;
  for (const Sample& a : t) {
    spc.push_back(steps / (2.0 * a.stamps[1] * ghz));
    cps.push_back(a.stamps[1] * ghz / steps);
  }
  r.add("steps_per_cycle", "M256 N256 K16 pair steps a cycle an SM, a pair's step counted over its two SMs (the card's unit; the static row: 0.00390)", spc);
  r.add("cycles_per_step", "cycles a pair step (the pair's, both SMs at once)", cps);
  const double a_bytes = resident ? 0 : static_cast<double>(S) * q.tiles * 64 * 16384, b_bytes = static_cast<double>(S) * q.tiles * (resident ? 4 : 64) * 16384;
  std::vector<double> l2, hbm;
  for (const Sample& a : t) {
    l2.push_back((a_bytes + b_bytes) / a.span_ns);
    hbm.push_back(((abig ? a_bytes : 0) + (bbig ? b_bytes : 0)) / a.span_ns);
  }
  r.add("l2_bytes_per_ns", "the operands' bytes a nanosecond through the L2, every SM at once (A a CTA's own, B a half a CTA: each B byte fetched once a pair)", l2);
  r.add("hbm_bytes_per_ns", "the operands' bytes a nanosecond read from HBM (the tables past the L2's: the 512 MiB ones), every SM at once", hbm);
  r.member("ctas", std::to_string(S));
  write_result(x, r);
}

}  // namespace probes
