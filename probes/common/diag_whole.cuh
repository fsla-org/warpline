// probes/common/diag_whole.cuh -- GROUP 7, THE TILE PAIR WHOLE AND THE READ BLOCK THROUGH REGISTERS (the intra's third request, cases 4 and 7;
// docs/specs/probes/diagnostics.md#the-groups-sm_100a), sm_100a's alone.
//
// `whole_pipe<ROT, SETS, AHEAD, ROUTE>`: the kernel's tile pair, the second request's case 1 at 4 stages (`diag_pipe.cuh`'s `intra_pipe`: warp 0 issues, warp 1's first lane
// copies a tile pair's coefficients (two 16 KiB bulk copies) and values (the tile-mode copy), the coefficient and value rings apart, the Grams AHEAD tile pairs before the value
// groups, a commit a level) with ONE OF
//   - the SCALE WARPS of `diag_score.cuh` (ROT 0 serial, 1 rotated; warps 2 to 9, the lane quarter a warp's `w % 4`) on it: the Gram into a tile waits the tile's FREE barrier, the
//     value group waits the weights the scale warps stored (a chain), SETS weight sets;
//   - the READ BLOCK THROUGH REGISTERS (ROUTE): four warps (2 to 5, one a lane quarter), a thread's lane its token (lanes 0 to 63 the first tile's lines, 64 to 127 the second's), for
//     a K32 slice two 16-byte `ld.global` (`.cg`, `.ca` or no hint) of its token's line of the slice's two 16-digit blocks from `[tile][16-digit block][64 lines][16 bytes]` and
//     one `tcgen05.st.32x32b.x8` at the slice's columns (the TS A at column kPipeA + 8 slice), the loads of a trip (4 slices) issued before the stores that use them:
//       kWBeside: block after block, unsynchronized, beside the pipeline (or, no pipeline, `blocks` blocks alone);
//       kWBlock: THE KERNEL'S FORM: the four warps are the drain warps and hold a whole next read block (32 loads a thread) in registers: the loads start when the issuer has issued
//                the Gram of the block's second to last tile pair, the stores when the last Gram has committed (its columns free), and the first Gram of the next block waits them;
//                every `block_pairs` tile pairs a new block (a different region of the table, the host's final A the last block's);
//       kWSlice: THE DEGRADED FORM: `slices` slices (1: 4 KiB, 9: 36 KiB) brought again before every tile pair's Gram, their loads issued ahead and their stores after the Gram before
//                has committed.
// The read block's A (the TS step's, tensor memory columns kPipeA on) is zero where a route writes it (beside, alone) and the block's words elsewhere. THE CHECK: a TS Gram stepped
// from what the route wrote equals the host's sums by a K-varying B, every word; the score tiles, the accumulator and the weights as the pipeline's.
#pragma once
#include "diag_score.cuh"

namespace probes {

enum WholeRoute : int { kWNone = 0, kWBeside = 1, kWBlock = 2, kWSlice = 3 };
constexpr const char* kWholeRouteNames[] = {"none", "beside", "kernel_form", "slices_every_tile_pair"};
constexpr const char* kWholeHintNames[] = {"no hint", ".cg", ".ca"};
constexpr int kWholeStages = 4, kWholeOwn = 32;

struct WholeArgs {
  int pairs, blocks, block_pairs, slices, hint, place, source;
  const uint8_t* coef;
  const uint8_t* table;
  unsigned long long* stats;  //: the scale warps' stat words (kScoreMaxWarps x kScoreSt a CTA), the launch's own
  unsigned long long* own;    //: a CTA's kWholeOwn words
};

//: the table's pair of tiles of CTA `cta` for level `level` of read block `bsel` (block 0 the second request's `pipe_pair`)
__host__ __device__ inline uint32_t whole_pair(uint32_t cta, int level, int bsel) { return copy_offset(cta, level + 2 * bsel, 2 * kReadTile) / kReadTile; }
//: the table's byte of token `token`'s line in level `level`'s digit block `block` of read block `bsel`, byte j
__host__ __device__ inline uint32_t whole_offset(uint32_t cta, int level, int token, int block, int j, int bsel) {
  return (whole_pair(cta, level, bsel) + token / 64) * kReadTile + block * 1024 + (token % 64) * 16 + j;
}
//: the word of token `token`'s A at the read block's column c of read block `bsel`
__host__ __device__ inline uint32_t whole_a_word(const uint8_t* table, uint32_t cta, int token, int c, int bsel) {
  const int k = c / 8, w = c % 8;
  const uint32_t at = whole_offset(cta, k / 8, token, 2 * (k % 8) + w / 4, 4 * (w % 4), bsel);
  return table[at] | table[at + 1] << 8 | table[at + 2] << 16 | static_cast<uint32_t>(table[at + 3]) << 24;
}
//: the weight word (a bf16 pair) of a token whose two levels' Gram words are s0 and s1: the scale warps' arithmetic (float products in the fragment's order)
__host__ __device__ inline uint32_t whole_weight_bits(uint32_t s0, uint32_t s1, int token) {
  const float a = static_cast<float>(static_cast<int>(s0)), b = static_cast<float>(static_cast<int>(s1));
  const float p = a * b;
  const float w = p * frag_scale(token % 32) * kScoreRegScale;
  return bf16_pair(w);
}
//: the Gram word of token `token` for level `level` of block `bsel` (B ones, K 256): the sum of the token's 256 bytes
inline uint32_t whole_gram_word(const uint8_t* table, uint32_t cta, int token, int level, int bsel) {
  uint32_t sum = 0;
  for (int b = 0; b < 16; ++b)
    for (int j = 0; j < 16; ++j) sum += table[whole_offset(cta, level, token, b, j, bsel)];
  return sum;
}

inline float whole_bf16_float(uint32_t half) {
  const uint32_t u = half << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

__device__ __forceinline__ uint4 whole_ldg(const uint8_t* p, int hint) {
  uint4 v;
  if (hint == 1)
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  else if (hint == 2)
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  else
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

//: N slices from slice s0 of read block `bsel`: two 16-byte loads a slice (the slice's two 16-digit blocks)
template <int N>
__device__ __forceinline__ void whole_loads(uint4 (&v)[2 * N], const uint8_t* table, uint32_t cta, int token, int s0, int bsel, int hint) {
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const int s = s0 + i;
    v[2 * i] = whole_ldg(table + whole_offset(cta, s / 8, token, 2 * (s % 8), 0, bsel), hint);
    v[2 * i + 1] = whole_ldg(table + whole_offset(cta, s / 8, token, 2 * (s % 8) + 1, 0, bsel), hint);
  }
}
//: the slices' stores: one `tcgen05.st.32x32b.x8` a slice at the warp's lane quarter, columns kPipeA + 8 s
template <int N>
__device__ __forceinline__ void whole_stores(const uint4 (&v)[2 * N], uint32_t at, int s0) {
#pragma unroll
  for (int i = 0; i < N; ++i)
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"r"(at + static_cast<uint32_t>(kPipeA + 8 * (s0 + i))), "r"(v[2 * i].x),
                 "r"(v[2 * i].y), "r"(v[2 * i].z), "r"(v[2 * i].w), "r"(v[2 * i + 1].x), "r"(v[2 * i + 1].y), "r"(v[2 * i + 1].z), "r"(v[2 * i + 1].w));
}

template <int ROT, int SETS, int AHEAD, int ROUTE>
__global__ void __launch_bounds__(ROT >= 0 ? 320 : 192) __maxnreg__(ROT >= 0 ? 200 : 255)
    whole_pipe(const __grid_constant__ CUtensorMap vmap, WholeArgs q, uint32_t* dump, unsigned long long* st, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  constexpr int S = kWholeStages, SCORE = ROT >= 0, SW = 8;
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t cfull[S], vfull[S], empty[S], cempty[S], cbar[2], fbar[2], wbar[4], rtrig, rready, done;
  __shared__ uint32_t t_issue[8], t_store[64], t_commit, route_cycles, route_blocks;
  __shared__ volatile int flag;
  __shared__ int route_done;
  constexpr int stg = pipe_stage(true, 72), coef = pipe_coef(true), w0 = pipe_w0(true), acc = pipe_acc(true);
  uint8_t* stages = dyn;
  uint8_t* cb = stages + S * stg;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int sl = 0; sl < S; ++sl) {
    uint8_t* sg = stages + sl * stg;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) reinterpret_cast<uint32_t*>(sg + coef + pipe_val(72))[i] = 0x3F803F80u;
  }
  for (int i = threadIdx.x; i < kPipeCheckB; i += blockDim.x) {
    const int g = i / 256, c = (i % 256) / 128, r = (i % 128) / 16, b = i % 16;
    cb[i] = static_cast<uint8_t>(pipe_check_b(8 * g + r, 16 * c + b));
  }
  tc_tiles_done();
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < S; ++i) {
      bar_init(smem_of(&cfull[i]), 1);
      bar_init(smem_of(&vfull[i]), 1);
      bar_init(smem_of(&empty[i]), 1);
      bar_init(smem_of(&cempty[i]), 1);
    }
    for (int i = 0; i < 2; ++i) {
      bar_init(smem_of(&cbar[i]), 1);
      bar_init(smem_of(&fbar[i]), SW);
    }
    for (int i = 0; i < 4; ++i) bar_init(smem_of(&wbar[i]), SW);
    bar_init(smem_of(&rtrig), 1);
    bar_init(smem_of(&rready), 4);
    bar_init(smem_of(&done), 1);
    flag = 0;
    route_cycles = 0;
    route_blocks = 0;
    route_done = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  //: tensor memory: the score tiles and the accumulator 0; the weight set (fixed unless the scale warps write it); the read block's A: the block's words, zero where a route writes it
  tm_fill(base, 0, kPipeA, [&](uint32_t l, int c) -> uint32_t {
    if (!SCORE && c >= w0 && c < w0 + 32) return a_word(kF16, 0, l);
    return 0u;
  });
  tm_fill(base, kPipeA, 512 - kPipeA, [&](uint32_t l, int c) -> uint32_t {
    const int slice = (c - kPipeA) / 8;
    const bool zero = ROUTE == kWBeside || (ROUTE == kWSlice && slice < q.slices);
    return zero ? 0u : whole_a_word(q.table, blockIdx.x, static_cast<int>(l), c - kPipeA, 0);
  });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const uint32_t sga = smem_of(stages);
  unsigned long long wait_c = 0, wait_v = 0, wait_empty = 0, free_wait = 0, gap = 0, gaps = 0, rgap = 0, rgaps = 0, mine = 0;
  if (w == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
#pragma unroll 1
    for (int p = 0; p < q.pairs + AHEAD; ++p) {
      if (p < q.pairs) {
        const int sl = p % S;
        {
          const unsigned long long a0 = clock64();
          dwait(smem_of(&cfull[sl]), (p / S) & 1, err);
          wait_c += clock64() - a0;
        }
        if constexpr (ROUTE == kWBlock) {
          if (p > 0 && p % q.block_pairs == 0) {
            dwait(smem_of(&rready), (p / q.block_pairs - 1) & 1, err);
            //: the cycles from the last Gram's commit seen by the route warps to this first Gram step
            rgap += clock32() - sh_get32(smem_of(&t_commit));
            ++rgaps;
          }
        }
        if constexpr (ROUTE == kWSlice) dwait(smem_of(&rready), p & 1, err);
        asm volatile("tcgen05.fence::after_thread_sync;");
        const unsigned long long c0 = clock64();
        const uint32_t sg = sga + sl * stg;
#pragma unroll
        for (int lv = 0; lv < 2; ++lv) {
          if constexpr (SCORE) {
            if (p > 0) {
              const unsigned long long a0 = clock64();
              dwait(smem_of(&fbar[lv]), (p - 1) & 1, err);
              free_wait += clock64() - a0;
              asm volatile("tcgen05.fence::after_thread_sync;");
            }
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int k = 8 * lv + i;
            i8_step<true>(t + 64 * lv, t + kPipeA + 8 * k, 0, tc_desc(sg + k * 2048), idesc_u8(128, 64), i != 0, one);
          }
          sh_put32(smem_of(&t_issue[(p & 3) * 2 + lv]), clock32());
          tc_commit_warp(smem_of(&cbar[lv]), one);
        }
        tc_commit_warp(smem_of(&cempty[sl]), one);
        mine += clock64() - c0;
        if constexpr (ROUTE == kWBlock) {
          if ((p + 2) % q.block_pairs == 0 && p + 2 < q.pairs)
            asm volatile("{.reg .pred e; setp.ne.b32 e, %1, 0;\n@e mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];}" ::"r"(smem_of(&rtrig)), "r"(one) : "memory");
        }
      }
      const int pv = p - AHEAD;
      if (pv >= 0 && pv < q.pairs) {
        const int sl = pv % S;
        {
          const unsigned long long a0 = clock64();
          dwait(smem_of(&vfull[sl]), (pv / S) & 1, err);
          wait_v += clock64() - a0;
        }
        if constexpr (SCORE) {
          dwait(smem_of(&wbar[pv & 3]), (pv >> 2) & 1, err);
        }
        asm volatile("tcgen05.fence::after_thread_sync;");
        const unsigned long long c0 = clock64();
        const uint64_t bd = pd_sw128(sga + sl * stg + coef);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dmma_warp(t + acc, t + (SETS == 2 && (pv & 1) ? kScoreSecondSet : w0) + 8 * j, bd + 2 * j, idesc_f16(128, 72), 1, one);
          if constexpr (SCORE) {
            if (j == 0) {
              const uint32_t now = clock32();
              uint32_t since = 0xFFFFFFFFu;
#pragma unroll
              for (int qq = 0; qq < SW; ++qq) since = min(since, now - sh_get32(smem_of(&t_store[(pv & 3) * 16 + qq])));
              gap += since;
              ++gaps;
            }
          }
        }
        tc_commit_warp(smem_of(&empty[sl]), one);
        mine += clock64() - c0;
      }
    }
    if (q.pairs > 0) {
      tc_commit_warp(smem_of(&done), one);
      dwait(smem_of(&done), 0, err);
      if (lane == 0) stamp_ns(st, 0, s);
    }
    if (lane == 0) {
      q.own[blockIdx.x * kWholeOwn + 0] = wait_c;
      q.own[blockIdx.x * kWholeOwn + 1] = wait_v;
      q.own[blockIdx.x * kWholeOwn + 3] = free_wait;
      q.own[blockIdx.x * kWholeOwn + 4] = gap;
      q.own[blockIdx.x * kWholeOwn + 5] = gaps;
      q.own[blockIdx.x * kWholeOwn + 8] = rgap;
      q.own[blockIdx.x * kWholeOwn + 9] = rgaps;
      q.own[blockIdx.x * kWholeOwn + 10] = mine;
      flag = 1;
    }
  } else if (w == 1 && q.pairs > 0) {
    if (lane == 0) {
#pragma unroll 1
      for (int p = 0; p < q.pairs; ++p) {
        const int sl = p % S, n = p / S;
        if (n > 0) {
          const unsigned long long a0 = clock64();
          dwait(smem_of(&cempty[sl]), (n - 1) & 1, err);
          wait_empty += clock64() - a0;
        }
        const uint32_t sg = sga + sl * stg, cbr = smem_of(&cfull[sl]), vb = smem_of(&vfull[sl]);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(cbr), "r"(pipe_coef_copied(true)) : "memory");
#pragma unroll
        for (int l = 0; l < 2; ++l)
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       ::"r"(sg + l * 16384), "l"(q.source ? q.coef + (q.source == 1 ? blockIdx.x : 0u) * 524288ull + ((2 * p + l) % 32) * 16384ull : q.coef + copy_offset(blockIdx.x, 2 * p + l, 16384)),
                         "n"(16384), "r"(cbr) : "memory");
        if (n > 0) {
          const unsigned long long a0 = clock64();
          dwait(smem_of(&empty[sl]), (n - 1) & 1, err);
          wait_empty += clock64() - a0;
        }
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(vb), "r"(pipe_val(72)) : "memory");
        const uint32_t at = q.source ? (q.source == 1 ? blockIdx.x : 0u) * 256 + 64 * (p % 4) : copy_offset(blockIdx.x, p, 64 * 512) / 512;
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     ::"r"(sg + coef), "l"(&vmap), "r"(32 * (p % 4)), "r"(at), "r"(vb) : "memory");
      }
      q.own[blockIdx.x * kWholeOwn + 2] = wait_empty;
    }
  } else if (SCORE && w >= 2 && w < 2 + SW) {
    const uint32_t quarter = base + ((32u * (w % 4)) << 16);
    score_scale<ROT, SW, SETS, 2>(q.pairs, w, 2, lane, quarter, w0, smem_of(cbar), smem_of(fbar), smem_of(wbar), smem_of(empty), S, smem_of(t_issue), smem_of(t_store), err,
                                  q.stats + (static_cast<size_t>(blockIdx.x) * kScoreMaxWarps + w) * kScoreSt);
  } else if (ROUTE != kWNone && w >= 2 && w < 6) {
    const int qd = w % 4, token = 32 * qd + lane;
    const uint32_t quarter = base + ((32u * qd) << 16);
    unsigned long long cyc = 0, blocks = 0;
    if constexpr (ROUTE == kWBeside) {
      //: block after block (`blocks` of them alone, until the issuer ends beside)
#pragma unroll 1
      for (int b = 0; q.pairs > 0 ? !flag : b < q.blocks; ++b) {
        const uint32_t c0 = clock32();
#pragma unroll 1
        for (int trip = 0; trip < 4; ++trip) {
          uint4 v[8];
          whole_loads<4>(v, q.table, blockIdx.x, token, 4 * trip, 0, q.hint);
          whole_stores<4>(v, quarter, 4 * trip);
          tm_wait_st();
        }
        cyc += clock32() - c0;
        ++blocks;
      }
    } else if constexpr (ROUTE == kWBlock) {
      const int nblocks = q.pairs / q.block_pairs;
#pragma unroll 1
      for (int b = 1; b < nblocks; ++b) {
        dwait(smem_of(&rtrig), (b - 1) & 1, err);
        const uint32_t c0 = clock32();
        uint4 v[32];
        if (!q.place) {
          whole_loads<16>(v, q.table, blockIdx.x, token, 0, b, q.hint);
        }
        //: the last Gram of the previous block committed (both levels' steps done): its A columns are free
        dwait(smem_of(&cbar[1]), (b * q.block_pairs - 1) & 1, err);
        if (w == 2 && lane == 0) sh_put32(smem_of(&t_commit), clock32());
        if (!q.place) {
          whole_stores<16>(v, quarter, 0);
          tm_wait_st();
        }
        asm volatile("tcgen05.fence::before_thread_sync;");
        cyc += clock32() - c0;
        ++blocks;
        bar_arrive_first(smem_of(&rready));
      }
    } else {
      //: THE DEGRADED FORM: before every tile pair's Gram, `slices` slices again (the loads issued ahead, the stores after the Gram before has committed)
#pragma unroll 1
      for (int p = 0; p < q.pairs; ++p) {
        const uint32_t c0 = clock32();
        if (q.slices == 1) {
          uint4 v[2];
          whole_loads<1>(v, q.table, blockIdx.x, token, 0, 0, q.hint);
          if (p > 0) {
            dwait(smem_of(&cbar[0]), (p - 1) & 1, err);
            dwait(smem_of(&cbar[1]), (p - 1) & 1, err);
          }
          whole_stores<1>(v, quarter, 0);
        } else {
          uint4 v[18];
          whole_loads<9>(v, q.table, blockIdx.x, token, 0, 0, q.hint);
          if (p > 0) {
            dwait(smem_of(&cbar[0]), (p - 1) & 1, err);
            dwait(smem_of(&cbar[1]), (p - 1) & 1, err);
          }
          whole_stores<9>(v, quarter, 0);
        }
        tm_wait_st();
        asm volatile("tcgen05.fence::before_thread_sync;");
        cyc += clock32() - c0;
        ++blocks;
        bar_arrive_first(smem_of(&rready));
      }
    }
    if (lane == 0) {
      atomicAdd(&route_cycles, static_cast<uint32_t>(cyc));
      atomicAdd(&route_blocks, static_cast<uint32_t>(blocks));
    }
    __syncwarp();
    if (lane == 0 && atomicAdd(&route_done, 1) == 3) stamp_ns(st, 5, s);
  }
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_end(s);
  __syncthreads();
  if (threadIdx.x == 0) {
    q.own[blockIdx.x * kWholeOwn + 6] = route_cycles;
    q.own[blockIdx.x * kWholeOwn + 7] = route_blocks;
  }
  //: THE ROUTE'S CHECK: a TS Gram stepped from what the route wrote against the K-varying B, into the check's two tiles
  if (ROUTE != kWNone && w == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    asm volatile("tcgen05.fence::after_thread_sync;");
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const uint32_t d = t + kPipeCheck + 64 * (k / 8), accumulate = (k % 8) != 0;
      i8_step<true>(d, t + kPipeA + 8 * k, 0, tc_desc(smem_of(cb)), idesc_u8(128, 64), accumulate, one);
    }
    tc_commit_warp(smem_of(&done), one);
    dwait(smem_of(&done), q.pairs > 0 ? 1 : 0, err);
  }
  __syncthreads();
  tm_sync();
  tm_dump(base, 0, 512, dump);
  tm_free(base);
#endif
}

using WholeKernel = void (*)(const CUtensorMap, WholeArgs, uint32_t*, unsigned long long*, uint32_t*, Span*);

//: the instantiations: p = {rot (-1 no scale warps), sets, ahead, route}
inline WholeKernel whole_of(int rot, int sets, int ahead, int route) {
#define WHOLE(R, SE, AH, RO) if (rot == R && sets == SE && ahead == AH && route == RO) return whole_pipe<R, SE, AH, RO>;
  WHOLE(0, 2, 1, 0) WHOLE(1, 2, 1, 0) WHOLE(1, 2, 2, 0) WHOLE(0, 2, 2, 0)
  WHOLE(-1, 1, 1, 1) WHOLE(-1, 1, 1, 2) WHOLE(-1, 1, 1, 3)
#undef WHOLE
  return nullptr;
}

//: the host's expected words of a CTA's dump `d` (128 lanes x 512): the wrong count. `bsel` the read block the last Gram read, `pairs` the tile pairs, `score` the scale warps' weights
//: (sets weight sets) or the fixed weights, `route` the route's check tiles; `checked` counts the words compared
inline long long whole_dump_wrong(const uint32_t* d, const uint8_t* tab, uint32_t cta, int pairs, int bsel, bool score, int sets, bool route, long long& checked) {
  long long wrong = 0;
  const int nb = 72;
  for (int l = 0; l < 128; ++l) {
    const uint32_t* row = d + static_cast<size_t>(l) * 512;
    uint32_t sum[2];
    for (int tl = 0; tl < 2; ++tl) sum[tl] = whole_gram_word(tab, cta, l, tl, bsel);
    if (pairs > 0) {
      for (int tl = 0; tl < 2; ++tl)
        for (int col = 0; col < 64; ++col, ++checked) wrong += row[64 * tl + col] != sum[tl];
      const uint32_t weight_word = score ? whole_weight_bits(sum[0], sum[1], l) : a_word(kF16, 0, l);
      const float weight = score ? whole_bf16_float(weight_word & 0xFFFFu) : static_cast<float>(a_value(0, l));
      for (int col = 0; col < nb; ++col, ++checked) {
        const float want = static_cast<float>(pairs) * 64.0f * weight * (col < nb - 8 ? pipe_value(col % 64) : 1);
        wrong += row[160 + col] != host_bits_of(want);
      }
      for (int col = 0; col < 32; ++col, ++checked) wrong += row[128 + col] != weight_word;
      if (score && sets == 2)
        for (int col = 0; col < 32; ++col, ++checked) wrong += row[kScoreSecondSet + col] != weight_word;
    }
    if (route)
      for (int tl = 0; tl < 2; ++tl)
        for (int col = 0; col < 64; ++col, ++checked) {
          long long sm = 0;
          for (int kk = 0; kk < 8; ++kk)
            for (int kb = 0; kb < 32; ++kb) sm += static_cast<long long>(tab[whole_offset(cta, tl, l, 2 * kk + kb / 16, kb % 16, bsel)]) * pipe_check_b(col, kb);
          wrong += row[kPipeCheck + 64 * tl + col] != static_cast<uint32_t>(sm);
        }
  }
  return wrong;
}

//: A WHOLE CASE: p = {rot + 1 (0: no scale warps), sets, ahead, route, hint, place | alone << 1, slices, block_pairs}
inline void whole_case(Diag& x, const DiagCase& c) {
  const int rot = static_cast<int>(c.p[0]) - 1, sets = static_cast<int>(c.p[1]), ahead = static_cast<int>(c.p[2]), route = static_cast<int>(c.p[3]);
  const bool score = rot >= 0;
  const int S = x.d.sms, S_ = kWholeStages, stg = pipe_stage(true, 72);
  WholeArgs q{};
  const bool alone = route == kWBeside && ((c.p[5] >> 1) & 1) != 0;
  q.pairs = alone ? 0 : x.quick ? 8 : 1024;
  q.blocks = alone ? (x.quick ? 4 : 512) : 0;
  q.hint = static_cast<int>(c.p[4]);
  q.place = static_cast<int>(c.p[5] & 1);
  q.slices = static_cast<int>(c.p[6]);
  q.block_pairs = static_cast<int>(c.p[7]);
  q.source = 1;
  uint8_t *coef_own = nullptr, *value_own = nullptr;
  pipe_own_tables(S, coef_own, value_own);
  q.coef = coef_own;
  q.table = reinterpret_cast<const uint8_t*>(x.d.src);
  const CUtensorMap vmap = head_map(value_own, static_cast<uint64_t>(S) * 256);
  const size_t per_launch = static_cast<size_t>(S) * kScoreMaxWarps * kScoreSt;
  const size_t dump_words = static_cast<size_t>(S) * 128 * 512;
  unsigned long long* stats = reinterpret_cast<unsigned long long*>(x.scratch + ((dump_words + 4095) & ~size_t{4095}));
  unsigned long long* own = stats + per_launch * 9;
  if (reinterpret_cast<uint32_t*>(own + static_cast<size_t>(S) * kWholeOwn * 9) > x.scratch + kScratchWords) {
    std::fprintf(stderr, "diagnose: the whole pipeline's buffers do not fit the scratch\n");
    std::exit(2);
  }
  WholeKernel k = whole_of(rot, sets, ahead, route);
  const int dynamic = std::max(kDiagOccupy, S_ * stg + kPipeCheckB + 1024);
  occupy(k, dynamic - kDiagOccupy);
  const int threads = score ? 320 : 192;
  Result r;
  r.c = &c;
  int launches = 0;
  std::vector<Sample> t = timed(x, S, [&] {
    WholeArgs a = q;
    a.stats = stats + per_launch * static_cast<size_t>(launches % 9);
    a.own = own + static_cast<size_t>(S) * kWholeOwn * static_cast<size_t>(launches % 9);
    ++launches;
    k<<<S, threads, dynamic>>>(vmap, a, x.scratch, x.stamps, x.err, x.d.spans);
  }, kDiagRepeats, true);
  std::vector<uint8_t> tab(kCopyTable);
  CK(cudaMemcpy(tab.data(), x.d.src, kCopyTable, cudaMemcpyDeviceToHost));
  std::vector<uint32_t> d(dump_words);
  CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
  const int bsel = route == kWBlock && q.block_pairs > 0 ? (q.pairs - 1) / q.block_pairs : 0;
  long long wrong = 0, checked = 0;
  for (int cta = 0; cta < S; ++cta) wrong += whole_dump_wrong(&d[static_cast<size_t>(cta) * 128 * 512], tab.data(), static_cast<uint32_t>(cta), q.pairs, bsel, score, sets, route != kWNone, checked);
  r.check(counted(wrong, checked, "words of the score tiles (a level's Gram of the last block), the accumulator (pairs x 64 x the weight x the values), the weights, and the route's check Gram "
                                  "(a TS Gram stepped from what the route wrote, against a K-varying B)"));
  r.check(waits_check(x, S));
  const double ghz = card_ghz(x);
  const int first = x.quick ? 0 : 1;
  auto own_of = [&](size_t launch, int word) {
    std::vector<unsigned long long> o(static_cast<size_t>(S) * kWholeOwn);
    CK(cudaMemcpy(o.data(), own + static_cast<size_t>(S) * kWholeOwn * (launch % 9), o.size() * 8, cudaMemcpyDeviceToHost));
    double sum = 0;
    for (int cta = 0; cta < S; ++cta) sum += static_cast<double>(o[static_cast<size_t>(cta) * kWholeOwn + word]);
    return sum / S;
  };
  if (q.pairs > 0) {
    r.add("cycles_per_tile_pair", "cycles a tile pair an SM (the span over the tile pairs, the card's clock)", span_cycles(x, t, q.pairs));
    std::vector<double> wc, wv, we, fw, gp;
    for (size_t i = 0; i < t.size(); ++i) {
      const size_t l = first + i;
      wc.push_back(own_of(l, 0) / q.pairs);
      wv.push_back(own_of(l, 1) / q.pairs);
      we.push_back(own_of(l, 2) / q.pairs);
      fw.push_back(own_of(l, 3) / q.pairs);
      gp.push_back(own_of(l, 5) > 0 ? own_of(l, 4) / own_of(l, 5) : 0.0);
    }
    r.add("issuer_cycles_waiting_on_coefficients_per_tile_pair", "the issuer's cycles a tile pair waiting on a stage's coefficient barrier (the clock counter)", wc);
    r.add("issuer_cycles_waiting_on_values_per_tile_pair", "the issuer's cycles a tile pair waiting on a stage's values barrier (the clock counter)", wv);
    r.add("copy_lane_cycles_waiting_on_released_stage_per_tile_pair", "the copy lane's cycles a tile pair waiting on a released stage (coefficients and values, the clock counter)", we);
    if (score) {
      r.add("issuer_free_wait_cycles_per_tile_pair", "the issuer's cycles a tile pair waiting on a tile's FREE barrier (the clock counter)", fw);
      r.add("store_to_first_step_cycles", "cycles from the last scale warp's weights stored to the value group's first step issued (the clock counter)", gp);
      ScoreSeries series;
      long long bad = 0;
      for (size_t i = 0; i < t.size(); ++i) {
        std::vector<unsigned long long> st(per_launch);
        CK(cudaMemcpy(st.data(), stats + per_launch * ((first + i) % 9), per_launch * 8, cudaMemcpyDeviceToHost));
        //: the stats are indexed by warp: the scale warps are 2 to 9, folded as `score_fold` (warps 4 on) does: shift them to 4 on
        std::vector<unsigned long long> shifted(per_launch, 0);
        for (int cta = 0; cta < S; ++cta) {
          for (int j = 0; j < 3; ++j) shifted[static_cast<size_t>(cta) * kScoreMaxWarps * kScoreSt + j] = 0;
          for (int ww = 0; ww < 8; ++ww)
            for (int j = 0; j < kScoreSt; ++j)
              shifted[(static_cast<size_t>(cta) * kScoreMaxWarps + 1 + ww) * kScoreSt + j] = st[(static_cast<size_t>(cta) * kScoreMaxWarps + 2 + ww) * kScoreSt + j];
        }
        score_fold(shifted, S, 8, q.pairs, series, bad);
      }
      r.check(counted(bad, static_cast<long long>(t.size()) * S * 8, "scale warps whose arithmetic passes did not number the tile pairs"));
      r.add("commit_to_wait_return_cycles", "cycles from a level's last step issued to a scale warp's wait on its commit returning (the clock counter)", series.lat);
      r.add("load_issue_to_wait_return_cycles", "cycles from a tcgen05.ld issued to its wait's return (the clock counter)", series.ldc);
      r.add("arithmetic_cycles_per_tile_pair", "a scale warp's cycles a tile pair in the score-to-weight arithmetic alone (the clock counter)", series.arith);
      r.add("weight_store_cycles_per_tile_pair", "a scale warp's cycles a tile pair from its stores issued to the wait on them returning (the clock counter)", series.store);
      r.add("weight_set_wait_cycles_per_tile_pair", "a scale warp's cycles a tile pair waiting on a free weight set (the value group that last read it)", series.setwait);
    }
  }
  if (route != kWNone) {
    std::vector<double> cb, bw;
    for (size_t i = 0; i < t.size(); ++i) {
      const size_t l = first + i;
      const double blocks = own_of(l, 7), cyc = own_of(l, 6);
      cb.push_back(blocks > 0 ? cyc / blocks : 0.0);
    }
    r.add(route == kWSlice ? "route_cycles_per_tile_pair" : "route_cycles_per_read_block",
          route == kWBlock ? "a route warp's cycles from its loads' issue to its stores landed, a read block (the clock counter; the four warps' mean)"
                           : "a route warp's cycles a " + std::string(route == kWSlice ? "tile pair's slices" : "read block") + " (the clock counter; the four warps' mean)",
          cb);
    if (route == kWBeside && alone) {
      std::vector<double> cpb, bpc;
      for (const Sample& a : t) {
        cpb.push_back(a.stamps[5] * ghz / q.blocks);
        bpc.push_back(65536.0 * q.blocks / (a.stamps[5] * ghz));
      }
      r.add("cycles_per_read_block", "cycles a read block (the route's end over its read blocks: 16 K32 slices, 64 KiB)", cpb);
      r.add("bytes_per_cycle", "the route's bytes a cycle an SM (64 KiB a read block)", bpc);
    }
    if (route == kWBlock) {
      std::vector<double> gaps;
      for (size_t i = 0; i < t.size(); ++i) {
        const double n = own_of(first + i, 9);
        gaps.push_back(n > 0 ? own_of(first + i, 8) / n : 0.0);
      }
      r.add("last_gram_commit_to_next_block_first_step_cycles",
            "cycles from the read block's last Gram commit seen (the route's wait on it) to the next block's first Gram step issued (the clock counter); the in-place form is the same with no loads and no stores",
            gaps);
    }
    r.member("loads_a_read_block_a_thread", "32");
    r.member("stores_a_read_block_a_thread", "16");
    r.member("read_block_bytes", "65536");
    r.member("hint", json_text(kWholeHintNames[q.hint]));
    r.member("route", json_text(kWholeRouteNames[route]));
    if (route == kWSlice) r.member("slices_every_tile_pair", std::to_string(q.slices));
    if (route == kWBlock) r.member("tile_pairs_a_read_block", std::to_string(q.block_pairs));
  }
  r.member("tile_pairs", std::to_string(q.pairs));
  write_result(x, r);
}

}  // namespace probes
