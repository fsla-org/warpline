// probes/common/diag_score.cuh -- GROUP 7, THE SCORE LOOP: COMMIT, LOAD OUT, REUSE (docs/specs/probes/diagnostics.md#the-groups-sm_100a),
// sm_100a's alone. A score tile cannot take the next Gram until the scale warps have loaded the last one out of it: this is that loop on
// `g7.pipe.ts.resident.n72` (no copy, so the loop is alone).
//
// `score_loop<LEVEL, AHEAD, AFTER>`: warp 0 issues (one lane elected once) a tile pair's Gram, level a's 8 `kind::i8` steps M128 N64 K32
// into tile A (columns 0 to 63) and level b's 8 into tile B (64 to 127), A the read block in tensor memory, B the stage's coefficients
// (bytes 1), then the value group of the tile pair AHEAD tile pairs before (4 bf16 steps M128 N72 K16, A a weight set in tensor memory,
// B the stage's values and a ones tile). COMMIT: LEVEL 0 one commit after both levels' 16 steps, both tiles loaded after it; LEVEL 1 a
// commit after each level's 8 steps, a tile loaded as soon as its level commits. Warps 4 to 11 are the scale warps, two a lane quarter,
// each its 32 lanes x 32 columns of a tile: when a commit arrives on its barrier a warp issues one `tcgen05.ld.32x32b.x32` of its part
// of the tile, waits it, and its first lane arrives on the tile's FREE barrier (8 arrivals complete it); the issuer waits a tile's FREE
// barrier before the first step of the next Gram into it (that step does not accumulate). AFTER: 0 `bare` (the loaded words summed),
// 1 `fragment` (the first session's per-level score-to-weight arithmetic on the loaded words of both tiles, to its `tcgen05.st` of the
// weights: four x4 stores), 2 `chain` (the fragment, and the value group waits those weights: a barrier the scale warps arrive on after
// the store).
//
// THE OPERANDS: level L's digits of token l all hold a_L(l) (a_0 = 1 + l % 2, a_1 = 1 + (l / 2) % 2) and B is 1, so every word of a level's
// tile is 256 a_L(l); the fragment's weight is 256 a_0 x 256 a_1 x 2^-(l % 4) x 2^-17 = a_0 a_1 / 2^(l % 4 + 1), exact in bf16, and the
// weight set is written with those words before the span (`bare`: the pipeline's own weights), so a value group reads the same words
// before, during and after a store. Stamps (ns): word 0 the issuer's end.
//
// THE COUNTERS (cycles of the SM's counter): the issuer's cycles waiting on the FREE barriers and, `chain`, the cycles from the
// weights' store (the last scale warp's) to the value group's first step issued; a scale warp's cycles from a level's last step issued
// to its wait on the commit returning, and from a load's issue to its wait's return.
#pragma once
#include <string>
#include <type_traits>
#include <vector>

#include "diag_pipe.cuh"

namespace probes {

constexpr float kScoreRegScale = 1.0f / 131072.0f;
//: the level's digit value of token `l`
__host__ __device__ constexpr int score_a(int l, int level) { return level == 0 ? 1 + l % 2 : 1 + (l / 2) % 2; }
//: the weight of token `l` (the fragment's arithmetic: (256 a0 x 256 a1) x 2^-(l % 4) x 2^-17)
__host__ __device__ inline float score_weight(int l) {
  return static_cast<float>(256 * score_a(l, 0)) * static_cast<float>(256 * score_a(l, 1)) * (1.0f / static_cast<float>(1 << (l % 4))) * kScoreRegScale;
}
constexpr int kScoreStats = 8;

template <int LEVEL, int AHEAD, int AFTER>
__global__ void __launch_bounds__(384, 1) score_loop(int pairs, unsigned long long* stats, uint32_t* chk, uint32_t* dump, unsigned long long* st,
                                                     uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t cbar[2], fbar[2], wbar[4], vbar[2], done;
  __shared__ volatile unsigned long long t_issue[4][2], t_store[4][8];
  constexpr int coef = 32768, w0 = 128, acc = 160, nb = 72;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  //: THE STAGE, written once: coefficients 1, the values' rows, the ones tile
  for (int i = threadIdx.x; i < coef / 4; i += 384) reinterpret_cast<uint32_t*>(dyn)[i] = 0x01010101u;
  for (int i = threadIdx.x; i < pipe_val(nb) / 4; i += 384)
    reinterpret_cast<uint32_t*>(dyn + coef)[i] = bf16_pair(static_cast<float>(pipe_value((i * 4) / 128)));
  for (int i = threadIdx.x; i < 512; i += 384) reinterpret_cast<uint32_t*>(dyn + coef + pipe_val(nb))[i] = 0x3F803F80u;
  tc_tiles_done();
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < 2; ++i) {
      bar_init(smem_of(&cbar[i]), 1);
      bar_init(smem_of(&fbar[i]), 8);
      bar_init(smem_of(&vbar[i]), 1);
    }
    for (int i = 0; i < 4; ++i) bar_init(smem_of(&wbar[i]), 8);
    bar_init(smem_of(&done), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, kPipeA, [](uint32_t l, int c) -> uint32_t {
    if (c >= w0 && c < w0 + 32) return AFTER ? bf16_pair(score_weight(static_cast<int>(l))) : a_word(kF16, 0, l);
    return 0u;
  });
  tm_fill(base, kPipeA, 512 - kPipeA, [](uint32_t l, int c) -> uint32_t {
    return 0x01010101u * static_cast<uint32_t>(score_a(static_cast<int>(l), (c - kPipeA) / 64));
  });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const uint32_t sg = smem_of(dyn);
  if (w == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    unsigned long long idle = 0, gap = 0, gaps = 0;
#pragma unroll 1
    for (int p = 0; p < pairs + AHEAD; ++p) {
      if (p < pairs) {
#pragma unroll
        for (int lv = 0; lv < 2; ++lv) {
          if (p > 0) {
            const unsigned long long c0 = clock64();
            dwait(smem_of(&fbar[lv]), (p - 1) & 1, err);
            idle += clock64() - c0;
            asm volatile("tcgen05.fence::after_thread_sync;");
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int k = 8 * lv + i;
            i8_step<true>(t + 64 * lv, t + kPipeA + 8 * k, 0, tc_desc(sg + k * 2048), idesc_u8(128, 64), i != 0, one);
          }
          if constexpr (LEVEL) {
            t_issue[p & 3][lv] = clock64();
            tc_commit_warp(smem_of(&cbar[lv]), one);
          }
        }
        if constexpr (!LEVEL) {
          t_issue[p & 3][1] = clock64();
          tc_commit_warp(smem_of(&cbar[0]), one);
        }
      }
      const int pv = p - AHEAD;
      if (pv >= 0 && pv < pairs) {
        if constexpr (AFTER == 2) {
          dwait(smem_of(&wbar[pv & 3]), (pv >> 2) & 1, err);
          asm volatile("tcgen05.fence::after_thread_sync;");
        }
        const uint64_t bd = pd_sw128(sg + coef);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dmma_warp(t + acc, t + w0 + 8 * j, bd + 2 * j, idesc_f16(128, nb), 1, one);
          if constexpr (AFTER == 2) {
            if (j == 0) {
              const unsigned long long now = clock64();
              unsigned long long last = 0;
#pragma unroll
              for (int q = 0; q < 8; ++q) last = max(last, static_cast<unsigned long long>(t_store[pv & 3][q]));
              gap += now - last;
              ++gaps;
            }
          }
        }
        tc_commit_warp(smem_of(&vbar[pv & 1]), one);
        if (pv >= 1) dwait(smem_of(&vbar[(pv - 1) & 1]), ((pv - 1) >> 1) & 1, err);
      }
    }
    tc_commit_warp(smem_of(&done), one);
    dwait(smem_of(&done), 0, err);
    if (lane == 0) {
      stamp_ns(st, 0, s);
      unsigned long long* mine = stats + (static_cast<size_t>(blockIdx.x) * 12) * kScoreStats;
      mine[0] = idle;
      mine[1] = gap;
      mine[2] = gaps;
    }
  } else if (w >= 4 && w < 12) {
    const int qd = w % 4, h = (w - 4) / 4;
    const uint32_t quarter = base + ((32u * qd) << 16);
    const float lane_scale = frag_scale(lane);
    uint32_t sum = 0;
    unsigned long long lat = 0, nlat = 0, ldc = 0, nld = 0;
#pragma unroll 1
    for (int p = 0; p < pairs; ++p) {
      uint32_t r[2][32];
#pragma unroll
      for (int lv = 0; lv < 2; ++lv) {
        if (LEVEL || lv == 0) {
          dwait(smem_of(&cbar[LEVEL ? lv : 0]), p & 1, err);
          lat += clock64() - t_issue[p & 3][LEVEL ? lv : 1];
          ++nlat;
        }
        const unsigned long long c0 = clock64();
        pd_ld<kPd32x32b, 32>(quarter + 64 * lv + 32 * h, r[lv]);
        wait_ld();
        ldc += clock64() - c0;
        ++nld;
        bar_arrive_first(smem_of(&fbar[lv]));
      }
      if constexpr (AFTER == 0) {
#pragma unroll
        for (int i = 0; i < 32; ++i) sum += r[0][i] + r[1][i];
      } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) sum += r[0][i] + r[1][i];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t g1[8], g2[8], packed[4];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            g1[i] = r[0][8 * j + i];
            g2[i] = r[1][8 * j + i];
          }
          frag_weights<kFragLevel>(g1, g2, lane_scale, kScoreRegScale, packed);
          asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1, %2, %3, %4};" ::"r"(quarter + w0 + 16 * h + 4 * j), "r"(packed[0]),
                       "r"(packed[1]), "r"(packed[2]), "r"(packed[3]));
        }
        tm_wait_st();
        if constexpr (AFTER == 2) {
          if (lane == 0) t_store[p & 3][w - 4] = clock64();
          asm volatile("tcgen05.fence::before_thread_sync;");
          bar_arrive_first(smem_of(&wbar[p & 3]));
        }
      }
    }
    chk[blockIdx.x * 384 + threadIdx.x] = sum;
    if (lane == 0) {
      unsigned long long* mine = stats + (static_cast<size_t>(blockIdx.x) * 12 + w) * kScoreStats;
      mine[0] = lat;
      mine[1] = nlat;
      mine[2] = ldc;
      mine[3] = nld;
    }
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 512, dump);
  tm_free(base);
#endif
}


// ---- THE SCORE LOOP, PASSES AND WEIGHT SETS (the intra's third request, case 3): the scale warps' pass in three forms, each of which records its
// latencies as series of their own, and the pipeline whole (`diag_pipe.cuh`'s `kPipeScore` side) reuses the same warps.
//
// SERIAL: a level's load, its wait, the FREE arrival, then both levels' arithmetic and the weights' store (as `score_loop`'s). ROTATED: the warps hold TWO
// register sets of scores (a tile pair's 2 levels each), the pair's loads alternating by tile pair (two bodies of the loop, no register indexed at run time):
// a level's load of pair p is issued as soon as its commit arrives, and between its issue and the wait that lands it (before the FREE arrival, which needs
// the landed words) the arithmetic of the level before it (pair p - 1, half the 8-column groups a level) runs from the other set; the weights of pair p - 1
// are stored when both halves are done, and the last pair's arithmetic follows the loop. SW scale warps (warps 1 to SW beside the issuer, warp 0: the same sub-cores as warps 4 to 11 of `score_loop`, a thread count that leaves registers for the two sets): 8 (32 columns a level a warp: x32 loads) or 16
// (16 columns: x16 loads, four a lane quarter). SETS weight sets (columns 128 and 232): the weights of pair p go into set p % SETS, after the value group of
// pair p - SETS has released it (the cycles spent waiting are a series); one set waits the value group before it.
//: the counter's low 32 bits (a difference of two reads is exact to 2^32 cycles): the scale warps' counters are 32-bit, so their registers do not spill
__device__ __forceinline__ uint32_t clock32() { return static_cast<uint32_t>(clock()); }
__device__ __forceinline__ void sh_put32(uint32_t at, uint32_t v) { asm volatile("st.volatile.shared.u32 [%0], %1;" ::"r"(at), "r"(v)); }
__device__ __forceinline__ uint32_t sh_get32(uint32_t at) {
  uint32_t v;
  asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(at));
  return v;
}
constexpr int kScoreSt = 8, kScoreMaxWarps = 24, kScoreSecondSet = 232;
//: the stat words of a warp: 0 commit wait lag sum, 1 their count, 2 load issue to wait return sum, 3 their count, 4 arithmetic cycles, 5 weight set wait cycles, 6 store cycles, 7 passes
__host__ __device__ constexpr int score_cols(int sw) { return 256 / sw; }

template <int C>
__device__ __forceinline__ void score_arith(const uint32_t (&a)[C], const uint32_t (&b)[C], int j0, int j1, float lane_scale, uint32_t (&packed)[C / 2],
                                            uint32_t& sum) {
#pragma unroll
  for (int j = 0; j < C / 8; ++j) {
    if (j < j0 || j >= j1) continue;
    uint32_t g1[8], g2[8], pk[4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      g1[i] = a[8 * j + i];
      g2[i] = b[8 * j + i];
      sum += g1[i] + g2[i];
    }
    frag_weights<kFragLevel>(g1, g2, lane_scale, kScoreRegScale, pk);
#pragma unroll
    for (int i = 0; i < 4; ++i) packed[4 * j + i] = pk[i];
  }
}

template <int C>
__device__ __forceinline__ void score_store(uint32_t at, const uint32_t (&packed)[C / 2]) {
#pragma unroll
  for (int j = 0; j < C / 8; ++j)
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1, %2, %3, %4};" ::"r"(at + 4 * j), "r"(packed[4 * j]), "r"(packed[4 * j + 1]),
                 "r"(packed[4 * j + 2]), "r"(packed[4 * j + 3]));
}

//: THE SCALE WARPS' PASS: warp w (1 to SW: with the issuer warp 0 the same sub-cores as warps 4 on; a warp reads the lane quarter w % 4), lane `lane`, the tile pair loop of `pairs`; the barriers: `cbar[lv]` level lv's commit, `fbar[lv]` its tile's FREE (SW
//: arrivals), `wbar[4]` the weights (SW arrivals), `vdone[pv % vn]` the value group's commit; `t_issue[(p & 3) * 2 + lv]` the level's last step issued (a 32-bit counter),
//: `t_store[(p & 3) * 16 + warp]` the weights stored. The state is one struct so its registers are the pass's own: `step` loads and weighs, in the form's order
template <int ROT, int SW, int SETS, int AFTER>
struct ScoreScale {
  static constexpr int C = score_cols(SW), G = C / 8;
  uint32_t r[2][2][C], packed[C / 2];
  uint32_t sum = 0, lat = 0, ldc = 0, arith = 0, setwait = 0, stc = 0;
  int w, lane, h, first;
  uint32_t quarter, w0;
  uint32_t cbar, fbar, wbar, vdone, t_issue, t_store;
  int vn;
  uint32_t* err;

  //: the weights of pair pw: wait the set free (chain), store, wait the store, stamp, arrive
  __device__ __forceinline__ void weights(int pw) {
    if constexpr (AFTER == 2) {
      if (pw >= SETS) {
        const int pv = pw - SETS;
        const uint32_t c0 = clock32();
        dwait(vdone + 8 * (pv % vn), (pv / vn) & 1, err);
        setwait += clock32() - c0;
      }
    }
    const uint32_t c1 = clock32();
    score_store<C>(quarter + (SETS == 2 && (pw & 1) ? kScoreSecondSet : w0) + (C / 2) * h, packed);
    tm_wait_st();
    stc += clock32() - c1;
    if constexpr (AFTER == 2) {
      if (lane == 0) sh_put32(t_store + 4 * ((pw & 3) * 16 + (w - first)), clock32());
      asm volatile("tcgen05.fence::before_thread_sync;");
      bar_arrive_first(wbar + 8 * (pw & 3));
    }
  }
  __device__ __forceinline__ void level_wait(int p, int lv) {
    dwait(cbar + 8 * lv, p & 1, err);
    lat += clock32() - sh_get32(t_issue + 4 * ((p & 3) * 2 + lv));
  }
  //: SERIAL: both levels loaded and waited, then the arithmetic and the weights
  __device__ __forceinline__ void serial(int p) {
#pragma unroll
    for (int lv = 0; lv < 2; ++lv) {
      level_wait(p, lv);
      const uint32_t c0 = clock32();
      pd_ld<kPd32x32b, C>(quarter + 64 * lv + C * h, r[0][lv]);
      wait_ld();
      ldc += clock32() - c0;
      bar_arrive_first(fbar + 8 * lv);
    }
    const uint32_t c2 = clock32();
    score_arith<C>(r[0][0], r[0][1], 0, G, frag_scale(lane), packed, sum);
    arith += clock32() - c2;
    weights(p);
  }
  //: ROTATED, set S: pair p's loads into set S, the arithmetic of pair p - 1 (set S ^ 1) between a load's issue and its wait
  template <int S>
  __device__ __forceinline__ void rotated(int p) {
#pragma unroll
    for (int lv = 0; lv < 2; ++lv) {
      level_wait(p, lv);
      const uint32_t c0 = clock32();
      pd_ld<kPd32x32b, C>(quarter + 64 * lv + C * h, r[S][lv]);
      if (p > 0) {
        const uint32_t c2 = clock32();
        score_arith<C>(r[S ^ 1][0], r[S ^ 1][1], lv * G / 2, (lv + 1) * G / 2, frag_scale(lane), packed, sum);
        arith += clock32() - c2;
      }
      wait_ld();
      ldc += clock32() - c0;
      bar_arrive_first(fbar + 8 * lv);
    }
    if (p > 0) weights(p - 1);
  }
  //: the last pair's arithmetic (its loads were set 1's: pairs is even)
  __device__ __forceinline__ void last(int pairs) {
    const uint32_t c2 = clock32();
    score_arith<C>(r[1][0], r[1][1], 0, G, frag_scale(lane), packed, sum);
    arith += clock32() - c2;
    weights(pairs - 1);
  }
};

template <int ROT, int SW, int SETS, int AFTER>
__device__ __forceinline__ uint32_t score_scale(int pairs, int w, int first, int lane, uint32_t quarter, uint32_t w0, uint32_t cbar, uint32_t fbar, uint32_t wbar,
                                                uint32_t vdone, int vn, uint32_t t_issue, uint32_t t_store, uint32_t* err, unsigned long long* out) {
  ScoreScale<ROT, SW, SETS, AFTER> z;
  constexpr int C = ScoreScale<ROT, SW, SETS, AFTER>::C;
#pragma unroll
  for (int s = 0; s < 2; ++s)
#pragma unroll
    for (int lv = 0; lv < 2; ++lv)
#pragma unroll
      for (int i = 0; i < C; ++i) z.r[s][lv][i] = 0;
#pragma unroll
  for (int i = 0; i < C / 2; ++i) z.packed[i] = 0;
  z.w = w;
  z.lane = lane;
  z.first = first;
  z.h = (w - first) / 4;
  z.quarter = quarter;
  z.w0 = w0;
  z.cbar = cbar;
  z.fbar = fbar;
  z.wbar = wbar;
  z.vdone = vdone;
  z.vn = vn;
  z.t_issue = t_issue;
  z.t_store = t_store;
  z.err = err;
  if constexpr (ROT == 0) {
#pragma unroll 1
    for (int p = 0; p < pairs; ++p) z.serial(p);
  } else {
#pragma unroll 1
    for (int p = 0; p < pairs; p += 2) {
      z.template rotated<0>(p);
      z.template rotated<1>(p + 1);
    }
    z.last(pairs);
  }
  if (lane == 0) {
    out[0] = z.lat;
    out[1] = 2ull * pairs;
    out[2] = z.ldc;
    out[3] = 2ull * pairs;
    out[4] = z.arith;
    out[5] = z.setwait;
    out[6] = z.stc;
    out[7] = static_cast<unsigned long long>(pairs);
  }
  return z.sum;
}

//: THE SCORE LOOP WITH THE PASS AND THE WEIGHT SETS: the issuer as `score_loop`'s (a commit a level, Grams AHEAD tile pairs before the value groups, AFTER 1 fragment, 2
//: chain) with the weight set of the value group of pair pv, `pv % SETS`, and the scale warps `score_scale`'s
template <int ROT, int SW, int SETS, int AHEAD, int AFTER>
__global__ void __launch_bounds__(32 + 32 * SW) __maxnreg__(SW == 8 ? 224 : 112) score_pass(int pairs, unsigned long long* stats, uint32_t* chk, uint32_t* dump, unsigned long long* st,
                                                              uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t cbar[2], fbar[2], wbar[4], vbar[2], done;
  __shared__ uint32_t t_issue[8], t_store[64];
  constexpr int coef = 32768, w0 = 128, acc = 160, nb = 72, nthreads = 32 + 32 * SW;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int i = threadIdx.x; i < coef / 4; i += nthreads) reinterpret_cast<uint32_t*>(dyn)[i] = 0x01010101u;
  for (int i = threadIdx.x; i < pipe_val(nb) / 4; i += nthreads)
    reinterpret_cast<uint32_t*>(dyn + coef)[i] = bf16_pair(static_cast<float>(pipe_value((i * 4) / 128)));
  for (int i = threadIdx.x; i < 512; i += nthreads) reinterpret_cast<uint32_t*>(dyn + coef + pipe_val(nb))[i] = 0x3F803F80u;
  tc_tiles_done();
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < 2; ++i) {
      bar_init(smem_of(&cbar[i]), 1);
      bar_init(smem_of(&fbar[i]), SW);
      bar_init(smem_of(&vbar[i]), 1);
    }
    for (int i = 0; i < 4; ++i) bar_init(smem_of(&wbar[i]), SW);
    bar_init(smem_of(&done), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, kPipeA, [](uint32_t l, int c) -> uint32_t {
    if ((c >= w0 && c < w0 + 32) || (SETS == 2 && c >= kScoreSecondSet && c < kScoreSecondSet + 32)) return bf16_pair(score_weight(static_cast<int>(l)));
    return 0u;
  });
  tm_fill(base, kPipeA, 512 - kPipeA, [](uint32_t l, int c) -> uint32_t {
    return 0x01010101u * static_cast<uint32_t>(score_a(static_cast<int>(l), (c - kPipeA) / 64));
  });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const uint32_t sg = smem_of(dyn);
  if (w == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    unsigned long long idle = 0, gap = 0, gaps = 0;
#pragma unroll 1
    for (int p = 0; p < pairs + AHEAD; ++p) {
      if (p < pairs) {
#pragma unroll
        for (int lv = 0; lv < 2; ++lv) {
          if (p > 0) {
            const unsigned long long c0 = clock64();
            dwait(smem_of(&fbar[lv]), (p - 1) & 1, err);
            idle += clock64() - c0;
            asm volatile("tcgen05.fence::after_thread_sync;");
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int k = 8 * lv + i;
            i8_step<true>(t + 64 * lv, t + kPipeA + 8 * k, 0, tc_desc(sg + k * 2048), idesc_u8(128, 64), i != 0, one);
          }
          sh_put32(smem_of(&t_issue[(p & 3) * 2 + lv]), clock32());
          tc_commit_warp(smem_of(&cbar[lv]), one);
        }
      }
      const int pv = p - AHEAD;
      if (pv >= 0 && pv < pairs) {
        if constexpr (AFTER == 2) {
          dwait(smem_of(&wbar[pv & 3]), (pv >> 2) & 1, err);
          asm volatile("tcgen05.fence::after_thread_sync;");
        }
        const uint64_t bd = pd_sw128(sg + coef);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dmma_warp(t + acc, t + (SETS == 2 && (pv & 1) ? kScoreSecondSet : w0) + 8 * j, bd + 2 * j, idesc_f16(128, nb), 1, one);
          if constexpr (AFTER == 2) {
            if (j == 0) {
              //: the cycles since the LAST warp's store: the least of the 32-bit differences to the warps' stamps
              const uint32_t now = clock32();
              uint32_t since = 0xFFFFFFFFu;
#pragma unroll
              for (int q = 0; q < SW; ++q) since = min(since, now - sh_get32(smem_of(&t_store[(pv & 3) * 16 + q])));
              gap += since;
              ++gaps;
            }
          }
        }
        tc_commit_warp(smem_of(&vbar[pv & 1]), one);
        if (pv >= 1) dwait(smem_of(&vbar[(pv - 1) & 1]), ((pv - 1) >> 1) & 1, err);
      }
    }
    tc_commit_warp(smem_of(&done), one);
    dwait(smem_of(&done), 0, err);
    if (lane == 0) {
      stamp_ns(st, 0, s);
      unsigned long long* mine = stats + (static_cast<size_t>(blockIdx.x) * kScoreMaxWarps) * kScoreSt;
      mine[0] = idle;
      mine[1] = gap;
      mine[2] = gaps;
    }
  } else if (w >= 1 && w <= SW) {
    const uint32_t quarter = base + ((32u * (w % 4)) << 16);
    const uint32_t sum = score_scale<ROT, SW, SETS, AFTER>(pairs, w, 1, lane, quarter, w0, smem_of(cbar), smem_of(fbar), smem_of(wbar), smem_of(vbar), 2,
                                                          smem_of(t_issue), smem_of(t_store), err,
                                                          stats + (static_cast<size_t>(blockIdx.x) * kScoreMaxWarps + w) * kScoreSt);
    chk[blockIdx.x * nthreads + threadIdx.x] = sum;
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 512, dump);
  tm_free(base);
#endif
}

using ScorePassKernel = void (*)(int, unsigned long long*, uint32_t*, uint32_t*, unsigned long long*, uint32_t*, Span*);

//: the form's parameters: rot, scale warps (8 or 16), weight sets, Grams ahead, after (1 fragment, 2 chain)
inline ScorePassKernel score_pass_of(int rot, int sw, int sets, int ahead, int after) {
#define SCORE_PASS(R, W, SE, AH, AF) if (rot == R && sw == W && sets == SE && ahead == AH && after == AF) return score_pass<R, W, SE, AH, AF>;
  SCORE_PASS(0, 8, 1, 1, 1) SCORE_PASS(0, 8, 1, 1, 2) SCORE_PASS(0, 8, 2, 1, 2)
  SCORE_PASS(1, 8, 1, 1, 1) SCORE_PASS(1, 8, 1, 1, 2) SCORE_PASS(1, 8, 2, 1, 2)
  SCORE_PASS(1, 16, 1, 1, 1) SCORE_PASS(1, 16, 1, 1, 2) SCORE_PASS(1, 16, 2, 1, 2)
  SCORE_PASS(1, 8, 1, 2, 2) SCORE_PASS(1, 8, 2, 2, 2)
#undef SCORE_PASS
  return nullptr;
}

//: the stat words of every launch, a series each: means over the CTAs' and the scale warps' counts (`per` a tile pair where it says so)
struct ScoreSeries {
  std::vector<double> idle, gap, lat, ldc, arith, setwait, store;
};

//: a launch's stats `st` (CTA-major, kScoreMaxWarps x kScoreSt words a CTA) folded: the issuer's cycles a tile pair, the lag and load means a count, the scale warps' cycles a
//: tile pair (summed over their warps' counts: `sw` warps a CTA); `passes_bad` counts the scale warps whose arithmetic passes did not number `pairs`
inline void score_fold(const std::vector<unsigned long long>& st, int ctas, int sw, int pairs, ScoreSeries& out, long long& passes_bad) {
  double idle = 0, gap = 0, gaps = 0, lat = 0, nlat = 0, ldc = 0, nld = 0, arith = 0, setwait = 0, store = 0;
  for (int cta = 0; cta < ctas; ++cta) {
    const unsigned long long* b = &st[static_cast<size_t>(cta) * kScoreMaxWarps * kScoreSt];
    idle += static_cast<double>(b[0]);
    gap += static_cast<double>(b[1]);
    gaps += static_cast<double>(b[2]);
    for (int w = 1; w <= sw; ++w) {
      const unsigned long long* v = b + w * kScoreSt;
      lat += static_cast<double>(v[0]);
      nlat += static_cast<double>(v[1]);
      ldc += static_cast<double>(v[2]);
      nld += static_cast<double>(v[3]);
      arith += static_cast<double>(v[4]);
      setwait += static_cast<double>(v[5]);
      store += static_cast<double>(v[6]);
      passes_bad += v[7] != static_cast<unsigned long long>(pairs);
    }
  }
  const double warps = static_cast<double>(ctas) * sw;
  out.idle.push_back(idle / ctas / pairs);
  out.gap.push_back(gap / std::max(1.0, gaps));
  out.lat.push_back(lat / std::max(1.0, nlat));
  out.ldc.push_back(ldc / std::max(1.0, nld));
  out.arith.push_back(arith / warps / pairs);
  out.setwait.push_back(setwait / warps / pairs);
  out.store.push_back(store / warps / pairs);
}

//: the words of both score tiles, the weight sets and the accumulator, as the host's fill (a CTA's 128 lanes x 512 columns `d`): the count of wrong words of the CTA
inline long long score_pass_dump_wrong(const uint32_t* d, int pairs, int sets, int after, long long& checked) {
  long long wrong = 0;
  const int nb = 72;
  for (int l = 0; l < 128; ++l) {
    const uint32_t* row = d + static_cast<size_t>(l) * 512;
    for (int lv = 0; lv < 2; ++lv)
      for (int col = 0; col < 64; ++col, ++checked) wrong += row[64 * lv + col] != static_cast<uint32_t>(256 * score_a(l, lv));
    const float weight = after ? score_weight(l) : static_cast<float>(a_value(0, l));
    for (int col = 0; col < 32; ++col, ++checked) wrong += row[128 + col] != bf16_pair(weight);
    if (sets == 2)
      for (int col = 0; col < 32; ++col, ++checked) wrong += row[kScoreSecondSet + col] != bf16_pair(weight);
    for (int col = 0; col < nb; ++col, ++checked) {
      const float want = static_cast<float>(pairs) * 64.0f * weight * (col < nb - 8 ? pipe_value(col % 64) : 1);
      wrong += row[160 + col] != host_bits_of(want);
    }
  }
  return wrong;
}

//: the scale threads' sums: thread `th` of a CTA of `sw` scale warps (thread 128 on), its token l and C columns of both tiles, a word 256 a_L, over the tile pairs
inline long long score_pass_sums_wrong(const uint32_t* sums, int pairs, int sw, long long& checked) {
  long long bad = 0;
  const int C = 256 / sw;
  for (int th = 32; th < 32 + 32 * sw; ++th, ++checked) {
    const int l = 32 * ((th / 32) % 4) + th % 32;
    const uint32_t want = static_cast<uint32_t>(pairs) * static_cast<uint32_t>(C) * static_cast<uint32_t>(256 * (score_a(l, 0) + score_a(l, 1)));
    bad += sums[th] != want;
  }
  return bad;
}

//: A SCORE-PASS CASE: p = {rot, scale warps, weight sets, grams ahead, after}
inline void score_pass_case(Diag& x, const DiagCase& c) {
  const int rot = static_cast<int>(c.p[0]), sw = static_cast<int>(c.p[1]), sets = static_cast<int>(c.p[2]), ahead = static_cast<int>(c.p[3]),
            after = static_cast<int>(c.p[4]);
  const int S = x.d.sms, pairs = x.quick ? 4 : 1024, nthreads = 32 + 32 * sw;
  Result r;
  r.c = &c;
  ScorePassKernel k = score_pass_of(rot, sw, sets, ahead, after);
  occupy(k);
  const size_t per_launch = static_cast<size_t>(S) * kScoreMaxWarps * kScoreSt;
  unsigned long long* stats = reinterpret_cast<unsigned long long*>(x.scratch + (size_t{14} << 20));
  uint32_t* chk = x.scratch + (size_t{12} << 20);
  int launches = 0;
  std::vector<Sample> t = timed(x, S, [&] {
    k<<<S, nthreads, kDiagOccupy>>>(pairs, stats + per_launch * static_cast<size_t>(launches++ % 9), chk, x.scratch, x.stamps, x.err, x.d.spans);
  }, kDiagRepeats, true);
  std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * 512);
  CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
  std::vector<uint32_t> sums(static_cast<size_t>(S) * nthreads);
  CK(cudaMemcpy(sums.data(), chk, sums.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0, bad_sum = 0, sum_checked = 0, passes_bad = 0;
  for (int cta = 0; cta < S; ++cta) {
    wrong += score_pass_dump_wrong(&d[static_cast<size_t>(cta) * 128 * 512], pairs, sets, after, checked);
    bad_sum += score_pass_sums_wrong(&sums[static_cast<size_t>(cta) * nthreads], pairs, sw, sum_checked);
  }
  r.check(counted(wrong, checked, "words of both score tiles (a level's 256 a_L), the weight sets and the accumulator (pairs x 64 x the weight x the values)"));
  r.check(counted(bad_sum, sum_checked, "every scale thread's sum of its loaded words (its columns of each tile, 256 a_L a word, x the tile pairs)"));
  r.check(waits_check(x, S));
  //: every timed launch's stats, one sample a launch (the warm-up's, launch 0, is dropped unless the pass is one launch)
  ScoreSeries series;
  const int first = x.quick ? 0 : 1;
  for (size_t i = 0; i < t.size(); ++i) {
    std::vector<unsigned long long> st(per_launch);
    CK(cudaMemcpy(st.data(), stats + per_launch * ((first + i) % 9), per_launch * 8, cudaMemcpyDeviceToHost));
    score_fold(st, S, sw, pairs, series, passes_bad);
  }
  r.check(counted(passes_bad, static_cast<long long>(t.size()) * S * sw, "scale warps whose arithmetic passes did not number the tile pairs"));
  r.add("cycles_per_tile_pair", "cycles a tile pair an SM (the span over the tile pairs, the card's clock)", span_cycles(x, t, pairs));
  r.add("issuer_free_wait_cycles_per_tile_pair", "the issuer's cycles a tile pair waiting on a tile's FREE barrier (the clock counter)", series.idle);
  r.add("commit_to_wait_return_cycles", "cycles from a level's last step issued to a scale warp's wait on its commit returning (the clock counter)", series.lat);
  r.add("load_issue_to_wait_return_cycles",
        rot ? "cycles from a tcgen05.ld issued to its wait's return, the level before's arithmetic between them (the clock counter)"
            : "cycles from a tcgen05.ld issued to its wait's return (the clock counter)",
        series.ldc);
  r.add("arithmetic_cycles_per_tile_pair", "a scale warp's cycles a tile pair in the score-to-weight arithmetic alone (the clock counter)", series.arith);
  r.add("weight_store_cycles_per_tile_pair", "a scale warp's cycles a tile pair from its weights' stores issued to the wait on them returning (the clock counter)",
        series.store);
  if (after == 2) {
    r.add("store_to_first_step_cycles", "cycles from the last scale warp's weights stored to the value group's first step issued (the clock counter)", series.gap);
    r.add("weight_set_wait_cycles_per_tile_pair", "a scale warp's cycles a tile pair waiting on a free weight set (the value group that last read it)", series.setwait);
  }
  r.member("tile_pairs", std::to_string(pairs));
  write_result(x, r);
}

constexpr const char* kScoreFormNames[] = {"serial", "rotated"};

inline void score_pass_add_cases(std::vector<DiagCase>& v) {
  const auto add = [&](int rot, int sw, int sets, int ahead, int after) {
    std::string id = std::string("g7.score.pass.") + kScoreFormNames[rot] + (sw == 16 ? ".w16" : ".w8") + ".a" + std::to_string(ahead) + "." + (after == 1 ? "fragment" : "chain") +
                     (after == 2 ? ".sets" + std::to_string(sets) : "");
    v.push_back(diag_case(id, 7, Tier::core, score_pass_case, {rot, sw, sets, ahead, after},
                          std::string("\"form\": \"score_pass\", \"pass\": \"") + kScoreFormNames[rot] + "\", \"scale_warps\": " + std::to_string(sw) +
                              ", \"weight_sets\": " + std::to_string(sets) + ", \"grams_ahead\": " + std::to_string(ahead) + ", \"after_the_loads\": \"" +
                              (after == 1 ? "fragment" : "chain") + "\", \"commit\": \"a commit after each level's 8 steps\"",
                          std::string("THE SCORE LOOP, every latency a series of its own, ") + std::to_string(sw) + " scale warps, " + kScoreFormNames[rot] +
                              (rot ? " (two register sets: a level's load issued into the set not in use as its commit arrives, the level before's arithmetic between the issue and the "
                                     "wait that lands it)"
                                   : " (load, wait, arithmetic, store)") +
                              ", " + std::to_string(sets) + " weight set" + (sets == 1 ? "" : "s") + ", " + (after == 1 ? "fragment alone" : "chain: the value group waits the weights") +
                              ", Grams " + std::to_string(ahead) + " tile pair" + (ahead == 1 ? "" : "s") + " ahead",
                          0.7));
    v.back().isolated = true;
  };
  for (int rot : {0, 1})
    for (int sw : {8, 16}) {
      if (!rot && sw == 16) continue;
      add(rot, sw, 1, 1, 1);
      add(rot, sw, 1, 1, 2);
      add(rot, sw, 2, 1, 2);
    }
  add(1, 8, 1, 2, 2);
  add(1, 8, 2, 2, 2);
}

using ScoreKernel = void (*)(int, unsigned long long*, uint32_t*, uint32_t*, unsigned long long*, uint32_t*, Span*);

inline ScoreKernel score_of(int level, int ahead, int after) {
#define SCORE_AFTER(L, A) return after == 0 ? score_loop<L, A, 0> : after == 1 ? score_loop<L, A, 1> : score_loop<L, A, 2>;
  if (level == 0 && ahead == 1) { SCORE_AFTER(0, 1) }
  if (level == 0) { SCORE_AFTER(0, 2) }
  if (ahead == 1) { SCORE_AFTER(1, 1) }
  SCORE_AFTER(1, 2)
#undef SCORE_AFTER
}

constexpr const char* kScoreAfterNames[] = {"bare", "fragment", "chain"};

//: A SCORE-LOOP CASE: p = {commit per level, grams ahead, after}
inline void score_case(Diag& x, const DiagCase& c) {
  const int level = static_cast<int>(c.p[0]), ahead = static_cast<int>(c.p[1]), after = static_cast<int>(c.p[2]);
  const int S = x.d.sms, pairs = x.quick ? 4 : 1024, nb = 72;
  Result r;
  r.c = &c;
  ScoreKernel k = score_of(level, ahead, after);
  occupy(k);
  unsigned long long* stats = reinterpret_cast<unsigned long long*>(x.scratch + (size_t{14} << 20));
  uint32_t* chk = x.scratch + (size_t{12} << 20);
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, 384, kDiagOccupy>>>(pairs, stats, chk, x.scratch, x.stamps, x.err, x.d.spans); }, kDiagRepeats, true);
  std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * 512);
  CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
  std::vector<uint32_t> sums(static_cast<size_t>(S) * 384);
  CK(cudaMemcpy(sums.data(), chk, sums.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0, bad_sum = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int l = 0; l < 128; ++l) {
      const uint32_t* row = &d[(static_cast<size_t>(cta) * 128 + l) * 512];
      for (int lv = 0; lv < 2; ++lv)
        for (int col = 0; col < 64; ++col, ++checked) wrong += row[64 * lv + col] != static_cast<uint32_t>(256 * score_a(l, lv));
      const float weight = after ? score_weight(l) : static_cast<float>(a_value(0, l));
      for (int col = 0; col < 32; ++col, ++checked) wrong += row[128 + col] != bf16_pair(weight);
      for (int col = 0; col < nb; ++col, ++checked) {
        const float want = static_cast<float>(pairs) * 64.0f * weight * (col < nb - 8 ? pipe_value(col % 64) : 1);
        wrong += row[160 + col] != host_bits_of(want);
      }
    }
  for (int cta = 0; cta < S; ++cta)
    for (int th = 128; th < 384; ++th) {
      const int l = 32 * ((th / 32) % 4) + th % 32;
      const uint32_t want = static_cast<uint32_t>(pairs) * 32u * static_cast<uint32_t>(256 * (score_a(l, 0) + score_a(l, 1)));
      bad_sum += sums[static_cast<size_t>(cta) * 384 + th] != want;
    }
  r.check(counted(wrong, checked, "words of both score tiles (a level's 256 a_L), the weight set and the accumulator (pairs x 64 x the weight x the values)"));
  r.check(counted(bad_sum, 8LL * 32 * S, "every scale thread's sum of its loaded words (32 columns of each tile, 256 a_L a word, x the tile pairs)"));
  r.check(waits_check(x, S));
  std::vector<unsigned long long> st(static_cast<size_t>(S) * 12 * kScoreStats);
  CK(cudaMemcpy(st.data(), stats, st.size() * 8, cudaMemcpyDeviceToHost));
  double idle = 0, lat = 0, nlat = 0, ldc = 0, nld = 0, gap = 0, gaps = 0;
  for (int cta = 0; cta < S; ++cta) {
    const unsigned long long* b = &st[static_cast<size_t>(cta) * 12 * kScoreStats];
    idle += static_cast<double>(b[0]);
    gap += static_cast<double>(b[1]);
    gaps += static_cast<double>(b[2]);
    for (int w = 4; w < 12; ++w) {
      lat += static_cast<double>(b[w * kScoreStats]);
      nlat += static_cast<double>(b[w * kScoreStats + 1]);
      ldc += static_cast<double>(b[w * kScoreStats + 2]);
      nld += static_cast<double>(b[w * kScoreStats + 3]);
    }
  }
  r.add("cycles_per_tile_pair", "cycles a tile pair an SM (the span over the tile pairs, the card's clock)", span_cycles(x, t, pairs));
  r.member("issuer_free_wait_cycles_per_tile_pair",
           "{\"mean\": " + json_number(idle / S / pairs) + ", \"unit\": \"the issuer's cycles waiting on the tiles' FREE barriers a tile pair, the tensor core's idle (last launch)\"}");
  r.member("commit_to_wait_return_cycles",
           "{\"mean\": " + json_number(lat / std::max(1.0, nlat)) + ", \"unit\": \"cycles from a level's last step issued to a scale warp's wait on its commit returning (last launch, the clock counter)\"}");
  r.member("load_issue_to_wait_return_cycles",
           "{\"mean\": " + json_number(ldc / std::max(1.0, nld)) + ", \"unit\": \"cycles from a tcgen05.ld.32x32b.x32 issued to its wait's return (last launch, the clock counter)\"}");
  if (after == 2)
    r.member("store_to_first_step_cycles",
             "{\"mean\": " + json_number(gap / std::max(1.0, gaps)) + ", \"unit\": \"cycles from the last scale warp's weights stored to the value group's first step issued (last launch, the clock counter)\"}");
  r.member("tile_pairs", std::to_string(pairs));
  write_result(x, r);
}

//: the group's cases (each isolated: new forms), appended to `v`
inline void score_add_cases(std::vector<DiagCase>& v) {
  score_pass_add_cases(v);
  for (int level : {0, 1})
    for (int ahead : {1, 2})
      for (int after : {0, 1, 2}) {
        v.push_back(diag_case(std::string("g7.score.") + (level ? "level" : "pair") + ".a" + std::to_string(ahead) + "." + kScoreAfterNames[after], 7, Tier::core,
                              score_case, {level, ahead, after},
                              std::string("\"form\": \"score_loop\", \"commit\": \"") + (level ? "a commit after each level's 8 steps" : "one commit after both levels' 16 steps") +
                                  "\", \"grams_ahead\": " + std::to_string(ahead) + ", \"after_the_loads\": \"" + kScoreAfterNames[after] + "\"",
                              std::string("THE SCORE LOOP on the TS resident N72 pipeline: eight scale warps load a level's score tile when its ") +
                                  (level ? "own commit lands" : "pair commit lands") + " and its first lane arrives on the tile's FREE barrier, the issuer waiting it before the next "
                                  "Gram into the tile; the value group " + std::to_string(ahead) + " tile pair" + (ahead == 1 ? "" : "s") + " behind the Grams; after the loads: " +
                                  (after == 0 ? "nothing" : after == 1 ? "the score-to-weight fragment to its tcgen05.st of the weights"
                                                                       : "the fragment, and the value group waits those weights"),
                              0.6));
        v.back().isolated = true;
      }
}

}  // namespace probes
