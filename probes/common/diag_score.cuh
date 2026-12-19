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
