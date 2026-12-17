// probes/common/tcgen05_i8.cuh -- BLACKWELL'S INTEGER TENSOR STEP (docs/specs/floor/floor.md#the-probes), sm_100a's alone:
// `tcgen05_i8_rate(N, a_tmem, chains)`, the `tensor` rows of `tcgen05.mma.cta_group::1.kind::i8`, u8 x u8 -> s32, m128nNk32
// (N 32, 64, 128), A a shared tile (`a_tmem` false: SS) or a block of tensor memory (`a_tmem` true: TS), B a shared tile, both
// K-major with no swizzle. WARP 0 of a CTA an SM ISSUES as `tcgen05_rate` does (the whole warp in the loop, one lane
// `elect.sync` chose once before it predicating each step and commit: the steps back to back in the SASS), STEPS steps a commit
// group, each group committed to a barrier (two, alternately) and the group before it waited for (two groups in flight), swept
// over 16, 32, 64, 128, 256, 512 and 1,024 steps a group (a group past 64 steps its chunks of 64, `tc_chunk`: the group's own
// cost, its commit's and its wait's round trip, is paid once a group, so a narrow N's step approaches its bound as the group
// deepens -- the pipe's N / 2 cycles TS, the shared-memory port's (4,096 + 32 N) / 128 SS -- by half the rest a doubling); CHAINS accumulators: one (`chain` true: every step into the one before it) or two
// alternating a step (`chain` false: the intra's levels alternate, each its own accumulator). A step is one warp instruction.
// EXACT: A's bytes alternate 129 and 255 along K and B's are 1 (a signed reading of A differs), so a step adds 16 x 129 +
// 16 x 255 = 6,144 to every cell of its accumulator, and every cell of each accumulator holds 6,144 x its steps (8,192 of the
// launch's 16,384 at most: 50,331,648 or, one chain, 100,663,296, below 2^31), read back by `tcgen05.ld`; and one all-255
// eight-step Gram (A and B 255, eight steps into one fresh accumulator, the 256 digits of a level) holds 16,646,400 in every
// cell. Tensor memory: the accumulators at columns [0, N) and [N, 2N), A at column 256 (8 columns: 32 bytes a lane).
#pragma once
#include <string>
#include <string_view>

#include "diag_tensor.cuh"
#include "tcgen05.cuh"

namespace probes {

//: A's column in tensor memory, a TS step's
constexpr int kI8A = 256;
//: a u8 Gram step's 32 products of bytes 129 and 255 (alternating) by 1: what each step adds to a cell
constexpr long long kI8Step = 16LL * 129 + 16LL * 255;

//: ONE kind::i8 STEP issued by every lane of a converged warp and predicated on `one` (the elected lane's 1): A from tensor memory
//: (ATMEM: its address) or a shared tile (its descriptor), accumulating where `acc`
template <bool ATMEM>
__device__ __forceinline__ void i8_step(uint32_t d, uint32_t a_tm, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t acc,
                                        uint32_t one) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  if constexpr (ATMEM)
    asm volatile("{.reg .pred p, e; setp.ne.b32 p, %4, 0; setp.ne.b32 e, %5, 0;\n"
                 "@e tcgen05.mma.cta_group::1.kind::i8 [%0], [%1], %2, %3, p;}" ::"r"(d), "r"(a_tm), "l"(b_desc), "r"(idesc),
                 "r"(acc), "r"(one));
  else
    asm volatile("{.reg .pred p, e; setp.ne.b32 p, %4, 0; setp.ne.b32 e, %5, 0;\n"
                 "@e tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, p;}" ::"r"(d), "l"(a_desc), "l"(b_desc), "r"(idesc),
                 "r"(acc), "r"(one));
#endif
}

//: the cells of columns [0, cols) a warp of the first four reads back (its 32 lanes) that differ from `want(column)`
template <class W>
__device__ __forceinline__ uint32_t i8_wrong(uint32_t tmem, int cols, W want) {
  uint32_t wrong = 0;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  const uint32_t lane = (32u * ((threadIdx.x / 32) % 4)) << 16;
#pragma unroll 1
  for (int c = 0; c < cols; c += 8) {
    uint32_t r[8];
    tm_ld8(tmem + lane + c, r);
#pragma unroll
    for (int i = 0; i < 8; ++i) wrong += r[i] != want(c + i);
  }
#endif
  return wrong;
}

//: THE INTEGER STEP RATE: warp 0 issues `groups` groups of STEPS steps, step k into accumulator k % CHAINS, each group committed
//: to a barrier (two, alternately) and the group before it waited for; FILL 2 (bytes 129 and 255, B 1) or, the Gram's check,
//: 3 (A and B 255, `groups` 1, eight steps of the group alone issued: `steps`). Then each of the first four warps reads its lanes
//: of the accumulators back: `wrong[thread]`
template <int N, bool ATMEM, int CHAINS, int STEPS>
__global__ void __launch_bounds__(kThreads, 1) tc_i8_steps(int groups, int fill, uint32_t* wrong, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint8_t a_tile[4096];
  __shared__ __align__(1024) uint8_t b_tile[N * 32];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bars[2];
  tc_a_tile<kI8>(a_tile, fill, 128);
  tc_b_tile<kI8>(b_tile, N * 32, fill);
  tc_tiles_done();
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bars[0]), 1);
    bar_init(smem_of(&bars[1]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t tmem = base_s;
  if (ATMEM) tm_fill(tmem, kI8A, 8, [&](uint32_t lane, int) { return a_word(kI8, fill, lane); });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const uint32_t bar0 = smem_of(&bars[0]), bar1 = smem_of(&bars[1]);
  if (__shfl_sync(0xFFFFFFFFu, threadIdx.x / 32, 0) == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, tmem, 0), one = elect_one();
    const uint64_t a = tc_desc(smem_of(a_tile)), b = tc_desc(smem_of(b_tile));
    constexpr uint32_t idesc = idesc_u8(128, N);
#pragma unroll 1
    for (int g = 0; g < groups; ++g) {
      //: a group deeper than kTcChunk is its chunks, each kTcChunk steps unrolled and back to back, a loop's back edge between
      //: them (no wait, no commit: one commit group)
#pragma unroll 1
      for (int r = 0; r < STEPS / tc_chunk(STEPS); ++r) {
#pragma unroll
        for (int k = 0; k < tc_chunk(STEPS); ++k) {
          const uint32_t accumulate = g != 0 || r != 0 || k >= CHAINS;
          i8_step<ATMEM>(t + (k % CHAINS) * N, t + kI8A, a, b, idesc, accumulate, one);
        }
      }
      tc_commit_warp((g & 1) ? bar1 : bar0, one);
      if (g >= 1) tc_wait((g & 1) ? bar0 : bar1, ((g - 1) >> 1) & 1);   // the group before it
    }
  }
  if (threadIdx.x == 0) {
    const int last = groups - 1;
    tc_wait((last & 1) ? bar1 : bar0, (last >> 1) & 1);
  }
  span_end(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  uint32_t w = 0;
  if (threadIdx.x < 128) {
    const long long per = static_cast<long long>(STEPS) * groups / CHAINS;
    const uint32_t want = static_cast<uint32_t>(per * i8_row(fill, 0));
    w = i8_wrong(tmem, CHAINS * N, [&](int) { return want; });
  }
  wrong[blockIdx.x * blockDim.x + threadIdx.x] = w;
  tm_free(tmem);
#endif
}

//: THE ALL-255 GRAM: eight steps (256 digits) into one fresh accumulator, A and B 255, committed and waited for; every cell
//: 8 x 32 x 255 x 255 = 16,646,400: `wrong[thread]`
template <int N, bool ATMEM>
__global__ void __launch_bounds__(kThreads, 1) tc_i8_gram(uint32_t* wrong) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint8_t a_tile[4096];
  __shared__ __align__(1024) uint8_t b_tile[N * 32];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bar;
  tc_a_tile<kI8>(a_tile, 3, 128);
  tc_b_tile<kI8>(b_tile, N * 32, 3);
  tc_tiles_done();
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t tmem = base_s;
  if (ATMEM) tm_fill(tmem, kI8A, 8, [](uint32_t lane, int) { return a_word(kI8, 3, lane); });
  tm_sync();
  if (__shfl_sync(0xFFFFFFFFu, threadIdx.x / 32, 0) == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, tmem, 0), one = elect_one();
    const uint64_t a = tc_desc(smem_of(a_tile)), b = tc_desc(smem_of(b_tile));
#pragma unroll
    for (int k = 0; k < 8; ++k) i8_step<ATMEM>(t, t + kI8A, a, b, idesc_u8(128, N), k != 0, one);
    tc_commit_warp(smem_of(&bar), one);
  }
  if (threadIdx.x == 0) tc_wait(smem_of(&bar), 0);
  tm_sync();
  uint32_t w = 0;
  if (threadIdx.x < 128) w = i8_wrong(tmem, N, [](int) { return 16646400u; });
  wrong[blockIdx.x * blockDim.x + threadIdx.x] = w;
  tm_free(tmem);
#endif
}

//: the `tensor` row of one form: N, A's source, its accumulators, swept over the steps a group
template <int N, bool ATMEM, int CHAINS>
void tc_i8_row(Device& d) {
  std::optional<Row> row = sweep<16, 32, 64, 128, 256, 512, 1024>([&](auto n) -> std::optional<Row> {
    constexpr int T = decltype(n)::value;
    const int groups = kTcSteps / T, S = d.sms;
    const auto kernel = tc_i8_steps<N, ATMEM, CHAINS, T>;
    const int per_sm = one_cta(kernel);
    one_cta(tc_i8_gram<N, ATMEM>);
    const std::string key = ", \"shape\": \"m128n" + std::to_string(N) + "k32\", \"dtype\": \"u8.s32\", \"chain\": " +
                            (CHAINS == 1 ? "true" : "false") + ", \"a_registers\": false, \"a_tmem\": " + (ATMEM ? "true" : "false");
    const std::string words = std::string("tcgen05.mma.cta_group::1.kind::i8, u8 x u8 into s32, A from ") +
                              (ATMEM ? "tensor memory (TS)" : "a shared tile (SS)") + ", B a shared tile, both K-major, warp 0 of a "
                              "CTA an SM issuing (one lane elect.sync chose once) " + std::to_string(T) + " steps a commit group " +
                              (CHAINS == 1 ? std::string("into one accumulator") : "into two accumulators alternating a step") +
                              ", the group before it waited for";
    return measure(d, S, static_cast<double>(kTcSteps) * S, {"tensor", key, words, ""},
                   [&] { kernel<<<S, kThreads, kOneCtaSmem>>>(groups, 2, d.sums, d.spans); },
                   [&] {
                     std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads);
                     CK(cudaMemcpy(got.data(), d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
                     long long wrong = 0;
                     for (uint32_t w : got) wrong += w;
                     compared("CTAs an SM holds (one CTA an SM)", per_sm, 1);
                     counted(wrong, static_cast<long long>(S) * 128 * N * CHAINS,
                             "accumulator cells (6,144 x each accumulator's steps: A bytes 129 and 255, B 1)");
                     tc_i8_gram<N, ATMEM><<<S, kThreads, kOneCtaSmem>>>(d.sums);
                     CK(cudaDeviceSynchronize());
                     CK(cudaMemcpy(got.data(), d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
                     wrong = 0;
                     for (uint32_t w : got) wrong += w;
                     return counted(wrong, static_cast<long long>(S) * 128 * N,
                                    "cells of the all-255 eight-step Gram (16,646,400 each)");
                   });
  });
  if (row) d.rows.push_back(*row);
}

template <int N>
void tc_i8_form(Device& d, bool tmem, int chains) {
  if (tmem) chains == 1 ? tc_i8_row<N, true, 1>(d) : tc_i8_row<N, true, 2>(d);
  else chains == 1 ? tc_i8_row<N, false, 1>(d) : tc_i8_row<N, false, 2>(d);
}

inline void tcgen05_i8_run(Device& d, std::string_view, const Measure& m) {
  if (d.prop.major != 10) {
    std::fprintf(stderr, "tcgen05_i8_rate: a card of compute capability 10.x measures it; this card is %d.%d\n", d.prop.major,
                 d.prop.minor);
    std::exit(2);
  }
  const bool tmem = (m.b & 1) != 0;
  const int chains = static_cast<int>(m.b >> 1);
  switch (m.a) {
    case 32: tc_i8_form<32>(d, tmem, chains); break;
    case 64: tc_i8_form<64>(d, tmem, chains); break;
    case 128: tc_i8_form<128>(d, tmem, chains); break;
    default: std::fprintf(stderr, "tcgen05_i8_rate: N %lld is none of 32, 64, 128\n", m.a); std::exit(2);
  }
}

//: the `tensor` row of m128nNk32 u8.s32 (N 32, 64, 128), A from a shared tile or (`a_tmem`) tensor memory, into one accumulator
//: (`chains` 1: `chain` true) or two alternating a step (`chains` 2: `chain` false)
constexpr Measure tcgen05_i8_rate(int n, bool a_tmem, int chains) { return {&tcgen05_i8_run, n, (chains << 1) | (a_tmem ? 1 : 0)}; }

}  // namespace probes
