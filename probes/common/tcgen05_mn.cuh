// probes/common/tcgen05_mn.cuh -- BLACKWELL'S TENSOR STEP WITH B MN-MAJOR (docs/specs/floor/floor.md#the-probes), sm_100a's alone:
// `tcgen05_mn_rate(M, N, a_tmem, chains)`, the `tensor` rows of `tcgen05.mma.cta_group::1.kind::f16`, mMnNk16 bf16.f32 (M 64 and
// 128, N 72), B a shared tile read MN-MAJOR (the instruction descriptor's bit 16, "transpose B", set), A K-major, a shared tile
// (`a_tmem` false: SS) or a block of tensor memory (`a_tmem` true: TS). WARP 0 of a CTA an SM ISSUES as `tcgen05_rate` does (the
// whole warp in the loop, one lane `elect.sync` chose once before it predicating each step and commit: the steps back to back in
// the SASS, `sm_100a.declarations.json`), STEPS steps a commit group, each group committed to a barrier (two, alternately) and the
// group before it waited for (two groups in flight), swept over 8, 16, 32 and 64 steps a group, and 128 where still rising at 64
// (`sweep_extending`; a group past 64 steps its chunks of 64, `tc_chunk`): the B200's diagnostics at 1500 MHz (`g1.warp.*.n72.*`,
// the warp's issue, B K-major) read 39.7, 37.9 and 37.0 cycles a step at 8, 16 and 32 steps a group at M64 and M128 alike, about
// 36 + 28 / S, so a doubling past 32 is within 1%. CHAINS accumulators: one (`chain` true: every step into the one before it) or
// two alternating a step (`chain` false), D's columns [0, N) and [128, 128 + N). The instruction descriptor is the kernel's
// argument, as the diagnostics' is. A step is one warp instruction.
//
// EXACT, EVERY CELL: A and B are bf16 ones (both tiles whole, so the layout moves no product), D's 256 columns at all 128 lanes are
// the sentinel -1.0 before the span, and after it every cell of them is read back by `tcgen05.ld`: a cell of an accumulator's
// columns on a lane the shape writes (M128 every lane; M64 the low 16 of each 32-lane quarter, its row r at lane
// (r / 16) * 32 + r % 16) holds 16 x its accumulator's steps, every other cell the sentinel. Tensor memory: D at columns [0, 256),
// A at column 256 (`kTcA`, 8 columns: K16 bf16).
//
// M128 AT N72 IS LEGAL BY THE PTX ISA (Table 48: kind::f16, cta_group::1, M64 and M128 take N 8 to 256 in steps of 8) THOUGH
// CUTLASS'S UMMA REFUSES IT (it asserts N a multiple of 16 at M128): its forms are ISOLATED, each a measure of its own, the tensor
// fact's last, so a descriptor the hardware refuses costs that measure alone (the card's writer runs the fact on past a measure a
// process ended in, `record_card.probe_table`).
#pragma once
#include <string>
#include <string_view>

#include "diag_tensor.cuh"
#include "tcgen05.cuh"

namespace probes {

//: the instruction descriptor's bit 16, B's major-ness: set, B is MN-major ("transpose B")
constexpr uint32_t kTcBMnMajor = 1u << 16;
//: the second accumulator's first column (chain false)
constexpr int kTcSecond = 128;
//: D's sentinel, bf16 ones' products never reach it: -1.0f
constexpr uint32_t kTcSentinel = 0xBF800000u;

//: the instruction descriptor of kind::f16 with B MN-major: D f32, A and B bf16, A K-major, N >> 3 and M >> 4
__host__ __device__ constexpr uint32_t tc_mn_idesc(int m, int n) { return tc_idesc(m, n) | kTcBMnMajor; }

//: whether the shape writes D's lane (M128 every lane, M64 the low 16 of each 32-lane quarter)
__host__ __device__ constexpr bool tc_mn_writes(int m, int lane) { return m == 128 || lane % 32 < 16; }

//: THE STEP RATE WITH B MN-MAJOR: warp 0 issues `groups` groups of STEPS steps, step k into accumulator k % CHAINS, each group
//: committed to a barrier (two, alternately) and the group before it waited for; then each of the first four warps reads its
//: lanes of D's 256 columns back against the sentinel and the accumulators' 16 x their steps: `wrong[thread]`
template <int M, int N, bool ATMEM, int CHAINS, int STEPS>
__global__ void __launch_bounds__(kThreads, 1) tc_mn_steps(int groups, uint32_t idesc, uint32_t* wrong, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint32_t a_tile[128 * 16 / 2];
  __shared__ __align__(1024) uint32_t b_tile[256 * 16 / 2];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bars[2];
#pragma unroll 1
  for (int i = threadIdx.x; i < static_cast<int>(sizeof(a_tile) / 4); i += blockDim.x) a_tile[i] = kTcOnes;
#pragma unroll 1
  for (int i = threadIdx.x; i < static_cast<int>(sizeof(b_tile) / 4); i += blockDim.x) b_tile[i] = kTcOnes;
  tc_tiles_done();
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bars[0]), 1);
    bar_init(smem_of(&bars[1]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t tmem = base_s;
  tm_fill(tmem, 0, kTcA, [](uint32_t, int) { return kTcSentinel; });
  if (ATMEM) tm_fill(tmem, kTcA, 8, [](uint32_t, int) { return kTcOnes; });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const uint32_t bar0 = smem_of(&bars[0]), bar1 = smem_of(&bars[1]);
  if (__shfl_sync(0xFFFFFFFFu, threadIdx.x / 32, 0) == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, tmem, 0), one = elect_one();
    const uint64_t a = tc_desc(smem_of(a_tile)), b = tc_desc(smem_of(b_tile));
#pragma unroll 1
    for (int g = 0; g < groups; ++g) {
#pragma unroll 1
      for (int r = 0; r < STEPS / tc_chunk(STEPS); ++r) {
#pragma unroll
        for (int k = 0; k < tc_chunk(STEPS); ++k) {
          const uint32_t accumulate = g != 0 || r != 0 || k >= CHAINS;
          const uint32_t d = t + (k % CHAINS) * kTcSecond;
          if (ATMEM) dmma_warp(d, t + kTcA, b, idesc, accumulate, one);
          else dmma_warp_ss(d, a, b, idesc, accumulate, one);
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
    const int lane = threadIdx.x;
    const uint32_t sum = __float_as_uint(16.0f * static_cast<float>(static_cast<long long>(STEPS) * groups / CHAINS));
    //: the expected word selected without a branch (a lane-dependent branch a column is a join in the check's loop)
    const uint32_t writes = tc_mn_writes(M, lane) ? 1u : 0u;
#pragma unroll 1
    for (int c = 0; c < kTcA; c += 8) {
      uint32_t got[8];
      tm_ld8(tmem + ((32u * (lane / 32)) << 16) + c, got);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = c + j;
        const uint32_t held =
            writes & (static_cast<uint32_t>(col < N) | (static_cast<uint32_t>(CHAINS == 2) &
                                                        static_cast<uint32_t>(col >= kTcSecond) &
                                                        static_cast<uint32_t>(col < kTcSecond + N)));
        w += got[j] != (kTcSentinel ^ ((kTcSentinel ^ sum) & (0u - held)));
      }
    }
  }
  wrong[blockIdx.x * blockDim.x + threadIdx.x] = w;
  tm_free(tmem);
#endif
}

//: the `tensor` row of one form: M, N, A's source, its accumulators, swept over the steps a group
template <int M, int N, bool ATMEM, int CHAINS>
void tc_mn_row(Device& d) {
  std::optional<Row> row = sweep_extending<128, 8, 16, 32, 64>([&](auto n) -> std::optional<Row> {
    constexpr int T = decltype(n)::value;
    const int groups = kTcSteps / T, S = d.sms;
    const auto kernel = tc_mn_steps<M, N, ATMEM, CHAINS, T>;
    const int per_sm = one_cta(kernel);
    const std::string key = ", \"shape\": \"m" + std::to_string(M) + "n" + std::to_string(N) +
                            "k16\", \"dtype\": \"bf16.f32\", \"chain\": " + (CHAINS == 1 ? "true" : "false") +
                            ", \"a_registers\": false, \"a_tmem\": " + (ATMEM ? "true" : "false");
    const std::string words = std::string("tcgen05.mma.cta_group::1.kind::f16, A K-major from ") +
                              (ATMEM ? "tensor memory (TS)" : "a shared tile (SS)") + ", B a shared tile MN-major (descriptor bit "
                              "16), warp 0 of a CTA an SM issuing (one lane elect.sync chose once) " + std::to_string(T) +
                              " steps a commit group " +
                              (CHAINS == 1 ? std::string("into one accumulator") : "into two accumulators alternating a step") +
                              ", the group before it waited for";
    return measure(d, S, static_cast<double>(kTcSteps) * S, {"tensor", key, words, ""},
                   [&] { kernel<<<S, kThreads, kOneCtaSmem>>>(groups, tc_mn_idesc(M, N), d.sums, d.spans); },
                   [&] {
                     std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads);
                     CK(cudaMemcpy(got.data(), d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
                     long long wrong = 0;
                     for (uint32_t w : got) wrong += w;
                     compared("CTAs an SM holds (one CTA an SM)", per_sm, 1);
                     return counted(wrong, static_cast<long long>(S) * 128 * kTcA,
                                    "cells of D's 256 columns at 128 lanes (16 x each accumulator's steps where the shape "
                                    "writes, the sentinel -1.0 elsewhere)");
                   });
  });
  if (row) d.rows.push_back(*row);
}

template <int M>
void tc_mn_form(Device& d, bool tmem, int chains) {
  if (tmem) chains == 1 ? tc_mn_row<M, 72, true, 1>(d) : tc_mn_row<M, 72, true, 2>(d);
  else chains == 1 ? tc_mn_row<M, 72, false, 1>(d) : tc_mn_row<M, 72, false, 2>(d);
}

inline void tcgen05_mn_run(Device& d, std::string_view, const Measure& m) {
  if (d.prop.major != 10) {
    std::fprintf(stderr, "tcgen05_mn_rate: a card of compute capability 10.x measures it; this card is %d.%d\n", d.prop.major,
                 d.prop.minor);
    std::exit(2);
  }
  const int shape_m = static_cast<int>(m.b >> 2), chains = static_cast<int>((m.b >> 1) & 1) + 1;
  const bool tmem = (m.b & 1) != 0;
  if (m.a != 72) {
    std::fprintf(stderr, "tcgen05_mn_rate: N %lld is not 72\n", m.a);
    std::exit(2);
  }
  switch (shape_m) {
    case 64: tc_mn_form<64>(d, tmem, chains); break;
    case 128: tc_mn_form<128>(d, tmem, chains); break;
    default: std::fprintf(stderr, "tcgen05_mn_rate: M %d is none of 64, 128\n", shape_m); std::exit(2);
  }
}

//: the `tensor` row of mMnNk16 bf16.f32 with B MN-major (M 64, 128; N 72), A from a shared tile or (`a_tmem`) tensor memory,
//: into one accumulator (`chains` 1: `chain` true) or two alternating a step (`chains` 2: `chain` false)
constexpr Measure tcgen05_mn_rate(int m, int n, bool a_tmem, int chains) {
  return {&tcgen05_mn_run, n, (m << 2) | ((chains - 1) << 1) | (a_tmem ? 1 : 0)};
}

}  // namespace probes
