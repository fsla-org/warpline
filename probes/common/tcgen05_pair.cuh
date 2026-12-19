// probes/common/tcgen05_pair.cuh -- A CTA PAIR'S NARROW STEP (docs/specs/floor/floor.md#the-probes), sm_100a's alone:
// `tcgen05_pair_n64_rate(int8, a_tmem, chains)`, the `tensor` rows of `tcgen05.mma.cta_group::2` m256n64k16 bf16.f32
// (`kind::f16`) and m256n64k32 u8.s32 (`kind::i8`), the pair of a cluster of 2 CTAs with the even CTA's warp 0 issuing (the whole
// warp in the loop, one lane `elect.sync` chose once predicating each step and commit: the steps back to back in the SASS), the
// commit multicast to both CTAs' barriers and, after the last group, one more to a barrier both CTAs wait for (`tcgen05_pair_rate`'s
// protocol). A is split by M (each CTA its own 128 rows: a shared tile of its own, `a_tmem` false, or its own tensor memory, `a_tmem`
// true) and B by N (each CTA its own 32 columns, a shared tile of its own: both SMs use both halves), so at N64 the operand fetch,
// not the tensor core, binds: the rows say whether a staged half is fetched once for both SMs or once by each. One accumulator
// (`chain` true) or two alternating a step (`chain` false: columns [0, 64) and [64, 128)), swept over 16, 32, 64, 128 and 256
// steps a commit group (a group past 64 steps its chunks of 64, `tc_chunk`). EXACT: A's value is a lane's (bf16 1 in a quarter's low
// half and 2 in its high; u8 129 and 255 alternating along K), B's 1, so every cell of both CTAs' accumulators holds 16 x its steps
// x A (bf16) or 6,144 x its steps (u8).
#pragma once
#include <string>
#include <string_view>

#include "tcgen05_i8.cuh"

namespace probes {

//: ONE STEP of the pair, issued by every lane of a converged warp and predicated on `one`: A from tensor memory or a shared tile
template <int KIND, bool ATMEM>
__device__ __forceinline__ void pair_step(uint32_t d, uint32_t a_tm, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t acc,
                                          uint32_t one) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  if constexpr (KIND == kF16) {
    if constexpr (ATMEM)
      asm volatile("{.reg .pred p, e; setp.ne.b32 p, %4, 0; setp.ne.b32 e, %5, 0;\n"
                   "@e tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;}" ::"r"(d), "r"(a_tm), "l"(b_desc), "r"(idesc),
                   "r"(acc), "r"(one));
    else
      asm volatile("{.reg .pred p, e; setp.ne.b32 p, %4, 0; setp.ne.b32 e, %5, 0;\n"
                   "@e tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;}" ::"r"(d), "l"(a_desc), "l"(b_desc), "r"(idesc),
                   "r"(acc), "r"(one));
  } else {
    if constexpr (ATMEM)
      asm volatile("{.reg .pred p, e; setp.ne.b32 p, %4, 0; setp.ne.b32 e, %5, 0;\n"
                   "@e tcgen05.mma.cta_group::2.kind::i8 [%0], [%1], %2, %3, p;}" ::"r"(d), "r"(a_tm), "l"(b_desc), "r"(idesc),
                   "r"(acc), "r"(one));
    else
      asm volatile("{.reg .pred p, e; setp.ne.b32 p, %4, 0; setp.ne.b32 e, %5, 0;\n"
                   "@e tcgen05.mma.cta_group::2.kind::i8 [%0], %1, %2, %3, p;}" ::"r"(d), "l"(a_desc), "l"(b_desc), "r"(idesc),
                   "r"(acc), "r"(one));
  }
#endif
}

//: the pair's commit, multicast to both CTAs' barriers at the same offset
__device__ __forceinline__ void pair_commit(uint32_t bar, uint32_t one) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("{.reg .pred e; setp.ne.b32 e, %2, 0;\n"
               "@e tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;}"
               ::"r"(bar), "h"(static_cast<uint16_t>(3)), "r"(one) : "memory");
#endif
}

//: THE PAIR'S N64 STEP RATE: the even CTA's warp 0 issues `groups` groups of STEPS steps, step k into accumulator k % CHAINS;
//: every CTA's first four warps read their accumulators back (`wrong[thread]`)
template <int KIND, bool ATMEM, int CHAINS, int STEPS>
__global__ void __launch_bounds__(kThreads, 1) tc_pair64(int groups, uint32_t* wrong, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint8_t a_tile[4096];
  __shared__ __align__(1024) uint8_t b_tile[1024];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bars[3];
  constexpr int fill = KIND == kI8 ? 2 : 0;
  tc_a_tile<KIND>(a_tile, fill, 128);
  tc_b_tile<KIND>(b_tile, 1024, fill);
  tc_tiles_done();
  if (threadIdx.x < 32) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_of(&base_s)), "n"(kTcColumns));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  }
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bars[0]), 1);
    bar_init(smem_of(&bars[1]), 1);
    bar_init(smem_of(&bars[2]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  const uint32_t tmem = base_s;
  if (ATMEM) tm_fill(tmem, kI8A, 8, [&](uint32_t lane, int) { return a_word(KIND, fill, lane); });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const uint32_t bar0 = smem_of(&bars[0]), bar1 = smem_of(&bars[1]);
  if (__shfl_sync(0xFFFFFFFFu, threadIdx.x / 32, 0) == 0 && (blockIdx.x % 2) == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, tmem, 0), one = elect_one();
    const uint64_t a = tc_desc(smem_of(a_tile)), b = tc_desc(smem_of(b_tile));
    constexpr uint32_t idesc = KIND == kI8 ? idesc_u8(256, 64) : idesc_f16(256, 64);
#pragma unroll 1
    for (int g = 0; g < groups; ++g) {
#pragma unroll 1
      for (int r = 0; r < STEPS / tc_chunk(STEPS); ++r) {
#pragma unroll
        for (int k = 0; k < tc_chunk(STEPS); ++k) {
          const uint32_t accumulate = g != 0 || r != 0 || k >= CHAINS;
          pair_step<KIND, ATMEM>(t + (k % CHAINS) * 64, t + kI8A, a, b, idesc, accumulate, one);
        }
      }
      pair_commit((g & 1) ? bar1 : bar0, one);
      if (g >= 1) tc_wait((g & 1) ? bar0 : bar1, ((g - 1) >> 1) & 1);
    }
    pair_commit(smem_of(&bars[2]), one);
  }
  if (threadIdx.x == 0) tc_wait(smem_of(&bars[2]), 0);
  span_end(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  uint32_t w = 0;
  if (threadIdx.x < 128) {
    const long long per = static_cast<long long>(STEPS) * groups / CHAINS;
    const uint32_t want = KIND == kI8 ? static_cast<uint32_t>(per * i8_row(2, 0))
                                      : __float_as_uint(16.0f * static_cast<float>(per) * static_cast<float>(a_value(0, threadIdx.x)));
    w = i8_wrong(tmem, CHAINS * 64, [&](int) { return want; });
  }
  wrong[blockIdx.x * blockDim.x + threadIdx.x] = w;
  tm_sync();
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (threadIdx.x < 32) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tmem), "n"(kTcColumns));
#endif
}

//: the `tensor` row of one form, swept over the steps a group
template <int KIND, bool ATMEM, int CHAINS>
void tc_pair64_row(Device& d) {
  std::optional<Row> row = sweep<16, 32, 64, 128, 256>([&](auto n) -> std::optional<Row> {
    constexpr int T = decltype(n)::value;
    const int groups = kTcSteps / T;
    const auto kernel = tc_pair64<KIND, ATMEM, CHAINS, T>;
    const int per_sm = one_cta(kernel);
    cudaLaunchConfig_t config{};
    config.blockDim = dim3(kThreads);
    config.dynamicSmemBytes = kOneCtaSmem;
    cudaLaunchAttribute cluster{};
    cluster.id = cudaLaunchAttributeClusterDimension;
    cluster.val.clusterDim.x = 2;
    cluster.val.clusterDim.y = 1;
    cluster.val.clusterDim.z = 1;
    config.attrs = &cluster;
    config.numAttrs = 1;
    config.gridDim = dim3(d.sms / 2 * 2);
    int clusters = 0;
    CK(cudaOccupancyMaxActiveClusters(&clusters, kernel, &config));
    const int S = 2 * std::min(d.sms / 2, clusters);
    config.gridDim = dim3(S);
    const std::string key = std::string(", \"shape\": \"m256n64k") + (KIND == kI8 ? "32" : "16") + "\", \"dtype\": \"" +
                            (KIND == kI8 ? "u8.s32" : "bf16.f32") + "\", \"chain\": " + (CHAINS == 1 ? "true" : "false") +
                            ", \"a_registers\": false, \"a_tmem\": " + (ATMEM ? "true" : "false");
    const std::string words = std::string("tcgen05.mma.cta_group::2.kind::") + (KIND == kI8 ? "i8" : "f16") +
                              ", a CTA pair's step (A split by M, each CTA's own 128 rows from " +
                              (ATMEM ? "its own tensor memory" : "its own shared tile") +
                              "; B split by N, each CTA's own 32 columns in its own shared tile), the even CTA's warp 0 issuing (one lane "
                              "elect.sync chose once) " + std::to_string(T) + " steps a commit group " +
                              (CHAINS == 1 ? std::string("into one accumulator") : "into two accumulators alternating a step") +
                              ", the group before it waited for";
    return measure(d, S, static_cast<double>(kTcSteps) * (S / 2), {"tensor", key, words, ""},
                   [&] { CK(cudaLaunchKernelEx(&config, kernel, groups, d.sums, d.spans)); },
                   [&] {
                     std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads);
                     CK(cudaMemcpy(got.data(), d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
                     long long wrong = 0;
                     for (uint32_t w : got) wrong += w;
                     compared("CTAs an SM holds (one CTA an SM)", per_sm, 1);
                     return counted(wrong, static_cast<long long>(S) * 128 * 64 * CHAINS,
                                    "accumulator cells of both CTAs (16 x A's lane value x the steps, or 6,144 x the steps: A bytes 129 and 255, B 1)");
                   });
  });
  if (row) d.rows.push_back(*row);
}

inline void tcgen05_pair_n64_run(Device& d, std::string_view, const Measure& m) {
  if (d.prop.major != 10) {
    std::fprintf(stderr, "tcgen05_pair_n64_rate: a card of compute capability 10.x measures it; this card is %d.%d\n", d.prop.major,
                 d.prop.minor);
    std::exit(2);
  }
  const bool i8 = m.a != 0, tmem = (m.b & 1) != 0;
  const int chains = static_cast<int>(m.b >> 1);
  if (i8) {
    if (tmem) chains == 1 ? tc_pair64_row<kI8, true, 1>(d) : tc_pair64_row<kI8, true, 2>(d);
    else chains == 1 ? tc_pair64_row<kI8, false, 1>(d) : tc_pair64_row<kI8, false, 2>(d);
  } else {
    if (tmem) chains == 1 ? tc_pair64_row<kF16, true, 1>(d) : tc_pair64_row<kF16, true, 2>(d);
    else chains == 1 ? tc_pair64_row<kF16, false, 1>(d) : tc_pair64_row<kF16, false, 2>(d);
  }
}

//: the `tensor` row of a CTA pair's m256n64k16 bf16.f32 (`int8` false) or m256n64k32 u8.s32 (`int8` true), A from each CTA's own
//: shared tile or (`a_tmem`) own tensor memory, into one accumulator (`chains` 1) or two alternating a step (`chains` 2)
constexpr Measure tcgen05_pair_n64_rate(bool int8, bool a_tmem, int chains) {
  return {&tcgen05_pair_n64_run, int8 ? 1 : 0, (chains << 1) | (a_tmem ? 1 : 0)};
}

}  // namespace probes
