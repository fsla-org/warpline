// probes/common/tcgen05.cuh -- BLACKWELL'S TENSOR STEP AND TENSOR MEMORY (docs/specs/floor/floor.md#the-probes), sm_100a's alone
// (`__CUDA_ARCH_FEAT_SM100_ALL`; the host code refuses a card of another compute capability):
//
// ONE CTA AN SM (`one_cta`: kOneCtaSmem of dynamic shared memory each launch, the occupancy calculator's count checked), a CTA
// pair's launch the clusters that fit at once (`cudaOccupancyMaxActiveClusters`): no SM holds two CTAs, no TPC two pairs.
//
// `tcgen05_rate(N, a_tmem)`: the `tensor` rows of `tcgen05.mma.cta_group::1.kind::f16`, m128nNk16 bf16.f32, B a shared tile of
// ones and A a shared tile (`a_tmem` false) or a block of tensor memory (`a_tmem` true), WARP 0 of a CTA an SM issuing STEPS steps
// into one accumulator (the K loop of a tile: `chain` true) and committing them to a barrier, each group's wait for the one before
// it (two groups in flight), swept over 4, 8, 16, 32 and 64 steps a group, and 128 where still rising at 64 (`sweep_extending`;
// a group past 64 steps its chunks of 64, `tc_chunk`): a group's own cost, its commit's and its wait's round trip, is paid once a
// group (the B200's m128n64k16 SS step read 54.3, 51.3, 49.7 and 49.0 cycles at 4 to 32 steps a group, 48.3 + 22 / S: a doubling
// past 32 within 1%); `tcgen05_pair_rate(N)`: the same of a CTA pair
// (`cta_group::2`, a cluster of 2, the even CTA's warp 0 issuing), m256nNk16, the pair's commit multicast to both CTAs' barriers.
// THE WARP ISSUES, as the diagnostics' `g1.warp.*` cases do (`diag_tensor.cuh`): the whole warp is in the loop, one lane chosen
// once before it (`elect.sync`) predicating each step and commit, so the steps are back to back in the SASS
// (`sm_100a.declarations.json`); one thread's issue is wrapped a step by the assembler (a loop over the warp's active lanes, an
// ELECT and a BRA.U.ANY a step), and that thread, not the pipe, sets its rate (the diagnostics: ~55 cycles a step at 32 a group).
// A step is one warp instruction, its issuing warp's. Exact: every accumulator of tensor memory holds 16 x the steps (a step adds
// K = 16 products of ones), read back by `tcgen05.ld`.
//
// `tmem_access(op)`: the `tmem.access` measures, tensor memory's stores (`tcgen05.st.32x32b.xC`) or loads (`tcgen05.ld`) alone,
// C 8, 16, 32 columns a lane an instruction, on 4 and 16 warps of a CTA an SM (a warp its quarter of the lanes, warp % 4): the
// stores 8 instructions a warp a trip and one wait (`tcgen05.wait::st`), the bytes a cycle an SM in flight at once; the LOADS
// ONE AT A TIME a warp, each load waited (`tcgen05.wait::ld`) and its address reading the sum of the one before: a dependent
// round trip a load, the bytes a cycle an SM of the warps' round trips (a latency's rate, not the stores' bandwidth; the
// diagnostics' independent-load burst is the bandwidth). Exact: the stores' last trip read back, the loads' sums of the words
// stored. THE COPY (`Tmem::cp`): `tcgen05.cp.cta_group::1.128x256b` of a shared tile of 4 KiB (tagged words) into tensor memory, issued by one
// elected lane of warp 0, 8 copies a trip (8 groups of 8 columns) and the trip's commit waited: the bytes a cycle an SM. Exact, whatever
// the layout the copy reads the tile in: every group of columns holds the tile's words (the sorted words of a group of 128 lanes x 8 columns
// equal the tile's).
#pragma once
#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

#include "core.cuh"
#include "descriptor.cuh"
#include "kinds.cuh"

namespace probes {

//: the steps a launch issues at every count of the sweep, a CTA (pair)'s: 16 x the steps stays exact in an f32 accumulator
constexpr int kTcSteps = 1 << 14;
//: A COMMIT GROUP'S CHUNK: a group of more steps than this is a loop of chunks of it, each unrolled and back to back (one
//: commit a group whatever its chunks), so a deep group's code is a chunk's
constexpr int kTcChunk = 64;
__host__ __device__ constexpr int tc_chunk(int steps) { return steps < kTcChunk ? steps : kTcChunk; }
//: tensor memory's columns a CTA allocates (all of an SM's: one CTA an SM), the accumulator at 0 and A at kTcA
constexpr int kTcColumns = 512, kTcA = 256;
//: the trips of a tensor-memory access launch, 8 instructions a warp a trip
constexpr int kTmemIters = 4096, kTmemBatch = 8;
//: bf16 1.0 twice, a 32-bit word of A or B
constexpr uint32_t kTcOnes = 0x3F803F80u;

__device__ __forceinline__ uint32_t tc_smem(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

//: the lane of a converged warp `elect.sync` chooses: 1 on it, 0 on the others
__device__ __forceinline__ uint32_t elect_one() {
  uint32_t one = 0;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("{.reg .pred p; .reg .b32 r; elect.sync r|p, 0xFFFFFFFF; selp.b32 %0, 1, 0, p;}" : "=r"(one));
#endif
  return one;
}

//: a shared tile's descriptor, no swizzle, K-major: core matrices of 8 rows x 16 bytes, 128 bytes apart along K (LBO) and 256
//: along M or N (SBO), version 1 (sm_100). The tiles are all ones, so the layout moves no product
__device__ __forceinline__ uint64_t tc_desc(uint32_t addr) {
  return (static_cast<uint64_t>(addr >> 4) & 0x3FFF) | (static_cast<uint64_t>(128 >> 4) << 16) |
         (static_cast<uint64_t>(256 >> 4) << 32) | (1ull << 46);
}

//: the instruction descriptor of kind::f16: D f32, A and B bf16, both K-major, N >> 3 and M >> 4
__host__ __device__ constexpr uint32_t tc_idesc(int m, int n) {
  return (1u << 4) | (1u << 7) | (1u << 10) | (static_cast<uint32_t>(n >> 3) << 17) | (static_cast<uint32_t>(m >> 4) << 24);
}

//: a wait on a commit's barrier, bounded (`bounded_wait`: a hang is the row's failed check)
__device__ __forceinline__ void tc_wait(uint32_t bar, uint32_t parity) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  bounded_wait(bar, parity);
#endif
}

//: the accumulator's columns [0, N) a warp of the first four reads back (its 32 lanes), against `want`: the wrong cells
template <int N>
__device__ __forceinline__ uint32_t tc_wrong(uint32_t tmem, float want) {
  uint32_t wrong = 0;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  const uint32_t lane = (32u * ((threadIdx.x / 32) % 4)) << 16;
#pragma unroll 1
  for (int c = 0; c < N; c += 8) {
    uint32_t r[8];
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                 : "r"(tmem + lane + c));
    asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
    for (int i = 0; i < 8; ++i) wrong += __uint_as_float(r[i]) != want;
  }
#endif
  return wrong;
}

//: THE STEP RATE: warp 0 issues `groups` groups of STEPS steps into one accumulator, each group committed to a barrier (two,
//: alternately) and the group before it waited for (every lane waits); PAIR, a CTA pair's (`cta_group::2`, the even CTA's warp 0
//: issuing, the commit multicast to both), and after the last group one more commit multicast to both CTAs' third barrier (`done`,
//: one phase), which every CTA of the pair waits for: the odd CTA never follows the groups' phases (it could fall two phases
//: behind a barrier and wait for a phase that never comes). THE WARP'S ISSUE: its index and the tensor memory base made the
//: warp's own by a shuffle (operands the assembler knows uniform, no loop over the lanes around a step), one lane chosen once
//: (`elect_one`) predicating each step and commit. Each CTA's first four warps then read their accumulator lanes back:
//: `wrong[thread]`
template <int N, bool ATMEM, bool PAIR, int STEPS>
__global__ void __launch_bounds__(kThreads, 1) tc_steps(int groups, uint32_t* wrong, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint32_t tiles[(128 * 16 + 256 * 16) / 2];
  __shared__ uint32_t base;
  __shared__ __align__(8) uint64_t bars[3];
#pragma unroll 1
  for (int i = threadIdx.x; i < static_cast<int>(sizeof(tiles) / 4); i += blockDim.x) tiles[i] = kTcOnes;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (threadIdx.x < 32) {
    if (PAIR) {
      asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(tc_smem(&base)), "n"(kTcA));
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    } else {
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(tc_smem(&base)), "n"(kTcColumns));
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
  }
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(tc_smem(&bars[0])));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(tc_smem(&bars[1])));
    if (PAIR) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(tc_smem(&bars[2])));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  if (PAIR) asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::after_thread_sync;");
  const uint32_t tmem = base;
  if (ATMEM && threadIdx.x < 128) {
    const uint32_t lane = (32u * (threadIdx.x / 32)) << 16;
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %1, %1, %1, %1, %1, %1, %1};"
                 ::"r"(tmem + lane + kTcA), "r"(kTcOnes));
    asm volatile("tcgen05.wait::st.sync.aligned;");
  }
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const bool issues = __shfl_sync(0xFFFFFFFFu, threadIdx.x / 32, 0) == 0 && (!PAIR || (blockIdx.x % 2) == 0);
  const uint32_t bar0 = tc_smem(&bars[0]), bar1 = tc_smem(&bars[1]);
  if (issues) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, tmem, 0), one = elect_one();
    const uint64_t a = tc_desc(tc_smem(&tiles[0])), b = tc_desc(tc_smem(&tiles[128 * 16 / 2]));
    constexpr uint32_t idesc = tc_idesc(PAIR ? 256 : 128, N);
#pragma unroll 1
    for (int g = 0; g < groups; ++g) {
#pragma unroll 1
      for (int r = 0; r < STEPS / tc_chunk(STEPS); ++r)
#pragma unroll
      for (int k = 0; k < tc_chunk(STEPS); ++k) {
        const uint32_t accumulate = (g | r | k) != 0;
        if (PAIR)
          asm volatile("{.reg .pred p, e; setp.ne.b32 p, %4, 0; setp.ne.b32 e, %5, 0;\n"
                       "@e tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;}"
                       ::"r"(t), "l"(a), "l"(b), "r"(idesc), "r"(accumulate), "r"(one));
        else if (ATMEM)
          asm volatile("{.reg .pred p, e; setp.ne.b32 p, %4, 0; setp.ne.b32 e, %5, 0;\n"
                       "@e tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;}"
                       ::"r"(t), "r"(t + kTcA), "l"(b), "r"(idesc), "r"(accumulate), "r"(one));
        else
          asm volatile("{.reg .pred p, e; setp.ne.b32 p, %4, 0; setp.ne.b32 e, %5, 0;\n"
                       "@e tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;}"
                       ::"r"(t), "l"(a), "l"(b), "r"(idesc), "r"(accumulate), "r"(one));
      }
      const uint32_t bar = (g & 1) ? bar1 : bar0;
      if (PAIR)
        asm volatile("{.reg .pred e; setp.ne.b32 e, %2, 0;\n"
                     "@e tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;}"
                     ::"r"(bar), "h"(static_cast<uint16_t>(3)), "r"(one) : "memory");
      else
        asm volatile("{.reg .pred e; setp.ne.b32 e, %1, 0;\n"
                     "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];}"
                     ::"r"(bar), "r"(one) : "memory");
      if (g >= 1) tc_wait((g & 1) ? bar0 : bar1, ((g - 1) >> 1) & 1);   // the group before it
    }
    if (PAIR)
      asm volatile("{.reg .pred e; setp.ne.b32 e, %2, 0;\n"
                   "@e tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;}"
                   ::"r"(tc_smem(&bars[2])), "h"(static_cast<uint16_t>(3)), "r"(one) : "memory");
  }
  if (threadIdx.x == 0) {
    //: a CTA waits for the last group's commit on its own barrier; a pair's both for `done`
    const int last = groups - 1;
    if (PAIR) tc_wait(tc_smem(&bars[2]), 0);
    else tc_wait((last & 1) ? bar1 : bar0, (last >> 1) & 1);
  }
  span_end(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  uint32_t w = 0;
  if (threadIdx.x < 128) w = tc_wrong<N>(tmem, 16.0f * STEPS * groups);
  wrong[blockIdx.x * blockDim.x + threadIdx.x] = w;
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  if (PAIR) asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (threadIdx.x < 32) {
    if (PAIR) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tmem), "n"(kTcA));
    else asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "n"(kTcColumns));
  }
#endif
}

//: one `tcgen05.st.32x32b.xC` of a lane's C words at `at` (its warp's lanes, C columns)
template <int C>
__device__ __forceinline__ void tmem_put(uint32_t at, const uint32_t (&v)[C]) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  if constexpr (C == 8)
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"r"(at), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]));
  if constexpr (C == 16)
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};" ::"r"(at), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]));
  if constexpr (C == 32)
    asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};" ::"r"(at), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]), "r"(v[18]), "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]), "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31]));
#endif
}

//: one `tcgen05.ld.32x32b.xC` at `at` and its wait: the sum of a lane's C words
template <int C>
__device__ __forceinline__ uint32_t tmem_sum(uint32_t at) {
  uint32_t sum = 0;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  uint32_t r[C];
  if constexpr (C == 8)
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "r"(at));
  if constexpr (C == 16)
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]) : "r"(at));
  if constexpr (C == 32)
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]) : "r"(at));
  asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
  for (int i = 0; i < C; ++i) sum += r[i];
#endif
  return sum;
}

//: TENSOR MEMORY ALONE: WARPS warps of a CTA an SM, each its quarter of the lanes (warp % 4), kTmemBatch instructions of C
//: columns a lane a trip and their wait; STORE, `tcgen05.st` of the trip's words (the last trip's read back: `got`), else
//: `tcgen05.ld` of words stored once, summed (`got`, a thread's sum)
template <bool STORE, int C>
__global__ void __launch_bounds__(kThreads, 1) tmem_loop(int iters, int warps, uint32_t* got, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ uint32_t base;
  if (threadIdx.x < 32) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(tc_smem(&base)), "n"(kTcColumns));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int warp = threadIdx.x / 32;
  const bool active = warp < warps;
  //: a warp's columns: the warps that share a quarter of the lanes (warp % 4) each a quarter of the columns (warp / 4), its
  //: kTmemBatch instructions' C columns wrapping within it (a warp stores and loads its own words alone)
  constexpr uint32_t quarter = kTcColumns / 4;
  const uint32_t at = base + ((32u * (warp % 4)) << 16) + (warp / 4) * quarter;
  uint32_t v[C];
#pragma unroll
  for (int i = 0; i < C; ++i) v[i] = threadIdx.x * 131u + i;
  if (!STORE && active) {
#pragma unroll
    for (int k = 0; k < kTmemBatch; ++k) tmem_put<C>(at + (k * C) % quarter, v);
    asm volatile("tcgen05.wait::st.sync.aligned;");
  }
  //: the next load's address reads the sum so far through a mask that is zero at run time (`iters` under 2^30) and the assembler cannot
  //: know: a load is issued after the words of the one before it are folded, and no batch's words are held across the loop (the
  //: assembler would spill them, as it does for x32)
  const uint32_t no_bits = static_cast<uint32_t>(iters) >> 30;
  uint32_t sum = 0;
  span_begin(s);
  if (active) {
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
      if (STORE) {
#pragma unroll
        for (int i = 0; i < C; ++i) v[i] += 1;
#pragma unroll
        for (int k = 0; k < kTmemBatch; ++k) tmem_put<C>(at + (k * C) % quarter, v);
        asm volatile("tcgen05.wait::st.sync.aligned;");
      } else {
#pragma unroll
        for (int k = 0; k < kTmemBatch; ++k) sum += tmem_sum<C>(at + (k * C) % quarter + (sum & no_bits));
      }
    }
  }
  span_end(s);
  if (STORE && active) sum = tmem_sum<C>(at + ((kTmemBatch - 1) * C) % quarter);
  got[blockIdx.x * blockDim.x + threadIdx.x] = sum;
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  if (threadIdx.x < 32) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(base), "n"(kTcColumns));
#endif
}

//: the `tensor` row of one form: N, A's source, a CTA pair's or a CTA's, swept over the steps a group
template <int N, bool ATMEM, bool PAIR>
void tc_row(Device& d) {
  std::optional<Row> row = sweep_extending<128, 4, 8, 16, 32, 64>([&](auto n) -> std::optional<Row> {
    constexpr int T = decltype(n)::value;
    const int groups = kTcSteps / T;
    const auto kernel = tc_steps<N, ATMEM, PAIR, T>;
    const int per_sm = one_cta(kernel);
    cudaLaunchConfig_t config{};
    config.blockDim = dim3(kThreads);
    config.dynamicSmemBytes = kOneCtaSmem;
    cudaLaunchAttribute cluster{};
    cluster.id = cudaLaunchAttributeClusterDimension;
    cluster.val.clusterDim.x = PAIR ? 2 : 1;
    cluster.val.clusterDim.y = 1;
    cluster.val.clusterDim.z = 1;
    config.attrs = &cluster;
    config.numAttrs = 1;
    //: a pair's CTAs: the clusters of 2 the card holds at once (an SM of a GPC left without a partner idles), at most every SM's
    int S = d.sms;
    if (PAIR) {
      config.gridDim = dim3(d.sms / 2 * 2);
      int clusters = 0;
      CK(cudaOccupancyMaxActiveClusters(&clusters, kernel, &config));
      S = 2 * std::min(d.sms / 2, clusters);
    }
    config.gridDim = dim3(S);
    const std::string key = ", \"shape\": \"m" + std::to_string(PAIR ? 256 : 128) + "n" + std::to_string(N) +
                            "k16\", \"dtype\": \"bf16.f32\", \"chain\": true, \"a_registers\": false, \"a_tmem\": " +
                            (ATMEM ? "true" : "false");
    const std::string words = std::string("tcgen05.mma.cta_group::") + (PAIR ? "2" : "1") + ".kind::f16, A from " +
                              (ATMEM ? "tensor memory" : "a shared tile") + ", B a shared tile, warp 0 " +
                              (PAIR ? "of a CTA pair's even CTA" : "of a CTA an SM") + " issuing (one lane elect.sync chose "
                              "once) " + std::to_string(T) + " steps a commit group into one accumulator, the group before it "
                              "waited for";
    return measure(d, S, static_cast<double>(kTcSteps) * (PAIR ? S / 2 : S), {"tensor", key, words, ""},
                   [&] { CK(cudaLaunchKernelEx(&config, kernel, groups, d.sums, d.spans)); },
                   [&] {
                     std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads);
                     CK(cudaMemcpy(got.data(), d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
                     long long wrong = 0;
                     for (uint32_t w : got) wrong += w;
                     compared("CTAs an SM holds (one CTA an SM)", per_sm, 1);
                     return counted(wrong, static_cast<long long>(S) * 128 * N, "accumulator cells (16 x the steps)");
                   });
  });
  if (row) d.rows.push_back(*row);
}

inline void tcgen05_run(Device& d, std::string_view, const Measure& m) {
  if (d.prop.major != 10) {
    std::fprintf(stderr, "tcgen05_rate: a card of compute capability 10.x measures it; this card is %d.%d\n", d.prop.major,
                 d.prop.minor);
    std::exit(2);
  }
  const bool tmem = m.b != 0, pair = m.text == "pair";
  switch (m.a) {
    case 64: pair ? tc_row<64, false, true>(d) : tmem ? tc_row<64, true, false>(d) : tc_row<64, false, false>(d); break;
    case 128: pair ? tc_row<128, false, true>(d) : tmem ? tc_row<128, true, false>(d) : tc_row<128, false, false>(d); break;
    case 192: pair ? tc_row<192, false, true>(d) : tmem ? tc_row<192, true, false>(d) : tc_row<192, false, false>(d); break;
    case 256: pair ? tc_row<256, false, true>(d) : tmem ? tc_row<256, true, false>(d) : tc_row<256, false, false>(d); break;
    default: std::fprintf(stderr, "tcgen05_rate: N %lld is none of 64, 128, 192, 256\n", m.a); std::exit(2);
  }
}

//: the `tensor` row of m128nNk16 (N 64, 128, 192, 256), A from a shared tile or (`a_tmem`) tensor memory
constexpr Measure tcgen05_rate(int n, bool a_tmem) { return {&tcgen05_run, n, a_tmem ? 1 : 0}; }
//: the `tensor` row of a CTA pair's m256nNk16 (N 64, 128, 192, 256), A and B shared tiles
constexpr Measure tcgen05_pair_rate(int n) { return {&tcgen05_run, n, 0, "pair"}; }

//: one `tmem.access` measure: STORE or load, C columns a lane, `warps` warps
template <bool STORE, int C>
void tmem_one(Device& d, int warps) {
  const int S = d.sms;
  const double bytes = 128.0 * C * kTmemBatch * kTmemIters * warps * S;   // 32 lanes x C x 4 bytes an instruction
  const int per_sm = one_cta(tmem_loop<STORE, C>);
  std::optional<Row> r = single(measure(
      d, S, bytes,
      {"tmem.access",
       std::string(", \"op\": \"") + (STORE ? "tcgen05.st" : "tcgen05.ld") + "\", \"shape\": \"32x32b\", \"columns\": " +
           std::to_string(C) + ", \"warps\": " + std::to_string(warps),
       std::string(STORE ? "tcgen05.st" : "tcgen05.ld") + ".32x32b.x" + std::to_string(C) + ", " +
           (STORE ? std::to_string(kTmemBatch) + " a warp a trip and one wait, "
                  : std::string("one at a time a warp, each waited and its address reading the sum of the one before (a "
                                "dependent round trip, a latency's rate), ")) +
           std::to_string(warps) + " warps a CTA an SM: the bytes a cycle an SM",
       ""},
      [&] { tmem_loop<STORE, C><<<S, kThreads, kOneCtaSmem>>>(kTmemIters, warps, d.sums, d.spans); },
      [&] {
        std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads);
        CK(cudaMemcpy(got.data(), d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
        long long wrong = 0, checked = 0;
        for (int c = 0; c < S; ++c)
          for (int t = 0; t < warps * 32; ++t, ++checked) {
            uint32_t want = 0;
            for (int i = 0; i < C; ++i) want += t * 131u + i + (STORE ? kTmemIters : 0u);
            if (!STORE) want *= static_cast<uint32_t>(kTmemIters) * kTmemBatch;
            wrong += got[static_cast<size_t>(c) * kThreads + t] != want;
          }
        compared("CTAs an SM holds (one CTA an SM)", per_sm, 1);
        return counted(wrong, checked, STORE ? "lanes' last trip read back" : "lanes' sums of the words loaded");
      }), kTmemBatch);
  if (r) d.measures.push_back(*r);
}

inline void tmem_cp_one(Device& d);

inline void tmem_access_run(Device& d, std::string_view, const Measure& m) {
  if (d.prop.major != 10) {
    std::fprintf(stderr, "tmem_access: a card of compute capability 10.x measures it; this card is %d.%d\n", d.prop.major,
                 d.prop.minor);
    std::exit(2);
  }
  if (m.a == 2) return tmem_cp_one(d);
  for (int warps : {4, 16}) {
    if (m.a) {
      tmem_one<true, 8>(d, warps);
      tmem_one<true, 16>(d, warps);
      tmem_one<true, 32>(d, warps);
    } else {
      tmem_one<false, 8>(d, warps);
      tmem_one<false, 16>(d, warps);
      tmem_one<false, 32>(d, warps);
    }
  }
}

//: THE COPY'S TILE: 1,024 tagged words (a word of a copy's 4 KiB source), and the columns a CTA's copies land in: 8 groups of 8
__host__ __device__ constexpr uint32_t tmem_cp_word(uint32_t i) { return i * 0x9E3779B1u + 0x1234567u; }
constexpr int kTmemCpGroups = 8, kTmemCpColumns = 64;

//: `tcgen05.cp.cta_group::1.128x256b` a trip: kTmemCpGroups copies of the tile, each into 8 columns of its own, committed and waited, `iters` trips; then the 64 columns read back
//: (`dump`: lane l, column c at l 64 + c) by the first 4 warps
__global__ void __launch_bounds__(kThreads, 1) tmem_cp_loop(int iters, uint32_t* dump, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint32_t tile[1024];
  __shared__ uint32_t base;
  __shared__ __align__(8) uint64_t bar;
#pragma unroll 1
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) tile[i] = tmem_cp_word(i);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (threadIdx.x < 32) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(tc_smem(&base)), "n"(kTcColumns));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(tc_smem(&bar)));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;");
  const uint32_t tmem = base, b = tc_smem(&bar);
  span_begin(s);
  if (__shfl_sync(0xFFFFFFFFu, threadIdx.x / 32, 0) == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, tmem, 0), one = elect_one();
    const uint64_t desc = tc_desc(tc_smem(&tile[0]));
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
#pragma unroll
      for (int k = 0; k < kTmemCpGroups; ++k)
        asm volatile("{.reg .pred e; setp.ne.b32 e, %2, 0;\n@e tcgen05.cp.cta_group::1.128x256b [%0], %1;}" ::"r"(t + 8 * k), "l"(desc), "r"(one) : "memory");
      asm volatile("{.reg .pred e; setp.ne.b32 e, %1, 0;\n@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];}" ::"r"(b), "r"(one) : "memory");
      tc_wait(b, it & 1);
    }
  }
  span_end(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  if (threadIdx.x < 128) {
    const uint32_t lane_bits = (32u * (threadIdx.x / 32)) << 16;
#pragma unroll 1
    for (int c = 0; c < kTmemCpColumns; c += 8) {
      uint32_t r[8];
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                   : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "r"(tmem + lane_bits + c));
      asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
      for (int i = 0; i < 8; ++i) dump[(static_cast<size_t>(blockIdx.x) * 128 + threadIdx.x) * kTmemCpColumns + c + i] = r[i];
    }
  }
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  if (threadIdx.x < 32) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "n"(kTcColumns));
#endif
}

//: the wrong words of one CTA's dump `d` (128 lanes x 64 columns, lane l column c at l 64 + c) (host code): each of the 8 groups of 8 columns holds, whatever the layout, the tile's 1,024
//: words once (the sorted words of the group equal the tile's sorted words); counts the words compared in `checked`
inline long long tmem_cp_wrong(const uint32_t* d, long long& checked) {
  std::vector<uint32_t> want(1024);
  for (uint32_t i = 0; i < 1024; ++i) want[i] = tmem_cp_word(i);
  std::sort(want.begin(), want.end());
  long long wrong = 0;
  for (int g = 0; g < kTmemCpGroups; ++g) {
    std::vector<uint32_t> got;
    for (int l = 0; l < 128; ++l)
      for (int c = 0; c < 8; ++c) got.push_back(d[l * kTmemCpColumns + 8 * g + c]);
    std::sort(got.begin(), got.end());
    for (size_t i = 0; i < 1024; ++i, ++checked) wrong += got[i] != want[i];
  }
  return wrong;
}

//: the `tmem.access` measure of the copy: one warp, 8 copies a trip, the bytes a cycle an SM
inline void tmem_cp_one(Device& d) {
  const int S = d.sms;
  static uint32_t* dump = nullptr;
  if (!dump) CK(cudaMalloc(&dump, static_cast<size_t>(S) * 128 * kTmemCpColumns * 4));
  const double bytes = 4096.0 * kTmemCpGroups * kTmemIters * S;
  const int per_sm = one_cta(tmem_cp_loop);
  std::optional<Row> r = single(measure(
      d, S, bytes,
      {"tmem.access",
       ", \"op\": \"tcgen05.cp\", \"shape\": \"128x256b\", \"columns\": 8, \"warps\": 1",
       "tcgen05.cp.cta_group::1.128x256b of a shared tile of 4 KiB into 8 columns of 128 lanes, 8 copies a trip into 8 groups of columns and one commit waited a trip, "
       "issued by one elected lane of one warp a CTA an SM: the bytes a cycle an SM",
       ""},
      [&] { tmem_cp_loop<<<S, kThreads, kOneCtaSmem>>>(kTmemIters, dump, d.spans); },
      [&] {
        std::vector<uint32_t> got(static_cast<size_t>(S) * 128 * kTmemCpColumns);
        CK(cudaMemcpy(got.data(), dump, got.size() * 4, cudaMemcpyDeviceToHost));
        long long wrong = 0, checked = 0;
        for (int c = 0; c < S; ++c) wrong += tmem_cp_wrong(&got[static_cast<size_t>(c) * 128 * kTmemCpColumns], checked);
        compared("CTAs an SM holds (one CTA an SM)", per_sm, 1);
        return counted(wrong, checked, "words of the 8 groups of columns (each the tile's 1,024 words once)");
      }), kTmemCpGroups);
  if (r) d.measures.push_back(*r);
}

enum class Tmem : int { load, store, cp };
//: the `tmem.access` measures of tensor memory's loads or stores: 8, 16, 32 columns a lane, on 4 and 16 warps
constexpr Measure tmem_access(Tmem op) { return {&tmem_access_run, op == Tmem::cp ? 2 : op == Tmem::store ? 1 : 0}; }

}  // namespace probes
