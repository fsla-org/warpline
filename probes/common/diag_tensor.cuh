// probes/common/diag_tensor.cuh -- THE TENSOR STEP'S DIAGNOSTICS (docs/specs/probes/diagnostics.md#the-tensor-step), sm_100a's alone:
// `tcgen05.mma.cta_group::1` issued by one thread of a CTA an SM, D in tensor memory, B a shared tile, A a shared tile or tensor
// memory, `kind::f16` (bf16 x bf16 -> f32, K16) or `kind::i8` (u8 x u8 -> s32, K32).
//
// `tc_seq`: a SEQUENCE of steps in the two-group pipeline (DEPTH steps a commit, the group before it waited for), its steps
// placed by MODE: FIXED (one A and one D: a dependent chain), COLUMNS (D alternating between two column ranges of the low lane
// half, A fixed: two chains on the same lanes), HALVES (A and D alternating between the low and high lane halves, `16 << 16` added
// to both addresses: two chains on complementary lanes); M128 is FIXED at M 128. MASK: the disable-output-lane mask (four
// words, bit l of word w lane 32w + l). `tc_burst`: BURST steps issued then committed and waited for, a burst at a time, each
// burst's cycles on the issuer's counter. ISSUE: the steps of `tc_seq` issued by ONE THREAD (thread 0, its warp's other lanes
// off: the assembler wraps each step in a loop over the warp's active lanes, an ELECT and a BRA.U.ANY a step) or by its WARP (warp
// 0 whole in the loop, its lane `elect.sync` chose once before it predicating each step and commit). `tc_mixed`: kind::i8 and kind::f16 groups of 12 steps in a schedule (interleaved,
// blocks, one kind alone). `tc_relay`: a completed s32 fragment loaded from tensor memory, converted to f32, scaled, packed to
// bf16 pairs and stored back, F fragments in flight.
//
// Every launch's tensor memory is laid out alike: D's columns [0, 256) (a sentinel where no step writes: -1.0, or -1 for s32), A
// at column 256 (8 columns: K16 bf16 or K32 u8), and read back whole after the span (`tm_dump`); the host holds every word of
// it exactly against the steps the plan issued. A's value is a lane's: 1 in the low half of each 32-lane quarter and 2 in the
// high (`fill` 0), or 1 + the lane (`fill` 1, the TAGS a single untimed launch checks first, so a permutation of lanes that
// constants hide is seen); kind::i8's bytes alternate 129 and 255 (`fill` 2: above 127, so a signed reading differs), or are
// 255 with B 255 (`fill` 3: the all-255 Gram), or 1 + the lane (`fill` 4). B is 1 (bf16 1.0, or the byte 1), or in the tags'
// launch (1 + n % 8) x (1 + (n / 8) % 4) at its row n (`bfill` 1: distinct across any 32 columns, at most 32, so the tags'
// largest word, 32 steps x 16 x 128 x 32 = 2^21, stays exact), so D's column n holds its own factor and a permutation of D's
// columns within 32 (a column moved within its 8, or a block of 8 moved), or a B read at the wrong N rows, is seen.
#pragma once
#include <string>

#include "diagnose.cuh"
#include "tcgen05.cuh"

namespace probes {

enum TcMode : int { kFixed = 0, kColumns = 1, kHalves = 2 };
enum TcKind : int { kF16 = 0, kI8 = 1 };

//: the instruction descriptors: kind::f16 (D f32, A and B bf16) and kind::i8 (D s32, A and B u8), both K-major, N >> 3 at bit
//: 17, M >> 4 at bit 24
__host__ __device__ constexpr uint32_t idesc_f16(int m, int n) { return tc_idesc(m, n); }
__host__ __device__ constexpr uint32_t idesc_u8(int m, int n) {
  return (2u << 4) | (static_cast<uint32_t>(n >> 3) << 17) | (static_cast<uint32_t>(m >> 4) << 24);
}

//: the lane a row of D (and of A) is at: M128 row r at lane r; M64 row r at lane (r / 16) * 32 + r % 16 of the low halves
__host__ __device__ constexpr int lane_of_row(int r, int m) { return m == 128 ? r : (r / 16) * 32 + r % 16; }

//: A's value at a lane (kind::f16's)
__host__ __device__ constexpr int a_value(int fill, int lane) { return fill == 1 ? 1 + lane : ((lane % 32) < 16 ? 1 : 2); }

//: A's byte k (0 to 31) of a lane's row (kind::i8's)
__host__ __device__ constexpr uint32_t a_byte(int fill, int lane, int k) {
  return fill == 2 ? ((k & 1) ? 255u : 129u) : fill == 3 ? 255u : static_cast<uint32_t>(1 + lane);
}

//: a lane's row of one kind::i8 step against B: the sum of its 32 products
__host__ __device__ constexpr long long i8_row(int fill, int lane) {
  return fill == 2 ? 16LL * 129 + 16LL * 255 : fill == 3 ? 32LL * 255 * 255 : 32LL * (1 + lane);
}

//: A's word at a lane in tensor memory (a column: two bf16, or four u8)
__host__ __device__ inline uint32_t a_word(int kind, int fill, int lane) {
  if (kind == kF16) return bf16_pair(static_cast<float>(a_value(fill, lane)));
  return a_byte(fill, lane, 0) | a_byte(fill, lane, 1) << 8 | a_byte(fill, lane, 2) << 16 | a_byte(fill, lane, 3) << 24;
}

__host__ __device__ constexpr uint32_t sentinel(int kind) { return kind == kF16 ? 0xBF800000u : 0xFFFFFFFFu; }

//: THE STEP: one `tcgen05.mma.cta_group::1` of KIND, A from tensor memory (`a_tm`) or a shared tile (`a_desc`), the mask's four
//: words where MASK, accumulating where `acc`
template <int KIND, bool ATMEM, bool MASK>
__device__ __forceinline__ void dmma(uint32_t d, uint32_t a_tm, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t acc,
                                     const uint32_t (&m)[4]) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define PROBES_MMA_HEAD "{.reg .pred p; setp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::"
  if constexpr (ATMEM && MASK) {
    if constexpr (KIND == kF16)
      asm volatile(PROBES_MMA_HEAD "f16 [%0], [%1], %2, %3, {%5, %6, %7, %8}, p;}" ::"r"(d), "r"(a_tm), "l"(b_desc), "r"(idesc),
                   "r"(acc), "r"(m[0]), "r"(m[1]), "r"(m[2]), "r"(m[3]));
    else
      asm volatile(PROBES_MMA_HEAD "i8 [%0], [%1], %2, %3, {%5, %6, %7, %8}, p;}" ::"r"(d), "r"(a_tm), "l"(b_desc), "r"(idesc),
                   "r"(acc), "r"(m[0]), "r"(m[1]), "r"(m[2]), "r"(m[3]));
  } else if constexpr (ATMEM) {
    if constexpr (KIND == kF16)
      asm volatile(PROBES_MMA_HEAD "f16 [%0], [%1], %2, %3, p;}" ::"r"(d), "r"(a_tm), "l"(b_desc), "r"(idesc), "r"(acc));
    else
      asm volatile(PROBES_MMA_HEAD "i8 [%0], [%1], %2, %3, p;}" ::"r"(d), "r"(a_tm), "l"(b_desc), "r"(idesc), "r"(acc));
  } else if constexpr (MASK) {
    if constexpr (KIND == kF16)
      asm volatile(PROBES_MMA_HEAD "f16 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;}" ::"r"(d), "l"(a_desc), "l"(b_desc), "r"(idesc),
                   "r"(acc), "r"(m[0]), "r"(m[1]), "r"(m[2]), "r"(m[3]));
    else
      asm volatile(PROBES_MMA_HEAD "i8 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;}" ::"r"(d), "l"(a_desc), "l"(b_desc), "r"(idesc),
                   "r"(acc), "r"(m[0]), "r"(m[1]), "r"(m[2]), "r"(m[3]));
  } else {
    if constexpr (KIND == kF16)
      asm volatile(PROBES_MMA_HEAD "f16 [%0], %1, %2, %3, p;}" ::"r"(d), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(acc));
    else
      asm volatile(PROBES_MMA_HEAD "i8 [%0], %1, %2, %3, p;}" ::"r"(d), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(acc));
  }
#undef PROBES_MMA_HEAD
#endif
}

__device__ __forceinline__ void tc_commit(uint32_t bar) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar) : "memory");
#endif
}

//: the shared tiles: A 128 rows x 32 bytes and B `rows` rows x 32 bytes, no swizzle, K-major core matrices (8 rows x 16 bytes,
//: 128 bytes apart along K, 256 along M or N: `tc_desc`), A's row r the value of its lane (`lane_of_row`)
template <int KIND>
__device__ __forceinline__ void tc_a_tile(uint8_t* a, int fill, int m) {
  for (int i = threadIdx.x; i < 4096; i += kThreads) {
    const int row = (i / 256) * 8 + (i % 128) / 16, k = ((i % 256) / 128) * 16 + i % 16;
    const int lane = m == 128 ? row : lane_of_row(row % 64, 64);
    if constexpr (KIND == kF16) {
      const uint32_t bits = bf16_of(static_cast<float>(a_value(fill, lane)));
      a[i] = static_cast<uint8_t>((k & 1) ? bits >> 8 : bits & 0xFF);
    } else {
      a[i] = static_cast<uint8_t>(a_byte(fill, lane, k));
    }
  }
}

//: B's value at its row n: 1, or (`bfill` 1, the tags') (1 + n % 8) x (1 + (n / 8) % 4)
__host__ __device__ constexpr int b_value(int bfill, int n) { return bfill == 1 ? (1 + n % 8) * (1 + (n / 8) % 4) : 1; }

template <int KIND>
__device__ __forceinline__ void tc_b_tile(uint8_t* b, int b_bytes, int fill, int bfill = 0) {
  for (int i = threadIdx.x; i < b_bytes; i += kThreads) {
    const int row = (i / 256) * 8 + (i % 128) / 16, v = b_value(bfill, row);
    if constexpr (KIND == kF16) {
      const uint32_t bits = bf16_of(static_cast<float>(v));
      b[i] = static_cast<uint8_t>((i & 1) ? bits >> 8 : bits & 0xFF);
    } else {
      b[i] = static_cast<uint8_t>(fill == 3 ? 255 : v);
    }
  }
}

//: the generic proxy's writes of the shared tiles seen by the tensor pipe's reads
__device__ __forceinline__ void tc_tiles_done() {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

template <int KIND>
__device__ __forceinline__ void tc_tiles(uint8_t* a, uint8_t* b, int b_bytes, int fill, int m, int bfill = 0) {
  tc_a_tile<KIND>(a, fill, m);
  tc_b_tile<KIND>(b, b_bytes, fill, bfill);
  tc_tiles_done();
}

//: a sequence's arguments: its instruction descriptor, its commit groups (a burst's: its bursts), D's two column ranges' starts
//: and A's column, the mask, whether each chain's first step starts its accumulator (1), every step accumulates onto the
//: sentinel (0) or (a burst's) each burst starts afresh (2), A's fill, M, B's fill (`b_value`)
struct TcArgs {
  uint32_t idesc;
  int groups;
  uint32_t d0, d1, a0;
  uint32_t mask[4];
  int fresh, fill, m, bfill;
};

//: the lane of a converged warp `elect.sync` chooses: 1 on it, 0 on the others
__device__ __forceinline__ uint32_t elect_one() {
  uint32_t one = 0;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("{.reg .pred p; .reg .b32 r; elect.sync r|p, 0xFFFFFFFF; selp.b32 %0, 1, 0, p;}" : "=r"(one));
#endif
  return one;
}

//: A WARP'S STEP: kind::f16, A in tensor memory, issued by every lane of a converged warp and predicated on `one` (the
//: elected lane's 1), so the step is the warp's own instruction, no loop over its lanes around it
__device__ __forceinline__ void dmma_warp(uint32_t d, uint32_t a_tm, uint64_t b_desc, uint32_t idesc, uint32_t acc, uint32_t one) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("{.reg .pred p, e; setp.ne.b32 p, %4, 0; setp.ne.b32 e, %5, 0;\n"
               "@e tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;}" ::"r"(d), "r"(a_tm), "l"(b_desc), "r"(idesc),
               "r"(acc), "r"(one));
#endif
}

//: a warp's step with A a shared tile (its descriptor), as `dmma_warp`
__device__ __forceinline__ void dmma_warp_ss(uint32_t d, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t acc, uint32_t one) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("{.reg .pred p, e; setp.ne.b32 p, %4, 0; setp.ne.b32 e, %5, 0;\n"
               "@e tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;}" ::"r"(d), "l"(a_desc), "l"(b_desc), "r"(idesc),
               "r"(acc), "r"(one));
#endif
}

__device__ __forceinline__ void tc_commit_warp(uint32_t bar, uint32_t one) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("{.reg .pred e; setp.ne.b32 e, %1, 0;\n"
               "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];}" ::"r"(bar), "r"(one) : "memory");
#endif
}

template <int KIND, bool ATMEM, int MODE, int DEPTH, bool MASK, int ISSUE>
__global__ void __launch_bounds__(kThreads, 1) tc_seq(TcArgs p, uint32_t* dump, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint8_t a_tile[4096];
  __shared__ __align__(1024) uint8_t b_tile[8192];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bars[2];
  tc_tiles<KIND>(a_tile, b_tile, sizeof(b_tile), p.fill, p.m, p.bfill);
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bars[0]), 1);
    bar_init(smem_of(&bars[1]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, 256, [](uint32_t, int) { return sentinel(KIND); });
  tm_fill(base, 256, 8, [&](uint32_t lane, int) { return a_word(KIND, p.fill, lane); });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  constexpr int chains = MODE == kFixed ? 1 : 2;
  if constexpr (ISSUE == 0) {
    if (threadIdx.x == 0) {
      const uint64_t ad = tc_desc(smem_of(a_tile)), bd = tc_desc(smem_of(b_tile));
      const uint32_t b0 = smem_of(&bars[0]), b1 = smem_of(&bars[1]);
#pragma unroll 1
      for (int g = 0; g < p.groups; ++g) {
#pragma unroll
        for (int k = 0; k < DEPTH; ++k) {
          const uint32_t half = (MODE == kHalves && (k & 1)) ? (16u << 16) : 0u;
          const uint32_t d = base + ((MODE == kColumns && (k & 1)) ? p.d1 : p.d0) + half;
          const uint32_t acc = p.fresh ? static_cast<uint32_t>(g != 0 || k >= chains) : 1u;
          dmma<KIND, ATMEM, MASK>(d, base + p.a0 + half, ad, bd, p.idesc, acc, p.mask);
        }
        tc_commit((g & 1) ? b1 : b0);
        if (g >= 1) dwait((g & 1) ? b0 : b1, ((g - 1) >> 1) & 1, err);
      }
      const int last = p.groups - 1;
      dwait((last & 1) ? b1 : b0, (last >> 1) & 1, err);
    }
  } else {
    //: THE WARP'S ISSUE: warp 0 whole (its index made the warp's own by a shuffle), the tensor memory base the warp's, one lane
    //: elected once; every lane waits
    static_assert(KIND == kF16 && ATMEM && !MASK, "a warp issues kind::f16 with A in tensor memory alone");
    if (__shfl_sync(0xFFFFFFFFu, threadIdx.x / 32, 0) == 0) {
      const uint32_t wbase = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
      const uint64_t bd = tc_desc(smem_of(b_tile));
      const uint32_t b0 = smem_of(&bars[0]), b1 = smem_of(&bars[1]);
#pragma unroll 1
      for (int g = 0; g < p.groups; ++g) {
#pragma unroll
        for (int k = 0; k < DEPTH; ++k) {
          const uint32_t half = (MODE == kHalves && (k & 1)) ? (16u << 16) : 0u;
          const uint32_t d = wbase + ((MODE == kColumns && (k & 1)) ? p.d1 : p.d0) + half;
          const uint32_t acc = p.fresh ? static_cast<uint32_t>(g != 0 || k >= chains) : 1u;
          dmma_warp(d, wbase + p.a0 + half, bd, p.idesc, acc, one);
        }
        tc_commit_warp((g & 1) ? b1 : b0, one);
        if (g >= 1) dwait((g & 1) ? b0 : b1, ((g - 1) >> 1) & 1, err);
      }
      const int last = p.groups - 1;
      dwait((last & 1) ? b1 : b0, (last >> 1) & 1, err);
    }
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 256, dump);
  tm_free(base);
#endif
}

//: BURSTS: the issuer's `p.groups` bursts of BURST steps (0: the commit alone), each committed and waited for, its cycles on
//: the issuer's counter: `out[cta]` the sum, least and most, and the least of two counter reads back to back (the timing's own)
template <int KIND, bool ATMEM, int BURST>
__global__ void __launch_bounds__(kThreads, 1) tc_burst(TcArgs p, uint32_t* dump, unsigned long long* out, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint8_t a_tile[4096];
  __shared__ __align__(1024) uint8_t b_tile[8192];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bar;
  tc_tiles<KIND>(a_tile, b_tile, sizeof(b_tile), p.fill, p.m);
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, 256, [](uint32_t, int) { return sentinel(KIND); });
  tm_fill(base, 256, 8, [&](uint32_t lane, int) { return a_word(KIND, p.fill, lane); });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  if (threadIdx.x == 0) {
    const uint64_t ad = tc_desc(smem_of(a_tile)), bd = tc_desc(smem_of(b_tile));
    const uint32_t b = smem_of(&bar);
    unsigned long long sum = 0, least = ~0ull, most = 0, empty = ~0ull;
#pragma unroll 1
    for (int t = 0; t < p.groups; ++t) {
      const unsigned long long t0 = clock64();
#pragma unroll
      for (int k = 0; k < BURST; ++k) {
        const uint32_t acc = p.fresh == 2 ? static_cast<uint32_t>(k != 0) : static_cast<uint32_t>(t != 0 || k != 0);
        dmma<KIND, ATMEM, false>(base + p.d0, base + p.a0, ad, bd, p.idesc, acc, p.mask);
      }
      tc_commit(b);
      dwait(b, t & 1, err);
      const unsigned long long t1 = clock64();
      sum += t1 - t0;
      least = t1 - t0 < least ? t1 - t0 : least;
      most = t1 - t0 > most ? t1 - t0 : most;
      const unsigned long long e0 = clock64(), e1 = clock64();
      empty = e1 - e0 < empty ? e1 - e0 : empty;
    }
    out[blockIdx.x * 4 + 0] = sum;
    out[blockIdx.x * 4 + 1] = least;
    out[blockIdx.x * 4 + 2] = most;
    out[blockIdx.x * 4 + 3] = empty;
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 256, dump);
  tm_free(base);
#endif
}

//: THE MIXED SCHEDULE's arguments: the two descriptors (kind::i8 M128 N64 SS into D's columns [0, 64), kind::f16 M128 N`f16_n` TS
//: into [128, 128 + f16_n)), the commit groups (12 steps each), the schedule (0: each group 8 i8 then 4 f16; 1: blocks of
//: `block` groups, 2/3 of them 12 i8 each, then 1/3 of 12 f16; 2: i8 alone; 3: f16 alone)
struct MixArgs {
  uint32_t i8_desc, f16_desc;
  int groups, order, block, f16_n;
};

//: the body of a group at position `pos` of its block (0: mixed, 1: i8, 2: f16)
__device__ __forceinline__ int mix_body(const MixArgs& q, int pos) {
  if (q.order == 0) return 0;
  if (q.order == 2) return 1;
  if (q.order == 3) return 2;
  return pos < 2 * q.block / 3 ? 1 : 2;
}

__global__ void __launch_bounds__(kThreads, 1) tc_mixed(MixArgs q, uint32_t* dump, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint8_t a_i8[4096];
  __shared__ __align__(1024) uint8_t b_i8[2048];
  __shared__ __align__(1024) uint8_t b_f16[4096];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bars[2];
  tc_a_tile<kI8>(a_i8, 2, 128);
  tc_b_tile<kI8>(b_i8, sizeof(b_i8), 2);
  tc_b_tile<kF16>(b_f16, sizeof(b_f16), 0);
  tc_tiles_done();
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bars[0]), 1);
    bar_init(smem_of(&bars[1]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  const int f16_end = 128 + q.f16_n;
  tm_fill(base, 0, 256, [=](uint32_t, int c) { return (c < 64 || (c >= 128 && c < f16_end)) ? 0u : 0xFFFFFFFFu; });
  tm_fill(base, 256, 8, [](uint32_t lane, int) { return a_word(kF16, 0, lane); });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  if (threadIdx.x == 0) {
    const uint64_t ad = tc_desc(smem_of(a_i8)), bi = tc_desc(smem_of(b_i8)), bf = tc_desc(smem_of(b_f16));
    const uint32_t b0 = smem_of(&bars[0]), b1 = smem_of(&bars[1]), di = base, df = base + 128, af = base + 256;
    const uint32_t none[4] = {0, 0, 0, 0};
    int pos = 0;
#pragma unroll 1
    for (int g = 0; g < q.groups; ++g) {
      const int body = mix_body(q, pos);
      pos = pos + 1 == q.block ? 0 : pos + 1;
      if (body == 0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) dmma<kI8, false, false>(di, 0, ad, bi, q.i8_desc, 1, none);
#pragma unroll
        for (int k = 0; k < 4; ++k) dmma<kF16, true, false>(df, af, 0, bf, q.f16_desc, 1, none);
      } else if (body == 1) {
#pragma unroll
        for (int k = 0; k < 12; ++k) dmma<kI8, false, false>(di, 0, ad, bi, q.i8_desc, 1, none);
      } else {
#pragma unroll
        for (int k = 0; k < 12; ++k) dmma<kF16, true, false>(df, af, 0, bf, q.f16_desc, 1, none);
      }
      tc_commit((g & 1) ? b1 : b0);
      if (g >= 1) dwait((g & 1) ? b0 : b1, ((g - 1) >> 1) & 1, err);
    }
    const int last = q.groups - 1;
    dwait((last & 1) ? b1 : b0, (last >> 1) & 1, err);
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 256, dump);
  tm_free(base);
#endif
}

//: a relay's s32 word at a lane and column: an even integer in [-200, 198], so its half is exact in bf16
__host__ __device__ constexpr int relay_value(int lane, int c) { return 2 * ((lane * 16 + c) % 200) - 200; }

//: THE REGISTER RELAY: warps 0-3, each its lane quarter, `iters` trips of F fragments: F `tcgen05.ld.32x32b.x8` of s32 (columns
//: [8f, 8f + 8)) and one wait, each word converted to f32 and scaled by `scale` (0.5), packed in bf16 pairs and stored to A's
//: columns (`tcgen05.st.32x32b.x4` at 256 + 4f), and the stores' wait
template <int F>
__global__ void __launch_bounds__(kThreads, 1) tc_relay(int iters, float scale, uint32_t* dump, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ uint32_t base_s;
  tm_alloc(&base_s);
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, 256, [](uint32_t lane, int c) { return c < 16 ? static_cast<uint32_t>(relay_value(lane, c)) : 0xFFFFFFFFu; });
  tm_fill(base, 256, 8, [](uint32_t, int) { return 0xFFFFFFFFu; });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int w = threadIdx.x / 32;
  if (w < 4) {
    const uint32_t quarter = base + ((32u * w) << 16);
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
      uint32_t r[F][8];
#pragma unroll
      for (int f = 0; f < F; ++f)
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                     : "=r"(r[f][0]), "=r"(r[f][1]), "=r"(r[f][2]), "=r"(r[f][3]), "=r"(r[f][4]), "=r"(r[f][5]), "=r"(r[f][6]),
                       "=r"(r[f][7])
                     : "r"(quarter + 8 * f));
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
      for (int f = 0; f < F; ++f) {
        uint32_t packed[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float lo = static_cast<float>(static_cast<int>(r[f][2 * j])) * scale;
          const float hi = static_cast<float>(static_cast<int>(r[f][2 * j + 1])) * scale;
          asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed[j]) : "f"(hi), "f"(lo));
        }
        asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1, %2, %3, %4};" ::"r"(quarter + 256 + 4 * f), "r"(packed[0]),
                     "r"(packed[1]), "r"(packed[2]), "r"(packed[3]));
      }
      tm_wait_st();
    }
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 256, 8, dump);
  tm_free(base);
#endif
}

// ---- host

//: A SEQUENCE'S PLAN, what the host holds its tensor memory to: kind, mode, M, N, fill, the accumulate rule, D's column starts,
//: the mask, the steps issued, B's fill
struct TcPlan {
  int kind = kF16, mode = kFixed, m = 128, n = 64, fill = 0, fresh = 1, bfill = 0;
  uint32_t d0 = 0, d1 = 128, mask[4] = {0, 0, 0, 0};
  long long steps = 0;
};

//: the word D's lane `lane`, column `col` holds after the plan
inline uint32_t tc_expect(const TcPlan& q, int lane, int col) {
  const int chains = q.mode == kFixed ? 1 : 2;
  const long long per = q.steps / chains;
  long long sum = 0;
  bool hit = false;
  const bool enabled = !((q.mask[lane / 32] >> (lane % 32)) & 1u);
  for (int c = 0; c < chains; ++c) {
    const uint32_t start = (q.mode == kColumns && c == 1) ? q.d1 : q.d0;
    const bool high = q.mode == kHalves && c == 1;
    const bool lanes = q.m == 128 || (((lane % 32) >= 16) == high);
    if (!lanes || !enabled || col < static_cast<int>(start) || col >= static_cast<int>(start) + q.n) continue;
    hit = true;
    sum += per * b_value(q.bfill, col - static_cast<int>(start)) *
           (q.kind == kF16 ? 16LL * a_value(q.fill, lane) : i8_row(q.fill, lane));
  }
  if (!hit) return sentinel(q.kind);
  if (q.fresh != 1) sum -= 1;   // onto the sentinel, -1 either way
  if (q.kind == kI8) return static_cast<uint32_t>(static_cast<int32_t>(sum));
  const float f = static_cast<float>(sum);
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

//: a dump (every CTA's 128 lanes x `cols` words from column `col0`) against `want(lane, col)`: the check's words, and the lanes any
//: of whose words differ from the sentinel (the lanes the steps reached), as four words of a lane each
template <class W>
std::string dump_check(const Diag& x, int ctas, int col0, int cols, W want, const char* what, std::string* reached = nullptr,
                       uint32_t blank = 0) {
  std::vector<uint32_t> got(static_cast<size_t>(ctas) * 128 * cols);
  CK(cudaMemcpy(got.data(), x.scratch, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0;
  uint32_t lanes[4] = {0, 0, 0, 0};
  for (int c = 0; c < ctas; ++c)
    for (int l = 0; l < 128; ++l)
      for (int k = 0; k < cols; ++k) {
        const uint32_t g = got[(static_cast<size_t>(c) * 128 + l) * cols + k];
        wrong += g != want(l, col0 + k);
        if (c == 0 && g != blank) lanes[l / 32] |= 1u << (l % 32);
      }
  if (reached) {
    char b[80];
    std::snprintf(b, sizeof b, "[\"%08x\", \"%08x\", \"%08x\", \"%08x\"]", lanes[0], lanes[1], lanes[2], lanes[3]);
    *reached = b;
  }
  return counted(wrong, static_cast<long long>(got.size()), what);
}

using SeqKernel = void (*)(TcArgs, uint32_t*, uint32_t*, Span*);

template <int KIND, bool ATMEM, int MODE, bool MASK, int ISSUE = 0>
SeqKernel seq_at(int depth) {
  switch (depth) {
    case 4: return tc_seq<KIND, ATMEM, MODE, 4, MASK, ISSUE>;
    case 8: return tc_seq<KIND, ATMEM, MODE, 8, MASK, ISSUE>;
    case 16: return tc_seq<KIND, ATMEM, MODE, 16, MASK, ISSUE>;
    case 32: return tc_seq<KIND, ATMEM, MODE, 32, MASK, ISSUE>;
  }
  return nullptr;
}

//: the sequence kernels the cases use: kind::f16 TS in every mode (a thread's issue, or the warp's), masked
//: FIXED, SS FIXED; kind::i8 SS and TS FIXED
inline SeqKernel seq_kernel(int kind, bool atmem, int mode, bool mask, int depth, int issue = 0) {
  if (issue == 1) {
    if (kind != kF16 || !atmem || mask) return nullptr;
    if (mode == kFixed) return seq_at<kF16, true, kFixed, false, 1>(depth);
    if (mode == kColumns) return seq_at<kF16, true, kColumns, false, 1>(depth);
    if (mode == kHalves) return seq_at<kF16, true, kHalves, false, 1>(depth);
    return nullptr;
  }
  if (kind == kF16 && atmem && !mask) {
    if (mode == kFixed) return seq_at<kF16, true, kFixed, false>(depth);
    if (mode == kColumns) return seq_at<kF16, true, kColumns, false>(depth);
    if (mode == kHalves) return seq_at<kF16, true, kHalves, false>(depth);
  }
  if (kind == kF16 && atmem && mask && mode == kFixed && (depth == 8 || depth == 16)) return seq_at<kF16, true, kFixed, true>(depth);
  if (kind == kF16 && !atmem && !mask && mode == kFixed) return seq_at<kF16, false, kFixed, false>(depth);
  if (kind == kI8 && !mask && mode == kFixed && depth <= 16) return atmem ? seq_at<kI8, true, kFixed, false>(depth) : seq_at<kI8, false, kFixed, false>(depth);
  return nullptr;
}

//: the steps a sequence issues (even, the same for every mode and depth: 16384); the correctness pass's
constexpr long long kSeqSteps = 1 << 14, kSeqQuick = 64;

//: A SEQUENCE CASE: p = {mode, M, N, depth, A in tensor memory, kind, active rows (a mask: 16, 32 or 64; 0: none), issue (0: one
//: thread, 1: its warp)}. The tags' launch first (one commit group, untimed beside the timed: A 1 + the lane, B (1 + n % 8)(1 + (n / 8) % 4)), then
//: the timed launches, the last read back whole
inline void seq_case(Diag& x, const DiagCase& c) {
  const int mode = static_cast<int>(c.p[0]), m = static_cast<int>(c.p[1]), n = static_cast<int>(c.p[2]),
            depth = static_cast<int>(c.p[3]), kind = static_cast<int>(c.p[5]), rows = static_cast<int>(c.p[6]),
            issue = static_cast<int>(c.p[7]);
  const bool atmem = c.p[4] != 0, masked = rows > 0;
  const int S = x.d.sms;
  Result r;
  r.c = &c;
  SeqKernel k = seq_kernel(kind, atmem, mode, masked, depth, issue);
  if (!k) {
    r.check("no kernel is compiled for this form");
    write_result(x, r);
    return;
  }
  occupy(k);
  TcPlan q;
  q.kind = kind;
  q.mode = mode;
  q.m = m;
  q.n = n;
  q.fresh = masked ? 0 : 1;
  if (masked) {
    //: the low halves' lanes of the first rows / 16 quarters enabled; every other lane's bit set (disabled)
    for (int w = 0; w < 4; ++w) q.mask[w] = (w < rows / 16) ? 0xFFFF0000u : 0xFFFFFFFFu;
  }
  const uint32_t idesc = kind == kF16 ? idesc_f16(m, n) : idesc_u8(m, n);
  const auto launch = [&](int groups) {
    TcArgs a{idesc, groups, q.d0, q.d1, 256, {q.mask[0], q.mask[1], q.mask[2], q.mask[3]}, q.fresh, q.fill, m, q.bfill};
    k<<<S, kThreads, kDiagOccupy>>>(a, x.scratch, x.err, x.d.spans);
  };
  //: THE TAGS: one group, A 1 + the lane, B (1 + n % 8) x (1 + (n / 8) % 4) at its row n
  q.fill = kind == kF16 ? 1 : 4;
  q.bfill = 1;
  q.steps = depth;
  launch(1);
  CK(cudaDeviceSynchronize());
  CK(cudaGetLastError());
  r.check(dump_check(x, S, 0, 256, [&](int l, int col) { return tc_expect(q, l, col); },
                     "words of D after the tags' launch (A 1 + the lane, B (1 + n % 8)(1 + (n / 8) % 4))"));
  //: THE TIMED: A a constant a lane half (1 and 2), or kind::i8's bytes 129 and 255; B 1
  q.fill = kind == kF16 ? 0 : 2;
  q.bfill = 0;
  q.steps = x.quick ? kSeqQuick : kSeqSteps;
  const int groups = static_cast<int>(q.steps / depth);
  std::vector<Sample> t = timed(x, S, [&] { launch(groups); });
  std::string reached;
  r.check(dump_check(x, S, 0, 256, [&](int l, int col) { return tc_expect(q, l, col); }, "words of D after the last launch",
                     &reached, sentinel(kind)));
  r.check(waits_check(x, S));
  r.add("cycles_per_step", "cycles a step an SM (the card's clock)", span_cycles(x, t, static_cast<double>(q.steps)));
  r.add("counter_cycles_per_step", "the SM cycle counter's cycles a step",
        cycles(x, t, static_cast<double>(q.steps) * card_ghz(x), [](const Sample& a) { return a.counter; }));
  if (masked)
    r.add("cycles_per_useful_row", "cycles a step an SM over the rows the mask enables (the card's clock)",
          span_cycles(x, t, static_cast<double>(q.steps) * rows));
  r.member("steps", std::to_string(q.steps));
  r.member("lanes_reached", reached);
  write_result(x, r);
}

using BurstKernel = void (*)(TcArgs, uint32_t*, unsigned long long*, uint32_t*, Span*);

inline BurstKernel burst_kernel(int kind, bool atmem, int burst) {
  if (kind == kF16 && atmem) {
    switch (burst) {
      case 0: return tc_burst<kF16, true, 0>;
      case 1: return tc_burst<kF16, true, 1>;
      case 2: return tc_burst<kF16, true, 2>;
      case 4: return tc_burst<kF16, true, 4>;
      case 8: return tc_burst<kF16, true, 8>;
    }
  }
  if (kind == kI8 && !atmem && burst == 8) return tc_burst<kI8, false, 8>;
  return nullptr;
}

//: A BURST CASE: p = {M, N, burst steps, A in tensor memory, kind, bursts, fill (kind::i8: 2 or 3), each burst afresh}
inline void burst_case(Diag& x, const DiagCase& c) {
  const int m = static_cast<int>(c.p[0]), n = static_cast<int>(c.p[1]), burst = static_cast<int>(c.p[2]),
            kind = static_cast<int>(c.p[4]), fill = static_cast<int>(c.p[6]), fresh = c.p[7] ? 2 : 1;
  const bool atmem = c.p[3] != 0;
  const int bursts = x.quick ? std::min<int>(4, static_cast<int>(c.p[5])) : static_cast<int>(c.p[5]);
  const int S = x.d.sms;
  Result r;
  r.c = &c;
  BurstKernel k = burst_kernel(kind, atmem, burst);
  if (!k) {
    r.check("no kernel is compiled for this form");
    write_result(x, r);
    return;
  }
  occupy(k);
  unsigned long long* acc = reinterpret_cast<unsigned long long*>(x.scratch + (size_t{1} << 23));
  const uint32_t idesc = kind == kF16 ? idesc_f16(m, n) : idesc_u8(m, n);
  std::vector<Sample> t = timed(x, S, [&] {
    TcArgs a{idesc, bursts, 0, 128, 256, {0, 0, 0, 0}, fresh, fill, m};
    k<<<S, kThreads, kDiagOccupy>>>(a, x.scratch, acc, x.err, x.d.spans);
  });
  TcPlan q;
  q.kind = kind;
  q.mode = kFixed;
  q.m = m;
  q.n = n;
  q.fill = fill;
  q.steps = fresh == 2 ? burst : static_cast<long long>(burst) * bursts;
  r.check(dump_check(x, S, 0, 256,
                     [&](int l, int col) { return burst == 0 ? sentinel(kind) : tc_expect(q, l, col); },
                     "words of D after the last launch"));
  r.check(waits_check(x, S));
  std::vector<unsigned long long> o(static_cast<size_t>(S) * 4);
  CK(cudaMemcpy(o.data(), acc, o.size() * 8, cudaMemcpyDeviceToHost));
  double sum = 0, least = 1e300, most = 0, empty = 1e300;
  for (int i = 0; i < S; ++i) {
    sum += static_cast<double>(o[i * 4]) / S;
    least = std::min(least, static_cast<double>(o[i * 4 + 1]));
    most = std::max(most, static_cast<double>(o[i * 4 + 2]));
    empty = std::min(empty, static_cast<double>(o[i * 4 + 3]));
  }
  r.add("cycles_per_burst", "cycles a burst, issue through its commit's wait (the span over the bursts, the card's clock)",
        span_cycles(x, t, bursts));
  r.member("issuer_counter", "{\"mean\": " + json_number(sum / bursts) + ", \"least\": " + json_number(least) +
                                 ", \"most\": " + json_number(most) + ", \"empty_read\": " + json_number(empty) +
                                 ", \"unit\": \"the issuer's cycle counter, a burst (last launch)\"}");
  r.member("bursts", std::to_string(bursts));
  write_result(x, r);
}

//: A MIXED CASE: p = {order, block, M (128), the f16 steps' N}: kind::i8 M128 N64 SS and kind::f16 M128 N TS, 12 steps a commit
//: group, the steps' counts equal across the schedules (8 i8 and 4 f16 a round, R rounds)
inline void mixed_case(Diag& x, const DiagCase& c) {
  const int order = static_cast<int>(c.p[0]), block = static_cast<int>(c.p[1]), fn = static_cast<int>(c.p[3]);
  const int R = x.quick ? 24 : 1536, S = x.d.sms;
  const int groups = order <= 1 ? R : order == 2 ? 2 * R / 3 : R / 3;
  Result r;
  r.c = &c;
  occupy(tc_mixed);
  std::vector<Sample> t = timed(x, S, [&] {
    tc_mixed<<<S, kThreads, kDiagOccupy>>>({idesc_u8(128, 64), idesc_f16(128, fn), groups, order, block, fn}, x.scratch, x.err,
                                           x.d.spans);
  });
  const long long i8_steps = order == 3 ? 0 : 8LL * R, f16_steps = order == 2 ? 0 : 4LL * R;
  r.check(dump_check(x, S, 0, 256,
                     [&](int l, int col) -> uint32_t {
                       if (col < 64) return static_cast<uint32_t>(i8_steps * i8_row(2, l));
                       if (col >= 128 && col < 128 + fn) {
                         const float f = static_cast<float>(16 * f16_steps * a_value(0, l));
                         uint32_t u;
                         std::memcpy(&u, &f, 4);
                         return u;
                       }
                       return 0xFFFFFFFFu;
                     },
                     "words of both accumulators after the last launch"));
  r.check(waits_check(x, S));
  r.add("cycles", "cycles of the launch's steps an SM (the card's clock)", span_cycles(x, t));
  r.add("cycles_per_step", "cycles a step an SM", span_cycles(x, t, static_cast<double>(i8_steps + f16_steps)));
  r.member("i8_steps", std::to_string(i8_steps));
  r.member("f16_steps", std::to_string(f16_steps));
  write_result(x, r);
}

//: A RELAY CASE: p = {fragments in flight (1 or 2)}
inline void relay_case(Diag& x, const DiagCase& c) {
  const int F = static_cast<int>(c.p[0]), S = x.d.sms, iters = x.quick ? 16 : 4096;
  Result r;
  r.c = &c;
  const auto k = F == 1 ? tc_relay<1> : tc_relay<2>;
  occupy(k);
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, kThreads, kDiagOccupy>>>(iters, 0.5f, x.scratch, x.d.spans); });
  r.check(dump_check(x, S, 256, 8,
                     [&](int l, int col) -> uint32_t {
                       const int f = (col - 256) / 4, j = (col - 256) % 4;
                       if (f >= F) return 0xFFFFFFFFu;
                       const float lo = relay_value(l, 8 * f + 2 * j) * 0.5f, hi = relay_value(l, 8 * f + 2 * j + 1) * 0.5f;
                       return bf16_of(hi) << 16 | bf16_of(lo);
                     },
                     "bf16 words relayed into A's columns"));
  r.add("cycles_per_fragment", "cycles a fragment a warp (4 warps, one a lane quarter, the card's clock)",
        span_cycles(x, t, static_cast<double>(iters) * F));
  r.member("iters", std::to_string(iters));
  write_result(x, r);
}

}  // namespace probes
