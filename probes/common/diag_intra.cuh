// probes/common/diag_intra.cuh -- GROUP 7, THE INTRA'S REQUEST (docs/specs/probes/diagnostics.md#the-groups-sm_100a), sm_100a's alone:
// the schedule a Blackwell intra kernel runs (an integer Gram a routing level, u8 x u8 -> s32 K32, its scores converted to bf16
// weights in tensor memory, a bf16 value step M128 TS into an f32 accumulator drained to global memory), each piece timed alone
// and beside the integer and value steps on one SM. Every step is WARP-ISSUED as `g1.warp.*` is: warp 0 whole in the loop, one
// lane `elect.sync` chose once before it predicating each step and commit (the steps back to back in the SASS).
//
// `intra_mma`: THE COMMIT GROUP. FORMS (`intra_spec`): WIDE, 16 kind::i8 steps M128 N64 SS (two levels of 256 digits, 8 steps
// into each of two accumulators, a level after the other) then 4 kind::f16 (bf16) steps M128 N72 TS (K 64); WIDE32, 16 i8 steps
// M128 N32 then 2 bf16 steps M128 N136 TS; NARROW, 3 i8 steps M128 N64 SS (three 16-digit levels, a step into each of three
// accumulators, the step's second K half a zero block) then 4 bf16 steps M128 N72 TS. Every step reads tiles of its own (each
// i8 step its own A and B, each value step its own B), so the shared-memory port moves what the kernel's would. A group's steps
// are committed to its own barrier (two, alternately); 2 GROUPS IN FLIGHT (group g + 1 issued before group g's wait) or 1 (each
// waited at once); BODY: both kinds, the i8 steps alone or the bf16 steps alone (each kind alone at equal counts). The issuer's
// own cycles a group (its counter from its group's first step to its commit) beside the span's.
//
// `intra_side`: A ROLE ALONE AND BESIDE WIDE (2 in flight), the same kernel, registers and work, warp 0 the issuer (its groups 0:
// the role alone) and warps 1 to W the role, on all four sub-cores (warp % 4):
//   FRAGMENT (the score-to-weight fragment), W 4, 8 or 16, F 1 or 2 fragments in flight a warp: a fragment is two
//     `tcgen05.ld.32x32b.x8` (two levels' s32 scores) and, PER LEVEL, 16 `cvt.rn.f32.s32`, 8 f32 multiplies of the two levels and
//     16 by two scales (the lane's and a register's), or, PAIRWISE, 8 `mul.wide.s32` and 8 `cvt.rn.f32.s64` of the products, then
//     the same 16; then 4 `cvt.rn.bf16x2.f32` and one `tcgen05.st.32x32b.x4` of the packed weights. Scores L1 in [-7, 7] and
//     L2 in [1, 16] and scales powers of two: every weight exact in bf16, every stored word held.
//   DRAIN (warps 1 to 4, a lane quarter each), an M128 x 72-column f32 accumulator (64 numerator channels and the mass in
//     column 64) drained `iters` times into the CTA's own contiguous range (128 rows of 256 bytes, then the 128 masses' 512-byte
//     row): `tcgen05.ld.32x32b.x8` -> registers -> `st.shared` (lane = row: the rows contiguous, as the bulk reduction reads
//     them, so a warp's stores meet in one bank set: the staging's cost is the layout's) -> `fence.proxy.async.shared::cta` ->
//     one lane's `cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32` of 256, 4,096 or 32,768 bytes (128, 8 or 1 an
//     accumulator) and one of 512 (the masses), two staging buffers (a pass's group read before its buffer is staged again);
//     against `red.global.add.v2.f32` and `.v4.f32` from the registers (lane = row) and one `red.global.add.f32` the mass; the
//     staging alone; the bulk reduction alone (from rows staged once).
//
// `intra_copy`: STAGING COPIES from a warmed 16 MiB table the L2 holds: the 1-D bulk copy (`cp.async.bulk.shared::cta.global`,
// completed on an mbarrier) of C bytes (1, 2, 16, 32, 64 KiB), K copies a slot (1; and 16 of 1 KiB: the issuing lane's own
// rate), two slots in flight, a consumer warp that reads one word a slot and frees it; beside warp 0's M128 N64 SS integer steps
// whose B operand is the tile just copied (16 KiB, eight B operands: a 256-digit level's 8 steps, the slot's full barrier
// waited before them and freed by their commit), against the steps alone (B a fixed tile, the same counts); and the TILE-MODE
// tensor-map copy of a 64-row x 128-byte box at a row stride of 512 bytes (one write head of four), swizzle 128B.
//
// `bf16_gram`: THE BF16 GRAM'S EXACTNESS (optional): kind::f16, bf16 operands holding the integers 0 to 255, K16, 16 steps SS into
// one f32 accumulator: all 255 (every word 16,646,400) and a mixed pattern held bitwise to its integer sum.
#pragma once
#include <cmath>
#include <string>

#include "diag_supply.cuh"
#include "diag_tensor.cuh"
#include "tcgen05_i8.cuh"

namespace probes {

enum IntraForm : int { kWide = 0, kWide32 = 1, kNarrow = 2 };
constexpr const char* kIntraFormNames[] = {"wide", "wide_n32", "narrow"};
enum IntraBody : int { kBoth = 0, kI8Alone = 1, kBf16Alone = 2 };
constexpr const char* kIntraBodyNames[] = {"both", "i8_alone", "bf16_alone"};

//: a form's steps: the i8 steps' N, count and accumulators (each its count / accumulators steps, a level after another), whether
//: a step's second K half is a zero block; the bf16 steps' N and count; the bf16 accumulator's column and A's (8 a step)
struct IntraSpec {
  int i8_n, i8_steps, i8_accs;
  bool half_k;
  int bf_n, bf_steps, d_bf, a_bf;
};

__host__ __device__ constexpr IntraSpec intra_spec(int form) {
  return form == kWide ? IntraSpec{64, 16, 2, false, 72, 4, 128, 200}
       : form == kWide32 ? IntraSpec{32, 16, 2, false, 136, 2, 64, 200}
                         : IntraSpec{64, 3, 3, true, 72, 4, 192, 264};
}

//: a form's shared bytes: an A tile (4 KiB) and a B tile a step, and the bf16 steps' B tiles
__host__ __device__ constexpr int intra_smem(int form) {
  return intra_spec(form).i8_steps * (4096 + intra_spec(form).i8_n * 32) + intra_spec(form).bf_steps * intra_spec(form).bf_n * 32;
}

//: the i8 value a step adds to a cell (A bytes 129 and 255, B 1; a zero second K half: half of it)
__host__ __device__ constexpr long long intra_i8_step(int form) { return intra_spec(form).half_k ? kI8Step / 2 : kI8Step; }

//: THE TILES, by the CTA's every thread (any block size): an i8 A tile (fill 2, a zero second K half where HALF), B tiles of
//: `bytes` of 1 (u8) or 1.0 (bf16)
__device__ __forceinline__ void intra_a_tile(uint8_t* a, bool half) {
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
    const int k = ((i % 256) / 128) * 16 + i % 16;
    a[i] = half && k >= 16 ? 0 : static_cast<uint8_t>(a_byte(2, 0, k));
  }
}

__device__ __forceinline__ void intra_b_tile(uint8_t* b, int bytes, bool bf16) {
  for (int i = threadIdx.x; i < bytes; i += blockDim.x) b[i] = bf16 ? ((i & 1) ? 0x3F : 0x80) : 1;
}

//: the form's tiles laid out from `sm`: the i8 A tiles, the i8 B tiles, the bf16 B tiles
template <int FORM>
__device__ __forceinline__ void intra_tiles(uint8_t* sm) {
  constexpr IntraSpec f = intra_spec(FORM);
  for (int k = 0; k < f.i8_steps; ++k) intra_a_tile(sm + k * 4096, f.half_k);
  intra_b_tile(sm + f.i8_steps * 4096, f.i8_steps * f.i8_n * 32, false);
  intra_b_tile(sm + f.i8_steps * (4096 + f.i8_n * 32), f.bf_steps * f.bf_n * 32, true);
  tc_tiles_done();
}

//: the form's tensor memory before a launch: its accumulators 0, the bf16 steps' A (1 and 2 by lane half), the rest of
//: [0, `cols`) the sentinel
template <int FORM>
__device__ __forceinline__ void intra_tm_init(uint32_t base, int cols) {
  tm_fill(base, 0, cols, [](uint32_t lane, int c) -> uint32_t {
    constexpr IntraSpec f = intra_spec(FORM);
    if (c < f.i8_n * f.i8_accs || (c >= f.d_bf && c < f.d_bf + f.bf_n)) return 0u;
    if (c >= f.a_bf && c < f.a_bf + 8 * f.bf_steps) return a_word(kF16, 0, lane);
    return 0xFFFFFFFFu;
  });
}

//: THE ISSUER'S GROUPS (warp 0 whole, `one` the elected lane's 1): `groups` groups of the form's BODY, each committed to its own
//: barrier (b0, b1 alternately), INFLIGHT 1 (each waited at once) or 2 (the one before waited after it is issued); returns the
//: issuer's counter cycles from each group's first step to its commit, summed
template <int FORM, int BODY, int INFLIGHT>
__device__ __forceinline__ unsigned long long intra_issue(uint32_t t, uint32_t one, const uint8_t* sm, int groups, uint32_t b0,
                                                          uint32_t b1, uint32_t* err) {
  unsigned long long own = 0;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  constexpr IntraSpec f = intra_spec(FORM);
  const uint32_t a0 = smem_of(sm), bi0 = a0 + f.i8_steps * 4096, bf0 = bi0 + f.i8_steps * f.i8_n * 32;
  constexpr uint32_t di = idesc_u8(128, f.i8_n), df = idesc_f16(128, f.bf_n);
#pragma unroll 1
  for (int g = 0; g < groups; ++g) {
    const unsigned long long c0 = clock64();
    if constexpr (BODY != kBf16Alone) {
#pragma unroll
      for (int k = 0; k < f.i8_steps; ++k)
        i8_step<false>(t + (k / (f.i8_steps / f.i8_accs)) * f.i8_n, 0, tc_desc(a0 + k * 4096), tc_desc(bi0 + k * f.i8_n * 32), di, 1,
                       one);
    }
    if constexpr (BODY != kI8Alone) {
#pragma unroll
      for (int k = 0; k < f.bf_steps; ++k) dmma_warp(t + f.d_bf, t + f.a_bf + 8 * k, tc_desc(bf0 + k * f.bf_n * 32), df, 1, one);
    }
    tc_commit_warp((g & 1) ? b1 : b0, one);
    own += clock64() - c0;
    if constexpr (INFLIGHT == 1) dwait((g & 1) ? b1 : b0, (g >> 1) & 1, err);
    else if (g >= 1) dwait((g & 1) ? b0 : b1, ((g - 1) >> 1) & 1, err);
  }
  if (INFLIGHT == 2 && groups > 0) {
    const int last = groups - 1;
    dwait((last & 1) ? b1 : b0, (last >> 1) & 1, err);
  }
#endif
  return own;
}

//: THE COMMIT GROUP ALONE: warp 0 issues `groups` groups; tensor memory's columns [0, 296) dumped after the span; `own[cta]` the
//: issuer's cycles
template <int FORM, int BODY, int INFLIGHT>
__global__ void __launch_bounds__(kThreads, 1) intra_mma(int groups, uint32_t* dump, unsigned long long* own, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bars[2];
  intra_tiles<FORM>(dyn);
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bars[0]), 1);
    bar_init(smem_of(&bars[1]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  intra_tm_init<FORM>(base, 296);
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  if (__shfl_sync(0xFFFFFFFFu, threadIdx.x / 32, 0) == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    const unsigned long long c = intra_issue<FORM, BODY, INFLIGHT>(t, one, dyn, groups, smem_of(&bars[0]), smem_of(&bars[1]), err);
    if (threadIdx.x == 0) own[blockIdx.x] = c;
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 296, dump);
  tm_free(base);
#endif
}

// ---- a role beside WIDE

enum IntraSide : int { kFragLevel = 0, kFragPair = 1, kDrainBulk = 2, kDrainRedV2 = 3, kDrainRedV4 = 4, kDrainStage = 5,
                       kDrainReduce = 6 };
constexpr const char* kIntraSideNames[] = {"per_level", "pairwise", "bulk", "red_v2", "red_v4", "stage", "reduce"};
//: the fragment's columns: a warp's two levels' scores at 256 + 32 h + 16 f (h its warp's index among those of its lane quarter,
//: f the fragment), its weights at 384 + 16 h + 4 f; the drain's accumulator at 256 (72 columns)
constexpr int kFragIn = 256, kFragOut = 384, kDrainAcc = 256, kDrainCols = 72;
//: the drain's range a CTA: 128 rows of 64 f32, then the 128 masses
constexpr int kDrainRowBytes = 256, kDrainBytes = 128 * kDrainRowBytes, kDrainMassBytes = 512;
constexpr int kDrainStageBytes = kDrainBytes + kDrainMassBytes;

//: a fragment's scores: level 1 in [-7, 7], level 2 in [1, 16], at (lane, the fragment's column j), and the lane's scale 2^-(lane % 4)
__host__ __device__ constexpr int frag_l1(int lane, int j) { return (lane * 7 + j * 3) % 15 - 7; }
__host__ __device__ constexpr int frag_l2(int lane, int j) { return 1 + (lane + j * 5) % 16; }
__host__ __device__ inline float frag_scale(int lane) { return 1.0f / static_cast<float>(1 << (lane % 4)); }
//: the drain's value at (row, channel column): small integers, so every sum is exact
__host__ __device__ constexpr int drain_value(int row, int col) { return 1 + col % 8 + row % 4; }

inline uint32_t host_bits_of(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

//: ONE FRAGMENT's weights from its scores (r1: level 1, r2: level 2), packed: PER LEVEL or PAIRWISE
template <int SIDE>
__device__ __forceinline__ void frag_weights(const uint32_t (&r1)[8], const uint32_t (&r2)[8], float lane_scale, float reg_scale,
                                             uint32_t (&packed)[4]) {
  float w[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float p;
    if constexpr (SIDE == kFragLevel) {
      float a, b;
      asm("cvt.rn.f32.s32 %0, %1;" : "=f"(a) : "r"(r1[i]));
      asm("cvt.rn.f32.s32 %0, %1;" : "=f"(b) : "r"(r2[i]));
      p = a * b;
    } else {
      long long q;
      asm("mul.wide.s32 %0, %1, %2;" : "=l"(q) : "r"(r1[i]), "r"(r2[i]));
      asm("cvt.rn.f32.s64 %0, %1;" : "=f"(p) : "l"(q));
    }
    w[i] = p * lane_scale * reg_scale;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed[j]) : "f"(w[2 * j + 1]), "f"(w[2 * j]));
}

//: A ROLE BESIDE WIDE: warp 0 issues `groups` WIDE groups (2 in flight; 0: the role alone), warps 1 to `warps` run SIDE `iters`
//: times (F fragments in flight a fragment warp; a drain pass a time) into `rows` (the drain's ranges, a CTA its own); the
//: stamps (ns from the CTA's start): word 0 the issuer's end, 1 to 4 the role's warps' last issue (a fragment warp's end), 5 to
//: 8 a drain warp's end (its reductions' completion waited and fenced)
template <int SIDE, int F, int SIZE>
__global__ void __launch_bounds__(1024, 1) intra_side(int groups, int warps, int iters, float reg_scale, float* rows, uint32_t* dump,
                                                      unsigned long long* st, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bars[2];
  constexpr bool drain = SIDE >= kDrainBulk;
  float* stage = reinterpret_cast<float*>(dyn + ((intra_smem(kWide) + 1023) / 1024) * 1024);
  intra_tiles<kWide>(dyn);
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bars[0]), 1);
    bar_init(smem_of(&bars[1]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  intra_tm_init<kWide>(base, 256);
  if (drain) {
    tm_fill(base, kDrainAcc, kDrainCols, [](uint32_t lane, int c) {
      return __float_as_uint(static_cast<float>(drain_value(static_cast<int>(lane), c - kDrainAcc)));
    });
    tm_fill(base, kDrainAcc + kDrainCols, 512 - kDrainAcc - kDrainCols, [](uint32_t, int) { return 0xFFFFFFFFu; });
  } else {
    tm_fill(base, kFragIn, kFragOut - kFragIn, [](uint32_t lane, int c) {
      const int j = (c - kFragIn) % 8, level = ((c - kFragIn) / 8) % 2;
      return static_cast<uint32_t>(level ? frag_l2(static_cast<int>(lane % 32), j) : frag_l1(static_cast<int>(lane % 32), j));
    });
    tm_fill(base, kFragOut, 512 - kFragOut, [](uint32_t, int) { return 0xFFFFFFFFu; });
  }
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  //: the stamp word a role's end writes (one site of the global timer for every role: the probes' bound on its reads)
  int end_word = -1;
  if (SIDE == kDrainReduce && w >= 1 && w <= 4)
    for (int i = (w - 1) * 32 + lane; i < 128 * kDrainCols; i += 128) {
      const int row = i / kDrainCols, c = i % kDrainCols;
      if (c < 64) stage[row * 64 + c] = static_cast<float>(drain_value(row, c));
      else if (c == 64) stage[128 * 64 + row] = static_cast<float>(drain_value(row, c));
    }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  if (w == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    intra_issue<kWide, kBoth, 2>(t, one, dyn, groups, smem_of(&bars[0]), smem_of(&bars[1]), err);
    end_word = 0;
  } else if (!drain && w <= warps) {
    //: THE FRAGMENT: warp w's lane quarter w % 4, its index among the quarter's warps h = (w - 1) / 4
    const int h = (w - 1) / 4;
    const uint32_t quarter = base + ((32u * (w % 4)) << 16);
    const float lane_scale = frag_scale(lane);
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
      uint32_t r1[F][8], r2[F][8];
#pragma unroll
      for (int q = 0; q < F; ++q) {
        const uint32_t at = quarter + kFragIn + 32 * h + 16 * q;
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                     : "=r"(r1[q][0]), "=r"(r1[q][1]), "=r"(r1[q][2]), "=r"(r1[q][3]), "=r"(r1[q][4]), "=r"(r1[q][5]), "=r"(r1[q][6]),
                       "=r"(r1[q][7])
                     : "r"(at));
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                     : "=r"(r2[q][0]), "=r"(r2[q][1]), "=r"(r2[q][2]), "=r"(r2[q][3]), "=r"(r2[q][4]), "=r"(r2[q][5]), "=r"(r2[q][6]),
                       "=r"(r2[q][7])
                     : "r"(at + 8));
      }
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
      for (int q = 0; q < F; ++q) {
        uint32_t packed[4];
        frag_weights<SIDE>(r1[q], r2[q], lane_scale, reg_scale, packed);
        asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1, %2, %3, %4};" ::"r"(quarter + kFragOut + 16 * h + 4 * q),
                     "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]));
      }
      tm_wait_st();
    }
    end_word = 1 + h;
  } else if (drain && w >= 1 && w <= 4) {
    //: THE DRAIN: warp w's lane quarter (rows 32 (w % 4) + lane), the 4 warps meeting at named barrier 1 around each pass's
    //: staging; warp 1's first lane issues the bulk reductions
    const int q = w % 4, row = 32 * q + lane;
    const uint32_t quarter = base + ((32u * q) << 16);
    float* mine = rows + static_cast<size_t>(blockIdx.x) * (kDrainStageBytes / 4);
    const bool issuer = w == 1 && lane == 0;
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
      float* buf = stage + (it & 1) * (kDrainStageBytes / 4);
      if constexpr (SIDE == kDrainBulk || SIDE == kDrainReduce) {
        //: the pass two before read this buffer: its bulk group waited (at most one outstanding)
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
        asm volatile("bar.sync 1, 128;" ::: "memory");
      }
      if constexpr (SIDE != kDrainReduce) {
#pragma unroll
        for (int c = 0; c < kDrainCols; c += 8) {
          uint32_t r[8];
          tm_ld8(quarter + kDrainAcc + c, r);
          if constexpr (SIDE == kDrainRedV2) {
            if (c < 64) {
#pragma unroll
              for (int j = 0; j < 4; ++j)
                asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(mine + row * 64 + c + 2 * j), "f"(__uint_as_float(r[2 * j])),
                             "f"(__uint_as_float(r[2 * j + 1])) : "memory");
            } else {
              asm volatile("red.global.add.f32 [%0], %1;" ::"l"(mine + 128 * 64 + row), "f"(__uint_as_float(r[0])) : "memory");
            }
          } else if constexpr (SIDE == kDrainRedV4) {
            if (c < 64) {
#pragma unroll
              for (int j = 0; j < 2; ++j)
                asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(mine + row * 64 + c + 4 * j),
                             "f"(__uint_as_float(r[4 * j])), "f"(__uint_as_float(r[4 * j + 1])), "f"(__uint_as_float(r[4 * j + 2])),
                             "f"(__uint_as_float(r[4 * j + 3])) : "memory");
            } else {
              asm volatile("red.global.add.f32 [%0], %1;" ::"l"(mine + 128 * 64 + row), "f"(__uint_as_float(r[0])) : "memory");
            }
          } else {
            if (c < 64) {
              float4* at = reinterpret_cast<float4*>(buf + row * 64 + c);
              at[0] = make_float4(__uint_as_float(r[0]), __uint_as_float(r[1]), __uint_as_float(r[2]), __uint_as_float(r[3]));
              at[1] = make_float4(__uint_as_float(r[4]), __uint_as_float(r[5]), __uint_as_float(r[6]), __uint_as_float(r[7]));
            } else {
              buf[128 * 64 + row] = __uint_as_float(r[0]);
            }
          }
        }
        if constexpr (SIDE == kDrainBulk || SIDE == kDrainStage) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      }
      if constexpr (SIDE == kDrainBulk || SIDE == kDrainReduce) {
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (issuer) {
          const float* from = SIDE == kDrainReduce ? stage : buf;
#pragma unroll 1
          for (int b = 0; b < kDrainBytes; b += SIZE)
            asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
                         ::"l"(reinterpret_cast<uint8_t*>(mine) + b), "r"(smem_of(reinterpret_cast<const uint8_t*>(from) + b)), "n"(SIZE)
                         : "memory");
          asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
                       ::"l"(mine + 128 * 64), "r"(smem_of(from + 128 * 64)), "n"(kDrainMassBytes) : "memory");
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
      }
    }
    if (lane == 0) stamp_ns(st, 1 + (w - 1), s);
    if ((SIDE == kDrainBulk || SIDE == kDrainReduce) && issuer) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    end_word = 5 + (w - 1);
  }
  if (end_word >= 0 && lane == 0) stamp_ns(st, end_word, s);
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 448, dump);
  tm_free(base);
#endif
}

// ---- staging copies

enum IntraCopy : int { kCopyBulk = 0, kCopyBesideSteps = 1, kStepsAlone = 2, kCopyTensorMap = 3, kCopyReadBlock = 4 };
//: THE READ BLOCK's layout: u8 [tile][16 blocks][64 lines x 16 bytes] (a tile 16 KiB), a box one block of two consecutive tiles
//: (2 KiB, tile t's 1 KiB then tile t + 1's, adjacent in shared memory), 16 boxes a level (its blocks), two levels in flight
constexpr int kReadBlocks = 16, kReadLines = 64, kReadTile = kReadBlocks * kReadLines * 16;
//: the table the copies read: the source's first 16 MiB (its words `word_of`'s), or (the steps' B operands) the destination's
//: first 16 MiB of bytes 1
constexpr uint32_t kCopyTable = 16u << 20;

//: the offset of CTA `cta`'s slot j in the table: hashed, aligned to the slot
__host__ __device__ inline uint32_t copy_offset(uint32_t cta, uint32_t j, uint32_t slot_bytes) {
  uint32_t h = (cta * 0x9E3779B1u) ^ (j * 0x85EBCA77u);
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 13;
  return h % (kCopyTable / slot_bytes) * slot_bytes;
}

//: STAGING: `slots` slots of K copies of C bytes each (warp 1's first lane issuing, two slots in flight, each slot's full barrier
//: expecting its bytes), warp 2 consuming (one word a slot summed, the slot freed); MODE kCopyBesideSteps: warp 0 issues 8 M128
//: N64 SS i8 steps a slot whose B operands are its 8 2 KiB blocks (the full barrier waited first, the commit freeing it);
//: kStepsAlone: warp 0's steps alone, B two fixed slots, the same counts; kCopyTensorMap: a tile-mode copy of a 64-row x
//: 128-byte box (row stride 512, swizzle 128B) a slot; kCopyReadBlock: the read block's level a slot, its 16 boxes of 2 KiB (a
//: block of two consecutive tiles, no swizzle) from the issuing lane, the last two levels' every byte dumped after the span. Stamps
//: (ns): word 0 the issuer's last copy issued, 1 the steps' end, 2 the consumer's end
template <int MODE, int C, int K>
__global__ void __launch_bounds__(kThreads, 1) intra_copy(const __grid_constant__ CUtensorMap map, const uint8_t* table, int slots,
                                                         uint32_t* sums, uint32_t* dump, unsigned long long* st, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t full[2], empty[2], done;
  constexpr int slot = C * K;
  constexpr bool steps = MODE == kCopyBesideSteps || MODE == kStepsAlone;
  uint8_t* a_tile = dyn + 2 * slot;
  if (steps) {
    intra_a_tile(a_tile, false);
    if (MODE == kStepsAlone) intra_b_tile(dyn, 2 * slot, false);
    tc_tiles_done();
  }
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < 2; ++i) {
      bar_init(smem_of(&full[i]), 1);
      bar_init(smem_of(&empty[i]), 1);
    }
    bar_init(smem_of(&done), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, 64, [](uint32_t, int) { return 0u; });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  uint32_t sum = 0;
  //: the stamp word a role's end writes (one site of the global timer: the probes' bound on its reads)
  int end_word = -1;
  if (w == 1 && MODE != kStepsAlone) {
    if (lane == 0) {
#pragma unroll 1
      for (int j = 0; j < slots; ++j) {
        const int b = j & 1, n = j >> 1;
        if (n > 0) dwait(smem_of(&empty[b]), (n - 1) & 1, err);
        const uint32_t dst = smem_of(dyn + b * slot), bar = smem_of(&full[b]);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(slot) : "memory");
        if constexpr (MODE == kCopyReadBlock) {
          //: the level's tile pair (even: 32 KiB aligned), its 16 blocks a box each
          const uint32_t tile = copy_offset(blockIdx.x, j, 2 * kReadTile) / kReadTile;
#pragma unroll
          for (int k = 0; k < K; ++k)
            asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];"
                         ::"r"(dst + k * C), "l"(&map), "r"(0), "r"(0), "r"(k), "r"(tile), "r"(bar) : "memory");
        } else if constexpr (MODE == kCopyTensorMap) {
          const uint32_t at = copy_offset(blockIdx.x, j, 64 * 512) / 512;
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                       ::"r"(dst), "l"(&map), "r"(32 * (j % 4)), "r"(at), "r"(bar) : "memory");
        } else {
          const uint8_t* from = table + copy_offset(blockIdx.x, j, slot);
#pragma unroll
          for (int k = 0; k < K; ++k)
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         ::"r"(dst + k * C), "l"(from + k * C), "n"(C), "r"(bar) : "memory");
        }
      }
      end_word = 0;
    }
  } else if (w == 2 && !steps) {
#pragma unroll 1
    for (int j = 0; j < slots; ++j) {
      const int b = j & 1, n = j >> 1;
      dwait(smem_of(&full[b]), n & 1, err);
      if (lane == 0) sum += *reinterpret_cast<const volatile uint32_t*>(dyn + b * slot);
      __syncwarp();
      bar_arrive_first(smem_of(&empty[b]));
    }
    end_word = lane == 0 ? 2 : -1;
  } else if (w == 0 && steps) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    const uint64_t ad = tc_desc(smem_of(a_tile));
    constexpr uint32_t di = idesc_u8(128, 64);
#pragma unroll 1
    for (int j = 0; j < slots; ++j) {
      const int b = j & 1, n = j >> 1;
      if (MODE == kCopyBesideSteps) dwait(smem_of(&full[b]), n & 1, err);
      else if (n > 0) dwait(smem_of(&empty[b]), (n - 1) & 1, err);
      asm volatile("tcgen05.fence::after_thread_sync;");
      const uint32_t tile = smem_of(dyn + b * slot);
#pragma unroll
      for (int k = 0; k < 8; ++k) i8_step<false>(t, 0, ad, tc_desc(tile + k * 2048), di, 1, one);
      tc_commit_warp(smem_of(&empty[b]), one);
    }
    tc_commit_warp(smem_of(&done), one);
    dwait(smem_of(&done), 0, err);
    end_word = lane == 0 ? 1 : -1;
  }
  if (end_word >= 0) stamp_ns(st, end_word, s);
  span_end(s);
  sums[blockIdx.x * kThreads + threadIdx.x] = sum;
  if constexpr (MODE == kCopyReadBlock) {
    //: the last two levels as landed (every byte, the host's check), both slots: the last level's and the one before it
    __syncthreads();
    const uint32_t* landed = reinterpret_cast<const uint32_t*>(dyn);
    for (int i = threadIdx.x; i < 2 * slot / 4; i += kThreads) dump[static_cast<size_t>(blockIdx.x) * (2 * slot / 4) + i] = landed[i];
  }
  tm_sync();
  if constexpr (MODE != kCopyReadBlock) tm_dump(base, 0, 64, dump);
  tm_free(base);
#endif
}

//: the tensor map of the copies' tile-mode form: the table as rows of 512 bytes (128 words), a box of 64 rows x 128 bytes,
//: swizzle 128B
inline CUtensorMap head_map(void* base, uint64_t rows = kCopyTable / 512, uint32_t box_rows = 64) {
  void* entry = nullptr;
  cudaDriverEntryPointQueryResult found{};
  CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &found));
  CUtensorMap map{};
  const cuuint64_t dims[2] = {128, rows}, strides[1] = {512};
  const cuuint32_t box[2] = {32, box_rows}, element[2] = {1, 1};
  const CUresult r = reinterpret_cast<EncodeTiled>(entry)(&map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, base, dims, strides, box, element,
                                                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                                          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    std::fprintf(stderr, "intra_copy: cuTensorMapEncodeTiled refused the map (%d)\n", static_cast<int>(r));
    std::exit(2);
  }
  return map;
}

//: THE READ BLOCK's tensor map: the table as u8 [tile][16 blocks][64 lines][16 bytes] (dimensions innermost first: 16 bytes, 64
//: lines, 16 blocks, the tiles), a box of 16 bytes x 64 lines x 1 block x 2 tiles, no swizzle
inline CUtensorMap read_block_map(void* base) {
  void* entry = nullptr;
  cudaDriverEntryPointQueryResult found{};
  CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &found));
  CUtensorMap map{};
  const cuuint64_t dims[4] = {16, kReadLines, kReadBlocks, kCopyTable / kReadTile}, strides[3] = {16, 16 * kReadLines, kReadTile};
  const cuuint32_t box[4] = {16, kReadLines, 1, 2}, element[4] = {1, 1, 1, 1};
  const CUresult r = reinterpret_cast<EncodeTiled>(entry)(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, base, dims, strides, box, element,
                                                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                                          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    std::fprintf(stderr, "intra_copy: cuTensorMapEncodeTiled refused the read block's map (%d)\n", static_cast<int>(r));
    std::exit(2);
  }
  return map;
}

// ---- the bf16 Gram's exactness

//: the bf16 Gram's operands: the integers 0 to 255 (exact in bf16), all 255 (`fill` 1) or A's row r, k-th (r 7 + k 13) % 256
//: and B's row n, k-th (n 11 + k 5) % 256 (`fill` 0)
__host__ __device__ constexpr int gram_a(int fill, int r, int k) { return fill ? 255 : (r * 7 + k * 13) % 256; }
__host__ __device__ constexpr int gram_b(int fill, int n, int k) { return fill ? 255 : (n * 11 + k * 5) % 256; }

//: 16 kind::f16 steps M128 N64 K16 SS into one fresh f32 accumulator (A and B the integers above, each element at its place in
//: the K-major core matrices `tc_desc` reads: 8 rows x 8 bf16, 128 bytes apart along K and 256 along M or N), committed and
//: waited for, issued as the warp's; D dumped
__global__ void __launch_bounds__(kThreads, 1) bf16_gram(int fill, uint32_t* dump, uint32_t* err) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint16_t a[2048];
  __shared__ __align__(1024) uint16_t b[1024];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bar;
  for (int i = threadIdx.x; i < 2048 + 1024; i += blockDim.x) {
    const int e = i < 2048 ? i : i - 2048, row = (e / 128) * 8 + (e % 64) / 8, k = ((e % 128) / 64) * 8 + e % 8;
    const uint16_t v = static_cast<uint16_t>(bf16_of(static_cast<float>(i < 2048 ? gram_a(fill, row, k) : gram_b(fill, row, k))));
    (i < 2048 ? a : b)[e] = v;
  }
  tc_tiles_done();
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  if (__shfl_sync(0xFFFFFFFFu, threadIdx.x / 32, 0) == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
#pragma unroll
    for (int k = 0; k < 16; ++k) dmma_warp_ss(t, tc_desc(smem_of(a)), tc_desc(smem_of(b)), idesc_f16(128, 64), k != 0, one);
    tc_commit_warp(smem_of(&bar), one);
    dwait(smem_of(&bar), 0, err);
  }
  tm_sync();
  tm_dump(base, 0, 64, dump);
  tm_free(base);
#endif
}

// ---- host

using IntraMmaKernel = void (*)(int, uint32_t*, unsigned long long*, uint32_t*, Span*);

template <int FORM, int BODY>
IntraMmaKernel intra_mma_at(int inflight) { return inflight == 1 ? intra_mma<FORM, BODY, 1> : intra_mma<FORM, BODY, 2>; }

template <int FORM>
IntraMmaKernel intra_mma_of(int body, int inflight) {
  return body == kBoth ? intra_mma_at<FORM, kBoth>(inflight) : body == kI8Alone ? intra_mma_at<FORM, kI8Alone>(inflight)
                                                                                 : intra_mma_at<FORM, kBf16Alone>(inflight);
}

//: the word the form's tensor memory holds at (lane, column) after `groups` groups of BODY (`groups` 0: none issued)
inline uint32_t intra_expect(int form, int body, long long groups, int lane, int col) {
  const IntraSpec f = intra_spec(form);
  if (col < f.i8_n * f.i8_accs)
    return body == kBf16Alone ? 0u : static_cast<uint32_t>(static_cast<int32_t>(groups * (f.i8_steps / f.i8_accs) * intra_i8_step(form)));
  if (col >= f.d_bf && col < f.d_bf + f.bf_n) {
    const float v = body == kI8Alone ? 0.0f : static_cast<float>(16LL * a_value(0, lane) * f.bf_steps * groups);
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return u;
  }
  if (col >= f.a_bf && col < f.a_bf + 8 * f.bf_steps) return a_word(kF16, 0, lane);
  return 0xFFFFFFFFu;
}

//: A COMMIT-GROUP CASE: p = {form, body, groups in flight (1 or 2)}
inline void intra_mma_case(Diag& x, const DiagCase& c) {
  const int form = static_cast<int>(c.p[0]), body = static_cast<int>(c.p[1]), inflight = static_cast<int>(c.p[2]);
  const int S = x.d.sms, groups = x.quick ? 16 : 2048;
  Result r;
  r.c = &c;
  IntraMmaKernel k = form == kWide ? intra_mma_of<kWide>(body, inflight) : form == kWide32 ? intra_mma_of<kWide32>(body, inflight)
                                                                                           : intra_mma_of<kNarrow>(body, inflight);
  occupy(k);
  unsigned long long* own = reinterpret_cast<unsigned long long*>(x.d.sums);
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, kThreads, kDiagOccupy>>>(groups, x.scratch, own, x.err, x.d.spans); });
  r.check(dump_check(x, S, 0, 296, [&](int l, int col) { return intra_expect(form, body, groups, l, col); },
                     "words of the accumulators, A and the sentinel after the last launch"));
  r.check(waits_check(x, S));
  std::vector<unsigned long long> o(S);
  CK(cudaMemcpy(o.data(), own, S * 8, cudaMemcpyDeviceToHost));
  double mean = 0;
  for (unsigned long long v : o) mean += static_cast<double>(v) / S;
  const IntraSpec f = intra_spec(form);
  const int steps = (body == kBf16Alone ? 0 : f.i8_steps) + (body == kI8Alone ? 0 : f.bf_steps);
  r.add("cycles_per_group", "cycles a commit group an SM (the span over the groups, the card's clock)", span_cycles(x, t, groups));
  r.add("cycles_per_step", "cycles a step an SM", span_cycles(x, t, static_cast<double>(groups) * steps));
  r.member("issuer_cycles_per_group", "{\"mean\": " + json_number(mean / groups) +
                                          ", \"unit\": \"the issuer's counter cycles from a group's first step to its commit (last launch)\"}");
  r.member("groups", std::to_string(groups));
  r.member("steps_per_group", std::to_string(steps));
  write_result(x, r);
}

using IntraSideKernel = void (*)(int, int, int, float, float*, uint32_t*, unsigned long long*, uint32_t*, Span*);

inline IntraSideKernel intra_side_of(int side, int f, int size) {
  if (side == kFragLevel) return f == 1 ? intra_side<kFragLevel, 1, 0> : intra_side<kFragLevel, 2, 0>;
  if (side == kFragPair) return f == 1 ? intra_side<kFragPair, 1, 0> : intra_side<kFragPair, 2, 0>;
  if (side == kDrainBulk)
    return size == 256 ? intra_side<kDrainBulk, 1, 256> : size == 4096 ? intra_side<kDrainBulk, 1, 4096> : intra_side<kDrainBulk, 1, 32768>;
  if (side == kDrainRedV2) return intra_side<kDrainRedV2, 1, 0>;
  if (side == kDrainRedV4) return intra_side<kDrainRedV4, 1, 0>;
  if (side == kDrainStage) return intra_side<kDrainStage, 1, 0>;
  return intra_side<kDrainReduce, 1, 32768>;
}

//: A ROLE CASE: p = {side, warps (a fragment's 4, 8 or 16; a drain's 4), fragments in flight, beside WIDE (0 or 1), a bulk
//: reduction's bytes}
inline void intra_side_case(Diag& x, const DiagCase& c) {
  const int side = static_cast<int>(c.p[0]), warps = static_cast<int>(c.p[1]), F = static_cast<int>(c.p[2]),
            size = static_cast<int>(c.p[4]);
  const bool beside = c.p[3] != 0, drain = side >= kDrainBulk;
  const int S = x.d.sms, groups = beside ? (x.quick ? 16 : 2048) : 0, iters = x.quick ? 4 : drain ? 256 : 2048;
  Result r;
  r.c = &c;
  IntraSideKernel k = intra_side_of(side, F, size);
  const int smem = ((intra_smem(kWide) + 1023) / 1024) * 1024 + (drain ? 2 * kDrainStageBytes : 0);
  const int dynamic = std::max(kDiagOccupy, smem);
  occupy(k, dynamic - kDiagOccupy);
  float* rows = reinterpret_cast<float*>(x.d.dst);
  const size_t range = static_cast<size_t>(S) * kDrainStageBytes;
  if (drain) CK(cudaMemset(rows, 0, range));
  const int threads = 32 * (1 + warps);
  std::vector<Sample> t = timed(x, S, [&] {
    k<<<S, threads, dynamic>>>(groups, warps, iters, 0.5f, rows, x.scratch, x.stamps, x.err, x.d.spans);
  }, kDiagRepeats, true);
  const int launches = x.quick ? 1 : 1 + kDiagRepeats;
  //: tensor memory after the last launch: WIDE's columns, then the role's: a fragment's scores held and its weights stored
  //: exactly (a column no active fragment writes the sentinel), or the drain's accumulator held
  r.check(dump_check(x, S, 0, 448,
                     [&](int l, int col) -> uint32_t {
                       if (col < 256) return intra_expect(kWide, kBoth, groups, l, col);
                       if (drain)
                         return col < kDrainAcc + kDrainCols ? host_bits_of(static_cast<float>(drain_value(l, col - kDrainAcc)))
                                                             : 0xFFFFFFFFu;
                       if (col < kFragOut) {
                         const int j = (col - kFragIn) % 8, level = ((col - kFragIn) / 8) % 2;
                         return static_cast<uint32_t>(level ? frag_l2(l % 32, j) : frag_l1(l % 32, j));
                       }
                       const int h = (col - kFragOut) / 16, q = ((col - kFragOut) % 16) / 4, j = (col - kFragOut) % 4;
                       //: the warp of lane quarter l / 32 and index h: 1 + 4 h + (l / 32 + 3) % 4 (warp % 4 its quarter)
                       const int warp = 1 + 4 * h + ((l / 32) + 3) % 4;
                       if (col >= kFragOut + 64 || warp > warps || q >= F) return 0xFFFFFFFFu;
                       const auto weight = [&](int i) {
                         return static_cast<float>(frag_l1(l % 32, i) * frag_l2(l % 32, i)) * frag_scale(l % 32) * 0.5f;
                       };
                       return bf16_of(weight(2 * j + 1)) << 16 | bf16_of(weight(2 * j));
                     },
                     "words of tensor memory after the last launch: WIDE's accumulators (none issued: 0), the role's inputs held "
                     "and its bf16 weights exact"));
  if (drain) {
    std::vector<float> got(range / 4);
    CK(cudaMemcpy(got.data(), rows, range, cudaMemcpyDeviceToHost));
    long long wrong = 0, checked = 0;
    const double times = side == kDrainStage ? 0.0 : static_cast<double>(iters) * launches;
    for (int cta = 0; cta < S; ++cta)
      for (int i = 0; i < 128 * 64 + 128; ++i, ++checked) {
        const int row = i < 128 * 64 ? i / 64 : i - 128 * 64, col = i < 128 * 64 ? i % 64 : 64;
        wrong += got[static_cast<size_t>(cta) * (128 * 64 + 128) + i] != static_cast<float>(drain_value(row, col) * times);
      }
    r.check(counted(wrong, checked, "sums of the CTAs' ranges after the kernels' boundary (the staging alone: 0)"));
  }
  r.check(waits_check(x, S));
  const auto most = [](const Sample& a, int first, int n) {
    double m = 0;
    for (int i = first; i < first + n; ++i)
      if (!std::isnan(a.stamps[i])) m = std::max(m, a.stamps[i]);
    return m;
  };
  r.add("span_cycles", "the CTA's span (the card's clock)", span_cycles(x, t));
  if (groups)
    r.add("issuer_cycles_per_group", "cycles a WIDE group to the issuer's end", cycles(x, t, groups, [&](const Sample& a) { return most(a, 0, 1); }));
  if (!drain) {
    r.add("cycles_per_fragment_a_warp", "cycles a fragment a warp, to the role's last warp's end",
          cycles(x, t, static_cast<double>(iters) * F, [&](const Sample& a) { return most(a, 1, 4); }));
    std::vector<double> vals;
    for (const Sample& a : t) vals.push_back(static_cast<double>(warps) * 32 * 8 * iters * F / (most(a, 1, 4) * card_ghz(x)));
    r.add("values_per_cycle", "weights a cycle an SM (8 a lane a fragment), to the role's end", vals);
  } else {
    const double per128 = static_cast<double>(iters) * kDrainStageBytes / 128;
    r.add("issue_cycles_per_128B", "cycles to issue a 128 useful bytes an SM (the drain warps' last issue)",
          cycles(x, t, per128, [&](const Sample& a) { return most(a, 1, 4); }));
    r.add("performed_cycles_per_128B", "cycles a 128 useful bytes an SM to the drain warps' fence after their reductions (the bulk "
          "group's completion waited first)", cycles(x, t, per128, [&](const Sample& a) { return most(a, 5, 4); }));
  }
  r.member("iters", std::to_string(iters));
  r.member("groups", std::to_string(groups));
  write_result(x, r);
}

using IntraCopyKernel = void (*)(const CUtensorMap, const uint8_t*, int, uint32_t*, uint32_t*, unsigned long long*, uint32_t*, Span*);

inline IntraCopyKernel intra_copy_of(int mode, int bytes, int k) {
  if (mode == kCopyBesideSteps) return intra_copy<kCopyBesideSteps, 16384, 1>;
  if (mode == kStepsAlone) return intra_copy<kStepsAlone, 16384, 1>;
  if (mode == kCopyTensorMap) return intra_copy<kCopyTensorMap, 8192, 1>;
  if (mode == kCopyReadBlock) return intra_copy<kCopyReadBlock, 2048, kReadBlocks>;
  if (bytes == 1024) return k == 16 ? intra_copy<kCopyBulk, 1024, 16> : intra_copy<kCopyBulk, 1024, 1>;
  return bytes == 2048 ? intra_copy<kCopyBulk, 2048, 1> : bytes == 16384 ? intra_copy<kCopyBulk, 16384, 1>
       : bytes == 32768 ? intra_copy<kCopyBulk, 32768, 1> : intra_copy<kCopyBulk, 65536, 1>;
}

//: A STAGING CASE: p = {mode, copy bytes, copies a slot}
inline void intra_copy_case(Diag& x, const DiagCase& c) {
  const int mode = static_cast<int>(c.p[0]), bytes = static_cast<int>(c.p[1]), K = static_cast<int>(c.p[2]);
  const int S = x.d.sms, slots = x.quick ? 4 : 1024, slot = bytes * K;
  Result r;
  r.c = &c;
  IntraCopyKernel k = intra_copy_of(mode, bytes, K);
  const int dynamic = std::max(kDiagOccupy, 2 * slot + 4096);
  occupy(k, dynamic - kDiagOccupy);
  const bool steps = mode == kCopyBesideSteps || mode == kStepsAlone;
  //: the steps' B operands are bytes 1 (the destination's first 16 MiB); the copies alone read the source's words
  const uint8_t* table = steps ? reinterpret_cast<const uint8_t*>(x.d.dst) : reinterpret_cast<const uint8_t*>(x.d.src);
  if (steps) CK(cudaMemset(x.d.dst, 1, kCopyTable));
  const CUtensorMap map = mode == kCopyReadBlock ? read_block_map(x.d.src) : head_map(x.d.src);
  std::vector<Sample> t = timed(x, S, [&] {
    k<<<S, kThreads, dynamic>>>(map, table, slots, x.d.sums, x.scratch, x.stamps, x.err, x.d.spans);
  }, kDiagRepeats, true);
  if (steps) {
    r.check(dump_check(x, S, 0, 64, [&](int, int) { return static_cast<uint32_t>(8LL * slots * kI8Step); },
                       "words of the steps' accumulator after the last launch (8 steps a slot, B bytes 1)"));
  } else {
    std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads);
    CK(cudaMemcpy(got.data(), x.d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
    long long wrong = 0;
    for (int cta = 0; cta < S; ++cta) {
      uint32_t want = 0;
      for (int j = 0; j < slots; ++j) {
        const uint64_t word = mode == kCopyTensorMap ? copy_offset(cta, j, 64 * 512) / 4 + 32 * (j % 4)
                            : mode == kCopyReadBlock ? copy_offset(cta, j, 2 * kReadTile) / 4
                                                     : copy_offset(cta, j, slot) / 4;
        want += word_of(word);
      }
      wrong += got[static_cast<size_t>(cta) * kThreads + 64] != want;
    }
    r.check(counted(wrong, S, "consumers' sums of each slot's first word"));
    if (mode == kCopyReadBlock) {
      //: EVERY LANDED BYTE of the last two levels: box k of level j is tile t's block k then tile t + 1's, t its level's pair
      const size_t words = 2 * static_cast<size_t>(slot) / 4;
      std::vector<uint32_t> landed(static_cast<size_t>(S) * words);
      CK(cudaMemcpy(landed.data(), x.scratch, landed.size() * 4, cudaMemcpyDeviceToHost));
      long long bad = 0;
      for (int cta = 0; cta < S; ++cta)
        for (int j = slots - 2; j < slots; ++j) {
          const uint32_t tile = copy_offset(cta, j, 2 * kReadTile) / kReadTile, b = j & 1;
          for (int k = 0; k < K; ++k)
            for (int half = 0; half < 2; ++half)
              for (int i = 0; i < 1024 / 4; ++i) {
                const uint64_t from = (static_cast<uint64_t>(tile + half) * kReadTile + k * 1024) / 4 + i;
                bad += landed[cta * words + (b * slot + k * 2048 + half * 1024) / 4 + i] != word_of(from);
              }
        }
      r.check(counted(bad, static_cast<long long>(S) * words, "landed words of the last two levels (every byte, against the table's)"));
    }
  }
  r.check(waits_check(x, S));
  const double total = static_cast<double>(slots) * slot;
  if (mode != kStepsAlone) {
    std::vector<double> bpc;
    for (const Sample& a : t) bpc.push_back(total / (a.ns * card_ghz(x)));
    r.add("bytes_per_cycle", "the copies' bytes a cycle an SM (the span)", bpc);
    r.add("issue_cycles_per_copy", "cycles the issuing lane takes a copy (its last issue over its copies)",
          cycles(x, t, static_cast<double>(slots) * K, [](const Sample& a) { return a.stamps[0]; }));
  }
  if (steps) r.add("cycles_per_step", "cycles an i8 step an SM (the span)", span_cycles(x, t, 8.0 * slots));
  r.member("slots", std::to_string(slots));
  r.member("slot_bytes", std::to_string(slot));
  write_result(x, r);
}

//: FOUR ACCUMULATORS (the card's `tensor` rows hold one and two): `tc_i8_steps` with steps into four accumulators alternating,
//: p = {N (32 or 64), A in tensor memory, steps a commit group (16 to 512; past 64 its chunks of 64, `tc_chunk`)}; every cell of
//: the four 6,144 x its steps
inline void i8_quad_case(Diag& x, const DiagCase& c) {
  const int n = static_cast<int>(c.p[0]), depth = static_cast<int>(c.p[2]), S = x.d.sms;
  const bool tmem = c.p[1] != 0;
  const int steps = x.quick ? std::max(4 * depth, 512) : kTcSteps, groups = steps / depth;
  Result r;
  r.c = &c;
  using K = void (*)(int, int, uint32_t*, Span*);
  const auto pick = [&](auto nn, auto tm) -> K {
    constexpr int N = decltype(nn)::value;
    constexpr bool T = decltype(tm)::value;
    return depth == 16    ? tc_i8_steps<N, T, 4, 16>
           : depth == 32  ? tc_i8_steps<N, T, 4, 32>
           : depth == 64  ? tc_i8_steps<N, T, 4, 64>
           : depth == 128 ? tc_i8_steps<N, T, 4, 128>
           : depth == 256 ? tc_i8_steps<N, T, 4, 256>
                          : tc_i8_steps<N, T, 4, 512>;
  };
  using I32 = std::integral_constant<int, 32>;
  using I64 = std::integral_constant<int, 64>;
  K k = n == 32 ? (tmem ? pick(I32{}, std::true_type{}) : pick(I32{}, std::false_type{}))
                : (tmem ? pick(I64{}, std::true_type{}) : pick(I64{}, std::false_type{}));
  occupy(k);
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, kThreads, kDiagOccupy>>>(groups, 2, x.d.sums, x.d.spans); });
  std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads);
  CK(cudaMemcpy(got.data(), x.d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0;
  for (uint32_t w : got) wrong += w;
  r.check(counted(wrong, static_cast<long long>(S) * 128 * n * 4, "cells of the four accumulators (6,144 x each one's steps)"));
  r.add("cycles_per_step", "cycles a step an SM (the card's clock)", span_cycles(x, t, steps));
  r.member("steps", std::to_string(steps));
  write_result(x, r);
}

//: THE BF16 GRAM CASE: p = {fill (1: all 255, 0: the mixed pattern)}; one launch, no timing
inline void bf16_gram_case(Diag& x, const DiagCase& c) {
  const int fill = static_cast<int>(c.p[0]), S = x.d.sms;
  Result r;
  r.c = &c;
  occupy(bf16_gram);
  bf16_gram<<<S, kThreads, kDiagOccupy>>>(fill, x.scratch, x.err);
  CK(cudaDeviceSynchronize());
  CK(cudaGetLastError());
  r.check(dump_check(x, S, 0, 64,
                     [&](int l, int n) -> uint32_t {
                       long long sum = 0;
                       for (int k = 0; k < 16; ++k) sum += static_cast<long long>(gram_a(fill, l, k)) * gram_b(fill, n, k);
                       const float v = static_cast<float>(16 * sum);
                       uint32_t u;
                       std::memcpy(&u, &v, 4);
                       return u;
                     },
                     fill ? "words of the all-255 Gram (16,646,400 each)" : "words of the mixed Gram, bitwise its integer sum"));
  r.check(waits_check(x, S));
  write_result(x, r);
}

}  // namespace probes
