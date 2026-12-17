// probes/common/kinds.cuh -- ONE PIPE'S INSTRUCTIONS ALONE (docs/specs/floor/floor.md#the-probes): a timed loop of one KIND of
// warp instruction (an opcode: IADD3, LOP3, IMAD, POPC, SHFL, LDS, ...), nothing else in its trip but the loop's own counter,
// compare and branch. Each thread keeps C independent CHAINS, each a RING of three registers whose every step reads the other
// two (`ring_step`): three distinct inputs, so the assembler folds no two steps into one, and each step depends on the one
// before it, so a chain is serial and C chains are C in flight. A trip is kKindSteps steps of the kind, whatever C.
//
//   `issue_kinds(class)`: the kinds of an instruction class, 16 warps a CTA an SM, each swept over 2, 4, 8 chains: each kind's
//      best an `issue.kind` measure, and the best kind the class's `issue.<class>` row (one pipe's rate, as `issue.float` is)
//   `placed_kinds()`: a kind in a PLACEMENT (`issue.placed`): the warps of the CTA that issue it, the sub-cores they sit on
//      (warp % 4) and its chains, the rest of the CTA's warps waiting at the span's barrier: one warp's dependent chain (the
//      kind's latency, 1 / rate cycles a step), one warp alone with 1 to 8 chains, the memory instructions from 1, 4 and 16 warps
//   `issue_kinds(float_class | pack | ballot)`, `placed_floats()`: sm_100a's solve kinds (`float_kind`: a chain two registers and the
//      kind's two operands kernel words), each alone and in its placements, the FFMA and FMNMX+FFMA at 4, 8 and 12 warps
//   `beside_kinds()`: a lone warp's LOP3 rings beside k warps issuing LOP3 without end, on its sub-core or the others, it the
//      oldest or the youngest of its sub-core's warps (`issue.beside`)
//   `taken_branches()`: the LOP3 rings with a taken branch every E steps, warp-uniform or divergent-wrapped (`branch.taken`)
#pragma once
#include <array>
#include <cmath>
#include <cstring>
#include <string_view>

#include <cuda_fp16.h>

#include "core.cuh"
#include "descriptor.cuh"

namespace probes {

//: THE KINDS: each an opcode the SASS check holds the trip to (`kind_name`)
enum KindOp : int {
  kIadd3 = 0,
  kLop3,
  kShf,
  kImad,
  kImadWide,
  kSetpSel,
  kPopc,
  kFlo,
  kBrev,
  kShfl,
  kVote,
  kRedux,
  kLds,
  kSts,
  kStsLds,
  kFfma,
  kImadLop3,
  kI2fS32,
  kI2fS64,
  kI2fU64,
  kFmnmx,
  kFadd,
  kFmul,
  kMufuEx2,
  kMufuLg2,
  kFmnmxFfma,
  kEx2Ffma4,
  kFsetpVote,
  kLop3pVote,
  kHadd2,
  kHmul2,
  kHfma2,
  kHmnmx2,
  kHfma2Ffma,
  kHfma2x2Ffma,
  kF2fpPack,
  kHadd2F32,
  kFmnmx3,
  kSlowMix4,
  kSlowMix6,
  kKindOps
};

constexpr const char* kind_name(int op) {
  constexpr const char* names[] = {"IADD3", "LOP3", "SHF",  "IMAD", "IMAD.WIDE", "ISETP+SEL", "POPC",  "FLO", "BREV",
                                   "SHFL",  "VOTE", "REDUX", "LDS", "STS",       "STS+LDS",   "FFMA", "IMAD+LOP3",
                                   "I2FP.F32.S32", "I2F.S64", "I2F.U64", "FMNMX", "FADD", "FMUL", "MUFU.EX2", "MUFU.LG2",
                                   "FMNMX+FFMA", "MUFU.EX2+4FFMA", "FSETP+VOTE", "LOP3.P+VOTE", "HADD2+HFMA2", "HMUL2+HFMA2", "HFMA2",
                                   "HMNMX2", "HFMA2+FFMA", "2HFMA2+FFMA", "F2FP.F16.F32.PACK_AB", "HADD2.F32", "FMNMX3",
                                   "2FMNMX+FSETP+VOTE+4FFMA", "2FMNMX+FSETP+VOTE+2LOP3+6FFMA"};
  return names[op];
}

//: what a kind's step is, in words (a row's `probe`)
constexpr const char* kind_step(int op) {
  constexpr const char* words[] = {
      "a = a + b + c (add.u32 twice: one IADD3)",
      "a = a ^ (b & c) (lop3.b32 0x78)",
      "a = the high word of {a, b} << (c & 31) (shf.l.wrap.b32)",
      "a = a * b + c (mad.lo.u32: IMAD)",
      "a = lo(c) * hi(c) + b, 64-bit (mad.wide.u32, compiled IMAD.WIDE.U32 with no addend, IADD3 and IADD3.X or IMAD.X: 3 a step)",
      "a = a < b ? b : c (setp.lt.u32 and selp.b32: ISETP and SEL)",
      "a = popc(c)",
      "a = bfind(c), the highest set bit (FLO)",
      "a = brev(c)",
      "a = c of the lane xor 1 (shfl.sync.bfly)",
      "q = vote.any(q) on a predicate a chain (vote.sync.any.pred), each chain's predicate set from its register and read "
      "back once a trip (an ISETP and a SEL a chain a trip, counted)",
      "a = the warp's sum of c (redux.sync.add.u32: REDUX into a uniform register and its move to the lane's, 2 a step)",
      "a = ld.volatile.shared [a]: a pointer chase, each lane's 64 words of its own bank, the load to its use",
      "st.volatile.shared of the trip's index to the thread's own word, each a chain's word (no load: the stores alone)",
      "st.volatile.shared [a], a then a = ld.volatile.shared [a]: a store and the load of the same word, the load to its use",
      "x = x * 1 + 1 (fma.rn.f32)",
      "IMAD and LOP3 steps alternating in each ring (the class's two pipes, if they are two)",
      "a = the f32 of c read as an s32 (cvt.rn.f32.s32: I2FP.F32.S32)",
      "x.lo = the f32 of the register pair x read as an s64 (cvt.rn.f32.s64: I2F.S64 into the pair's own low word, its high "
      "word held)",
      "x.lo = the f32 of the register pair x read as a u64 (cvt.rn.f32.u64: I2F.U64 into the pair's own low word, its high "
      "word held)",
      "x = max(x, y) and x = min(x, z) alternating (max.f32, min.f32: FMNMX), y -100 and z 100 kernel words, x back at its seed",
      "x = x + y and x = x + z alternating (add.rn.f32: FADD), y 3 and z -3 kernel words, x back at its seed",
      "x = x * y (mul.rn.f32: FMUL), y -1 a kernel word, x back at its seed every second step",
      "x = ex2(-x) (ex2.approx.ftz.f32, the negation an operand modifier: MUFU.EX2 alone), x at its fixed point 0.6411857",
      "x = lg2(x) (lg2.approx.ftz.f32: MUFU.LG2 alone), x at its fixed point +inf (log2 of +inf), a non-finite operand",
      "x = max(x, y) (FMNMX) and x = x * 1 + 1 (FFMA) alternating in each chain (whether the two share a pipe)",
      "e = ex2(-e) (MUFU.EX2) then four f = f * 1 + 1 (FFMA) on a second register of the chain: 4 FFMA to 1 EX2, two "
      "independent streams (5 instructions a step; the FFMA's rate is 4/5 of the kind's)",
      "p = w read as an f32 > t (setp.gt.f32: FSETP), then w = the warp's ballot of p (vote.sync.ballot.b32: VOTE.ANY into a "
      "register), each lane's threshold t set so the ballot is the chain's constructed word, w at that word (2 a step)",
      "p = (w & m) != 0 (lop3.b32 with a predicate destination: LOP3.LUT P), then w = the warp's ballot of p (VOTE.ANY into "
      "a register), m a byte of the word a lane, w at its constructed word (2 a step)",
      "x = x + y and x = x + z alternating (add.rn.f16x2), y (3, -5) and z (-3, 5) kernel halves, x back at its seed: the "
      "assembler compiles every second add to HFMA2 (x * 1 + y) in every form tried (.rn, .ftz, one operand, a temporary), "
      "so no listing holds HADD2 alone: 48 HADD2 and 48 HFMA2 a trip",
      "x = x * y (mul.rn.f16x2), y (-1, -1) kernel halves, x back at its seed every second step: the assembler compiles every "
      "second multiply to HFMA2 (x * y + -0), so no listing holds HMUL2 alone: 48 HMUL2 and 48 HFMA2 a trip",
      "x = x * y + z (fma.rn.f16x2: HFMA2), y (-1, -1) and z (3, 5) kernel halves, x back at its seed every second step",
      "x = max(x, y) and x = min(x, z) alternating (max.f16x2, min.f16x2: HMNMX2), y (-100, -100) and z (100, 100), x back "
      "at its seed",
      "h = h * y + z (fma.rn.f16x2: HFMA2) and f = f * 1 + 1 (FFMA) alternating, one to one, h and f two registers of the "
      "chain",
      "h = h * y + z twice (HFMA2) then f = f * 1 + 1 (FFMA), two to one, h and f two registers of the chain",
      "x = {y, x} packed to an f16 pair (cvt.rn.f16x2.f32: F2FP.F16.F32.PACK_AB), its high half y's (2.0, a kernel word) and "
      "its low half x's: x at its fixed point, the f32 bits 0x40004002 (the conversion alone, no inverse)",
      "x = the f32 of x's high half read as an f16 (cvt.f32.f16: HADD2.F32), x at its fixed point 2.0 (the conversion alone, "
      "no inverse)",
      "x = max(x, y, z) (the three-input max.f32: FMNMX3, which the assembler also makes of two two-input maxes in a row), y "
      "-100 and z -50 kernel words, x back at its seed",
      "THE SLOW CLASS TOGETHER (the entmax stream's): x = max(x, y), x = min(x, z) (two FMNMX), p = x > t then x = the warp's "
      "ballot of p (FSETP, VOTE), and four f = f * 1 + 1 (FFMA), each chain four registers (x its constructed ballot word, t its "
      "lane's threshold, f, and g unused): 8 instructions a step, 4 of the slow class",
      "THE QUANTIZE SWEEP with its packing: the slow class's four (two FMNMX, FSETP, VOTE), g = g ^ (y & z) and g = g ^ (x & z) "
      "(two LOP3, the second reading the ballot), and six f = f * 1 + 1 (FFMA): 12 instructions a step"};
  return words[op];
}

//: the warp instructions a step of the kind compiles to, the SASS check's: ISETP and SEL; a store and its load; REDUX and the
//: move of its uniform result into the lane's register; the 64-bit multiply-add's IMAD.WIDE, IADD3 and IADD3.X (or IMAD.X:
//: the assembler splits the add off a sum the next step reads at once, `wide_step`)
__host__ __device__ constexpr int kind_per_step(int op) {
  return op == kSetpSel || op == kStsLds || op == kRedux || op == kFsetpVote || op == kLop3pVote ? 2
       : op == kImadWide                                                                        ? 3
       : op == kEx2Ffma4                                                                        ? 5
       : op == kSlowMix4                                                                        ? 8
       : op == kSlowMix6                                                                        ? 12
                                                                                                : 1;
}

//: A FLOAT KIND (sm_100a's solve and packed-half kinds): a chain two registers (`x`, and `u`: a mixed kind's second stream, a
//: ballot's threshold or byte mask), the kind's two operands the thread's words kKindWords - 2 and - 1 (`y`, `z`), read once
//: before the loop; a chain's step index decides an alternating kind's instruction
__host__ __device__ constexpr bool float_kind(int op) { return op >= kFmnmx && op <= kFmnmx3; }

//: A SLOW-CLASS MIX (`kSlowMix4`, `kSlowMix6`): a chain four registers (`x` the ballot's word, `u` its lane's threshold, `f` the
//: FFMA's, `g` the LOP3's), the kind's two operands the last two words, as a float kind's; a step the whole mix
__host__ __device__ constexpr bool mix_kind(int op) { return op == kSlowMix4 || op == kSlowMix6; }
//: the FFMA a mix's step holds
__host__ __device__ constexpr int mix_ffma(int op) { return op == kSlowMix4 ? 4 : 6; }

//: a 64-bit conversion's kind: a chain a register PAIR, each step converting the pair into its own low word, its high word
//: held (a ring of pairs converts each pair a step after another conversion of it, which the assembler finds and moves)
__host__ __device__ constexpr bool pair_kind(int op) { return op == kI2fS64 || op == kI2fU64; }

//: THE TRIP: kKindSteps steps of the kind a thread, whatever its chains (a ring kind's C rings x 3 registers x 32 / C rounds;
//: a register kind's C chains x 96 / C rounds); kKindTable words a lane of the pointer chase's table
constexpr int kKindSteps = 96, kKindTable = 64, kKindIters = 8192, kKindShort = 16;
//: the words a thread's state takes at most: 32 rings of 3 registers, 16 of 3 64-bit ones
constexpr int kKindWords = 96;

__host__ __device__ constexpr bool ring_kind(int op) {
  return op == kIadd3 || op == kLop3 || op == kShf || op == kImad || op == kSetpSel || op == kPopc || op == kFlo ||
         op == kBrev || op == kShfl || op == kRedux || op == kImadLop3 || op == kI2fS32;
}

//: a thread's words of state: a ring kind 3 a chain (a 64-bit one 6), a register kind 1
__host__ __device__ constexpr int kind_words(int op, int c) {
  return op == kImadWide ? 6 * c : mix_kind(op) ? 4 * c : pair_kind(op) || float_kind(op) ? 2 * c : ring_kind(op) ? 3 * c : c;
}

//: the kind's instructions a trip, and every instruction of its loop (the kind's, the vote's predicates set and read back,
//: and the loop's own counter, compare and branch; sm_80's 64-bit loop a fourth, under 0.4% of its trip, not counted): what
//: the SASS check holds
__host__ __device__ constexpr int kind_trip(int op) { return kKindSteps * kind_per_step(op); }
//: (the mixed float kinds' loops hold one more: a constant the assembler moves into a register a trip, held by the SASS check)
__host__ __device__ constexpr int kind_loop_instructions(int op, int c) {
  return kind_trip(op) + (op == kVote ? 2 * c : 0) + 3 +
         (op == kFmnmxFfma || op == kEx2Ffma4 || op == kHfma2Ffma || op == kHfma2x2Ffma || mix_kind(op) ? 1 : 0);
}

//: A RING'S STEP of kind OP: `a` from itself and the ring's two others, `b` the next and `c` the one before it (the step just
//: done): three distinct inputs, so no two steps fold; a one-input kind reads `c` alone. `odd`: the mixed kind's LOP3 steps
template <int OP>
__device__ __forceinline__ void ring_step(uint32_t& a, uint32_t b, uint32_t c, bool odd) {
  if constexpr (OP == kIadd3) {
    asm volatile("add.u32 %0, %0, %1;\n\tadd.u32 %0, %0, %2;" : "+r"(a) : "r"(b), "r"(c));
  } else if constexpr (OP == kLop3) {
    asm volatile("lop3.b32 %0, %0, %1, %2, 0x78;" : "+r"(a) : "r"(b), "r"(c));
  } else if constexpr (OP == kShf) {
    asm volatile("shf.l.wrap.b32 %0, %1, %0, %2;" : "+r"(a) : "r"(b), "r"(c));
  } else if constexpr (OP == kImad) {
    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(a) : "r"(b), "r"(c));
  } else if constexpr (OP == kSetpSel) {
    asm volatile("{\n\t.reg .pred p;\n\tsetp.lt.u32 p, %0, %1;\n\tselp.b32 %0, %1, %2, p;\n\t}" : "+r"(a) : "r"(b), "r"(c));
  } else if constexpr (OP == kPopc) {
    asm volatile("popc.b32 %0, %1;" : "=r"(a) : "r"(c));
  } else if constexpr (OP == kFlo) {
    asm volatile("bfind.u32 %0, %1;" : "=r"(a) : "r"(c));
  } else if constexpr (OP == kBrev) {
    asm volatile("brev.b32 %0, %1;" : "=r"(a) : "r"(c));
  } else if constexpr (OP == kShfl) {
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=r"(a) : "r"(c));
  } else if constexpr (OP == kRedux) {
#if __CUDA_ARCH__ >= 800
    asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(a) : "r"(c));
#endif
  } else if constexpr (OP == kI2fS32) {
    asm volatile("{\n\t.reg .f32 f;\n\tcvt.rn.f32.s32 f, %1;\n\tmov.b32 %0, f;\n\t}" : "=r"(a) : "r"(c));
  } else if constexpr (OP == kImadLop3) {
    if (odd)
      asm volatile("lop3.b32 %0, %0, %1, %2, 0x78;" : "+r"(a) : "r"(b), "r"(c));
    else
      asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(a) : "r"(b), "r"(c));
  }
}

//: a step of the 64-bit ring: a = lo(c) * hi(c) + b, the product of the step just done's two halves added to the one before
//: it. The assembler compiles a 64-bit multiply-add whose sum a later step reads as IMAD.WIDE with no addend, IADD3 and
//: IADD3.X (or IMAD.X), to have the low word sooner, in every form tried (the sum in place, an immediate multiplier, the
//: product the chain): the kind is the three, a measure alone, never its class's row
__device__ __forceinline__ void wide_step(uint64_t& a, uint64_t b, uint64_t c) {
  asm volatile("{\n\t.reg .u32 l, h;\n\tmov.b64 {l, h}, %2;\n\tmad.wide.u32 %0, l, h, %1;\n\t}" : "=l"(a) : "l"(b), "l"(c));
}

//: a step of a 64-bit conversion's chain: x.lo = the f32 of the pair x read as an s64 (or, U64, a u64), x.hi held: the
//: conversion's result is the pair's own low word, so no move joins it to the high one
template <bool U64>
__device__ __forceinline__ void convert_step(uint64_t& x) {
  if constexpr (U64)
    asm volatile("{\n\t.reg .f32 l;\n\t.reg .b32 lo, hi;\n\tcvt.rn.f32.u64 l, %0;\n\tmov.b64 {lo, hi}, %0;\n\t"
                 "mov.b32 lo, l;\n\tmov.b64 %0, {lo, hi};\n\t}" : "+l"(x));
  else
    asm volatile("{\n\t.reg .f32 l;\n\t.reg .b32 lo, hi;\n\tcvt.rn.f32.s64 l, %0;\n\tmov.b64 {lo, hi}, %0;\n\t"
                 "mov.b32 lo, l;\n\tmov.b64 %0, {lo, hi};\n\t}" : "+l"(x));
}

//: A SLOW-CLASS MIX'S STEP: the two FMNMX on x (its ballot word, an f32 in [0.5, 2): max with y -100 and min with z 100 hold
//: it), FSETP of x against its lane's threshold u and the ballot back into x (its constructed word), MIX6's two LOP3 on g (the
//: second reading the ballot: four inputs, which no LOP3 folds), and the FFMA on f
template <int OP>
__device__ __forceinline__ void mix_step(uint32_t& x, uint32_t u, float& f, uint32_t& g, uint32_t y, uint32_t z) {
  float a = __uint_as_float(x);
  asm volatile("max.f32 %0, %0, %1;" : "+f"(a) : "f"(__uint_as_float(y)));
  asm volatile("min.f32 %0, %0, %1;" : "+f"(a) : "f"(__uint_as_float(z)));
  x = __float_as_uint(a);
  asm volatile("{\n\t.reg .pred p;\n\t.reg .f32 w, t;\n\tmov.b32 w, %0;\n\tmov.b32 t, %1;\n\tsetp.gt.f32 p, w, t;\n\t"
               "vote.sync.ballot.b32 %0, p, 0xffffffff;\n\t}" : "+r"(x) : "r"(u));
  if constexpr (OP == kSlowMix6) {
    asm volatile("lop3.b32 %0, %0, %1, %2, 0x78;" : "+r"(g) : "r"(y), "r"(z));
    asm volatile("lop3.b32 %0, %0, %1, %2, 0x78;" : "+r"(g) : "r"(x), "r"(z));
  }
#pragma unroll
  for (int i = 0; i < mix_ffma(OP); ++i) asm volatile("fma.rn.f32 %0, %0, 0f3F800000, 0f3F800000;" : "+f"(f));
}

//: A FLOAT KIND'S STEP, the chain's `s`-th of its trip (an unrolled index: an alternating kind's choice is the assembler's
//: constant): `x` the chain's register, `u` its second (a mixed kind's other stream, a ballot's threshold or byte mask), `y` and
//: `z` the kind's operands (kernel words, so the assembler folds none of them away)
template <int OP>
__device__ __forceinline__ void float_step(uint32_t& x, uint32_t& u, uint32_t y, uint32_t z, int s) {
  float a = __uint_as_float(x), b = __uint_as_float(u);
  const float fy = __uint_as_float(y), fz = __uint_as_float(z);
  if constexpr (OP == kFmnmx) {
    if (s & 1) asm volatile("min.f32 %0, %0, %1;" : "+f"(a) : "f"(fz));
    else asm volatile("max.f32 %0, %0, %1;" : "+f"(a) : "f"(fy));
  } else if constexpr (OP == kFmnmx3) {
    asm volatile("max.f32 %0, %0, %1, %2;" : "+f"(a) : "f"(fy), "f"(fz));
  } else if constexpr (OP == kFadd) {
    asm volatile("add.rn.f32 %0, %0, %1;" : "+f"(a) : "f"((s & 1) ? fz : fy));
  } else if constexpr (OP == kFmul) {
    asm volatile("mul.rn.f32 %0, %0, %1;" : "+f"(a) : "f"(fy));
  } else if constexpr (OP == kMufuEx2) {
    asm volatile("{\n\t.reg .f32 n;\n\tneg.f32 n, %0;\n\tex2.approx.ftz.f32 %0, n;\n\t}" : "+f"(a));
  } else if constexpr (OP == kMufuLg2) {
    asm volatile("lg2.approx.ftz.f32 %0, %0;" : "+f"(a));
  } else if constexpr (OP == kFmnmxFfma) {
    if (s & 1) asm volatile("fma.rn.f32 %0, %0, 0f3F800000, 0f3F800000;" : "+f"(a));
    else asm volatile("max.f32 %0, %0, %1;" : "+f"(a) : "f"(fy));
  } else if constexpr (OP == kEx2Ffma4) {
    asm volatile("{\n\t.reg .f32 n;\n\tneg.f32 n, %0;\n\tex2.approx.ftz.f32 %0, n;\n\t}" : "+f"(a));
    asm volatile("fma.rn.f32 %0, %0, 0f3F800000, 0f3F800000;\n\tfma.rn.f32 %0, %0, 0f3F800000, 0f3F800000;\n\t"
                 "fma.rn.f32 %0, %0, 0f3F800000, 0f3F800000;\n\tfma.rn.f32 %0, %0, 0f3F800000, 0f3F800000;" : "+f"(b));
  } else if constexpr (OP == kFsetpVote) {
    asm volatile("{\n\t.reg .pred p;\n\t.reg .f32 w, t;\n\tmov.b32 w, %0;\n\tmov.b32 t, %1;\n\tsetp.gt.f32 p, w, t;\n\t"
                 "vote.sync.ballot.b32 %0, p, 0xffffffff;\n\t}" : "+r"(x) : "r"(u));
    return;
  } else if constexpr (OP == kLop3pVote) {
    asm volatile("{\n\t.reg .pred p;\n\t.reg .b32 d;\n\tlop3.or.b32 d|p, %0, %1, 0, 0xc0, 0;\n\t"
                 "vote.sync.ballot.b32 %0, p, 0xffffffff;\n\t}" : "+r"(x) : "r"(u));
    return;
  } else if constexpr (OP == kHadd2) {
    asm volatile("add.rn.f16x2 %0, %0, %1;" : "+r"(x) : "r"((s & 1) ? z : y));
    return;
  } else if constexpr (OP == kHmul2) {
    asm volatile("mul.rn.f16x2 %0, %0, %1;" : "+r"(x) : "r"(y));
    return;
  } else if constexpr (OP == kHfma2) {
    asm volatile("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(x) : "r"(y), "r"(z));
    return;
  } else if constexpr (OP == kHmnmx2) {
    if (s & 1) asm volatile("min.f16x2 %0, %0, %1;" : "+r"(x) : "r"(z));
    else asm volatile("max.f16x2 %0, %0, %1;" : "+r"(x) : "r"(y));
    return;
  } else if constexpr (OP == kHfma2Ffma || OP == kHfma2x2Ffma) {
    if ((OP == kHfma2Ffma && (s & 1)) || (OP == kHfma2x2Ffma && s % 3 == 2))
      asm volatile("fma.rn.f32 %0, %0, 0f3F800000, 0f3F800000;" : "+f"(b));
    else
      asm volatile("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(x) : "r"(y), "r"(z));
    u = __float_as_uint(b);
    return;
  } else if constexpr (OP == kF2fpPack) {
    asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(x) : "f"(fy), "f"(a));
    return;
  } else if constexpr (OP == kHadd2F32) {
    asm volatile("{\n\t.reg .b16 l, h;\n\t.reg .f32 f;\n\tmov.b32 {l, h}, %0;\n\tcvt.f32.f16 f, h;\n\tmov.b32 %0, f;\n\t}"
                 : "+r"(x));
    return;
  }
  x = __float_as_uint(a);
  u = __float_as_uint(b);
}

#define PROBES_R2(s) s s
#define PROBES_R3(s) s s s
#define PROBES_R4(s) PROBES_R2(s) PROBES_R2(s)
#define PROBES_R8(s) PROBES_R4(s) PROBES_R4(s)
#define PROBES_R16(s) PROBES_R8(s) PROBES_R8(s)
#define PROBES_R32(s) PROBES_R16(s) PROBES_R16(s)
#define PROBES_VOTE(n) "vote.sync.any.pred q" #n ", q" #n ", 0xffffffff;\n\t"

//: A VOTE TRIP: C predicates, each set from its chain's register, kKindSteps vote.any steps, each into the predicate it read,
//: and read back: one asm, so the predicates stay predicates (a predicate cannot cross two)
template <int C>
__device__ __forceinline__ void vote_trip(uint32_t (&x)[C]) {
  if constexpr (C == 1) {
    asm volatile("{\n\t.reg .pred q0;\n\tsetp.ne.u32 q0, %0, 0;\n\t" PROBES_R32(PROBES_R3(PROBES_VOTE(0)))
                 "selp.u32 %0, 1, 0, q0;\n\t}"
                 : "+r"(x[0]));
  } else if constexpr (C == 2) {
    asm volatile("{\n\t.reg .pred q0, q1;\n\tsetp.ne.u32 q0, %0, 0;\n\tsetp.ne.u32 q1, %1, 0;\n\t" PROBES_R16(
                     PROBES_R3(PROBES_VOTE(0) PROBES_VOTE(1))) "selp.u32 %0, 1, 0, q0;\n\tselp.u32 %1, 1, 0, q1;\n\t}"
                 : "+r"(x[0]), "+r"(x[1]));
  } else if constexpr (C == 4) {
    asm volatile("{\n\t.reg .pred q0, q1, q2, q3;\n\tsetp.ne.u32 q0, %0, 0;\n\tsetp.ne.u32 q1, %1, 0;\n\tsetp.ne.u32 q2, %2, "
                 "0;\n\tsetp.ne.u32 q3, %3, 0;\n\t" PROBES_R8(PROBES_R3(PROBES_VOTE(0) PROBES_VOTE(1) PROBES_VOTE(2)
                                                                       PROBES_VOTE(3))) "selp.u32 %0, 1, 0, q0;\n\tselp.u32 %1, "
                                                                                        "1, 0, q1;\n\tselp.u32 %2, 1, 0, "
                                                                                        "q2;\n\tselp.u32 %3, 1, 0, q3;\n\t}"
                 : "+r"(x[0]), "+r"(x[1]), "+r"(x[2]), "+r"(x[3]));
  }
}

//: THE KIND'S LOOP: the warps of `active` (a bit a warp of the CTA's 16) run `iters` trips of kind OP with C chains a thread,
//: the others wait at the span's barrier (they issue nothing); every thread's state in and out (`kind_words` words, each
//: 32-bit; a 64-bit register two). The pointer chase's table, and the stores' words, are the CTA's shared memory; a shared
//: address out is its offset from the table's base
template <int OP, int C>
__global__ void __launch_bounds__(kThreads, 1) kind_loop(int iters, uint32_t active, const uint32_t* init, uint32_t* out, Span* s) {
  constexpr int kTable = OP == kLds ? kKindTable * 32 : OP == kSts || OP == kStsLds ? 16 * 8 * 32 : 1;
  __shared__ uint32_t tab[kTable];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const uint32_t* in = init + threadIdx.x * kKindWords;
  uint32_t* o = out + (blockIdx.x * kThreads + threadIdx.x) * kKindWords;
  const uint32_t base = shared_address(tab);
  if constexpr (OP == kLds)
    for (int i = threadIdx.x; i < kTable; i += kThreads)
      tab[i] = base + 4u * ((i / 32 + 1) % kKindTable * 32 + i % 32);
  span_begin(s);
  //: the warp's choice by a vote, so the assembler knows it uniform (a warp-wide shuffle, vote or reduction under a branch it
  //: cannot prove uniform is compiled twice, a converged form and a fallback)
  if (__all_sync(0xffffffffu, (active >> warp) & 1)) {
    if constexpr (ring_kind(OP)) {
      uint32_t x[C][3];
#pragma unroll
      for (int j = 0; j < C; ++j)
#pragma unroll
        for (int k = 0; k < 3; ++k) x[j][k] = in[3 * j + k];
#pragma unroll 1
      for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int r = 0; r < kKindSteps / (3 * C); ++r)
#pragma unroll
          for (int k = 0; k < 3; ++k)
#pragma unroll
            for (int j = 0; j < C; ++j) ring_step<OP>(x[j][k], x[j][(k + 1) % 3], x[j][(k + 2) % 3], (r * 3 + k + j) & 1);
      }
#pragma unroll
      for (int j = 0; j < C; ++j)
#pragma unroll
        for (int k = 0; k < 3; ++k) o[3 * j + k] = x[j][k];
    } else if constexpr (pair_kind(OP)) {
      uint64_t x[C];
#pragma unroll
      for (int j = 0; j < C; ++j) x[j] = in[2 * j] | static_cast<uint64_t>(in[2 * j + 1]) << 32;
#pragma unroll 1
      for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int r = 0; r < kKindSteps / C; ++r)
#pragma unroll
          for (int j = 0; j < C; ++j) convert_step<OP == kI2fU64>(x[j]);
      }
#pragma unroll
      for (int j = 0; j < C; ++j) {
        o[2 * j] = static_cast<uint32_t>(x[j]);
        o[2 * j + 1] = static_cast<uint32_t>(x[j] >> 32);
      }
    } else if constexpr (mix_kind(OP)) {
#if __CUDA_ARCH__ >= 1000
      uint32_t x[C], u[C], g[C];
      float f[C];
      const uint32_t y = in[kKindWords - 2], z = in[kKindWords - 1];
#pragma unroll
      for (int j = 0; j < C; ++j) {
        x[j] = in[4 * j];
        u[j] = in[4 * j + 1];
        f[j] = __uint_as_float(in[4 * j + 2]);
        g[j] = in[4 * j + 3];
      }
#pragma unroll 1
      for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int r = 0; r < kKindSteps / C; ++r)
#pragma unroll
          for (int j = 0; j < C; ++j) mix_step<OP>(x[j], u[j], f[j], g[j], y, z);
      }
#pragma unroll
      for (int j = 0; j < C; ++j) {
        o[4 * j] = x[j];
        o[4 * j + 1] = u[j];
        o[4 * j + 2] = __float_as_uint(f[j]);
        o[4 * j + 3] = g[j];
      }
#endif
    } else if constexpr (float_kind(OP)) {
      //: sm_100a's kinds alone (a descriptor before it measures none of them: its kernels are empty)
#if __CUDA_ARCH__ >= 1000
      uint32_t x[C], u[C];
      const uint32_t y = in[kKindWords - 2], z = in[kKindWords - 1];
#pragma unroll
      for (int j = 0; j < C; ++j) {
        x[j] = in[2 * j];
        u[j] = in[2 * j + 1];
      }
#pragma unroll 1
      for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int r = 0; r < kKindSteps / C; ++r)
#pragma unroll
          for (int j = 0; j < C; ++j) float_step<OP>(x[j], u[j], y, z, r);
      }
#pragma unroll
      for (int j = 0; j < C; ++j) {
        o[2 * j] = x[j];
        o[2 * j + 1] = u[j];
      }
#endif
    } else if constexpr (OP == kImadWide) {
      uint64_t x[C][3];
#pragma unroll
      for (int j = 0; j < C; ++j)
#pragma unroll
        for (int k = 0; k < 3; ++k) x[j][k] = in[6 * j + 2 * k] | static_cast<uint64_t>(in[6 * j + 2 * k + 1]) << 32;
#pragma unroll 1
      for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int r = 0; r < kKindSteps / (3 * C); ++r)
#pragma unroll
          for (int k = 0; k < 3; ++k)
#pragma unroll
            for (int j = 0; j < C; ++j) wide_step(x[j][k], x[j][(k + 1) % 3], x[j][(k + 2) % 3]);
      }
#pragma unroll
      for (int j = 0; j < C; ++j)
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          o[6 * j + 2 * k] = static_cast<uint32_t>(x[j][k]);
          o[6 * j + 2 * k + 1] = static_cast<uint32_t>(x[j][k] >> 32);
        }
    } else if constexpr (OP == kVote) {
      uint32_t x[C];
#pragma unroll
      for (int j = 0; j < C; ++j) x[j] = in[j];
#pragma unroll 1
      for (int it = 0; it < iters; ++it) vote_trip<C>(x);
#pragma unroll
      for (int j = 0; j < C; ++j) o[j] = x[j];
    } else if constexpr (OP == kFfma) {
      float x[C];
#pragma unroll
      for (int j = 0; j < C; ++j) x[j] = static_cast<float>(in[j] & 0xff);
#pragma unroll 1
      for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int r = 0; r < kKindSteps / C; ++r)
#pragma unroll
          for (int j = 0; j < C; ++j) asm volatile("fma.rn.f32 %0, %0, 0f3F800000, 0f3F800000;" : "+f"(x[j]));
      }
#pragma unroll
      for (int j = 0; j < C; ++j) o[j] = __float_as_uint(x[j]);
    } else if constexpr (OP == kLds) {
      uint32_t x[C];
#pragma unroll
      for (int j = 0; j < C; ++j) x[j] = base + 4u * (j * (kKindTable / 8) * 32 + lane);
#pragma unroll 1
      for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int r = 0; r < kKindSteps / C; ++r)
#pragma unroll
          for (int j = 0; j < C; ++j) asm volatile("ld.volatile.shared.u32 %0, [%0];" : "+r"(x[j])::"memory");
      }
#pragma unroll
      for (int j = 0; j < C; ++j) o[j] = x[j] - base;
    } else if constexpr (OP == kSts || OP == kStsLds) {
      uint32_t x[C];
#pragma unroll
      for (int j = 0; j < C; ++j) x[j] = base + 4u * ((warp * 8 + j) * 32 + lane);
#pragma unroll 1
      for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int r = 0; r < kKindSteps / C; ++r)
#pragma unroll
          for (int j = 0; j < C; ++j) {
            if constexpr (OP == kSts)
              asm volatile("st.volatile.shared.u32 [%0], %1;" ::"r"(x[j]), "r"(it) : "memory");
            else
              asm volatile("st.volatile.shared.u32 [%0], %0;\n\tld.volatile.shared.u32 %0, [%0];" : "+r"(x[j])::"memory");
          }
      }
#pragma unroll
      for (int j = 0; j < C; ++j) o[j] = OP == kSts ? tab[(warp * 8 + j) * 32 + lane] : x[j] - base;
    }
  }
  span_end(s);
}

//: A HOST WARP of kind OP: its 32 lanes' state, `kind_words` words a lane, stepped as the loop steps it
struct HostWarp {
  std::vector<std::array<uint32_t, kKindWords>> lane = std::vector<std::array<uint32_t, kKindWords>>(32);
};

inline uint32_t host_bits(uint32_t x) {
  uint32_t r = 0;
  for (int i = 0; i < 32; ++i) r |= ((x >> i) & 1u) << (31 - i);
  return r;
}

inline uint32_t host_flo(uint32_t x) {
  if (!x) return 0xffffffffu;
  int i = 31;
  while (!(x >> i)) --i;
  return static_cast<uint32_t>(i);
}

//: one ring step for every lane: a (lane l's word `a`) from b and c, as `ring_step<OP>` computes it
inline void host_ring_step(int op, HostWarp& w, int a, int b, int c, bool odd) {
  uint32_t sum = 0;
  if (op == kRedux)
    for (int l = 0; l < 32; ++l) sum += w.lane[l][c];
  std::array<uint32_t, 32> cs;
  for (int l = 0; l < 32; ++l) cs[l] = w.lane[l][c];
  for (int l = 0; l < 32; ++l) {
    uint32_t& x = w.lane[l][a];
    const uint32_t y = w.lane[l][b], z = w.lane[l][c];
    const int n = z & 31;
    switch (odd && op == kImadLop3 ? kLop3 : op == kImadLop3 ? kImad : op) {
      case kIadd3: x = x + y + z; break;
      case kLop3: x = x ^ (y & z); break;
      case kShf: x = n ? (x << n) | (y >> (32 - n)) : x; break;
      case kImad: x = x * y + z; break;
      case kSetpSel: x = x < y ? y : z; break;
      case kPopc: x = static_cast<uint32_t>(__builtin_popcount(z)); break;
      case kFlo: x = host_flo(z); break;
      case kBrev: x = host_bits(z); break;
      case kShfl: x = cs[l ^ 1]; break;
      case kRedux: x = sum; break;
      case kI2fS32: {
        const float f = static_cast<float>(static_cast<int32_t>(z));
        std::memcpy(&x, &f, 4);
        break;
      }
    }
  }
}

//: TRIPS trips of kind OP with C chains on a host warp, as `kind_loop` runs them
template <int OP, int C>
void host_trips(HostWarp& w, long long trips) {
  for (long long t = 0; t < trips; ++t) {
    if constexpr (ring_kind(OP)) {
      for (int r = 0; r < kKindSteps / (3 * C); ++r)
        for (int k = 0; k < 3; ++k)
          for (int j = 0; j < C; ++j) host_ring_step(OP, w, 3 * j + k, 3 * j + (k + 1) % 3, 3 * j + (k + 2) % 3, (r * 3 + k + j) & 1);
    } else if constexpr (pair_kind(OP)) {
      //: a pair's conversion to an f32's bits, rounded to nearest as the instruction's .rn (the host's own rounding)
      for (auto& v : w.lane)
        for (int r = 0; r < kKindSteps / C; ++r)
          for (int j = 0; j < C; ++j) {
            const uint64_t p = v[2 * j] | static_cast<uint64_t>(v[2 * j + 1]) << 32;
            const float f = OP == kI2fU64 ? static_cast<float>(p) : static_cast<float>(static_cast<int64_t>(p));
            std::memcpy(&v[2 * j], &f, 4);
          }
    } else if constexpr (OP == kImadWide) {
      for (auto& v : w.lane)
        for (int r = 0; r < kKindSteps / (3 * C); ++r)
          for (int k = 0; k < 3; ++k)
            for (int j = 0; j < C; ++j) {
              const auto word = [&](int i) { return v[6 * j + 2 * i] | static_cast<uint64_t>(v[6 * j + 2 * i + 1]) << 32; };
              const uint64_t c = word((k + 2) % 3);
              const uint64_t got = static_cast<uint64_t>(static_cast<uint32_t>(c)) * static_cast<uint32_t>(c >> 32) + word((k + 1) % 3);
              v[6 * j + 2 * k] = static_cast<uint32_t>(got);
              v[6 * j + 2 * k + 1] = static_cast<uint32_t>(got >> 32);
            }
    } else if constexpr (OP == kVote) {
      for (int j = 0; j < C; ++j) {
        bool any = false;
        for (auto& v : w.lane) any = any || v[j] != 0;
        for (auto& v : w.lane) v[j] = any ? 1 : 0;
      }
    }
  }
}

inline uint32_t kind_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

inline float kind_float(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

//: an f16 pair of two small integers (exact in f16), the low half first
inline uint32_t host_halves(int lo, int hi) {
  return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(static_cast<float>(lo)))) |
         static_cast<uint32_t>(__half_as_ushort(__float2half_rn(static_cast<float>(hi)))) << 16;
}

//: x = 2^-x's fixed point (MUFU.EX2's chains converge to it within the approximation's error)
constexpr float kEx2Fixed = 0.641185744f;

//: a ballot chain's constructed word: lanes 24 to 29 always set (an f32 in [0.5, 1) read as a float), the rest by the chain
inline uint32_t ballot_word(int j) { return 0x3F000000u | ((0x5A5A5Au ^ (static_cast<uint32_t>(j) * 0x2468ACu)) & 0x00FFFFFFu); }

//: A FLOAT KIND's state: chain j's `x` (word 2j) and `u` (2j + 1), and the kind's operands `y` and `z` (the last two words).
//: The values are small integers (exact in f32 and f16), a fixed point or a constructed ballot word: every chain's end is known
//: exactly (`float_want`)
inline std::array<uint32_t, kKindWords> float_init(int op, int thread) {
  std::array<uint32_t, kKindWords> v{};
  const int lane = thread % 32;
  for (int j = 0; j < (kKindWords - 2) / 2; ++j) {
    uint32_t x = kind_bits(static_cast<float>(1 + (thread + 3 * j) % 64)), u = kind_bits(static_cast<float>((thread + j) % 64));
    if (op == kMufuEx2 || op == kEx2Ffma4) x = kind_bits(0.5f + 0.01f * static_cast<float>(j % 8));
    if (op == kMufuLg2) x = 0x7F800000u;
    if (op == kFsetpVote) {
      x = ballot_word(j);
      u = kind_bits(((x >> lane) & 1) ? kind_float(x) - 0.25f : kind_float(x) + 0.25f);
    }
    if (op == kLop3pVote) {
      x = (j & 1) ? 0xFF00FF00u : 0x00FF00FFu;
      u = 0xFFu << (8 * (lane / 8));
    }
    if (op == kHadd2 || op == kHmul2 || op == kHfma2 || op == kHmnmx2 || op == kHfma2Ffma || op == kHfma2x2Ffma)
      x = host_halves(1 + (thread + j) % 16, -(1 + (thread + 2 * j) % 16));
    if (op == kF2fpPack) x = 0x40004002u;
    if (op == kHadd2F32) x = 0x40000000u;
    v[2 * j] = x;
    v[2 * j + 1] = u;
  }
  uint32_t y = 0, z = 0;
  switch (op) {
    case kFmnmx: y = kind_bits(-100.0f), z = kind_bits(100.0f); break;
    case kFmnmx3: y = kind_bits(-100.0f), z = kind_bits(-50.0f); break;
    case kFadd: y = kind_bits(3.0f), z = kind_bits(-3.0f); break;
    case kFmul: y = kind_bits(-1.0f); break;
    case kFmnmxFfma: y = kind_bits(-1000.0f); break;
    case kHadd2: y = host_halves(3, -5), z = host_halves(-3, 5); break;
    case kHmul2: y = host_halves(-1, -1); break;
    case kHfma2:
    case kHfma2Ffma:
    case kHfma2x2Ffma: y = host_halves(-1, -1), z = host_halves(3, 5); break;
    case kHmnmx2: y = host_halves(-100, -100), z = host_halves(100, 100); break;
    case kF2fpPack: y = kind_bits(2.0f); break;
    default: break;
  }
  v[kKindWords - 2] = y;
  v[kKindWords - 1] = z;
  return v;
}

//: A SLOW-CLASS MIX's state: chain j's x (its ballot word), u (its lane's threshold: the word's bit set where x > u), f (a small
//: integer) and g (a word), words 4j to 4j + 3; y -100 and z 100 (the last two words)
inline std::array<uint32_t, kKindWords> mix_init(int thread) {
  std::array<uint32_t, kKindWords> v{};
  const int lane = thread % 32;
  for (int j = 0; j < (kKindWords - 2) / 4; ++j) {
    const uint32_t x = ballot_word(j);
    v[4 * j] = x;
    v[4 * j + 1] = kind_bits(((x >> lane) & 1) ? kind_float(x) - 0.25f : kind_float(x) + 0.25f);
    v[4 * j + 2] = kind_bits(static_cast<float>(1 + (thread + 3 * j) % 64));
    v[4 * j + 3] = word_of(static_cast<uint64_t>(thread) * 64 + j);
  }
  v[kKindWords - 2] = kind_bits(-100.0f);
  v[kKindWords - 1] = kind_bits(100.0f);
  return v;
}

//: a mix's word `i` after `trips` trips with C chains: x and u as they began, f its FFMA count's sum, g (MIX6) xored with
//: (y & z) ^ (x & z) every step
template <int OP, int C>
uint32_t mix_want(int i, const std::array<uint32_t, kKindWords>& init, long long trips) {
  const long long steps = trips * (kKindSteps / C);
  if (i % 4 == 2) return kind_bits(kind_float(init[i]) + static_cast<float>(mix_ffma(OP) * steps));
  if (i % 4 == 3 && OP == kSlowMix6 && (steps & 1)) {
    const uint32_t y = init[kKindWords - 2], z = init[kKindWords - 1], x = init[i - 3];
    return init[i] ^ (y & z) ^ (x & z);
  }
  return init[i];
}

//: a float kind's word `i` after `trips` trips with C chains, from its initial `init`: back at its seed (the alternating and
//: sign-flipping kinds after their even steps, the fixed points, the ballots' constructed words), or its FFMA count's sum
template <int OP, int C>
uint32_t float_want(int i, uint32_t init, long long trips) {
  const long long steps = trips * (kKindSteps / C);
  if (i % 2 == 0) {
    if (OP == kMufuEx2 || OP == kEx2Ffma4) return kind_bits(kEx2Fixed);
    if (OP == kFmnmxFfma) return kind_bits(kind_float(init) + static_cast<float>(steps / 2));
    return init;
  }
  if (OP == kEx2Ffma4) return kind_bits(kind_float(init) + static_cast<float>(4 * steps));
  if (OP == kHfma2Ffma) return kind_bits(kind_float(init) + static_cast<float>(steps / 2));
  if (OP == kHfma2x2Ffma) return kind_bits(kind_float(init) + static_cast<float>(steps / 3));
  return init;
}

//: the state a thread's kind starts from: the table's words, a thread its own (`word_of`), never 0 (a vote's chains start
//: some lanes 0: lane 0 alone set, every lane set, or none, by chain)
inline std::array<uint32_t, kKindWords> kind_init(int op, int thread) {
  if (float_kind(op)) return float_init(op, thread);
  if (mix_kind(op)) return mix_init(thread);
  std::array<uint32_t, kKindWords> v{};
  for (int i = 0; i < kKindWords; ++i) v[i] = word_of(static_cast<uint64_t>(thread) * kKindWords + i) | 1u;
  if (op == kVote)
    for (int j = 0; j < kKindWords; ++j) v[j] = j % 3 == 0 ? (thread % 32 == 0) : j % 3 == 1 ? 1u : 0u;
  return v;
}

//: THE KINDS' BENCH, made once a program: every thread's initial state, and the outputs
struct KindBench {
  uint32_t *init = nullptr, *out = nullptr;
  int* trips = nullptr;
  explicit KindBench(const Device& d) {
    CK(cudaMalloc(&init, 1024 * kKindWords * 4));
    CK(cudaMalloc(&out, static_cast<size_t>(d.sms) * 1024 * kKindWords * 4));
    CK(cudaMalloc(&trips, d.sms * 32 * sizeof(int)));
  }
  void load(int op) const {
    std::vector<uint32_t> h(1024 * kKindWords);
    for (int t = 0; t < 1024; ++t) {
      const auto v = kind_init(op, t);
      std::memcpy(&h[t * kKindWords], v.data(), sizeof v);
    }
    CK(cudaMemcpy(init, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
  }
};

inline KindBench& kind_bench(const Device& d) {
  static KindBench bench(d);
  return bench;
}

//: what a thread of kind OP with C chains holds after `trips` trips, against the launch's every CTA: the register kinds'
//: closed forms (the chase's slot, the stores' last index, the float's count), a ring kind's simulated warp (`host_trips`)
template <int OP, int C>
long long kind_wrong(const std::vector<uint32_t>& got, int ctas, int warp, long long trips, long long& checked) {
  HostWarp w;
  for (int l = 0; l < 32; ++l) w.lane[l] = kind_init(OP, warp * 32 + l);
  constexpr bool simulated = ring_kind(OP) || OP == kImadWide || pair_kind(OP) || OP == kVote;
  if constexpr (simulated) host_trips<OP, C>(w, trips);
  long long wrong = 0;
  for (int b = 0; b < ctas; ++b)
    for (int l = 0; l < 32; ++l)
      for (int i = 0; i < kind_words(OP, C); ++i) {
        uint32_t want = w.lane[l][i];
        const int j = i, lane = l;
        if constexpr (OP == kFfma) {
          const float f = static_cast<float>((w.lane[l][j] & 0xff) + trips * (kKindSteps / C));
          std::memcpy(&want, &f, 4);
        }
        if constexpr (OP == kLds) want = 4u * (((j * (kKindTable / 8)) + trips * (kKindSteps / C)) % kKindTable * 32 + lane);
        if constexpr (OP == kStsLds) want = 4u * ((warp * 8 + j) * 32 + lane);
        if constexpr (OP == kSts) want = static_cast<uint32_t>(trips - 1);
        if constexpr (float_kind(OP)) want = float_want<OP, C>(i, w.lane[l][i], trips);
        if constexpr (mix_kind(OP)) want = mix_want<OP, C>(i, w.lane[l], trips);
        const uint32_t g = got[(static_cast<size_t>(b) * kThreads + warp * 32 + l) * kKindWords + i];
        //: the approximate exponential's chains: within 1e-6 of its fixed point
        if (float_kind(OP) && (OP == kMufuEx2 || OP == kEx2Ffma4) && i % 2 == 0)
          wrong += !(std::fabs(kind_float(g) - kEx2Fixed) <= 1e-6f);
        else
          wrong += g != want;
        ++checked;
      }
  return wrong;
}

inline std::string counted_text(long long wrong, long long checked) { return counted(wrong, checked, "threads' words"); }

//: AN UNSWEPT MEASURE's one count (`count`: its chains, its batch), written as its sweep, as a chain's row is (`chained`): the
//: clock its launch ran at, NVML's and the counter's, its evidence in the recording
inline std::optional<Row> single(std::optional<Row> r, int count) { return one_count<Row>(std::move(r), count); }

inline int kind_warps(uint32_t active) { return __builtin_popcount(active); }

//: THE TIMED LAUNCH OF A KIND: `kind_loop<OP, C>` on the warps of `active`, its work the kind's steps a trip (`counted`:
//: every instruction of the loop, the loop's own too) x the trips x the warps x the SMs; checked exactly: every
//: active warp of every CTA after a short launch (kKindShort trips), and the first active warp of every CTA after the timed
//: launch's
template <int OP, int C>
std::optional<Row> kind_measured(Device& d, Row head, uint32_t active, bool counted) {
  const int S = d.sms;
  const KindBench& b = kind_bench(d);
  b.load(OP);
  const int trip = counted ? kind_loop_instructions(OP, C) : kKindSteps;
  return measure(d, S, static_cast<double>(trip) * kKindIters * kind_warps(active) * S, head,
                 [&] { kind_loop<OP, C><<<S, kThreads>>>(kKindIters, active, b.init, b.out, d.spans); },
                 [&] {
                   std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads * kKindWords);
                   long long wrong = 0, checked = 0;
                   CK(cudaMemcpy(got.data(), b.out, got.size() * 4, cudaMemcpyDeviceToHost));
                   const int first = __builtin_ctz(active);
                   wrong += kind_wrong<OP, C>(got, S, first, kKindIters, checked);
                   kind_loop<OP, C><<<S, kThreads>>>(kKindShort, active, b.init, b.out, d.spans);
                   CK(cudaDeviceSynchronize());
                   CK(cudaMemcpy(got.data(), b.out, got.size() * 4, cudaMemcpyDeviceToHost));
                   for (int w = 0; w < 16; ++w)
                     if ((active >> w) & 1) wrong += kind_wrong<OP, C>(got, S, w, kKindShort, checked);
                   return counted_text(wrong, checked);
                 });
}

//: AN INSTRUCTION CLASS's kinds (`issue_kinds`): the checker's class (`warpline.checker.model.INSTRUCTION_CLASSES`, as a
//: manifest spells it) and the kinds of it the probe measures, each one pipe's or unit's
enum class KindClass : int {
  integer_address,
  select_compare,
  shuffle,
  shared_load,
  shared_store,
  other,
  conversion_unit,
  float_class,
  pack,
  ballot
};

constexpr const char* class_name(KindClass k) {
  return k == KindClass::integer_address ? "integer_address"
       : k == KindClass::select_compare  ? "select_compare"
       : k == KindClass::shuffle         ? "shuffle"
       : k == KindClass::shared_load     ? "shared_load"
       : k == KindClass::shared_store    ? "shared_store"
       : k == KindClass::conversion_unit ? "conversion_unit"
       : k == KindClass::float_class     ? "float"
       : k == KindClass::pack            ? "pack"
       : k == KindClass::ballot          ? "select_compare"
                                         : "other";
}

//: the limit of a mixed kind's chains (`limit`): the most whose trip is whole rounds of the kind within the thread's state
inline constexpr char kKindRounds[] = "chains: the most whose 96 steps a trip are whole rounds of the kind within the thread's 96 words";

//: ONE KIND, 16 warps a CTA an SM, swept over 2, 4, 8 chains a thread (a vote's 2 and 4: the predicates a thread holds;
//: the IMAD+LOP3 pairing's to 32, IMAD.WIDE's to 16, the registers' limit):
//: its rate every warp instruction of the loop a cycle an SM, an `issue.kind` measure
template <int OP>
std::optional<Row> kind_swept(Device& d) {
  const auto each = [&](auto n) -> std::optional<Row> {
    constexpr int C = decltype(n)::value;
    return kind_measured<OP, C>(d,
                                {"issue.kind", std::string(", \"op\": \"") + kind_name(OP) + "\"",
                                 std::string(kind_name(OP)) + " alone, 16 warps a CTA an SM, " + std::to_string(C) +
                                     " independent rings of 3 registers a thread: " + kind_step(OP) + "; " +
                                     std::to_string(kind_loop_instructions(OP, C)) +
                                     " warp instructions a trip, every one counted (the loop's 3 too)",
                                 ""},
                                0xffffu, true);
  };
  if constexpr (OP == kVote) return sweep<2, 4>(each);
  //: the two-pipe pairing and the 64-bit kind keep rising past 8 chains on the H100 (each step's latency longer than one
  //: pipe's issue covers): the pairing on to 32, the 64-bit kind to the registers' limit (16 rings of 3 pairs: 96)
  else if constexpr (OP == kImadLop3) return sweep<2, 4, 8, 16, 32>(each);
  else if constexpr (OP == kImadWide) return sweep_to_limit<2, 4, 8, 16>(each);
  //: the integer-to-float conversions to 8 chains, 16 warps x 8 independent conversions a trip (the intra's question)
  else if constexpr (OP == kI2fS64 || OP == kI2fU64) return sweep<2, 4, 8>(each);
  //: THE MIXED HALF-AND-FLOAT KINDS kept rising at 8 chains on the B200 (5.1% and 3.6% from 4 to 8): a round of the trip is one
  //: kind across every chain, so C chains are runs of C instructions of one pipe between the switches, and the mix's rate is
  //: bound by the issue (one warp instruction a cycle a sub-core) and the packed pipe's half of it, which longer runs approach;
  //: swept on to the limit of the thread's state (kKindWords: 47 chains of two beside the two operands), at counts whose 96 steps
  //: a trip are whole rounds of the kind: one to one an even count of rounds (24 the most, 4 rounds), two to one a multiple of
  //: three (32 the most, 3 rounds)
  else if constexpr (OP == kHfma2Ffma) return sweep_with<kKindRounds, 0, 2, 4, 8, 16, 24>(each);
  else if constexpr (OP == kHfma2x2Ffma) return sweep_with<kKindRounds, 0, 2, 4, 8, 16, 32>(each);
  else return sweep<2, 4, 8>(each);
}

//: THE CLASS's KINDS, each an `issue.kind` measure, and the best of them in time its `issue.<class>` row: the class's rate
//: alone, one pipe's (the kinds the checker counts in one class but another pipe issues are measures alone: their class's
//: row is its fastest kind's)
template <int... OPS>
void class_kinds(Device& d, KindClass k, bool row) {
  std::optional<Row> best;
  (
      [&] {
        std::optional<Row> r = kind_swept<OPS>(d);
        if (!r) return;
        d.measures.push_back(*r);
        if (row && r->ok && (!best || r->rate * r->clock > best->rate * best->clock)) best = r;
      }(),
      ...);
  if (!best) return;
  best->stream = std::string("issue.") + class_name(k);
  const std::string op = best->extra.substr(best->extra.find(": \"") + 3);
  best->probe = "the class's fastest kind alone, " + op.substr(0, op.size() - 1) + "'s: " + best->probe;
  best->extra = "";
  d.rows.push_back(*best);
}

inline void issue_kinds_run(Device& d, std::string_view, const Measure& m) {
  switch (static_cast<KindClass>(m.a)) {
    case KindClass::integer_address:
      class_kinds<kIadd3, kLop3, kShf, kImad, kPopc, kFlo>(d, KindClass::integer_address, true);
      class_kinds<kImadWide, kImadLop3>(d, KindClass::integer_address, false);
      break;
    case KindClass::select_compare: class_kinds<kSetpSel, kVote>(d, KindClass::select_compare, true); break;
    case KindClass::shuffle: class_kinds<kShfl, kRedux>(d, KindClass::shuffle, true); break;
    case KindClass::shared_load: class_kinds<kLds>(d, KindClass::shared_load, true); break;
    case KindClass::shared_store: class_kinds<kSts>(d, KindClass::shared_store, true); break;
    case KindClass::other: class_kinds<kBrev>(d, KindClass::other, false); break;
    //: the conversion unit's integer-to-float kinds, measures alone (the class's row is no fastest kind's: the 32-bit one
    //: issues on another pipe than the 64-bit ones)
    case KindClass::conversion_unit: class_kinds<kI2fS32, kI2fS64, kI2fU64>(d, KindClass::conversion_unit, false); break;
    //: sm_100a's solve: the float pipe's kinds and the packed halves', measures alone (the class's row is `issue.float`, the
    //: FFMA's, `issue_rate`'s); the special-function unit's exponential and logarithm, alone and the exponential beside four
    //: FFMA; the pair's pack; the ballot of a compare (the mask fragment), float and integer
    case KindClass::float_class:
      class_kinds<kFmnmx, kFmnmx3, kFadd, kFmul, kFmnmxFfma, kHadd2, kHmul2, kHfma2, kHmnmx2, kHfma2Ffma, kHfma2x2Ffma, kHadd2F32>(
          d, KindClass::float_class, false);
      //: THE SLOW CLASS TOGETHER: FMNMX, FSETP and VOTE beside FFMA (and LOP3) in the entmax stream's and the quantize sweep's mix
      class_kinds<kSlowMix4, kSlowMix6>(d, KindClass::float_class, false);
      class_kinds<kMufuEx2, kMufuLg2, kEx2Ffma4>(d, KindClass::conversion_unit, false);
      break;
    case KindClass::pack: class_kinds<kF2fpPack>(d, KindClass::pack, false); break;
    case KindClass::ballot: class_kinds<kFsetpVote, kLop3pVote>(d, KindClass::ballot, false); break;
  }
}

//: an instruction class's kinds, each alone (`issue.kind` measures), and the class's row, its fastest kind's (`issue.<class>`;
//: `other`, the kinds the checker counts in no class: BREV, a measure alone)
constexpr Measure issue_kinds(KindClass k) { return {&issue_kinds_run, static_cast<long long>(k)}; }

//: A KIND IN A PLACEMENT: kind OP with C chains on the warps of `active` (`warps` of them, on `subcores` sub-cores), its rate
//: the kind's steps a cycle an SM (the loop's own instructions not counted), an `issue.placed` measure
template <int OP, int C>
void placed(Device& d, uint32_t active, int subcores) {
  const int warps = kind_warps(active);
  const std::string where = std::to_string(warps) + (warps == 1 ? " warp" : " warps") + " of a CTA an SM on " +
                            std::to_string(subcores) + (subcores == 1 ? " sub-core" : " sub-cores") + " (warp % 4), " +
                            (C == 1 ? std::string("one dependent chain a thread (cycles a step: warps over the rate)")
                                    : std::to_string(C) + " independent chains a thread");
  std::optional<Row> r = single(kind_measured<OP, C>(
      d,
      {"issue.placed",
       std::string(", \"op\": \"") + kind_name(OP) + "\", \"warps\": " + std::to_string(warps) +
           ", \"subcores\": " + std::to_string(subcores) + ", \"chains\": " + std::to_string(C),
       std::string(kind_name(OP)) + ", " + where + ", the CTA's other warps waiting at the span's barrier: " + kind_step(OP) +
           "; its " + std::to_string(kKindSteps) + " steps a trip counted (" + std::to_string(kind_per_step(OP)) +
           (kind_per_step(OP) == 1 ? " instruction" : " instructions") + " a step), the loop's own not",
       ""},
      active, false), C);
  if (r) d.measures.push_back(*r);
}

//: THE PLACEMENTS: each kind's dependent chain on one warp (its latency); one warp alone with 1, 2, 4, 8 chains of LOP3 and of
//: FFMA (its best issue rate with nothing else on the SM); the shared loads and stores from 1 warp, 4 on one sub-core, 4 on
//: four and 16 (`issue.placed`)
inline void placed_kinds_run(Device& d, std::string_view, const Measure& m) {
  const bool hopper = d.prop.major >= 9;
  placed<kIadd3, 1>(d, 1, 1);
  placed<kLop3, 1>(d, 1, 1);
  placed<kShf, 1>(d, 1, 1);
  placed<kImad, 1>(d, 1, 1);
  placed<kImadWide, 1>(d, 1, 1);
  placed<kSetpSel, 1>(d, 1, 1);
  placed<kPopc, 1>(d, 1, 1);
  placed<kFlo, 1>(d, 1, 1);
  placed<kBrev, 1>(d, 1, 1);
  placed<kShfl, 1>(d, 1, 1);
  placed<kVote, 1>(d, 1, 1);
  placed<kRedux, 1>(d, 1, 1);
  placed<kLds, 1>(d, 1, 1);
  placed<kStsLds, 1>(d, 1, 1);
  placed<kFfma, 1>(d, 1, 1);
  placed<kLop3, 2>(d, 1, 1);
  placed<kLop3, 4>(d, 1, 1);
  placed<kLop3, 8>(d, 1, 1);
  placed<kFfma, 2>(d, 1, 1);
  placed<kFfma, 4>(d, 1, 1);
  placed<kFfma, 8>(d, 1, 1);
  placed<kLds, 8>(d, 0x0001u, 1);
  placed<kLds, 8>(d, 0x1111u, 1);
  placed<kLds, 8>(d, 0x000fu, 4);
  placed<kLds, 8>(d, 0xffffu, 4);
  placed<kSts, 8>(d, 0x0001u, 1);
  placed<kSts, 8>(d, 0x1111u, 1);
  placed<kSts, 8>(d, 0x000fu, 4);
  placed<kSts, 8>(d, 0xffffu, 4);
  (void)hopper;
  (void)m;
}

//: the kinds in their placements (`issue.placed` measures)
constexpr Measure placed_kinds() { return {&placed_kinds_run}; }

//: THE INTEGER-TO-FLOAT CONVERSIONS PLACED: each kind's dependent chain on one warp (its latency, cycles a step = 1 / rate) and
//: 8 chains on one warp (`issue.placed` measures)
inline void placed_conversions_run(Device& d, std::string_view, const Measure&) {
  placed<kI2fS32, 1>(d, 1, 1);
  placed<kI2fS64, 1>(d, 1, 1);
  placed<kI2fU64, 1>(d, 1, 1);
  placed<kI2fS32, 8>(d, 1, 1);
  placed<kI2fS64, 8>(d, 1, 1);
  placed<kI2fU64, 8>(d, 1, 1);
}

//: the integer-to-float conversions in their placements: one warp, one chain and eight
constexpr Measure placed_conversions() { return {&placed_conversions_run}; }

//: THE SOLVE'S KINDS PLACED: each float, packed-half, special-function, pack and ballot kind's dependent chain on one warp (its
//: latency, cycles a step = 1 / rate), and FFMA and FMNMX+FFMA on 4 warps (one a sub-core) at 4 and 8 chains, 8 warps (two a
//: sub-core) at 4 and 8, and 12 (three a sub-core) at 4: whether one group of four warps reaches the float pipe's rate
inline void placed_floats_run(Device& d, std::string_view, const Measure&) {
  placed<kFmnmx, 1>(d, 1, 1);
  placed<kFmnmx3, 1>(d, 1, 1);
  placed<kFadd, 1>(d, 1, 1);
  placed<kFmul, 1>(d, 1, 1);
  placed<kMufuEx2, 1>(d, 1, 1);
  placed<kMufuLg2, 1>(d, 1, 1);
  placed<kFmnmxFfma, 1>(d, 1, 1);
  placed<kEx2Ffma4, 1>(d, 1, 1);
  placed<kFsetpVote, 1>(d, 1, 1);
  placed<kLop3pVote, 1>(d, 1, 1);
  placed<kHadd2, 1>(d, 1, 1);
  placed<kHmul2, 1>(d, 1, 1);
  placed<kHfma2, 1>(d, 1, 1);
  placed<kHmnmx2, 1>(d, 1, 1);
  placed<kHfma2Ffma, 1>(d, 1, 1);
  placed<kHfma2x2Ffma, 1>(d, 1, 1);
  placed<kF2fpPack, 1>(d, 1, 1);
  placed<kHadd2F32, 1>(d, 1, 1);
  placed<kFfma, 4>(d, 0x000fu, 4);
  placed<kFfma, 8>(d, 0x000fu, 4);
  placed<kFfma, 4>(d, 0x00ffu, 4);
  placed<kFfma, 8>(d, 0x00ffu, 4);
  placed<kFfma, 4>(d, 0x0fffu, 4);
  placed<kFmnmxFfma, 4>(d, 0x000fu, 4);
  placed<kFmnmxFfma, 8>(d, 0x000fu, 4);
  placed<kFmnmxFfma, 4>(d, 0x00ffu, 4);
  placed<kFmnmxFfma, 8>(d, 0x00ffu, 4);
  placed<kFmnmxFfma, 4>(d, 0x0fffu, 4);
  //: the slow class together: its latency (one warp, one chain) and the solver group's placement (8 warps, 4 sub-cores, 4 chains)
  placed<kSlowMix4, 1>(d, 1, 1);
  placed<kSlowMix6, 1>(d, 1, 1);
  placed<kSlowMix4, 4>(d, 0x00ffu, 4);
  placed<kSlowMix6, 4>(d, 0x00ffu, 4);
}

//: the solve's kinds in their placements (`issue.placed` measures)
constexpr Measure placed_floats() { return {&placed_floats_run}; }

//: BESIDE: a CTA of 32 warps an SM; the PROBE warp `probe` runs `iters` trips of 4 LOP3 rings, then raises the CTA's flag; the
//: warps of `busy` run the same trips until they see it, each its trips counted; the rest wait at the span's barrier
constexpr int kBesideThreads = 1024, kBesideIters = 4096;
//: the most trips a busy warp runs, a multiple of the probe warp's: far past any share of the sub-core's issue the probe warp
//: gets (a busy warp that reaches it ran while the probe warp did not end)
constexpr int kBesideCap = 64;

//: a beside trip: 96 steps of 4 LOP3 rings (a macro, so the probe's loop and the busy warps' sit at lines of their own: the
//: static manifest keys a loop by its source line, and one inlined function's two loops would be one key)
#define PROBES_BESIDE_TRIP(x)                                                                     \
  _Pragma("unroll") for (int r = 0; r < kKindSteps / 12; ++r)                                     \
  _Pragma("unroll") for (int k = 0; k < 3; ++k)                                                   \
  _Pragma("unroll") for (int j = 0; j < 4; ++j)                                                   \
  ring_step<kLop3>(x[j][k], x[j][(k + 1) % 3], x[j][(k + 2) % 3], false)

__global__ void __launch_bounds__(kBesideThreads, 1) beside_loop(int iters, int probe, uint32_t busy, const uint32_t* init,
                                                                  uint32_t* out, int* trips, Span* s) {
  __shared__ volatile int done;
  const int warp = threadIdx.x >> 5;
  if (threadIdx.x == 0) done = 0;
  const uint32_t* in = init + threadIdx.x * kKindWords;
  uint32_t* o = out + (blockIdx.x * kBesideThreads + threadIdx.x) * kKindWords;
  uint32_t x[4][3];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int k = 0; k < 3; ++k) x[j][k] = in[3 * j + k];
  span_begin(s);
  //: each warp's role by a vote, so the assembler knows it uniform: the probe's loop and the busy warps' are two loops, no
  //: divergence guard in either
  int n = 0;
  if (__all_sync(0xffffffffu, warp == probe)) {
#pragma unroll 1
    for (; n < iters; ++n) {
      PROBES_BESIDE_TRIP(x);
    }
    __syncwarp();
    if ((threadIdx.x & 31) == 0) done = 1;
  } else if (__all_sync(0xffffffffu, (busy >> warp) & 1)) {
    //: until the probe warp ends, or (a probe warp that never ends: a hang) kBesideCap x its trips, whichever is first: a busy
    //: warp's loop is bounded, and one that reached its cap is the check's (`beside_one`)
    const int cap = iters * kBesideCap;
#pragma unroll 1
    do {
      PROBES_BESIDE_TRIP(x);
      ++n;
    } while (done == 0 && n < cap);
  }
  if ((threadIdx.x & 31) == 0 && (warp == probe || ((busy >> warp) & 1))) trips[blockIdx.x * 32 + warp] = n;
  span_end(s);
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int k = 0; k < 3; ++k) o[3 * j + k] = x[j][k];
}

//: ONE PROBE WARP BESIDE `k` BUSY WARPS: on its sub-core (`same`) or the others, it the oldest of its sub-core's warps (warp
//: 0) or the youngest (warp 28, the last of sub-core 0's in a CTA of 32); its rate its own LOP3 a cycle an SM over the CTA's
//: span (the busy warps stop within a trip of its end): an `issue.beside` measure. Checked: the probe warp of every CTA
//: exactly, and each busy warp's lanes of every CTA after the trips it counted
inline void beside_one(Device& d, int k, bool same, bool youngest) {
  const int S = d.sms;
  const KindBench& b = kind_bench(d);
  const int probe = youngest ? 28 : 0;
  uint32_t busy = 0;
  for (int w = 0, n = 0; w < 32 && n < k; ++w) {
    if (w == probe || ((w % 4 == 0) != same)) continue;
    busy |= 1u << w;
    ++n;
  }
  std::optional<Row> r = single(measure(
      d, S, static_cast<double>(kKindSteps) * kBesideIters * S,
      {"issue.beside",
       ", \"beside\": " + std::to_string(k) + ", \"subcore\": \"" + (same ? "same" : "other") + "\", \"age\": \"" +
           (youngest ? "youngest" : "oldest") + "\"",
       std::string("one warp of 4 LOP3 rings (a ^ (b & c)) a thread, ") + std::to_string(kKindSteps) + " a trip, " +
           std::to_string(kBesideIters) + " trips, the " + (youngest ? "youngest (warp 28)" : "oldest (warp 0)") +
           " of its sub-core's, beside " + std::to_string(k) + " warps running the same trips until it ends, on " +
           (same ? "its sub-core" : "the other sub-cores") + ", a CTA of 32 warps an SM: its own LOP3 a cycle an SM",
       ""},
      [&] { beside_loop<<<S, kBesideThreads>>>(kBesideIters, probe, busy, b.init, b.out, b.trips, d.spans); },
      [&] {
        std::vector<uint32_t> got(static_cast<size_t>(S) * kBesideThreads * kKindWords);
        std::vector<int> n(S * 32);
        CK(cudaMemcpy(got.data(), b.out, got.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(n.data(), b.trips, n.size() * sizeof(int), cudaMemcpyDeviceToHost));
        long long wrong = 0, checked = 0;
        for (int w = 0; w < 32; ++w) {
          if (w != probe && !((busy >> w) & 1)) continue;
          for (int c = 0; c < S; ++c) {
            HostWarp h;
            for (int l = 0; l < 32; ++l) h.lane[l] = kind_init(kLop3, w * 32 + l);
            host_trips<kLop3, 4>(h, w == probe ? kBesideIters : n[c * 32 + w]);
            if (w == probe) wrong += n[c * 32 + w] != kBesideIters;
            else ++checked, wrong += n[c * 32 + w] >= kBesideIters * kBesideCap;
            for (int l = 0; l < 32; ++l)
              for (int i = 0; i < 12; ++i, ++checked)
                wrong += got[(static_cast<size_t>(c) * kBesideThreads + w * 32 + l) * kKindWords + i] != h.lane[l][i];
            if (w != probe) break;  //: a busy warp's trips differ by CTA: CTA 0's simulated
          }
        }
        return counted(wrong, checked, "threads' words");
      }), 4);
  if (r) d.measures.push_back(*r);
}

inline void beside_kinds_run(Device& d, std::string_view, const Measure&) {
  kind_bench(d).load(kLop3);
  for (bool same : {true, false})
    for (bool youngest : {false, true})
      for (int k : {1, 3, 7}) beside_one(d, k, same, youngest);
}

//: a lone warp beside busy ones (`issue.beside` measures)
constexpr Measure beside_kinds() { return {&beside_kinds_run}; }

//: A TAKEN BRANCH every EVERY steps of the LOP3 rings: FORM 1 warp-uniform (`bra.uni` on a kernel parameter), 2 divergent to
//: the assembler (`bra` on a word of each thread's own, which every thread takes); FORM 0 none. Each branch skips a
//: `nanosleep` and a LOP3, which no thread runs (a skipped LOP3 alone the assembler predicates: no branch is left)
template <int FORM, int EVERY>
__global__ void __launch_bounds__(kThreads, 1) branch_loop(int iters, uint32_t active, uint32_t take, const uint32_t* init,
                                                           uint32_t* out, Span* s) {
  const int warp = threadIdx.x >> 5;
  const uint32_t* in = init + threadIdx.x * kKindWords;
  uint32_t* o = out + (blockIdx.x * kThreads + threadIdx.x) * kKindWords;
  const uint32_t own = in[kKindWords - 1];
  uint32_t x[4][3];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int k = 0; k < 3; ++k) x[j][k] = in[3 * j + k];
  span_begin(s);
  if (__all_sync(0xffffffffu, (active >> warp) & 1)) {
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
#pragma unroll
      for (int r = 0; r < kKindSteps / 12; ++r)
#pragma unroll
        for (int k = 0; k < 3; ++k)
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            ring_step<kLop3>(x[j][k], x[j][(k + 1) % 3], x[j][(k + 2) % 3], false);
            if constexpr (FORM == 1) {
              if (((r * 3 + k) * 4 + j + 1) % EVERY == 0)
                asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.u32 q, %1, 0;\n\t@q bra.uni PROBES_TAKEN%=;\n\tnanosleep.u32 1;\n\txor.b32 "
                             "%0, %0, %1;\nPROBES_TAKEN%=:\n\t}"
                             : "+r"(x[j][k])
                             : "r"(take));
            } else if constexpr (FORM == 2) {
              if (((r * 3 + k) * 4 + j + 1) % EVERY == 0)
                asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.u32 q, %1, 0;\n\t@q bra PROBES_TAKEN%=;\n\tnanosleep.u32 1;\n\txor.b32 "
                             "%0, %0, %1;\nPROBES_TAKEN%=:\n\t}"
                             : "+r"(x[j][k])
                             : "r"(own));
            }
          }
    }
  }
  span_end(s);
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int k = 0; k < 3; ++k) o[3 * j + k] = x[j][k];
}

//: the instructions a branch trip RUNS, as the SASS check holds its loop: 96 LOP3 and the loop's own (3; with branches 4,
//: their predicate's compare kept in the loop), and each taken branch's BRA (a uniform one) or BSSY, BRA and BSYNC (one the
//: assembler wraps in its convergence pair); the NANOSLEEP and the LOP3 it skips are in the loop and never run
constexpr int branch_run(int form, int every) {
  return form == 0 ? kKindSteps + 3 : kKindSteps + 4 + (form == 1 ? 1 : 3) * (kKindSteps / every);
}

//: ONE BRANCH FORM on `warps` warps (4: one a sub-core; 16: four), its rate every instruction it runs a cycle an SM (the
//: branches too), a `branch.taken` measure; `none` the same rings with no branch (every: the trip's 96 steps)
template <int FORM, int EVERY>
void branch_one(Device& d, uint32_t active) {
  const int S = d.sms, warps = kind_warps(active);
  const KindBench& b = kind_bench(d);
  const char* form = FORM == 0 ? "none" : FORM == 1 ? "uniform" : "bssy";
  std::optional<Row> r = single(measure(
      d, S, static_cast<double>(branch_run(FORM, EVERY)) * kKindIters * warps * S,
      {"branch.taken",
       std::string(", \"form\": \"") + form + "\", \"every\": " + std::to_string(EVERY) + ", \"warps\": " + std::to_string(warps),
       std::string("4 LOP3 rings a thread, 96 steps a trip, ") + std::to_string(warps) + " warps a CTA an SM (" +
           (warps == 4 ? "one a sub-core" : "four a sub-core") + "), " +
           (FORM == 0 ? std::string("no branch")
                      : "a taken branch over one LOP3 every " + std::to_string(EVERY) + " steps, " +
                            (FORM == 1 ? "warp-uniform (bra.uni on a kernel parameter)"
                                       : "divergent to the assembler (bra on a word of each thread's own, every thread taking "
                                         "it)")) +
           ": every instruction it runs counted, " + std::to_string(branch_run(FORM, EVERY)) + " a trip",
       ""},
      [&] { branch_loop<FORM, EVERY><<<S, kThreads>>>(kKindIters, active, 1u, b.init, b.out, d.spans); },
      [&] {
        std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads * kKindWords);
        CK(cudaMemcpy(got.data(), b.out, got.size() * 4, cudaMemcpyDeviceToHost));
        long long wrong = 0, checked = 0;
        for (int w = 0; w < 16; ++w)
          if ((active >> w) & 1) {
            wrong += kind_wrong<kLop3, 4>(got, S, w, kKindIters, checked);
            break;
          }
        return counted(wrong, checked, "threads' words");
      }), 4);
  if (r) d.measures.push_back(*r);
}

inline void taken_branches_run(Device& d, std::string_view, const Measure&) {
  kind_bench(d).load(kLop3);
  for (uint32_t active : {0x000fu, 0xffffu}) {
    branch_one<0, kKindSteps>(d, active);
    branch_one<1, 1>(d, active);
    branch_one<1, 8>(d, active);
    branch_one<1, 32>(d, active);
    branch_one<2, 1>(d, active);
    branch_one<2, 8>(d, active);
    branch_one<2, 32>(d, active);
  }
}

//: the taken branch's forms (`branch.taken` measures)
constexpr Measure taken_branches() { return {&taken_branches_run}; }

}  // namespace probes
