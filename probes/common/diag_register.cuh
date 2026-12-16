// probes/common/diag_register.cuh -- THE REGISTER MMA CARRY (docs/specs/probes/diagnostics.md, group 6), sm_100a's alone: what
// service rates a warp keeps when it expands a small dense tile, contracts it at once by warp MMAs (`mma.sync` m16n8k16, bf16 into
// f32) and either updates a persistent f32 state in tensor memory or reduces its f32 output into global memory from registers.
//
// `rmma_loop<DT, GROUPS, KSTEPS>`: the warp MMA's rate and dependence, W warps a CTA (1, 4, 8 or 12, the CTA alone on its SM),
// GROUPS independent N8 accumulators a warp (1: one dependent chain; 9: M16 N72, 36 f32 a thread; 5: N40) sharing one A
// fragment, each its own B fragment, KSTEPS K16 steps into an accumulator a trip (1: a K16 fold; 2: a K32 readout); the
// fragments each their own word of global memory, read once before the loop (instruction.cuh's `Fragments`), so no two of them
// are one register and the loop is the MMAs and its own counter. The assembler issues a K32 trip as the GROUPS first steps, then
// the GROUPS second ones (the listing's order: each group's two steps GROUPS apart). DT 1 is the f16 control, the card's `tensor`
// row's own instruction at these shapes.
//
// `tmem_wide<MODE, G, PRE>`: the WIDE STATE ROUND TRIP, one CTA an SM, four warps, each its own lane quarter (warp w lanes 32 w to
// + 31), a stripe of tensor memory 16 rows x 8 G f32 columns (G 9: N72, 36 words a thread; G 5: N40, 20) moved by
// `tcgen05.ld.sync.aligned.16x256b.x8.b32` and the `.x1` at column + 64 (N40: `.x4` and `.x1` at + 32; the `.x1` issued first,
// `stripe_ld`) and one `tcgen05.wait::ld`, its words updated, and stored back by the matching `tcgen05.st` pair; a warp's 8
// stripes are the two 16-lane halves of its quarter in each of four 128-column slabs (stripe i: half i % 2, columns 128 (i / 2)
// to + 8 G), disjoint, visited in turn, a rotation of 8 trips, and `tcgen05.wait::st` before a stripe is loaded or stored again
// (once a rotation, its conflicting reuse). MODE: LOAD (the pair, the wait, every word folded into a sum), STORE (the pair of
// stores alone), TRIP (load, every word + 1.0, store), TRIP_MMA (load, a K16 x N(8 G) bf16 burst: one MMA a group, C the loaded
// words, store) and FIRST (a chain of pairs, each addressed by the last's first use: a word of each of its loads, masked by a
// runtime zero, so a trip is the pair's latency, its one wait and a first dependent use). PRE (LOAD and TRIP_MMA): the next
// stripe's load issued before the current one is consumed (two stripes' registers), against one live stripe (LOAD's next pair
// addressed by the sum of the last's words, masked by the runtime zero: `wait::ld` is no instruction, so without it the
// assembler issues the next pair among the last's readers); in the listing the next stripe's pair issues before the current
// stripe's store (one live stripe: after it), the assembler interleaving the two stripes' MMAs, but in a rotation's last trip
// after the store and the rotation's one wait::st. The register a word is in is the `.16x256b` layout (diag_tmem.cuh's HYPOTHESIS H, repetition r of an `.xN` at
// columns 8 r: register 4 g + j at lane `h_lane(t, j)`, column 8 g + `h_col(t, j)`), which is the m16n8 accumulator's: group
// g's C fragment, so TRIP_MMA's MMAs read and write the loaded registers in place, and its increments (`wide_a`, `wide_b`: A by
// row and k half, B by column and k half) land where the layout says, every word of the 512 columns held after the last launch
// (an untouched column, an untouched lane, its initial word).
//
// `carry_mix<RED>`: THE COEXISTENCE of the fold and the readout in one CTA of 512 threads, each role its own stream from one
// start to one end, no rendezvous inside the span, each warp stamping its own end. FOLD warps 0-3 (one a scheduler): TRIP_MMA's
// round trip with a K16 A fragment in registers, eight value octets of B (K16 x N8 bf16 each) loaded from shared memory by
// `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16` and the ninth B bf16 ones (the mass), a second K16 burst on the live
// accumulators where the schedule says. READOUT warps 4-11 (two a scheduler): strips of K32 x N72, two A fragments in registers,
// 18 B octets by the same `ldmatrix` (an octet 256 contiguous bytes, a k row 16: no bank conflict), into nine f32 groups, each
// strip's first K16 step from a zero accumulator; its epilogue LOCAL (the 36 words added into the thread's running totals) or RED
// (16 `red.global.add.v2.f32` a warp, the 8 value groups' two rows, and the mass group's first column by 2 `red.global.add.f32`
// from the first lane of each four-lane group: rows t / 4 and + 8, each of which the assembler branches around), then a
// `fence.acq_rel.gpu` before the warp's end stamp, so the readout ends when its reductions are performed. A strip's output rows
// are its own, in a CTA's own region (or every CTA's one region: SHARED); warps 12-15 idle at the end's barrier. THE MIX an epoch
// (the sparse reference): 32 fold round trips, 8 a fold warp (its 8 stripes, one rotation), 46 K16 fold bursts (14 second
// contributions on live accumulators) and 23 readout strips over the 8 readout warps; THE DENSE CONTROL: every round trip two
// bursts (64) and 24 strips, 3 a readout warp. The ownership rotates each epoch (the second bursts by (trip + 7 epoch) % 32 < 14,
// strip s to readout warp (s + epoch) % 8; the B set by trip or strip and epoch), so no warp holds the heavier share throughout.
// Each role alone and both together, the same kernel, registers, work and dependencies: the whole span and each role's end, over
// max(alone) and sum(alone).
#pragma once
#include <cuda_fp16.h>

#include <string>

#include "diag_tmem.cuh"

namespace probes {

// ---- the warp MMA

enum RmmaType : int { kRmmaBf16 = 0, kRmmaF16 = 1 };

//: one `mma.sync.aligned.m16n8k16.row.col.f32.<DT>.<DT>.f32`, C the accumulator itself
template <int DT>
__device__ __forceinline__ void wmma16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  if constexpr (DT == kRmmaBf16)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

//: the same into a fresh accumulator: C zero
__device__ __forceinline__ void wmma16_fresh(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.0f));
}

//: the most groups a warp holds (M16 N72) and the MMAs a warp issues at full length (each accumulator's steps at most 2^19, so
//: its sum, steps x (g + 1) / 16, stays exact in f32)
constexpr int kRmmaGroups = 9, kRmmaAll = 1 << 19;

//: the fragments of `rmma_loop`, each word its own word of global memory: A's two K16 fragments (4 words each: 1.0 everywhere)
//: and B's KSTEPS x GROUPS (2 words each: group g's (g + 1) 2^-8 everywhere), so every MMA adds (g + 1) / 16 to each of its
//: accumulator's words, exactly
struct RmmaFragments {
  uint32_t a[2][4];
  uint32_t b[2][kRmmaGroups][2];
};

template <int DT, int GROUPS, int KSTEPS>
__global__ void __launch_bounds__(kThreads, 1) rmma_loop(int iters, const RmmaFragments* fragments, float* out, Span* s) {
  const RmmaFragments f = *fragments;
  float c[GROUPS][4] = {};
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it)
#pragma unroll
    for (int g = 0; g < GROUPS; ++g)
#pragma unroll
      for (int k = 0; k < KSTEPS; ++k) wmma16<DT>(c[g], f.a[k], f.b[k][g][0], f.b[k][g][1]);
  span_end(s);
  float* o = out + (static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x) * (4 * kRmmaGroups);
#pragma unroll
  for (int g = 0; g < GROUPS; ++g)
#pragma unroll
    for (int j = 0; j < 4; ++j) o[4 * g + j] = c[g][j];
}

using RmmaKernel = void (*)(int, const RmmaFragments*, float*, Span*);

inline RmmaKernel rmma_kernel(int dt, int groups, int ksteps) {
  if (dt == kRmmaF16) return groups == 1 ? rmma_loop<kRmmaF16, 1, 1> : rmma_loop<kRmmaF16, 9, 1>;
  if (groups == 1) return rmma_loop<kRmmaBf16, 1, 1>;
  if (groups == 5) return ksteps == 1 ? rmma_loop<kRmmaBf16, 5, 1> : rmma_loop<kRmmaBf16, 5, 2>;
  return ksteps == 1 ? rmma_loop<kRmmaBf16, 9, 1> : rmma_loop<kRmmaBf16, 9, 2>;
}

//: a value's 16 bits as `dt` holds it (exact for 1.0 and the small multiples of 2^-8 the fragments hold), twice in a word
inline uint32_t half_pair(int dt, float v) {
  if (dt == kRmmaBf16) return bf16_pair(v);
  const __half_raw h = __float2half_rn(v);
  return static_cast<uint32_t>(h.x) * 0x10001u;
}

//: A WARP-MMA CASE: p = {dtype, groups, K16 steps an accumulator, warps}. The CTA is W warps alone on its SM (the diagnostics'
//: dynamic shared memory); every accumulator of every warp held after the last launch
inline void rmma_case(Diag& x, const DiagCase& c) {
  const int dt = static_cast<int>(c.p[0]), groups = static_cast<int>(c.p[1]), ksteps = static_cast<int>(c.p[2]),
            warps = static_cast<int>(c.p[3]), S = x.d.sms;
  const int iters = x.quick ? 64 : kRmmaAll / (groups * ksteps);
  const long long per_warp = static_cast<long long>(iters) * groups * ksteps;
  Result r;
  r.c = &c;
  static RmmaFragments* frags[2] = {nullptr, nullptr};
  if (!frags[dt]) {
    RmmaFragments h{};
    for (int k = 0; k < 2; ++k) {
      for (int i = 0; i < 4; ++i) h.a[k][i] = half_pair(dt, 1.0f);
      for (int g = 0; g < kRmmaGroups; ++g) h.b[k][g][0] = h.b[k][g][1] = half_pair(dt, (g + 1) / 256.0f);
    }
    CK(cudaMalloc(&frags[dt], sizeof(RmmaFragments)));
    CK(cudaMemcpy(frags[dt], &h, sizeof h, cudaMemcpyHostToDevice));
  }
  RmmaKernel k = rmma_kernel(dt, groups, ksteps);
  occupy(k);
  float* out = reinterpret_cast<float*>(x.scratch);
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, 32 * warps, kDiagOccupy>>>(iters, frags[dt], out, x.d.spans); });
  std::vector<float> got(static_cast<size_t>(S) * kThreads * 4 * kRmmaGroups);
  CK(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int th = 0; th < 32 * warps; ++th)
      for (int g = 0; g < groups; ++g)
        for (int j = 0; j < 4; ++j, ++checked)
          wrong += got[(static_cast<size_t>(cta) * kThreads + th) * 4 * kRmmaGroups + 4 * g + j] !=
                   static_cast<float>(static_cast<double>(iters) * ksteps * (g + 1) / 16.0);
  r.check(counted(wrong, checked, "accumulators, every warp's (iters x K16 steps x (g + 1) / 16)"));
  r.add("warp_mmas_per_sm_cycle", "warp MMAs (m16n8k16) a cycle an SM, every warp's (the card's clock)",
        per_cycle(x, t, static_cast<double>(per_warp) * warps));
  r.add("cycles_per_warp_mma", "cycles between a warp's MMAs (its span over its MMAs; the card's clock)",
        span_cycles(x, t, static_cast<double>(per_warp)));
  r.member("warp_mmas_a_warp", std::to_string(per_warp));
  r.member("ctas", std::to_string(S));
  write_result(x, r);
}

// ---- the wide state round trip

enum WideMode : int { kWLoad = 0, kWStore = 1, kWTrip = 2, kWTripMma = 3, kWFirst = 4 };
constexpr const char* kWideNames[] = {"ld", "st", "trip", "trip_mma", "first_use"};
//: a warp's stripes (two halves of its quarter in four slabs), a rotation's trips
constexpr int kStripes = 8;

//: stripe i of warp w: its first lane and first column
__host__ __device__ constexpr uint32_t stripe_lane(int w, int i) { return 32u * (w % 4) + 16u * (i % 2); }
__host__ __device__ constexpr uint32_t stripe_col(int i) { return 128u * (i / 2); }

//: a word of tensor memory before the span: a small integer as f32, its place's
__host__ __device__ inline uint32_t wide_init(uint32_t lane, int col) {
  const float v = static_cast<float>((lane * 5u + static_cast<uint32_t>(col) * 3u) % 64u);
#ifdef __CUDA_ARCH__
  return __float_as_uint(v);
#else
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return u;
#endif
}

//: a stored word (STORE): its warp, thread and register
__host__ __device__ constexpr uint32_t wide_tag(int w, int t, int q) {
  return 0x40000000u | static_cast<uint32_t>(w) << 16 | static_cast<uint32_t>(t) << 8 | static_cast<uint32_t>(q);
}

//: TRIP_MMA's operands, each of A's four words and B's two its own value (no register of a fragment a copy of another): A
//: 1 + (m >= 8) + 2 (k >= 8) (a0 1, a1 2, a2 3, a3 4), B 1 + (n + (k >= 8)) % 3 at column n of the stripe (thread t's column
//: 8 g + t / 4), so a burst adds 8 a(m, 0) b(0, n) + 8 a(m, 8) b(8, n) to its word
__host__ __device__ constexpr int wide_a(int m, int k) { return 1 + (m >= 8) + 2 * (k >= 8); }
__host__ __device__ constexpr int wide_b(int k, int n) { return 1 + (n + (k >= 8)) % 3; }
__host__ __device__ constexpr int wide_inc(int m, int n) { return 8 * wide_a(m, 0) * wide_b(0, n) + 8 * wide_a(m, 8) * wide_b(8, n); }

//: a stripe's load: `.16x256b.x8` and `.x1` at + 64 (G 9), or `.x4` and `.x1` at + 32 (G 5), THE `.x1` ISSUED FIRST: the
//: assembler keeps tensor-memory loads in their order but places each as late as its first reader allows, reusing the registers
//: of words already read; a `.x1` after the `.x8` was issued only once a reader had the `.x8`'s first words (a second round trip
//: a stripe, seen in the listing), while ahead of the `.x8` it is in flight with it, both before the stripe's first reader
template <int G>
__device__ __forceinline__ void stripe_ld(uint32_t at, uint32_t (&r)[4 * G]) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  static_assert(G == 9 || G == 5, "a stripe is N72 or N40");
  if constexpr (G == 9) {
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[32]), "=r"(r[33]), "=r"(r[34]), "=r"(r[35]) : "r"(at + 64));
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, "
        "%19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]), "=r"(r[9]),
          "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]),
          "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]),
          "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
        : "r"(at));
  } else {
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]) : "r"(at + 32));
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x4.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]), "=r"(r[9]),
          "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
        : "r"(at));
  }
#endif
}

//: a stripe's store: the matching `.16x256b` pair
template <int G>
__device__ __forceinline__ void stripe_st(uint32_t at, const uint32_t (&r)[4 * G]) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  if constexpr (G == 9) {
    asm volatile(
        "tcgen05.st.sync.aligned.16x256b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, "
        "%18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};" ::"r"(at),
        "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]), "r"(r[9]), "r"(r[10]),
        "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]), "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]),
        "r"(r[21]), "r"(r[22]), "r"(r[23]), "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]),
        "r"(r[31]));
    asm volatile("tcgen05.st.sync.aligned.16x256b.x1.b32 [%0], {%1, %2, %3, %4};" ::"r"(at + 64), "r"(r[32]), "r"(r[33]),
                 "r"(r[34]), "r"(r[35]));
  } else {
    asm volatile(
        "tcgen05.st.sync.aligned.16x256b.x4.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};" ::"r"(at),
        "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]), "r"(r[9]), "r"(r[10]),
        "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]));
    asm volatile("tcgen05.st.sync.aligned.16x256b.x1.b32 [%0], {%1, %2, %3, %4};" ::"r"(at + 32), "r"(r[16]), "r"(r[17]),
                 "r"(r[18]), "r"(r[19]));
  }
#endif
}

//: a stripe's words updated in place: + `one` (TRIP), or the K16 x N(8 G) burst, group g's C its four words (TRIP_MMA)
template <int MODE, int G>
__device__ __forceinline__ void stripe_update(uint32_t (&r)[4 * G], float one, const uint32_t (&a)[4], const uint32_t (&b)[G][2]) {
#pragma unroll
  for (int g = 0; g < G; ++g) {
    float c[4] = {__uint_as_float(r[4 * g]), __uint_as_float(r[4 * g + 1]), __uint_as_float(r[4 * g + 2]), __uint_as_float(r[4 * g + 3])};
    if constexpr (MODE == kWTripMma) wmma16<kRmmaBf16>(c, a, b[g][0], b[g][1]);
    else
#pragma unroll
      for (int j = 0; j < 4; ++j) c[j] += one;
#pragma unroll
    for (int j = 0; j < 4; ++j) r[4 * g + j] = __float_as_uint(c[j]);
  }
}

//: ONE TRIP of stripe I: one live stripe (`cur`), or (PRE) the next stripe's load issued into `nxt` before `cur` is consumed (the
//: last trip of the launch issues none: `more`; a round trip's last trip of a rotation issues it after its store and the
//: rotation's wait::st). The first trip's load is issued before the loop
template <int MODE, int G, bool PRE, int I>
__device__ __forceinline__ void wide_trip(uint32_t base, int w, uint32_t (&cur)[4 * G], uint32_t (&nxt)[4 * G], bool more, float one,
                                          const uint32_t (&a)[4], const uint32_t (&b)[G][2], const uint32_t (&tag)[4 * G], uint32_t& sum,
                                          uint32_t& chain, uint32_t zero) {
  const uint32_t at = base + (stripe_lane(w, I) << 16) + stripe_col(I);
  constexpr int J = (I + 1) % kStripes;
  const uint32_t at_next = base + (stripe_lane(w, J) << 16) + stripe_col(J);
  if constexpr (MODE == kWStore) {
    stripe_st<G>(at, tag);
  } else if constexpr (MODE == kWFirst) {
    //: THE DEPENDENT PAIR: its address reads the last pair's first use (`chain`, a word of each of its loads, masked by a runtime
    //: zero), so a pair issues only once the one before it is waited for and used: a trip is the pair's latency, its one wait
    //: and a first dependent use (and the address's own instructions); every word folded beside the chain
    stripe_ld<G>(at + (chain & zero), cur);
    wait_ld();
    chain = cur[0] + cur[4 * G - 1];
    sum += chain;
#pragma unroll
    for (int q = 0; q < 4 * G; ++q) sum += cur[q];
  } else if constexpr (PRE && J == 0 && MODE != kWLoad) {
    //: THE ROTATION'S LAST TRIP (PRE, a round trip): its stripe updated and stored first, then ONE wait::st for the rotation's 8
    //: stores, then the next stripe's load: each of the 8 is waited for before it is loaded again (the next stripe, the rotation's
    //: first, at once; this one six trips on), so no prefetch reads a stripe whose store is in flight
    wait_ld();
    stripe_update<MODE, G>(cur, one, a, b);
    stripe_st<G>(at, cur);
    tm_wait_st();
    if (more) stripe_ld<G>(at_next, nxt);
  } else {
    if constexpr (PRE) {
      wait_ld();
      if (more) stripe_ld<G>(at_next, nxt);
    } else {
      //: ONE LIVE STRIPE: LOAD's pair is addressed by the sum of every word of the last (masked by the runtime zero), so it issues
      //: only once the last stripe is wholly consumed (`wait::ld` is a scoreboard, no instruction of its own: nothing else keeps
      //: the next pair behind the last's readers); a round trip's pair follows the last's store (both `asm volatile`)
      stripe_ld<G>(MODE == kWLoad ? at + (sum & zero) : at, cur);
      wait_ld();
    }
    if constexpr (MODE == kWLoad) {
#pragma unroll
      for (int q = 0; q < 4 * G; ++q) sum += cur[q];
    } else {
      stripe_update<MODE, G>(cur, one, a, b);
      stripe_st<G>(at, cur);
    }
  }
}

//: THE WIDE ROUND TRIP: four warps, `rotations` x 8 trips each. Tensor memory is filled with `wide_init` before the span and read
//: back whole after it; a load's words are summed (`sums`)
template <int MODE, int G, bool PRE>
__global__ void __launch_bounds__(kWarpgroup, 1) tmem_wide(int rotations, float one, uint32_t* dump, uint32_t* sums,
                                                           Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ uint32_t base_s;
  tm_alloc(&base_s);
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, 512, [](uint32_t lane, int col) { return wide_init(lane, col); });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int w = threadIdx.x / 32, t = threadIdx.x % 32;
  const uint32_t a[4] = {bf16_pair(static_cast<float>(wide_a(0, 0))), bf16_pair(static_cast<float>(wide_a(8, 0))),
                         bf16_pair(static_cast<float>(wide_a(0, 8))), bf16_pair(static_cast<float>(wide_a(8, 8)))};
  uint32_t b[G][2], tag[4 * G];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    b[g][0] = bf16_pair(static_cast<float>(wide_b(0, 8 * g + t / 4)));
    b[g][1] = bf16_pair(static_cast<float>(wide_b(8, 8 * g + t / 4)));
  }
#pragma unroll
  for (int q = 0; q < 4 * G; ++q) tag[q] = wide_tag(w, t, q);
  uint32_t r0[4 * G], r1[4 * G], sum = 0;
  //: FIRST's chain and the runtime zero that masks it into the next pair's address
  uint32_t chain = 0;
  const uint32_t zero = static_cast<uint32_t>(rotations) >> 30;
  if constexpr (PRE) stripe_ld<G>(base + (stripe_lane(w, 0) << 16) + stripe_col(0), r0);
#pragma unroll 1
  for (int rot = 0; rot < rotations; ++rot) {
    //: a rotation's first stripe is the last's first again: its stores waited for before it is loaded or stored (PRE waits in the
    //: trip before, after that trip's store and before its prefetch)
    if (!PRE && MODE != kWLoad && MODE != kWFirst && rot > 0) tm_wait_st();
    const bool more = rot + 1 < rotations;
    wide_trip<MODE, G, PRE, 0>(base, w, r0, r1, true, one, a, b, tag, sum, chain, zero);
    wide_trip<MODE, G, PRE, 1>(base, w, r1, r0, true, one, a, b, tag, sum, chain, zero);
    wide_trip<MODE, G, PRE, 2>(base, w, r0, r1, true, one, a, b, tag, sum, chain, zero);
    wide_trip<MODE, G, PRE, 3>(base, w, r1, r0, true, one, a, b, tag, sum, chain, zero);
    wide_trip<MODE, G, PRE, 4>(base, w, r0, r1, true, one, a, b, tag, sum, chain, zero);
    wide_trip<MODE, G, PRE, 5>(base, w, r1, r0, true, one, a, b, tag, sum, chain, zero);
    wide_trip<MODE, G, PRE, 6>(base, w, r0, r1, true, one, a, b, tag, sum, chain, zero);
    wide_trip<MODE, G, PRE, 7>(base, w, r1, r0, more, one, a, b, tag, sum, chain, zero);
  }
  wait_ld();
  tm_wait_st();
  span_end(s);
  sums[blockIdx.x * kWarpgroup + threadIdx.x] = sum;
  tm_sync();
  tm_dump(base, 0, 512, dump);
  tm_free(base);
#endif
}

using WideKernel = void (*)(int, float, uint32_t*, uint32_t*, Span*);

template <int G>
WideKernel wide_kernel_of(int mode, bool pre) {
  switch (mode) {
    case kWLoad: return pre ? tmem_wide<kWLoad, G, true> : tmem_wide<kWLoad, G, false>;
    case kWStore: return tmem_wide<kWStore, G, false>;
    case kWTrip: return tmem_wide<kWTrip, G, false>;
    case kWTripMma: return pre ? tmem_wide<kWTripMma, G, true> : tmem_wide<kWTripMma, G, false>;
    default: return tmem_wide<kWFirst, G, false>;
  }
}

//: a stripe's word (m its row 0-15, n its column) and the thread and register that hold it (the layout's inverse)
inline std::pair<int, int> stripe_holder(int m, int n) {
  const int t = 4 * (m % 8) + (n % 8) / 2, j = (m >= 8 ? 2 : 0) + (n % 8) % 2;
  return {t, 4 * (n / 8) + j};
}

inline float f32_of(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline uint32_t bits_of(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

//: A WIDE ROUND-TRIP CASE: p = {mode, groups (9: N72, 5: N40), prefetch}. Every word of the 512 columns after the last launch
//: (each stripe's update times its visits, every other word its initial value), and a load's sums against the layout's words
inline void wide_case(Diag& x, const DiagCase& c) {
  const int mode = static_cast<int>(c.p[0]), G = static_cast<int>(c.p[1]), pre = static_cast<int>(c.p[2]), S = x.d.sms;
  const int rotations = x.quick ? 2 : 512, trips = rotations * kStripes;
  Result r;
  r.c = &c;
  WideKernel k = G == 9 ? wide_kernel_of<9>(mode, pre != 0) : wide_kernel_of<5>(mode, pre != 0);
  occupy(k);
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, kWarpgroup, kDiagOccupy>>>(rotations, 1.0f, x.scratch, x.d.sums, x.d.spans); });
  //: the words every stripe holds after a launch
  const auto want = [&](int lane, int col) -> uint32_t {
    const int w = lane / 32, n = col % 128, m = lane % 16;
    if (n >= 8 * G || mode == kWLoad || mode == kWFirst) return wide_init(lane, col);
    if (mode == kWStore) {
      const auto [th, q] = stripe_holder(m, n);
      return wide_tag(w, th, q);
    }
    const double inc = mode == kWTrip ? 1.0 : wide_inc(m, n);
    return bits_of(static_cast<float>(f32_of(wide_init(lane, col)) + inc * rotations));
  };
  r.check(dump_check(x, S, 0, 512, want, "words of tensor memory's 512 columns (the stripes' and the untouched)"));
  if (mode == kWLoad || mode == kWFirst) {
    std::vector<uint32_t> got(static_cast<size_t>(S) * kWarpgroup);
    CK(cudaMemcpy(got.data(), x.d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
    long long wrong = 0, checked = 0;
    for (int th = 0; th < kWarpgroup; ++th) {
      const int w = th / 32, tt = th % 32;
      uint32_t once = 0;
      for (int i = 0; i < kStripes; ++i)
        for (int q = 0; q < 4 * G; ++q) {
          const int lane = static_cast<int>(stripe_lane(w, i)) + h_lane(tt, q % 4), col = static_cast<int>(stripe_col(i)) + 8 * (q / 4) + h_col(tt, q % 4);
          once += wide_init(lane, col);
          if (mode == kWFirst && (q == 0 || q == 4 * G - 1)) once += wide_init(lane, col);
        }
      for (int cta = 0; cta < S; ++cta, ++checked) wrong += got[static_cast<size_t>(cta) * kWarpgroup + th] != once * static_cast<uint32_t>(rotations);
    }
    r.check(counted(wrong, checked, "threads' sums of the words loaded (the layout's words x the rotations)"));
  }
  const double bytes = 4.0 * 32 * 4 * G * 4 * trips;   // a trip's: 4 warps x 32 threads x 4 G words x 4 bytes
  r.add("cycles_per_trip", mode == kWFirst ? "cycles a trip of the four warps, each a chain of dependent pairs: a pair's latency, its one wait "
                                             "and its first dependent use (the card's clock)"
                                           : "cycles a trip of the four warps (each its own stripe; the card's clock)",
        span_cycles(x, t, trips));
  if (mode != kWStore) r.add("load_bytes_per_cycle", "bytes loaded from tensor memory a cycle an SM (the card's clock)", per_cycle(x, t, bytes));
  if (mode == kWStore || mode == kWTrip || mode == kWTripMma)
    r.add("store_bytes_per_cycle", "bytes stored to tensor memory a cycle an SM (the card's clock)", per_cycle(x, t, bytes));
  if (mode == kWTripMma)
    r.add("warp_mmas_per_sm_cycle", "warp MMAs a cycle an SM (the card's clock)", per_cycle(x, t, 4.0 * G * trips));
  r.member("trips", std::to_string(trips));
  r.member("bytes_a_trip_a_direction", std::to_string(32 * 4 * G * 4 * 4));
  write_result(x, r);
}

// ---- the coexistence of the fold and the readout

//: the B sets each role rotates through, a B octet's halves (16 k x 8 n bf16, k major: a k row 16 bytes), the most strips an epoch
constexpr int kCarrySets = 4, kOctet = 128, kCarryStrips = 24;

//: B's value (1 or 2) at (k, n) of role `role`'s set, step (the fold's burst or the readout's K16 half) and group; the readout's
//: ninth group (the mass) 1
__host__ __device__ constexpr int carry_b(int role, int set, int step, int g, int k, int n) {
  return 1 + (1 - (role == 1 && g == 8)) * (((k * 3 + n * 5 + g + set * 2 + step * 7 + role) % 7) & 1);
}

//: A's value (1 or 2) at (m, k): the fold's A and the readout's first K16 1 + ((m >= 8) ^ (k >= 8)); the readout's second
//: 1 + (m >= 8)
__host__ __device__ constexpr int carry_a(int second, int m, int k) { return second ? 1 + (m >= 8) : 1 + ((m >= 8) ^ (k >= 8)); }

//: a coexistence launch: its roles, epochs, mix and rows, and the A fragments (the fold's and the readout's first K16, the readout's
//: second) and B's ones (a pair: each register of a fragment its own word) as words the host made (`carry_frag`): runtime
//: values, so the assembler holds them in registers across the loops rather than making each again from an immediate each trip
//: or copying one register into a pair
struct CarryArgs {
  int on;            // bit 0 the fold, bit 1 the readout
  int epochs;
  int dense;         // 0 the sparse reference mix, 1 the dense control
  int shared_rows;   // 0 a CTA's own rows, 1 every CTA the same
  uint32_t a0[4], a1[4], ones[2];
};

//: an A fragment's four words (a0: rows 0-7 and k 0-7; a1: rows 8-15; a2: k 8-15; a3: both) at `carry_a`'s values, bf16 pairs
inline void carry_frag(int second, uint32_t (&a)[4]) {
  a[0] = bf16_pair(static_cast<float>(carry_a(second, 0, 0)));
  a[1] = bf16_pair(static_cast<float>(carry_a(second, 8, 0)));
  a[2] = bf16_pair(static_cast<float>(carry_a(second, 0, 8)));
  a[3] = bf16_pair(static_cast<float>(carry_a(second, 8, 8)));
}

//: whether the fold's trip `i` (0-31) of epoch `e` carries a second K16 burst
__host__ __device__ constexpr bool carry_second(int dense, int i, int e) { return dense || (i + 7 * e) % 32 < 14; }
//: an epoch's readout strips
__host__ __device__ constexpr int carry_strips(int dense) { return dense ? 24 : 23; }

__device__ __forceinline__ void ldm_trans(uint32_t at, uint32_t& b0, uint32_t& b1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(at) : "memory");
}

template <bool RED>
__global__ void __launch_bounds__(kThreads, 1) carry_mix(CarryArgs q, float* rows, float* mass, float* totals, uint32_t* dump,
                                                         unsigned long long* st, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(256) uint16_t fold_b[kCarrySets * 2 * 8 * kOctet];
  __shared__ __align__(256) uint16_t read_b[kCarrySets * 2 * 9 * kOctet];
  __shared__ uint32_t base_s;
  //: the octets, every thread the same count of halves (16 and 18 a thread: no thread's loop shorter, no join)
  static_assert(sizeof(fold_b) / 2 % kThreads == 0 && sizeof(read_b) / 2 % kThreads == 0, "the octets fill in whole rounds");
#pragma unroll 1
  for (int round = 0; round < static_cast<int>(sizeof(fold_b) / 2 / kThreads); ++round) {
    const int i = round * kThreads + threadIdx.x;
    fold_b[i] = static_cast<uint16_t>(bf16_of(static_cast<float>(carry_b(0, i / 2048, (i / 1024) % 2, (i / 128) % 8, (i / 8) % 16, i % 8))));
  }
#pragma unroll 1
  for (int round = 0; round < static_cast<int>(sizeof(read_b) / 2 / kThreads); ++round) {
    const int i = round * kThreads + threadIdx.x;
    read_b[i] = static_cast<uint16_t>(bf16_of(static_cast<float>(carry_b(1, i / 2304, (i / 1152) % 2, (i / 128) % 9, (i / 8) % 16, i % 8))));
  }
  tm_alloc(&base_s);
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, 512, [](uint32_t lane, int col) { return wide_init(lane, col); });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  //: the warp's index made the warp's own (a shuffle from its first lane): each role's branch is its whole warp's
  const int w = __shfl_sync(0xFFFFFFFFu, static_cast<int>(threadIdx.x / 32), 0), t = threadIdx.x % 32;
  //: a thread's row address in an octet for `ldmatrix .x2`: threads 0-15 the octet's 16 k rows
  const uint32_t lane_row = 16u * (t % 16);
  if (w < 4 && (q.on & 1)) {
    const uint32_t a[4] = {q.a0[0], q.a0[1], q.a0[2], q.a0[3]}, ones[2] = {q.ones[0], q.ones[1]}, octets = smem_of(fold_b) + lane_row;
#pragma unroll 1
    for (int e = 0; e < q.epochs; ++e) {
      //: this epoch's stripes are the last's: their stores waited for before the first is loaded again
      if (e > 0) tm_wait_st();
      //: a trip at a time (one live stripe: the assembler overlaps no two trips' registers)
#pragma unroll 1
      for (int j = 0; j < kStripes; ++j) {
        const int i = 8 * w + j, set = (i + e) % kCarrySets;
        const uint32_t at = base + (stripe_lane(w, j) << 16) + stripe_col(j);
        uint32_t r[36], bb[8][2];
        stripe_ld<9>(at, r);
#pragma unroll
        for (int g = 0; g < 8; ++g) ldm_trans(octets + 256u * ((set * 2 + 0) * 8 + g), bb[g][0], bb[g][1]);
        wait_ld();
#pragma unroll
        for (int g = 0; g < 9; ++g) {
          float c[4] = {__uint_as_float(r[4 * g]), __uint_as_float(r[4 * g + 1]), __uint_as_float(r[4 * g + 2]), __uint_as_float(r[4 * g + 3])};
          wmma16<kRmmaBf16>(c, a, g < 8 ? bb[g][0] : ones[0], g < 8 ? bb[g][1] : ones[1]);
#pragma unroll
          for (int k = 0; k < 4; ++k) r[4 * g + k] = __float_as_uint(c[k]);
        }
        if (carry_second(q.dense, i, e)) {
#pragma unroll
          for (int g = 0; g < 8; ++g) ldm_trans(octets + 256u * ((set * 2 + 1) * 8 + g), bb[g][0], bb[g][1]);
#pragma unroll
          for (int g = 0; g < 9; ++g) {
            float c[4] = {__uint_as_float(r[4 * g]), __uint_as_float(r[4 * g + 1]), __uint_as_float(r[4 * g + 2]), __uint_as_float(r[4 * g + 3])};
            wmma16<kRmmaBf16>(c, a, g < 8 ? bb[g][0] : ones[0], g < 8 ? bb[g][1] : ones[1]);
#pragma unroll
            for (int k = 0; k < 4; ++k) r[4 * g + k] = __float_as_uint(c[k]);
          }
        }
        stripe_st<9>(at, r);
      }
    }
    tm_wait_st();
    if (t == 0) stamp_ns(st, w, s);
  } else if (w >= 4 && w < 12 && (q.on & 2)) {
    const int rw = w - 4, strips = carry_strips(q.dense);
    const uint32_t a0[4] = {q.a0[0], q.a0[1], q.a0[2], q.a0[3]}, a1[4] = {q.a1[0], q.a1[1], q.a1[2], q.a1[3]};
    const uint32_t octets = smem_of(read_b) + lane_row;
    const size_t region = q.shared_rows ? 0 : static_cast<size_t>(blockIdx.x);
    float* my_rows = rows + region * kCarryStrips * 16 * 64 + (t / 4) * 64 + 2 * (t % 4);
    float* my_mass = mass + region * kCarryStrips * 16 + t / 4;
    float tot[9][4] = {};
#pragma unroll 1
    for (int e = 0; e < q.epochs; ++e) {
#pragma unroll 1
      for (int sidx = (rw - e % 8 + 8) % 8; sidx < strips; sidx += 8) {
        const int set = (sidx + e) % kCarrySets;
        float acc[9][4];
#pragma unroll
        for (int g = 0; g < 9; ++g) {
          uint32_t b0, b1;
          ldm_trans(octets + 256u * ((set * 2 + 0) * 9 + g), b0, b1);
          wmma16_fresh(acc[g], a0, b0, b1);
          ldm_trans(octets + 256u * ((set * 2 + 1) * 9 + g), b0, b1);
          wmma16<kRmmaBf16>(acc[g], a1, b0, b1);
        }
        if constexpr (RED) {
          float* row = my_rows + static_cast<size_t>(sidx) * 16 * 64;
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(row + 8 * g), "f"(acc[g][0]), "f"(acc[g][1]) : "memory");
            asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(row + 8 * 64 + 8 * g), "f"(acc[g][2]), "f"(acc[g][3]) : "memory");
          }
          float* m = my_mass + sidx * 16;
          asm volatile("{.reg .pred p; setp.eq.u32 p, %2, 0; @p red.global.add.f32 [%0], %1;}" ::"l"(m), "f"(acc[8][0]), "r"(t % 4) : "memory");
          asm volatile("{.reg .pred p; setp.eq.u32 p, %2, 0; @p red.global.add.f32 [%0], %1;}" ::"l"(m + 8), "f"(acc[8][2]), "r"(t % 4) : "memory");
        } else {
#pragma unroll
          for (int g = 0; g < 9; ++g)
#pragma unroll
            for (int k = 0; k < 4; ++k) tot[g][k] += acc[g][k];
        }
      }
    }
    if constexpr (RED) asm volatile("fence.acq_rel.gpu;" ::: "memory");
    if (t == 0) stamp_ns(st, w, s);
    float* o = totals + (static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x) * 36;
#pragma unroll
    for (int g = 0; g < 9; ++g)
#pragma unroll
      for (int k = 0; k < 4; ++k) o[4 * g + k] = tot[g][k];
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 512, dump);
  tm_free(base);
#endif
}

constexpr const char* kCarryRoles[] = {"fold", "read"};

//: the readout's strip value at row m (0-15), column n (0-71) of set `set`: its two K16 halves' products summed
inline double carry_strip(int set, int m, int n) {
  double v = 0;
  for (int step = 0; step < 2; ++step)
    for (int k = 0; k < 16; ++k) v += carry_a(step, m, k) * carry_b(1, set, step, n / 8, k, n % 8);
  return v;
}

//: the fold's burst increment at row m, column n of set `set`, burst `step`: the eight value groups' products, the ninth's A row sum
inline double carry_fold(int set, int step, int m, int n) {
  double v = 0;
  for (int k = 0; k < 16; ++k) v += carry_a(0, m, k) * (n / 8 < 8 ? carry_b(0, set, step, n / 8, k, n % 8) : 1);
  return v;
}

//: A COEXISTENCE CASE: p = {dense, red, shared rows}. Each role alone and both together, the same kernel and work: every word of
//: tensor memory (the fold's stripes, the rest untouched), the readout's rows and mass (RED) or each thread's totals (LOCAL), held
//: after each combination's last launch
inline void carry_case(Diag& x, const DiagCase& c) {
  const int dense = static_cast<int>(c.p[0]), red = static_cast<int>(c.p[1]), shared = static_cast<int>(c.p[2]), S = x.d.sms;
  const int epochs = x.quick ? 2 : 512, strips = carry_strips(dense);
  Result r;
  r.c = &c;
  const auto k = red ? carry_mix<true> : carry_mix<false>;
  occupy(k);
  const size_t row_words = static_cast<size_t>(S) * kCarryStrips * 16 * 64, mass_words = static_cast<size_t>(S) * kCarryStrips * 16;
  float *rows = nullptr, *mass = nullptr, *totals = nullptr;
  CK(cudaMalloc(&rows, row_words * 4));
  CK(cudaMalloc(&mass, mass_words * 4));
  CK(cudaMalloc(&totals, static_cast<size_t>(S) * kThreads * 36 * 4));
  //: THE FOLD'S EXPECTED STRIPES: warp w's stripe j after the epochs, every word's increments summed; THE READOUT'S rows (a strip
  //: index's, the epochs summed) and each thread's totals
  std::vector<double> fold(4 * kStripes * 16 * 72, 0.0), strip(static_cast<size_t>(kCarryStrips) * 16 * 72, 0.0);
  std::vector<double> tot(static_cast<size_t>(8) * 32 * 36, 0.0);
  //: a burst's and a strip's words by set, made once
  std::vector<double> burst(static_cast<size_t>(kCarrySets) * 2 * 16 * 72), strip_of(static_cast<size_t>(kCarrySets) * 16 * 72);
  for (int set = 0; set < kCarrySets; ++set)
    for (int m = 0; m < 16; ++m)
      for (int n = 0; n < 72; ++n) {
        for (int step = 0; step < 2; ++step) burst[((static_cast<size_t>(set) * 2 + step) * 16 + m) * 72 + n] = carry_fold(set, step, m, n);
        strip_of[(static_cast<size_t>(set) * 16 + m) * 72 + n] = carry_strip(set, m, n);
      }
  for (int e = 0; e < epochs; ++e) {
    for (int i = 0; i < 32; ++i) {
      const size_t set = static_cast<size_t>((i + e) % kCarrySets);
      for (int m = 0; m < 16; ++m)
        for (int n = 0; n < 72; ++n)
          fold[(static_cast<size_t>(i) * 16 + m) * 72 + n] += burst[((set * 2 + 0) * 16 + m) * 72 + n] +
                                                              (carry_second(dense, i, e) ? burst[((set * 2 + 1) * 16 + m) * 72 + n] : 0.0);
    }
    for (int si = 0; si < strips; ++si) {
      const int owner = (si + e) % 8;
      for (int m = 0; m < 16; ++m)
        for (int n = 0; n < 72; ++n) {
          const double v = strip_of[(static_cast<size_t>((si + e) % kCarrySets) * 16 + m) * 72 + n];
          strip[(static_cast<size_t>(si) * 16 + m) * 72 + n] += v;
          const auto [th, qq] = stripe_holder(m, n);
          tot[(static_cast<size_t>(owner) * 32 + th) * 36 + qq] += v;
        }
    }
  }
  const auto checks = [&](int on) {
    r.check(dump_check(x, S, 0, 512,
                       [&](int lane, int col) -> uint32_t {
                         const int w = lane / 32, n = col % 128, m = lane % 16, j = 2 * (col / 128) + (lane % 32) / 16;
                         if (!(on & 1) || n >= 72) return wide_init(lane, col);
                         return bits_of(static_cast<float>(f32_of(wide_init(lane, col)) + fold[(static_cast<size_t>(8 * w + j) * 16 + m) * 72 + n]));
                       },
                       "words of tensor memory's 512 columns (the fold's stripes and the untouched)"));
    if (!(on & 2)) return;
    if (red) {
      std::vector<float> got(row_words), gm(mass_words);
      CK(cudaMemcpy(got.data(), rows, row_words * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(gm.data(), mass, mass_words * 4, cudaMemcpyDeviceToHost));
      long long wrong = 0, checked = 0;
      const double ctas = shared ? S : 1;
      for (int cta = 0; cta < S; ++cta)
        for (int si = 0; si < kCarryStrips; ++si)
          for (int m = 0; m < 16; ++m) {
            const bool region = !shared || cta == 0, written = region && si < strips;
            for (int n = 0; n < 64; ++n, ++checked)
              wrong += got[((static_cast<size_t>(cta) * kCarryStrips + si) * 16 + m) * 64 + n] !=
                       (written ? static_cast<float>(ctas * strip[(static_cast<size_t>(si) * 16 + m) * 72 + n]) : 0.0f);
            ++checked;
            wrong += gm[(static_cast<size_t>(cta) * kCarryStrips + si) * 16 + m] !=
                     (written ? static_cast<float>(ctas * strip[(static_cast<size_t>(si) * 16 + m) * 72 + 64]) : 0.0f);
          }
      r.check(counted(wrong, checked, std::string("reduced rows' words and masses (") + (shared ? "every CTA's sum in one region" : "a CTA's own region") + ")"));
    } else {
      std::vector<float> got(static_cast<size_t>(S) * kThreads * 36);
      CK(cudaMemcpy(got.data(), totals, got.size() * 4, cudaMemcpyDeviceToHost));
      long long wrong = 0, checked = 0;
      for (int cta = 0; cta < S; ++cta)
        for (int th = 0; th < 256; ++th)
          for (int qq = 0; qq < 36; ++qq, ++checked)
            wrong += got[(static_cast<size_t>(cta) * kThreads + 128 + th) * 36 + qq] != static_cast<float>(tot[static_cast<size_t>(th) * 36 + qq]);
      r.check(counted(wrong, checked, "readout threads' totals (the strips each warp owned, summed)"));
    }
  };
  double alone[2] = {0, 0};
  std::string combos;
  for (int on : {1, 2, 3}) {
    CarryArgs q{on, epochs, dense, shared, {}, {}, {bf16_pair(1.0f), bf16_pair(1.0f)}};
    carry_frag(0, q.a0);
    carry_frag(1, q.a1);
    std::vector<Sample> t = timed(x, S, [&] {
      CK(cudaMemsetAsync(rows, 0, row_words * 4));
      CK(cudaMemsetAsync(mass, 0, mass_words * 4));
      k<<<S, kThreads, kDiagOccupy>>>(q, rows, mass, totals, x.scratch, x.stamps, x.d.spans);
    }, kDiagRepeats, true);
    checks(on);
    const std::string name = on == 1 ? "fold" : on == 2 ? "read" : "fold+read";
    const double ghz = card_ghz(x);
    std::vector<double> whole = span_cycles(x, t), ends[2];
    double mean = 0;
    for (const Sample& a : t) {
      mean += a.ns / t.size();
      for (int role = 0; role < 2; ++role) {
        double end = std::nan("");
        for (int wi = role ? 4 : 0; wi < (role ? 12 : 4); ++wi)
          if (!std::isnan(a.stamps[wi])) end = std::isnan(end) ? a.stamps[wi] : std::max(end, a.stamps[wi]);
        ends[role].push_back(end * ghz);
      }
    }
    r.add(name + ".whole_cycles", "cycles of the combination's whole span an SM (the card's clock)", whole);
    for (int role = 0; role < 2; ++role)
      if (on >> role & 1) r.add(name + "." + kCarryRoles[role] + "_end_cycles", "cycles from the span's start to the role's last warp's end (the card's clock)", ends[role]);
    if (on != 3) alone[on - 1] = mean;
    else {
      std::vector<double> over_max, over_sum;
      for (const Sample& a : t) {
        over_max.push_back(a.ns / std::max(alone[0], alone[1]));
        over_sum.push_back(a.ns / (alone[0] + alone[1]));
      }
      r.add(name + ".over_max_alone", "the whole span over the larger of the roles' mean spans alone", over_max);
      r.add(name + ".over_sum_alone", "the whole span over the sum of the roles' mean spans alone", over_sum);
    }
    combos += (combos.empty() ? "" : ", ") + json_text(name) + ": " + json_number(mean * ghz);
  }
  const int bursts = dense ? 64 : 46;
  r.member("mean_whole_cycles", "{" + combos + "}");
  r.member("work_an_epoch",
           "{\"epochs\": " + std::to_string(epochs) + ", \"fold_round_trips\": 32, \"fold_k16_bursts\": " + std::to_string(bursts) +
               ", \"fold_mmas\": " + std::to_string(9 * bursts) + ", \"fold_ldmatrix\": " + std::to_string(8 * bursts) +
               ", \"fold_tmem_bytes_each_way\": " + std::to_string(32 * 4608) + ", \"read_strips\": " + std::to_string(strips) +
               ", \"read_mmas\": " + std::to_string(18 * strips) + ", \"read_ldmatrix\": " + std::to_string(18 * strips) +
               ", \"red_f32x2\": " + std::to_string(red ? 16 * strips : 0) + ", \"red_f32_mass\": " + std::to_string(red ? 2 * strips : 0) + "}");
  CK(cudaFree(rows));
  CK(cudaFree(mass));
  CK(cudaFree(totals));
  write_result(x, r);
}

}  // namespace probes
