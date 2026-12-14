// probes/common/diag_supply.cuh -- CONTENTION AND SUPPLY (docs/specs/probes/diagnostics.md#contention-and-supply), sm_100a's alone.
//
// `red_rows`: four drain warps a CTA (warps 0-3) reduce into 1,024 rows of 64 f32 channels (256 bytes), a row a warp
// instruction (`red.global.add.v2.f32`, a lane its two channels), warp w the rows w, w + 4, ...; every CTA the same rows each
// pass, IN PHASE (every CTA from row 0) or ROTATED (CTA b from row 1024 b / CTAs, a multiple of 4: the warps' spacing kept),
// the same multiset of rows either way; optionally a scalar denominator add a row (its first lane, `red.global.add.f32`) and an
// independent M128 N128 SS tensor sequence beside (warp 4's first lane). Each drain warp stamps its last issue, and again after a
// `fence.acq_rel.gpu` (its reductions performed); the sums are held after the kernel's boundary.
// `bulk_red<MODE>`: the same drain on the same row lists (warp w the rows w, w + 4, ..., in phase or rotated), the rows' sums
// held in TENSOR MEMORY (the carry's: a row 64 channels, lane l of the warp's quarter channels 2l and 2l + 1 at the row's two
// columns, or for v4 a row pair's 16 lanes each 4 channels at 4 columns), the WHOLE PATH each way, 4 rows a trip, the trip's
// fragment loaded by one `tcgen05.ld.32x32b.x8` and used a trip late (the burst's form): TMEM -> registers ->
// `red.global.add.v2.f32` (a row a warp instruction) or `.v4.f32` (a row pair); TMEM -> registers -> `st.shared` (the warp's
// staging rows, two trips' of 4) -> `fence.proxy.async.shared::cta` -> `cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32`
// (the copy engine's NON-TENSOR bulk reduction, one instruction a 256-byte row from the warp's first lane, a bulk group a
// trip, the group before last waited read before its staging rows are written again), and its two halves apart: the STAGING
// alone (TMEM -> registers -> st.shared -> fence, no reduction) and the BULK REDUCTION alone (from rows staged once). Channel c
// adds c + 1, so a channel moved within its row is seen; the sums are held after the kernel's boundary.
// `l2_gather<PATH, ROW>`: a warmed table of ROW-byte rows every CTA shares (16 MiB, inside the L2), gathered by irregular row
// lists (an index array in global memory) into 64-row slots, two in flight: PATH 0 the copy engine's `tile::gather4` (one
// thread, 16 copies of four rows a slot, the slot's bytes completing its mbarrier), PATH 1 `cp.async.cg` 16 bytes a lane (one
// warp, a lane its two rows, each lane's copies arriving on the slot's mbarrier, `cp.async.mbarrier.arrive.noinc`); a
// consumer warp waits each slot and reads it, then frees it. The destination layout is the same: a slot's rows in order, ROW bytes
// each, no swizzle. `tma_tile<STAGES>`: contiguous 2D tiles (8 or 16 KiB: 64 or 128 rows of 128 bytes) of the 1 GiB table into
// shared memory by `cp.async.bulk.tensor` tile mode, STAGES in flight, each completing its mbarrier for a consumer warp.
#pragma once
#include <cuda.h>

#include <string>

#include "bulkrows.cuh"
#include "diag_tensor.cuh"
#include "diagnose.cuh"

namespace probes {

constexpr int kRedRows = 1024, kRedChannels = 64;

//: a reduction launch: its passes, whether rotated (each CTA's start the high word of its index x 1024 x `inv`, 2^32 over the CTAs),
//: the denominator add, the tensor sequence's steps beside (0: none) and its descriptor
struct RedArgs {
  int passes, rotated, den, mma_steps;
  uint32_t idesc, inv;
};

__global__ void __launch_bounds__(kThreads, 1) red_rows(RedArgs q, float* rows, float* den, uint32_t* err, unsigned long long* st,
                                                        Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint8_t a_tile[4096];
  __shared__ __align__(1024) uint8_t b_tile[8192];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bars[2];
  tc_tiles<kF16>(a_tile, b_tile, sizeof(b_tile), 0, 128);
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bars[0]), 1);
    bar_init(smem_of(&bars[1]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (w < 4) {
    const int start = q.rotated ? static_cast<int>(__umulhi(blockIdx.x * kRedRows, q.inv)) & ~3 : 0;
    const uint32_t den_lane = q.den && lane == 0;
#pragma unroll 1
    for (int pass = 0; pass < q.passes; ++pass)
#pragma unroll 4
      for (int i = w; i < kRedRows; i += 4) {
        const int row = (start + i) % kRedRows;
        asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(rows + row * kRedChannels + 2 * lane), "f"(1.0f), "f"(1.0f) : "memory");
        asm volatile("{.reg .pred p; setp.ne.b32 p, %2, 0; @p red.global.add.f32 [%0], %1;}" ::"l"(den + row), "f"(1.0f), "r"(den_lane) : "memory");
      }
    if (lane == 0) stamp(st, w);
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    if (lane == 0) stamp(st, 4 + w);
  } else if (w == 4 && lane == 0 && q.mma_steps > 0) {
    const uint64_t ad = tc_desc(smem_of(a_tile)), bd = tc_desc(smem_of(b_tile));
    const uint32_t b0 = smem_of(&bars[0]), b1 = smem_of(&bars[1]);
    const uint32_t none[4] = {0, 0, 0, 0};
    const int groups = q.mma_steps / 8;
#pragma unroll 1
    for (int g = 0; g < groups; ++g) {
#pragma unroll
      for (int k = 0; k < 8; ++k) dmma<kF16, false, false>(base, 0, ad, bd, q.idesc, static_cast<uint32_t>(g != 0 || k != 0), none);
      tc_commit((g & 1) ? b1 : b0);
      if (g >= 1) dwait((g & 1) ? b0 : b1, ((g - 1) >> 1) & 1, err);
    }
    dwait(((groups - 1) & 1) ? b1 : b0, ((groups - 1) >> 1) & 1, err);
    stamp(st, 8);
  }
  span_end(s);
  tm_sync();
  tm_free(base);
#endif
}

//: A REDUCTION CASE: p = {rotated, a denominator add a row, a tensor sequence beside}. Every launch of the case adds into the
//: same rows (zeroed once before), so each channel's sum is the launches x the CTAs x the passes, exact in f32
inline void red_case(Diag& x, const DiagCase& c) {
  const int S = x.d.sms, passes = x.quick ? 1 : 8;
  Result r;
  r.c = &c;
  float* rows = reinterpret_cast<float*>(x.d.dst);
  float* den = rows + kRedRows * kRedChannels;
  CK(cudaMemset(rows, 0, (kRedRows * kRedChannels + kRedRows) * 4));
  occupy(red_rows);
  const RedArgs q{passes, static_cast<int>(c.p[0]), static_cast<int>(c.p[1]), c.p[2] ? 8192 : 0, idesc_f16(128, 128),
                  static_cast<uint32_t>((1ull << 32) / S)};
  std::vector<Sample> t = timed(x, S, [&] { red_rows<<<S, kThreads, kDiagOccupy>>>(q, rows, den, x.err, x.stamps, x.d.spans); });
  const int launches = x.quick ? 1 : 1 + kDiagRepeats;
  std::vector<float> got(kRedRows * kRedChannels + kRedRows);
  CK(cudaMemcpy(got.data(), rows, got.size() * 4, cudaMemcpyDeviceToHost));
  const float want = static_cast<float>(launches) * S * passes;
  long long wrong = 0, checked = 0;
  for (int i = 0; i < kRedRows * kRedChannels; ++i, ++checked) wrong += got[i] != want;
  for (int i = 0; i < kRedRows; ++i, ++checked) wrong += got[kRedRows * kRedChannels + i] != (q.den ? want : 0.0f);
  r.check(counted(wrong, checked, "channels' and denominators' sums after the kernels' boundary"));
  r.check(waits_check(x, S));
  const double per128 = static_cast<double>(passes) * kRedRows * 256 / 128;
  const auto last = [](const Sample& a, int first) {
    double m = 0;
    for (int i = first; i < first + 4; ++i)
      if (!std::isnan(a.stamps[i])) m = std::max(m, a.stamps[i]);
    return m;
  };
  r.add("issue_cycles_per_128B", "cycles to issue a 128 useful bytes an SM (the drain warps' last reduction issued)",
        cycles(x, t, per128, [&](const Sample& a) { return last(a, 0); }));
  r.add("performed_cycles_per_128B", "cycles a 128 useful bytes an SM to the drain warps' fence after their reductions",
        cycles(x, t, per128, [&](const Sample& a) { return last(a, 4); }));
  r.add("kernel_ns", "the launch's time, event to event (the kernel's boundary)", cycles(x, t, card_ghz(x), [](const Sample& a) { return a.event_ns; }));
  if (q.mma_steps)
    r.add("mma_cycles_per_step", "the tensor sequence beside it: cycles a step",
          cycles(x, t, q.mma_steps, [](const Sample& a) { return a.stamps[8]; }));
  r.member("passes", std::to_string(passes));
  write_result(x, r);
}

// ---- the bulk-row reduction, from tensor memory

enum BulkRedMode : int { kTmemRedV2 = 0, kTmemRedV4 = 1, kTmemBulk = 2, kStageOnly = 3, kSmemBulk = 4 };
constexpr const char* kBulkRedNames[] = {"tmem.red_v2", "tmem.red_v4", "tmem.bulk", "tmem.stage", "smem.bulk"};
//: a row's instructions in the listing's loop (`//probes:sm100a_kernels`): its share of the trip's one LDTM.x8 and the loop's
//: own beside what each mode issues a row. HELD BY THE BUILD: sm_100a.declarations.json bounds each mode's loop's instructions
//: (the checker's count: every block of the loop, the assembler's divergence fallback among them) and the instructions it
//: times in it exactly, so a build whose loop differs refuses and these counts are never stale
constexpr const char* kBulkRedSass[] = {
    "a trip of 4 rows, 31 instructions: LDTM.x8, 4 REDG.E.ADD.F32x2 (a row each), their addresses and the loop's own (~8 a row)",
    "a trip of 4 rows, 23 instructions: LDTM.x8, 2 REDG.E.ADD.F32x4 (a row pair each), their addresses and the loop's own (~6 a row)",
    "a trip of 4 rows, 119 instructions on the loop's path (137 with the assembler's divergence fallback for the staging, never "
    "run by a converged warp): LDTM.x8, 4 STS.64, MEMBAR.ALL.CTA and FENCE.VIEW.ASYNC.S (the proxy fence), DEPBAR (the group "
    "before last read), 4 UBLKRED.G.S.ADD.F32.RN (a row each, each in the assembler's ELECT / R2UR.BROADCAST loop over the "
    "issuing lane: its operands made uniform), the commit (UTMACMDFLUSH) and the loop's own (~30 a row)",
    "a trip of 4 rows, 31 instructions on the loop's path (50 with the assembler's divergence fallback for the staging, never run "
    "by a converged warp): LDTM.x8, 4 STS.64, MEMBAR.ALL.CTA and FENCE.VIEW.ASYNC.S, and the loop's own (~8 a row)",
    "a trip of 4 rows, 91 instructions (100 with the pass loop's own around it): DEPBAR, 4 UBLKRED.G.S.ADD.F32.RN each in its "
    "ELECT / R2UR.BROADCAST loop, the commit (UTMACMDFLUSH), the addresses and the loop's own (~23 a row)"};
//: the rows a trip (one `tcgen05.ld.32x32b.x8`: 8 columns, 4 rows of 2 or 2 row pairs of 4), a warp's rows a pass
constexpr int kBulkRedTrip = 4, kBulkRedWarpRows = kRedRows / 4;

//: the word tensor memory holds at (lane, column) of a warp's quarter: the channel's increment c + 1 (f32), channel c of the row
//: the column's: v2's lane l channels 2l + (column % 2); v4's lanes l < 16 and 16 + l channels 4 (l % 16) + (column % 4)
__device__ inline uint32_t bulk_red_word(int mode, uint32_t lane, int col) {
  const int l = static_cast<int>(lane % 32);
  const int c = mode == kTmemRedV4 ? 4 * (l % 16) + col % 4 : 2 * l + col % 2;
  return __float_as_uint(static_cast<float>(c + 1));
}

template <int MODE>
__global__ void __launch_bounds__(kThreads, 1) bulk_red(RedArgs q, float* rows, uint32_t* staged, unsigned long long* st, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  //: a warp's staging rows: two trips of 4 rows, 256 bytes each (16-byte aligned, as the bulk copy needs)
  __shared__ __align__(128) float stage[4][2 * kBulkRedTrip][kRedChannels];
  __shared__ uint32_t base_s;
  tm_alloc(&base_s);
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, 512, [](uint32_t lane, int col) { return bulk_red_word(MODE, lane, col); });
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (MODE == kSmemBulk && w < 4)
    for (int i = lane; i < 2 * kBulkRedTrip * kRedChannels; i += 32) stage[w][i / kRedChannels][i % kRedChannels] = static_cast<float>(i % kRedChannels + 1);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  if (w < 4) {
    const int start = q.rotated ? static_cast<int>(__umulhi(blockIdx.x * kRedRows, q.inv)) & ~3 : 0;
    const uint32_t quarter = base + ((32u * w) << 16);
    //: the warp's k-th row of its list: (start + w + 4 k) mod 1024
    const auto row_of = [&](int k) { return static_cast<uint32_t>(start + w + 4 * k) & (kRedRows - 1); };
    uint32_t r[8] = {};
    const auto use = [&](int t) {
      //: the trip t's 4 rows (its fragment in r): reduced, staged, or both
      if constexpr (MODE == kTmemRedV2) {
#pragma unroll
        for (int j = 0; j < kBulkRedTrip; ++j)
          asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(rows + row_of(kBulkRedTrip * t + j) * kRedChannels + 2 * lane),
                       "f"(__uint_as_float(r[2 * j])), "f"(__uint_as_float(r[2 * j + 1])) : "memory");
      } else if constexpr (MODE == kTmemRedV4) {
#pragma unroll
        for (int j = 0; j < kBulkRedTrip / 2; ++j)
          asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                       ::"l"(rows + row_of(kBulkRedTrip * t + 2 * j + lane / 16) * kRedChannels + 4 * (lane % 16)),
                       "f"(__uint_as_float(r[4 * j])), "f"(__uint_as_float(r[4 * j + 1])), "f"(__uint_as_float(r[4 * j + 2])),
                       "f"(__uint_as_float(r[4 * j + 3])) : "memory");
      } else {
        const int set = t & 1;
        if constexpr (MODE != kSmemBulk) {
          //: the staging rows of the trip two before are read by their bulk group: waited (at most one group outstanding)
          if (MODE == kTmemBulk && lane == 0) asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
          __syncwarp();
#pragma unroll
          for (int j = 0; j < kBulkRedTrip; ++j)
            *reinterpret_cast<float2*>(&stage[w][kBulkRedTrip * set + j][2 * lane]) = make_float2(__uint_as_float(r[2 * j]), __uint_as_float(r[2 * j + 1]));
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncwarp();
        } else if (lane == 0) {
          asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
        }
        if (MODE != kStageOnly && lane == 0) {
#pragma unroll
          for (int j = 0; j < kBulkRedTrip; ++j)
            asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 256;"
                         ::"l"(rows + row_of(kBulkRedTrip * t + j) * kRedChannels), "r"(smem_of(&stage[w][kBulkRedTrip * set + j][0])) : "memory");
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
      }
    };
    constexpr int trips = kBulkRedWarpRows / kBulkRedTrip;
#pragma unroll 1
    for (int pass = 0; pass < q.passes; ++pass) {
#pragma unroll 1
      for (int t = 0; t <= trips; ++t) {
        //: the trip before's fragment landed (one wait), used; then this trip's fragment loaded (8 columns: rows 4t to 4t + 3,
        //: or row pairs 2t and 2t + 1), read only by the next trip
        if constexpr (MODE != kSmemBulk) asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        if (t > 0) use(t - 1);
        if (t < trips) {
          if constexpr (MODE != kSmemBulk)
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                         : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                         : "r"(quarter + 8 * t));
        }
      }
    }
    if (lane == 0) stamp(st, w);
    if ((MODE == kTmemBulk || MODE == kSmemBulk) && lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    if (lane == 0) stamp(st, 4 + w);
  }
  span_end(s);
  if (MODE >= kTmemBulk && w < 4) {
    //: the last trip's staging rows, a lane its own words: each channel's c + 1 (the staged words checked; what keeps the
    //: staging alone's stores)
    uint32_t bad = 0;
    const int set = (kBulkRedWarpRows / kBulkRedTrip - 1) & 1;
#pragma unroll
    for (int j = 0; j < kBulkRedTrip; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) bad += stage[w][kBulkRedTrip * set + j][2 * lane + h] != static_cast<float>(2 * lane + h + 1);
    staged[blockIdx.x * 128 + threadIdx.x] = bad;
  }
  tm_sync();
  tm_free(base);
#endif
}

//: A BULK-ROW REDUCTION CASE: p = {mode, rotated}. Every launch adds into the same rows (zeroed once before): each channel c's sum
//: is (c + 1) x the launches x the CTAs x the passes, exact in f32 (at most 64 x 8 x 148 x 8 < 2^24); the staging alone adds
//: nothing (its rows held at 0)
inline void bulk_red_case(Diag& x, const DiagCase& c) {
  const int mode = static_cast<int>(c.p[0]), S = x.d.sms, passes = x.quick ? 1 : 8;
  Result r;
  r.c = &c;
  float* rows = reinterpret_cast<float*>(x.d.dst);
  CK(cudaMemset(rows, 0, kRedRows * kRedChannels * 4));
  const auto k = mode == kTmemRedV2 ? bulk_red<kTmemRedV2> : mode == kTmemRedV4 ? bulk_red<kTmemRedV4>
               : mode == kTmemBulk ? bulk_red<kTmemBulk> : mode == kStageOnly ? bulk_red<kStageOnly> : bulk_red<kSmemBulk>;
  occupy(k);
  const RedArgs q{passes, static_cast<int>(c.p[1]), 0, 0, 0, static_cast<uint32_t>((1ull << 32) / S)};
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, kThreads, kDiagOccupy>>>(q, rows, x.d.sums, x.stamps, x.d.spans); });
  const int launches = x.quick ? 1 : 1 + kDiagRepeats;
  std::vector<float> got(kRedRows * kRedChannels);
  CK(cudaMemcpy(got.data(), rows, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (int i = 0; i < kRedRows * kRedChannels; ++i, ++checked)
    wrong += got[i] != (mode == kStageOnly ? 0.0f : static_cast<float>(i % kRedChannels + 1) * launches * S * passes);
  r.check(counted(wrong, checked, "channels' sums after the kernels' boundary (channel c adds c + 1)"));
  if (mode >= kTmemBulk) {
    std::vector<uint32_t> bad(static_cast<size_t>(S) * 128);
    CK(cudaMemcpy(bad.data(), x.d.sums, bad.size() * 4, cudaMemcpyDeviceToHost));
    long long n = 0;
    for (uint32_t b : bad) n += b;
    r.check(counted(n, static_cast<long long>(bad.size()) * 2 * kBulkRedTrip, "staged words of the last trip"));
  }
  r.check(waits_check(x, S));
  const double per128 = static_cast<double>(passes) * kRedRows * 256 / 128, rows_a_warp = static_cast<double>(passes) * kBulkRedWarpRows;
  const auto last = [](const Sample& a, int first) {
    double m = 0;
    for (int i = first; i < first + 4; ++i)
      if (!std::isnan(a.stamps[i])) m = std::max(m, a.stamps[i]);
    return m;
  };
  r.add("issue_cycles_per_128B", "cycles to issue a 128 useful bytes an SM (the drain warps' last issue)",
        cycles(x, t, per128, [&](const Sample& a) { return last(a, 0); }));
  r.add("performed_cycles_per_128B", "cycles a 128 useful bytes an SM to the drain warps' fence after their reductions (a bulk "
        "group's completion waited first)", cycles(x, t, per128, [&](const Sample& a) { return last(a, 4); }));
  r.add("issue_cycles_per_row", "cycles a drain warp takes to issue a row (its own span, 4 warps at once: the issue slots a row "
        "its sub-core gives it)", cycles(x, t, rows_a_warp, [&](const Sample& a) { return last(a, 0); }));
  r.add("kernel_ns", "the launch's time, event to event (the kernel's boundary)", cycles(x, t, card_ghz(x), [](const Sample& a) { return a.event_ns; }));
  r.member("passes", std::to_string(passes));
  r.member("instructions_a_row", json_text(kBulkRedSass[mode]));
  write_result(x, r);
}

// ---- the gather of a warmed table

//: the table's rows: 16 MiB of ROW-byte rows; a slot's 64 rows; a CTA's slots
constexpr uint32_t kGatherTableBytes = 16u << 20;
constexpr int kSlotRows = 64, kGatherSlots = 512;

//: the irregular row of slot j, row k of CTA `cta` (a hash: rows repeat across CTAs and slots, the table shared)
__host__ __device__ inline uint32_t gather_row(uint32_t cta, uint32_t j, uint32_t k, uint32_t rows) {
  uint32_t h = (cta * 0x9E3779B1u) ^ (j * 0x85EBCA77u) ^ (k * 0xC2B2AE3Du);
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 12;
  return h % rows;
}

template <int PATH, int ROW>
__global__ void __launch_bounds__(kThreads, 1) l2_gather(const __grid_constant__ CUtensorMap map, const uint32_t* table,
                                                         const uint32_t* idx, int slots, uint32_t* sums, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ __align__(8) uint64_t full[2], empty[2];
  constexpr int kSlotBytes = kSlotRows * ROW;
  if (threadIdx.x == 0) {
    for (int i = 0; i < 2; ++i) {
      bar_init(smem_of(&full[i]), PATH == 0 ? 1 : 32);
      bar_init(smem_of(&empty[i]), 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  span_begin(s);
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint32_t* mine = idx + static_cast<size_t>(blockIdx.x) * slots * kSlotRows;
  uint32_t sum = 0;
  if (w == 0) {
#pragma unroll 1
    for (int j = 0; j < slots; ++j) {
      const int st = j & 1, n = j >> 1;
      if (n > 0) dwait(smem_of(&empty[st]), (n - 1) & 1, err);
      const uint32_t slot = smem_of(dyn + st * kSlotBytes);
      if constexpr (PATH == 0) {
        if (lane == 0) {
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_of(&full[st])), "r"(kSlotBytes) : "memory");
#pragma unroll 4
          for (int q = 0; q < kSlotRows / 4; ++q) {
            const uint4 rws = reinterpret_cast<const uint4*>(mine + j * kSlotRows)[q];
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                ::"r"(slot + q * 4 * ROW), "l"(&map), "r"(0), "r"(rws.x), "r"(rws.y), "r"(rws.z), "r"(rws.w), "r"(smem_of(&full[st]))
                : "memory");
          }
        }
      } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int k = lane + 32 * h;
          const uint8_t* from = reinterpret_cast<const uint8_t*>(table) + static_cast<size_t>(mine[j * kSlotRows + k]) * ROW;
#pragma unroll
          for (int u = 0; u < ROW / 16; ++u)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(slot + k * ROW + 16 * u), "l"(from + 16 * u) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_of(&full[st])) : "memory");
      }
    }
  } else if (w == 1) {
#pragma unroll 1
    for (int j = 0; j < slots; ++j) {
      const int st = j & 1, n = j >> 1;
      dwait(smem_of(&full[st]), n & 1, err);
      const volatile uint32_t* slot = reinterpret_cast<const volatile uint32_t*>(dyn + st * kSlotBytes);
      sum += slot[lane * (ROW / 4)] + slot[(lane + 32) * (ROW / 4)];
      __syncwarp();
      bar_arrive_first(smem_of(&empty[st]));
    }
  }
  span_end(s);
  sums[blockIdx.x * kThreads + threadIdx.x] = sum;
#endif
}

//: A GATHER CASE: p = {path (0 gather4, 1 cp.async), row bytes}. The index array is the case's (in the general buffer), the
//: table the source's first 16 MiB (its words `word_of`'s), warmed by the warm-up launch
inline void gather_case(Diag& x, const DiagCase& c) {
  const int path = static_cast<int>(c.p[0]), row = static_cast<int>(c.p[1]), S = x.d.sms;
  const int slots = x.quick ? 4 : kGatherSlots;
  const uint32_t rows = kGatherTableBytes / row;
  Result r;
  r.c = &c;
  std::vector<uint32_t> idx(static_cast<size_t>(S) * slots * kSlotRows);
  for (int cta = 0; cta < S; ++cta)
    for (int j = 0; j < slots; ++j)
      for (int k = 0; k < kSlotRows; ++k) idx[(static_cast<size_t>(cta) * slots + j) * kSlotRows + k] = gather_row(cta, j, k, rows);
  CK(cudaMemcpy(x.scratch, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
  const CUtensorMap map = bulk_map(x.d.src, row, rows);
  using K = void (*)(const CUtensorMap, const uint32_t*, const uint32_t*, int, uint32_t*, uint32_t*, Span*);
  K k = path == 0 ? (row == 64 ? static_cast<K>(l2_gather<0, 64>) : static_cast<K>(l2_gather<0, 128>))
                  : (row == 64 ? static_cast<K>(l2_gather<1, 64>) : static_cast<K>(l2_gather<1, 128>));
  occupy(k);
  const uint32_t* table = reinterpret_cast<const uint32_t*>(x.d.src);
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, kThreads, kDiagOccupy>>>(map, table, x.scratch, slots, x.d.sums, x.err, x.d.spans); });
  std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads);
  CK(cudaMemcpy(got.data(), x.d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int lane = 0; lane < 32; ++lane, ++checked) {
      uint32_t want = 0;
      for (int j = 0; j < slots; ++j)
        for (int h = 0; h < 2; ++h)
          want += word_of(static_cast<uint64_t>(idx[(static_cast<size_t>(cta) * slots + j) * kSlotRows + lane + 32 * h]) * (row / 4));
      wrong += got[static_cast<size_t>(cta) * kThreads + 32 + lane] != want;
    }
  r.check(counted(wrong, checked, "consumer lanes' sums of the landed rows' first words"));
  r.check(waits_check(x, S));
  const double bytes = static_cast<double>(S) * slots * kSlotRows * row;
  std::vector<double> bw;
  for (const Sample& a : t) bw.push_back(bytes / a.span_ns);
  r.add("useful_bytes_per_ns", "the rows' bytes a nanosecond, every SM at once", bw);
  r.add("cycles_per_slot", "cycles a ready slot an SM (64 rows, the card's clock)", span_cycles(x, t, slots));
  r.member("in_flight_bytes", std::to_string(2 * kSlotRows * row));
  r.member("layout", json_text("a slot's rows in order, row-major, no swizzle (both paths)"));
  write_result(x, r);
}

// ---- contiguous tiles

//: a contiguous tile's map: the 1 GiB table as rows of 128 bytes (32 words), a box of `tile_rows` rows
inline CUtensorMap tile_map(void* base, uint32_t tile_rows) {
  void* entry = nullptr;
  cudaDriverEntryPointQueryResult found{};
  CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &found));
  CUtensorMap map{};
  const cuuint64_t dims[2] = {32, (1ull << 30) / 128}, strides[1] = {128};
  const cuuint32_t box[2] = {32, tile_rows}, element[2] = {1, 1};
  const CUresult r = reinterpret_cast<EncodeTiled>(entry)(&map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, base, dims, strides, box, element,
                                                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                                          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    std::fprintf(stderr, "tma_tile: cuTensorMapEncodeTiled refused the map (%d)\n", static_cast<int>(r));
    std::exit(2);
  }
  return map;
}

//: the row a CTA's tile t starts at
__host__ __device__ inline uint32_t tile_row(uint32_t cta, uint32_t t, uint32_t ctas, uint32_t tile_rows) {
  return static_cast<uint32_t>((static_cast<uint64_t>(t) * ctas + cta) * tile_rows % ((1ull << 30) / 128));
}

template <int STAGES>
__global__ void __launch_bounds__(kThreads, 1) tma_tile(const __grid_constant__ CUtensorMap map, int tiles, int tile_rows, uint32_t* sums,
                                                        uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ __align__(8) uint64_t full[STAGES], empty[STAGES];
  const int bytes = tile_rows * 128;
  if (threadIdx.x == 0) {
    for (int i = 0; i < STAGES; ++i) {
      bar_init(smem_of(&full[i]), 1);
      bar_init(smem_of(&empty[i]), 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  span_begin(s);
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  uint32_t sum = 0;
  if (threadIdx.x == 0) {
#pragma unroll 1
    for (int t = 0; t < tiles; ++t) {
      const int st = t % STAGES, n = t / STAGES;
      if (n > 0) dwait(smem_of(&empty[st]), (n - 1) & 1, err);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_of(&full[st])), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(smem_of(dyn + st * bytes)), "l"(&map), "r"(0), "r"(tile_row(blockIdx.x, t, gridDim.x, tile_rows)),
                     "r"(smem_of(&full[st]))
                   : "memory");
    }
  } else if (w == 1) {
#pragma unroll 1
    for (int t = 0; t < tiles; ++t) {
      const int st = t % STAGES, n = t / STAGES;
      dwait(smem_of(&full[st]), n & 1, err);
      const volatile uint32_t* tile = reinterpret_cast<const volatile uint32_t*>(dyn + st * bytes);
      sum += tile[lane * (bytes / 128)];
      __syncwarp();
      bar_arrive_first(smem_of(&empty[st]));
    }
  }
  span_end(s);
  sums[blockIdx.x * kThreads + threadIdx.x] = sum;
#endif
}

//: A CONTIGUOUS-TILE CASE: p = {tile bytes (8192 or 16384), stages (1 or 2)}
inline void tile_case(Diag& x, const DiagCase& c) {
  const int bytes = static_cast<int>(c.p[0]), stages = static_cast<int>(c.p[1]), S = x.d.sms, tiles = x.quick ? 4 : 1024;
  const int tile_rows = bytes / 128;
  Result r;
  r.c = &c;
  const CUtensorMap map = tile_map(x.d.src, tile_rows);
  const auto k = stages == 1 ? tma_tile<1> : tma_tile<2>;
  occupy(k);
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, kThreads, kDiagOccupy>>>(map, tiles, tile_rows, x.d.sums, x.err, x.d.spans); });
  std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads);
  CK(cudaMemcpy(got.data(), x.d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int lane = 0; lane < 32; ++lane, ++checked) {
      uint32_t want = 0;
      for (int tt = 0; tt < tiles; ++tt)
        want += word_of(static_cast<uint64_t>(tile_row(cta, tt, S, tile_rows)) * 32 + static_cast<uint64_t>(lane) * (bytes / 128));
      wrong += got[static_cast<size_t>(cta) * kThreads + 32 + lane] != want;
    }
  r.check(counted(wrong, checked, "consumer lanes' sums of the landed tiles' words"));
  r.check(waits_check(x, S));
  const double total = static_cast<double>(S) * tiles * bytes;
  std::vector<double> bw;
  for (const Sample& a : t) bw.push_back(total / a.span_ns);
  r.add("bytes_per_ns", "the tiles' bytes a nanosecond, every SM at once", bw);
  r.add("cycles_per_tile", "cycles a consumer-ready tile an SM (the card's clock)", span_cycles(x, t, tiles));
  write_result(x, r);
}

}  // namespace probes
