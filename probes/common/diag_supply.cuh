// probes/common/diag_supply.cuh -- CONTENTION AND SUPPLY (docs/specs/probes/diagnostics.md#contention-and-supply), sm_100a's alone.
//
// `red_rows`: four drain warps a CTA (warps 0-3) reduce into 1,024 rows of 64 f32 channels (256 bytes), a row a warp
// instruction (`red.global.add.v2.f32`, a lane its two channels), warp w the rows w, w + 4, ...; every CTA the same rows each
// pass, IN PHASE (every CTA from row 0) or ROTATED (CTA b from row 1024 b / CTAs, a multiple of 4: the warps' spacing kept),
// the same multiset of rows either way; optionally a scalar denominator add a row (its first lane, `red.global.add.f32`) and an
// independent M128 N128 SS tensor sequence beside (warp 4's first lane). Each drain warp stamps its last issue, and again after a
// `fence.acq_rel.gpu` (its reductions performed); the sums are held after the kernel's boundary.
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
