// probes/common/bulkrows.cuh -- THE COPY ENGINE'S FOUR-ROW COPIES (docs/specs/floor/floor.md#the-probes): sm_100a's
// `cp.async.bulk.tensor` `tile::gather4` (four rows of a 2D tensor at four row indices into shared memory, completed on an
// mbarrier) and `tile::scatter4` (four rows out of shared memory to four row indices, a bulk group), a row (`bulk.rows`) an
// operation and a row size: the rows' bytes a nanosecond, every SM at once. A tensor is a table as a 2D tensor of 32-bit words,
// `row_bytes / 4` words a row (a tensor map the host builds, `cuTensorMapEncodeTiled` through the runtime's driver entry point,
// no link to the driver): the gather's the scattered read's table (`scatter_table`: kScatterL2s of the card's L2s at least, 4
// GiB of its own on a B200, so a gathered row's sector-mates, the rows sharing its 32-byte sector or the L2's fetch, were
// gathered by a recent launch by a chance of 1 in 20 at most), the scatter's a destination of the same size of its own
// (`bulk_destination`: a scattered row's sector-mates written by a recent launch, and still dirty in the L2, by the same chance
// at most); a copy's box is one row of
// the tensor, the four rows at four row indices a copy. A CTA an SM, one thread issuing (the engine's own work is the rate
// measured), kBulkCopies copies each (kBulkRowsPerCta rows), the row indices a bijective scramble of the copies' running index
// over the launches (a multiplier odd modulo the table's rows; the launch's index a term of it), so no two copies of a launch
// touch one row, each launch touches rows the ones before it did not, and the rows are scattered over the table far past the
// L2. The copies in flight are swept: a gather's D a trip, TWO TRIPS IN FLIGHT (each trip its own tiles and barrier, the trip
// before waited for after a trip's copies issue, as the tensor step's groups are: the engine never drains between trips), D 4
// to 128 (128 KB of tiles at 128, dynamic shared memory, as many rows in flight as a latency-bound engine needs: a gather's
// rate rises with its copies in flight until the engine or HBM binds); a scatter's D 4, 8, 16 (posted writes, the group before
// the last waited for). Exact: the last trip's tiles read back against the table's words (a gather: the words its copies
// landed alone, a slot's first 4 x ROW bytes; the rest of a 512-byte slot is never written below 128-byte rows and holds what
// earlier kernels left in shared memory), and the rows the last trip scattered read back from the destination against the
// tile's words (a scatter).
#pragma once
#include <cuda.h>

#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"
#include "scatter.cuh"

namespace probes {

//: the copies a CTA issues (each four rows), the rows of a row size's table, and a tile's room (four rows of the largest row)
constexpr int kBulkCopies = 4096, kBulkRowsPerCta = 4 * kBulkCopies, kBulkTileWords = 128;
//: the scramble's odd multiplier
constexpr uint32_t kBulkMul = 2654435761u;

//: the table row copy `c` row `j` of CTA `cta` of `ctas` in the launch `launch` is at (`rows` a power of two, past a launch's
//: rows): a bijection of its running index over the launches (rows wrap only after the table's rows: a launch is
//: kBulkRowsPerCta rows an SM, so a B200's 4 GiB table, 148 SMs, wraps after about 110 launches at 16 bytes and 14 at 128)
__host__ __device__ inline uint32_t bulk_row(uint32_t launch, uint32_t ctas, uint32_t cta, uint32_t c, uint32_t j, uint32_t rows) {
  return (((launch * ctas + cta) * kBulkCopies + c) * 4 + j) * kBulkMul & (rows - 1);
}

//: the word of tile slot `k` at `w` a scatter writes
__host__ __device__ inline uint32_t bulk_tile_word(uint32_t cta, uint32_t k, uint32_t w) {
  return (cta * 31u + k + 1u) * 0x9E3779B1u + w * 2654435761u;
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define PROBES_BULK_SM100 1
#endif

//: a wait on a trip's barrier, bounded (`bounded_wait`: a hang is recorded and its launch ends)
__device__ __forceinline__ void bulk_wait(uint32_t bar, uint32_t parity) {
#ifdef PROBES_BULK_SM100
  bounded_wait(bar, parity);
#endif
}

//: GATHER4: the CTA's thread 0 issues D copies a trip, each four rows into its own tile of the trip's stage (trip t's tiles and
//: barrier the stage t & 1), then waits for the trip before it: two trips in flight; `trips` trips, the last two waited for;
//: then every thread sums the words of the last trip's tiles it holds that the copies landed (a slot's first ROW words: four
//: rows of ROW / 4; the slot's tail is never written below 128-byte rows, `bulk_landed`). Its tiles are dynamic shared memory,
//: 2 x D tiles of kBulkTileWords words (`bulk_gather_smem`)
template <int D>
constexpr int bulk_gather_smem() { return 2 * D * kBulkTileWords * 4; }

//: whether word `w` of a trip's tiles is one a gather of ROW-byte rows landed: a slot's first ROW words (four rows of ROW / 4)
template <int ROW>
__host__ __device__ constexpr bool bulk_landed(uint32_t w) { return w % kBulkTileWords < static_cast<uint32_t>(ROW); }

template <int ROW, int D>
__global__ void __launch_bounds__(kThreads, 1) bulk_gather(const __grid_constant__ CUtensorMap map, uint32_t rows, uint32_t launch,
                                                          uint32_t* sums, Span* s) {
  extern __shared__ __align__(128) uint32_t tiles[];
  __shared__ __align__(8) uint64_t bars[2];
  const uint32_t at = shared_address(tiles), b0 = shared_address(&bars[0]), b1 = shared_address(&bars[1]);
  constexpr uint32_t bytes = 4 * ROW;
  constexpr int trips = kBulkCopies / D;
  if (threadIdx.x == 0) {
#ifdef PROBES_BULK_SM100
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(b0));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(b1));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  }
  __syncthreads();
  span_begin(s);
  if (threadIdx.x == 0) {
#pragma unroll 1
    for (int t = 0; t < trips; ++t) {
#ifdef PROBES_BULK_SM100
      const uint32_t b = (t & 1) ? b1 : b0, stage = at + static_cast<uint32_t>(t & 1) * D * kBulkTileWords * 4;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(D * bytes) : "memory");
#pragma unroll
      for (int k = 0; k < D; ++k) {
        const uint32_t c = t * D + k, dst = stage + k * kBulkTileWords * 4;
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
            ::"r"(dst), "l"(&map), "r"(0), "r"(bulk_row(launch, gridDim.x, blockIdx.x, c, 0, rows)),
              "r"(bulk_row(launch, gridDim.x, blockIdx.x, c, 1, rows)), "r"(bulk_row(launch, gridDim.x, blockIdx.x, c, 2, rows)),
              "r"(bulk_row(launch, gridDim.x, blockIdx.x, c, 3, rows)), "r"(b) : "memory");
      }
#endif
      //: the trip before this one (its stage the next trip's): its n-th use of its barrier, parity n & 1
      if (t >= 1) bulk_wait((t & 1) ? b0 : b1, ((t - 1) >> 1) & 1);
    }
    bulk_wait(((trips - 1) & 1) ? b1 : b0, ((trips - 1) >> 1) & 1);
  }
  __syncthreads();
  span_end(s);
  uint32_t sum = 0;
  const uint32_t* last = tiles + ((trips - 1) & 1) * D * kBulkTileWords;
  for (uint32_t w = threadIdx.x; w < D * kBulkTileWords; w += kThreads)
    if (bulk_landed<ROW>(w)) sum += last[w];
  warpline::sink(sums, sum);
}

//: SCATTER4: tiles of known words (slot k's), the CTA's thread 0 issues D scatters a trip, each four rows out of its own tile, one
//: bulk group a trip, the group before the last waited for (a tile is read, never written, so the copies in flight only
//: contend), and the last trip's rows waited for whole
template <int ROW, int D>
__global__ void __launch_bounds__(kThreads, 1) bulk_scatter(const __grid_constant__ CUtensorMap map, uint32_t rows, uint32_t launch,
                                                           Span* s) {
  __shared__ __align__(128) uint32_t tiles[D * kBulkTileWords];
  for (uint32_t w = threadIdx.x; w < D * kBulkTileWords; w += kThreads)
    tiles[w] = bulk_tile_word(blockIdx.x, w / kBulkTileWords, w % kBulkTileWords);
#ifdef PROBES_BULK_SM100
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
  __syncthreads();
  const uint32_t at = shared_address(tiles);
  span_begin(s);
  if (threadIdx.x == 0) {
#pragma unroll 1
    for (int t = 0; t < kBulkCopies / D; ++t) {
#ifdef PROBES_BULK_SM100
#pragma unroll
      for (int k = 0; k < D; ++k) {
        const uint32_t c = t * D + k, src = at + k * kBulkTileWords * 4;
        asm volatile(
            "cp.async.bulk.tensor.2d.global.shared::cta.tile::scatter4.bulk_group [%0, {%1, %2, %3, %4, %5}], [%6];"
            ::"l"(&map), "r"(0), "r"(bulk_row(launch, gridDim.x, blockIdx.x, c, 0, rows)),
              "r"(bulk_row(launch, gridDim.x, blockIdx.x, c, 1, rows)), "r"(bulk_row(launch, gridDim.x, blockIdx.x, c, 2, rows)),
              "r"(bulk_row(launch, gridDim.x, blockIdx.x, c, 3, rows)), "r"(src) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
#endif
    }
#ifdef PROBES_BULK_SM100
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
  }
  __syncthreads();
  span_end(s);
}

//: the driver's tiled tensor-map encoder, through the runtime's entry point
using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

//: the 2D tensor of a table of `rows` rows of ROW bytes at `base`: 32-bit elements, a box of one row, no swizzle
inline CUtensorMap bulk_map(void* base, uint32_t row_bytes, uint32_t rows) {
  void* entry = nullptr;
  cudaDriverEntryPointQueryResult found{};
  CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &found));
  if (found != cudaDriverEntryPointSuccess || !entry) {
    std::fprintf(stderr, "bulk.rows: the driver has no cuTensorMapEncodeTiled\n");
    std::exit(2);
  }
  CUtensorMap map{};
  const cuuint64_t dims[2] = {row_bytes / 4, rows}, strides[1] = {row_bytes};
  const cuuint32_t box[2] = {row_bytes / 4, 1}, element[2] = {1, 1};
  const CUresult r = reinterpret_cast<EncodeTiled>(entry)(
      &map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, base, dims, strides, box, element, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    std::fprintf(stderr, "bulk.rows: cuTensorMapEncodeTiled refused the table's map (%d)\n", static_cast<int>(r));
    std::exit(2);
  }
  return map;
}

//: the gather's last trip's tiles against the table: each thread's sum of the landed words it holds (`bulk_landed`)
template <int ROW, int D>
std::string bulk_gather_check(const Device& d, int row, int ctas, uint32_t rows, uint32_t launch) {
  std::vector<uint32_t> got(static_cast<size_t>(ctas) * kThreads);
  CK(cudaMemcpy(got.data(), d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
  const uint32_t words = row / 4;
  long long wrong = 0;
  for (int cta = 0; cta < ctas; ++cta) {
    std::vector<uint32_t> tile(D * kBulkTileWords, 0);
    for (int k = 0; k < D; ++k)
      for (uint32_t j = 0; j < 4; ++j) {
        const uint64_t at = static_cast<uint64_t>(bulk_row(launch, ctas, cta, kBulkCopies - D + k, j, rows)) * words;
        for (uint32_t c = 0; c < words; ++c) tile[k * kBulkTileWords + j * words + c] = word_of(at + c);
      }
    for (uint32_t t = 0; t < kThreads; ++t) {
      uint32_t want = 0;
      for (uint32_t w = t; w < D * kBulkTileWords; w += kThreads)
        if (bulk_landed<ROW>(w)) want += tile[w];
      wrong += got[static_cast<size_t>(cta) * kThreads + t] != want;
    }
  }
  return counted(wrong, static_cast<long long>(got.size()), "threads' sums of the tiles' words");
}

//: the scatter's last trip's rows read back from the destination against the tile's words
template <int D>
std::string bulk_scatter_check(const uint32_t* dst, int row, int ctas, uint32_t rows, uint32_t launch) {
  const uint32_t words = row / 4;
  std::vector<uint32_t> got(words);
  long long wrong = 0, checked = 0;
  for (int cta = 0; cta < ctas; ++cta)
    for (int k = 0; k < D; ++k)
      for (uint32_t j = 0; j < 4; ++j, ++checked) {
        const uint64_t at = static_cast<uint64_t>(bulk_row(launch, ctas, cta, kBulkCopies - D + k, j, rows)) * words;
        CK(cudaMemcpy(got.data(), dst + at, words * 4, cudaMemcpyDeviceToHost));
        bool same = true;
        for (uint32_t c = 0; c < words; ++c) same &= got[c] == bulk_tile_word(cta, k, j * words + c);
        wrong += !same;
      }
  return counted(wrong, checked, "rows of the last trip read back");
}

//: THE SCATTER'S DESTINATION, `bytes` (the gather's table's size: kScatterL2s of the card's L2s at least): the 1 GiB destination
//: where that is enough, else a table of its own, allocated once and never filled (the check reads back only the rows written)
inline uint32_t* bulk_destination(Device& d, uint64_t bytes) {
  static uint32_t* own = nullptr;
  if (bytes <= kUnits * 16) return reinterpret_cast<uint32_t*>(d.dst);
  if (!own) CK(cudaMalloc(&own, bytes));
  return own;
}

//: one `bulk.rows` measure: the operation (gather: 0, scatter: 1) at ROW bytes a row, the copies in flight swept (a gather's 4
//: to 128, two trips in flight; a scatter's 4, 8, 16)
template <int ROW>
void bulk_rows_of(Device& d, std::string_view fact, bool scatter) {
  if (d.prop.major != 10) {
    std::fprintf(stderr, "bulk.rows: a card of compute capability 10.x measures it; this card is %d.%d\n", d.prop.major, d.prop.minor);
    std::exit(2);
  }
  const int S = d.sms;
  //: a gather's table, the scattered read's (kScatterL2s of the L2s at least); a scatter's, a destination of its size
  const ScatterTable table = scatter_table(d);
  const uint64_t table_bytes = table.units * 16;
  const uint32_t rows = static_cast<uint32_t>(table_bytes / ROW);
  uint32_t* const dst = scatter ? bulk_destination(d, table_bytes) : nullptr;
  const CUtensorMap map = scatter ? bulk_map(dst, ROW, rows) : bulk_map(const_cast<uint4*>(table.src), ROW, rows);
  //: every launch's index, the scramble's term (each launch new rows); the check reads the last's
  uint32_t launches = 0;
  const std::string key = std::string(", \"op\": \"") + (scatter ? "scatter4" : "gather4") + "\", \"row_bytes\": " + std::to_string(ROW);
  const auto words = [&](int D) {
    return std::string(scatter ? "tile::scatter4 out of shared memory" : "tile::gather4 into shared memory") + ", " +
           std::to_string(kBulkCopies) + " copies of four " + std::to_string(ROW) + "-byte rows at scrambled rows of a " +
           std::to_string(table_bytes >> 20) + " MB table a CTA, " + std::to_string(D) +
           (scatter ? " in flight" : " a trip, two trips in flight") + ", one thread issuing: the rows' bytes a nanosecond, every SM at once";
  };
  //: the table against the L2: a launch's rows (and their sectors' other rows) come back to the L2 only by chance
  const auto held = [&](uint64_t times) {
    counted(table_bytes < times * static_cast<uint64_t>(d.l2), 1,
            "the table's bytes at least " + std::to_string(times) + " x the L2's (" + std::to_string(table_bytes) + " against " +
                std::to_string(d.l2) + ")");
  };
  std::optional<Row> row;
  if (scatter) {
    row = sweep<4, 8, 16>([&](auto n) -> std::optional<Row> {
      constexpr int D = decltype(n)::value;
      return measure(d, S, static_cast<double>(S) * kBulkRowsPerCta * ROW, {std::string(fact), key, words(D), ""},
                     [&] { bulk_scatter<ROW, D><<<S, kThreads>>>(map, rows, ++launches, d.spans); },
                     [&] {
                       held(kScatterL2s);
                       return bulk_scatter_check<D>(dst, ROW, S, rows, launches);
                     });
    });
  } else {
    row = sweep<4, 8, 16, 32, 64, 128>([&](auto n) -> std::optional<Row> {
      constexpr int D = decltype(n)::value;
      const auto kernel = bulk_gather<ROW, D>;
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bulk_gather_smem<D>()));
      return measure(d, S, static_cast<double>(S) * kBulkRowsPerCta * ROW, {std::string(fact), key, words(D), ""},
                     [&] { kernel<<<S, kThreads, bulk_gather_smem<D>()>>>(map, rows, ++launches, d.sums, d.spans); },
                     [&] {
                       held(kScatterL2s);
                       return bulk_gather_check<ROW, D>(d, ROW, S, rows, launches);
                     });
    });
  }
  if (row) d.measures.push_back(*row);
}

inline void bulk_rows_run(Device& d, std::string_view fact, const Measure& m) {
  const bool scatter = m.b != 0;
  if (m.a == 16) return bulk_rows_of<16>(d, fact, scatter);
  if (m.a == 32) return bulk_rows_of<32>(d, fact, scatter);
  if (m.a == 64) return bulk_rows_of<64>(d, fact, scatter);
  if (m.a == 128) return bulk_rows_of<128>(d, fact, scatter);
  std::fprintf(stderr, "bulk.rows: no row of %lld bytes\n", m.a);
  std::exit(2);
}

//: the `bulk.rows` measure of `gather4` or `scatter4` at `row_bytes` (16, 32, 64 or 128) a row
constexpr Measure bulk_gather4(long long row_bytes) { return {&bulk_rows_run, row_bytes, 0}; }
constexpr Measure bulk_scatter4(long long row_bytes) { return {&bulk_rows_run, row_bytes, 1}; }

}  // namespace probes
