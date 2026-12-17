// probes/common/diag_producer.cuh -- GROUP 9, THE PRODUCER'S REQUEST (docs/specs/probes/diagnostics.md#the-groups-sm_100a), sm_100a's
// alone: the pieces a Blackwell producer kernel's schedule rests on beside the card's solve rows (`issue.kind`, `issue.placed`): an
// elected thread issues M128 N256 K16 bf16 steps into a 128-lane x 256-column f32 accumulator (lane a token, column a logit), its
// operands tile-mode tensor-map loads; solver warps drain it A ROW A LANE (`tcgen05.ld.32x32b.xN`: each thread its own token's
// row) and solve each row alone; the digits are stored to global memory. One CTA an SM of 256 threads (8 warps: 255 registers a
// thread, the most a wide load's registers need), every wait bounded (`dwait`).
//
// `pd_load<SHAPE, N, BATCH>`: THE DRAIN'S LOADS alone: `tcgen05.ld.sync.aligned.32x32b.xN` (N 16, 32, 64), INDEPENDENT (a trip's
//   BATCH loads into distinct registers, folded by the next trip after its one `tcgen05.wait::ld`, as group 2's burst: no add
//   of a trip reads its own loads, so its BATCH loads are in flight at once), on 4 warps (one a lane quarter, warp % 4) or 8 (two a
//   quarter, warp / 4 its 256-column half: disjoint column ranges); and (optional) `.16x64b.xN` and `.16x128b.xN`, the instruction's
//   16 lanes alternating between its quarter's low and high halves. Every word its place (lane << 16 | column); a thread's
//   (`.32x32b`) or a warp's (`.16x*`) sum held to the words its loads cover.
// `pd_sweep<N, OPS, WARPS, MODE>`: THE SWEEP: each of 4 warps its quarter's 32 rows x 256 columns of f32 logits in chunks of N,
//   the next chunk's load issued before the current chunk is consumed (one wait a chunk, two register buffers), one FMNMX a word
//   into a running max (OPS 1) or FMNMX, FADD and FFMA a word (OPS 3: the max, the sum and a scaled sum), the tile swept `tiles`
//   times, the next sweep's first chunk issued under the last chunk; on 8 warps over two tiles (warps 4 to 7 the columns 256 to
//   511). MODE: alone, BESIDE an M128 N256 K16 bf16 SS chain into the other 256 columns (warp 4, one lane elected once, groups
//   of 8 steps committed, the one before waited, until the solvers end), or the chain ALONE (a fixed count). Every row's max and
//   sums held, and the chain's accumulator (16 x its steps x A's lane value).
// `pd_tile<STAGES, BOXES>`: THE SUPPLY: tile-mode tensor-map loads of bf16 rows (`cp.async.bulk.tensor.2d` tile, an mbarrier a
//   stage), tiles of 128 or 256 rows of 128 or 512 bytes, swizzle none or 128B (a 512-byte row at 128B in four boxes of 128
//   bytes: a swizzled box's inner extent is at most its swizzle span), 1 or 2 stages, from a 2 MiB table every CTA reads or a
//   32 MiB table a distinct tile a CTA, both warmed into the L2 by the warm-up launch; a consumer warp reads a word a lane a tile
//   at its swizzled place (the layout held) and frees the stage.
// `pd_fed<N, DEPTH, RESIDENT>`: THE FED STEP: M128 NN K16 bf16 SS, B (and A, where not RESIDENT) streamed by the loads above in
//   stages of K 64 (a 128-byte swizzled box of N rows; A's 128 rows), DEPTH stages in flight, the issuer (warp 0, one lane elected
//   once) waiting a stage's full barrier before its four steps and committing them to its empty barrier; the producer (warp 1's
//   first lane) waiting the empty barrier before reloading. RESIDENT: A one 64 KiB tile (128 tokens x hidden 256) loaded before
//   the span, B a 2 MiB table (16 blocks of 256 rows x K 256), a tile 16 steps. STREAMED: K 4,096 a tile (256 steps), tile after
//   tile, A from a 512 MiB table (a distinct tile a CTA), B from a 16 MiB table every CTA reads or a 512 MiB one past the L2.
//   Both operands the 128B swizzle (UMMA's SWIZZLE_128B, K-major: 8-row atoms of 1,024 bytes, a K16 step 32 bytes along the
//   atom). Values A(r, k) = a(r) u(k), B(r, k) = b(r) v(k), small integers: every accumulator word of the last tile exact.
// `pd_store<MODE, WARPS>`: THE OUTPUT STORES on 4 or 8 warps, each CTA its own range of 16 KiB blocks (1 GiB a launch over the
//   card): DIRECT (`st.global.v4.u32`, 16 a warp back to back at 1 KiB strides, 512 contiguous bytes each), DIRECT beside 4
//   FFMA chains (32 FFMA a store), LANE (8 stores a lane contiguous, 128 bytes a lane, lanes 512 bytes apart) and STAGED
//   (`st.shared.v4` into the warp's 16 KiB block, `fence.proxy.async.shared::cta`, one `cp.async.bulk.global.shared::cta.bulk_group`
//   of the block, its read waited before the block is staged again). Every stored word (its index xor the launch's salt) held
//   after the kernel's boundary.
#pragma once
#include <cmath>
#include <string>

#include "bulkrows.cuh"
#include "diag_tmem.cuh"

namespace probes {

constexpr int kPdThreads = 256;

// ---- the drain's loads

enum PdShape : int { kPd32x32b = 0, kPd16x64b = 1, kPd16x128b = 2 };
constexpr const char* kPdShapeNames[] = {"32x32b", "16x64b", "16x128b"};
//: a load's registers a thread, columns an instruction and lanes an instruction
__host__ __device__ constexpr int pd_regs(int shape, int n) { return shape == kPd16x128b ? 2 * n : n; }
__host__ __device__ constexpr int pd_cols(int shape, int n) { return shape == kPd32x32b ? n : shape == kPd16x64b ? 2 * n : 4 * n; }
__host__ __device__ constexpr int pd_lanes(int shape) { return shape == kPd32x32b ? 32 : 16; }
//: instruction k of a trip: its lane offset in the warp's quarter (a 16-lane shape's halves alternate) and its first column
__host__ __device__ constexpr uint32_t pd_lane_of(int shape, int k) { return shape == kPd32x32b ? 0u : 16u * (k & 1); }
__host__ __device__ constexpr uint32_t pd_col_of(int shape, int n, int k) {
  return static_cast<uint32_t>((shape == kPd32x32b ? k : k / 2) * pd_cols(shape, n) % 256);
}

//: ONE `tcgen05.ld` of SHAPE and N into a thread's registers (no wait)
template <int SHAPE, int N>
__device__ __forceinline__ void pd_ld(uint32_t at, uint32_t (&r)[pd_regs(SHAPE, N)]) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  if constexpr (SHAPE == kPd32x32b && N == 16)
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
                 : "r"(at));
  else if constexpr (SHAPE == kPd32x32b && N == 32)
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15,"
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                   "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                   "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
                 : "r"(at));
  else if constexpr (SHAPE == kPd32x32b && N == 64)
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15,"
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31,"
                 "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47,"
                 "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                   "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                   "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]),
                   "=r"(r[32]), "=r"(r[33]), "=r"(r[34]), "=r"(r[35]), "=r"(r[36]), "=r"(r[37]), "=r"(r[38]), "=r"(r[39]),
                   "=r"(r[40]), "=r"(r[41]), "=r"(r[42]), "=r"(r[43]), "=r"(r[44]), "=r"(r[45]), "=r"(r[46]), "=r"(r[47]),
                   "=r"(r[48]), "=r"(r[49]), "=r"(r[50]), "=r"(r[51]), "=r"(r[52]), "=r"(r[53]), "=r"(r[54]), "=r"(r[55]),
                   "=r"(r[56]), "=r"(r[57]), "=r"(r[58]), "=r"(r[59]), "=r"(r[60]), "=r"(r[61]), "=r"(r[62]), "=r"(r[63])
                 : "r"(at));
  else if constexpr (SHAPE == kPd16x64b && N == 16)
    asm volatile("tcgen05.ld.sync.aligned.16x64b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
                 : "r"(at));
  else if constexpr (SHAPE == kPd16x64b && N == 32)
    asm volatile("tcgen05.ld.sync.aligned.16x64b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15,"
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                   "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                   "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
                 : "r"(at));
  else if constexpr (SHAPE == kPd16x64b && N == 64)
    asm volatile("tcgen05.ld.sync.aligned.16x64b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15,"
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31,"
                 "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47,"
                 "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                   "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                   "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]),
                   "=r"(r[32]), "=r"(r[33]), "=r"(r[34]), "=r"(r[35]), "=r"(r[36]), "=r"(r[37]), "=r"(r[38]), "=r"(r[39]),
                   "=r"(r[40]), "=r"(r[41]), "=r"(r[42]), "=r"(r[43]), "=r"(r[44]), "=r"(r[45]), "=r"(r[46]), "=r"(r[47]),
                   "=r"(r[48]), "=r"(r[49]), "=r"(r[50]), "=r"(r[51]), "=r"(r[52]), "=r"(r[53]), "=r"(r[54]), "=r"(r[55]),
                   "=r"(r[56]), "=r"(r[57]), "=r"(r[58]), "=r"(r[59]), "=r"(r[60]), "=r"(r[61]), "=r"(r[62]), "=r"(r[63])
                 : "r"(at));
  else if constexpr (SHAPE == kPd16x128b && N == 16)
    asm volatile("tcgen05.ld.sync.aligned.16x128b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15,"
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                   "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                   "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
                 : "r"(at));
  else if constexpr (SHAPE == kPd16x128b && N == 32)
    asm volatile("tcgen05.ld.sync.aligned.16x128b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15,"
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31,"
                 "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47,"
                 "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                   "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                   "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]),
                   "=r"(r[32]), "=r"(r[33]), "=r"(r[34]), "=r"(r[35]), "=r"(r[36]), "=r"(r[37]), "=r"(r[38]), "=r"(r[39]),
                   "=r"(r[40]), "=r"(r[41]), "=r"(r[42]), "=r"(r[43]), "=r"(r[44]), "=r"(r[45]), "=r"(r[46]), "=r"(r[47]),
                   "=r"(r[48]), "=r"(r[49]), "=r"(r[50]), "=r"(r[51]), "=r"(r[52]), "=r"(r[53]), "=r"(r[54]), "=r"(r[55]),
                   "=r"(r[56]), "=r"(r[57]), "=r"(r[58]), "=r"(r[59]), "=r"(r[60]), "=r"(r[61]), "=r"(r[62]), "=r"(r[63])
                 : "r"(at));
#endif
}

//: THE DRAIN'S LOADS: the first `warps` warps, `iters` trips of BATCH loads, folded a trip late (group 2's burst)
template <int SHAPE, int N, int BATCH>
__global__ void __launch_bounds__(kPdThreads, 1) pd_load(int iters, int warps, uint32_t* sums, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ uint32_t base_s;
  tm_alloc(&base_s);
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, 512, [](uint32_t lane, int col) { return place_word(lane, col); });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int w = threadIdx.x / 32;
  constexpr int R = pd_regs(SHAPE, N);
  uint32_t sum = 0;
  uint32_t r[BATCH][R] = {};
  if (w < warps) {
    const uint32_t at = base + ((32u * (w % 4)) << 16) + 256u * (w / 4);
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
      wait_ld();
#pragma unroll
      for (int k = 0; k < BATCH; ++k)
#pragma unroll
        for (int j = 0; j < R; ++j) sum += r[k][j];
#pragma unroll
      for (int k = 0; k < BATCH; ++k) pd_ld<SHAPE, N>(at + (pd_lane_of(SHAPE, k) << 16) + pd_col_of(SHAPE, N, k), r[k]);
    }
    wait_ld();
#pragma unroll
    for (int k = 0; k < BATCH; ++k)
#pragma unroll
      for (int j = 0; j < R; ++j) sum += r[k][j];
  }
  span_end(s);
  sums[blockIdx.x * kPdThreads + threadIdx.x] = sum;
  tm_sync();
  tm_free(base);
#endif
}

using PdLoadKernel = void (*)(int, int, uint32_t*, Span*);

inline PdLoadKernel pd_load_of(int shape, int n, int batch) {
  if (shape == kPd32x32b) {
    if (n == 16) return batch == 2 ? pd_load<kPd32x32b, 16, 2> : pd_load<kPd32x32b, 16, 4>;
    if (n == 32) return batch == 2 ? pd_load<kPd32x32b, 32, 2> : pd_load<kPd32x32b, 32, 4>;
    return pd_load<kPd32x32b, 64, 2>;
  }
  if (shape == kPd16x64b) return n == 16 ? pd_load<kPd16x64b, 16, 2> : n == 32 ? pd_load<kPd16x64b, 32, 2> : pd_load<kPd16x64b, 64, 2>;
  return n == 16 ? pd_load<kPd16x128b, 16, 2> : pd_load<kPd16x128b, 32, 2>;
}

//: the sum of the place words of lanes [lane0, lane0 + lanes) x columns [col0, col0 + cols), mod 2^32
inline uint32_t place_sum(uint32_t lane0, int lanes, uint32_t col0, int cols) {
  uint32_t sum = 0;
  for (int l = 0; l < lanes; ++l)
    for (int c = 0; c < cols; ++c) sum += place_word(lane0 + l, static_cast<int>(col0) + c);
  return sum;
}

//: A DRAIN LOAD CASE: p = {shape, N, batch, warps}. A `.32x32b` thread's sum held to its own row's words (lane = its quarter's
//: lane, its loads' columns) x the trips; a 16-lane shape's warp's sum (its 32 threads') to its loads' regions'
inline void pd_load_case(Diag& x, const DiagCase& c) {
  const int shape = static_cast<int>(c.p[0]), n = static_cast<int>(c.p[1]), batch = static_cast<int>(c.p[2]),
            warps = static_cast<int>(c.p[3]);
  const int S = x.d.sms, iters = x.quick ? 8 : 4096;
  Result r;
  r.c = &c;
  PdLoadKernel k = pd_load_of(shape, n, batch);
  occupy(k);
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, kPdThreads, kDiagOccupy>>>(iters, warps, x.d.sums, x.d.spans); });
  std::vector<uint32_t> got(static_cast<size_t>(S) * kPdThreads);
  CK(cudaMemcpy(got.data(), x.d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
  const int cols = pd_cols(shape, n), lanes = pd_lanes(shape);
  long long wrong = 0, checked = 0;
  for (int w = 0; w < warps; ++w) {
    const uint32_t q = 32u * (w % 4), cb = 256u * (w / 4);
    uint32_t warp_want = 0;
    std::vector<uint32_t> want(32, 0);
    for (int kk = 0; kk < batch; ++kk) {
      const uint32_t col0 = cb + pd_col_of(shape, n, kk);
      if (shape == kPd32x32b)
        for (int l = 0; l < 32; ++l) want[l] += place_sum(q + l, 1, col0, cols);
      else
        warp_want += place_sum(q + pd_lane_of(shape, kk), lanes, col0, cols);
    }
    for (int cta = 0; cta < S; ++cta) {
      uint32_t total = 0;
      for (int l = 0; l < 32; ++l) {
        const uint32_t g = got[static_cast<size_t>(cta) * kPdThreads + w * 32 + l];
        total += g;
        if (shape == kPd32x32b) {
          wrong += g != want[l] * static_cast<uint32_t>(iters);
          ++checked;
        }
      }
      if (shape != kPd32x32b) {
        wrong += total != warp_want * static_cast<uint32_t>(iters);
        ++checked;
      }
    }
  }
  r.check(counted(wrong, checked, shape == kPd32x32b ? "threads' sums of their rows' loaded words (place words x the trips)"
                                                     : "warps' sums of their loads' regions (place words x the trips)"));
  const double bytes = (shape == kPd16x128b ? 256.0 : 128.0) * n * batch * iters * warps;
  std::vector<double> rate;
  for (const Sample& a : t) rate.push_back(bytes / (a.ns * card_ghz(x)));
  r.add("bytes_per_cycle", "bytes a cycle an SM (the card's clock)", rate);
  r.add("cycles_per_instruction", "cycles a warp instruction a warp", span_cycles(x, t, static_cast<double>(batch) * iters));
  r.member("registers_a_thread", std::to_string(batch * pd_regs(shape, n)));
  write_result(x, r);
}

// ---- the sweep

enum PdSweepMode : int { kSweepAlone = 0, kSweepBeside = 1, kMmaAlone = 2 };
constexpr const char* kPdSweepModeNames[] = {"alone", "beside", "mma_alone"};
//: the logit at (row, column): small integers in [-30, 30], so every sum of a row is exact
__host__ __device__ constexpr int pd_logit(int row, int col) { return (row * 7 + col * 13) % 61 - 30; }
__host__ __device__ inline uint32_t pd_logit_bits(int row, int col) {
  const float f = static_cast<float>(pd_logit(row, col));
#ifdef __CUDA_ARCH__
  return __float_as_uint(f);
#else
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
#endif
}
//: the chain's groups a launch at most (8 steps each: 16 x 2 x the steps stays exact in f32)
constexpr int kPdChainCap = 32768;

//: the chain's shared tiles laid out as `tc_a_tile`'s and `tc_b_tile`'s, by any block size: A 128 rows x 32 bytes (bf16 1 in a
//: quarter's low 16 lanes, 2 in its high: `a_value(0, lane)`), B 256 rows x 32 bytes of bf16 1.0
__device__ __forceinline__ void pd_ab_tiles(uint8_t* a, uint8_t* b) {
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
    const int row = (i / 256) * 8 + (i % 128) / 16;
    const uint32_t bits = bf16_of(static_cast<float>(a_value(0, row)));
    a[i] = static_cast<uint8_t>((i & 1) ? bits >> 8 : bits & 0xFF);
  }
  for (int i = threadIdx.x; i < 8192; i += blockDim.x) b[i] = (i & 1) ? 0x3F : 0x80;
  tc_tiles_done();
}

//: THE SWEEP (and the chain beside it): `tiles` sweeps of the solver warps' tiles, the chain's `groups` (its cap where BESIDE:
//: it stops at the solvers' end). Stamps (ns): word 0 the last solver warp's end, 1 the chain's end
template <int N, int OPS, int WARPS, int MODE>
__global__ void __launch_bounds__(kPdThreads, 1) pd_sweep(int tiles, int groups, uint32_t* chk, uint32_t* steps_out, uint32_t* dump,
                                                          unsigned long long* st, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint8_t a_tile[4096];
  __shared__ __align__(1024) uint8_t b_tile[8192];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bars[2];
  __shared__ int solved;
  constexpr bool chain = MODE != kSweepAlone, sweep = MODE != kMmaAlone;
  if (chain) pd_ab_tiles(a_tile, b_tile);
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bars[0]), 1);
    bar_init(smem_of(&bars[1]), 1);
    solved = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, 512, [](uint32_t lane, int col) { return pd_logit_bits(static_cast<int>(lane), col); });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int w = threadIdx.x / 32;
  uint32_t check = 0;
  if (sweep && w < WARPS) {
    const uint32_t at = base + ((32u * (w % 4)) << 16) + 256u * (w / 4);
    constexpr int chunks = 256 / N;
    uint32_t buf[2][N];
    pd_ld<kPd32x32b, N>(at, buf[0]);
#pragma unroll 1
    for (int t = 0; t < tiles; ++t) {
      float m = __uint_as_float(0xFF800000u), sum = 0.0f, scaled = 0.0f;
#pragma unroll
      for (int c = 0; c < chunks; ++c) {
        //: chunk c landed; chunk c + 1 (the next sweep's first after the last) issued before chunk c is consumed
        wait_ld();
        pd_ld<kPd32x32b, N>(at + static_cast<uint32_t>(((c + 1) % chunks) * N), buf[(c + 1) & 1]);
#pragma unroll
        for (int j = 0; j < N; ++j) {
          const float v = __uint_as_float(buf[c & 1][j]);
          asm volatile("max.f32 %0, %0, %1;" : "+f"(m) : "f"(v));
          if constexpr (OPS == 3) {
            asm volatile("add.f32 %0, %0, %1;" : "+f"(sum) : "f"(v));
            asm volatile("fma.rn.f32 %0, %1, 0f3F000000, %0;" : "+f"(scaled) : "f"(v));
          }
        }
      }
      check += __float_as_uint(m) + 3u * __float_as_uint(sum) + 5u * __float_as_uint(scaled);
    }
    wait_ld();
    __syncwarp();
    if ((threadIdx.x & 31) == 0 && atomicAdd(&solved, 1) == WARPS - 1) stamp_ns(st, 0, s);
  } else if (chain && w == 4) {
    const uint32_t d = __shfl_sync(0xFFFFFFFFu, base, 0) + 256u, one = elect_one();
    const uint64_t ad = tc_desc(smem_of(a_tile)), bd = tc_desc(smem_of(b_tile));
    constexpr uint32_t id = idesc_f16(128, 256);
    int g = 0;
#pragma unroll 1
    while (g < groups) {
#pragma unroll
      for (int k = 0; k < 8; ++k) dmma_warp_ss(d, ad, bd, id, (g > 0 || k > 0) ? 1u : 0u, one);
      tc_commit_warp(smem_of(&bars[g & 1]), one);
      if (g >= 1) dwait(smem_of(&bars[(g - 1) & 1]), ((g - 1) >> 1) & 1, err);
      ++g;
      if (MODE == kSweepBeside && *reinterpret_cast<volatile int*>(&solved) == WARPS) break;
    }
    dwait(smem_of(&bars[(g - 1) & 1]), ((g - 1) >> 1) & 1, err);
    if ((threadIdx.x & 31) == 0) {
      steps_out[blockIdx.x] = 8u * static_cast<uint32_t>(g);
      stamp_ns(st, 1, s);
    }
  }
  span_end(s);
  chk[blockIdx.x * kPdThreads + threadIdx.x] = check;
  tm_sync();
  if (chain) tm_dump(base, 256, 256, dump);
  tm_free(base);
#endif
}

using PdSweepKernel = void (*)(int, int, uint32_t*, uint32_t*, uint32_t*, unsigned long long*, uint32_t*, Span*);

template <int N>
PdSweepKernel pd_sweep_n(int ops, int warps, int mode) {
  if (warps == 8) return ops == 1 ? pd_sweep<N, 1, 8, kSweepAlone> : pd_sweep<N, 3, 8, kSweepAlone>;
  if (mode == kSweepBeside) return ops == 1 ? pd_sweep<N, 1, 4, kSweepBeside> : pd_sweep<N, 3, 4, kSweepBeside>;
  return ops == 1 ? pd_sweep<N, 1, 4, kSweepAlone> : pd_sweep<N, 3, 4, kSweepAlone>;
}

inline PdSweepKernel pd_sweep_of(int n, int ops, int warps, int mode) {
  if (mode == kMmaAlone) return pd_sweep<32, 1, 4, kMmaAlone>;
  //: x64's three-instruction sweep is not built: the assembler spills 64 words of its two buffers beside the running values
  if (n == 64) return warps == 8 ? pd_sweep<64, 1, 8, kSweepAlone> : mode == kSweepBeside ? pd_sweep<64, 1, 4, kSweepBeside> : pd_sweep<64, 1, 4, kSweepAlone>;
  return n == 16 ? pd_sweep_n<16>(ops, warps, mode) : pd_sweep_n<32>(ops, warps, mode);
}

inline uint32_t pd_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

//: A SWEEP CASE: p = {N, ops (1 or 3), warps (4 or 8), mode}. Every solver thread's checksum held to its row's max and sums (x
//: the sweeps); the chain's accumulator (columns 256 to 511) held to 16 x its steps x A's lane value
inline void pd_sweep_case(Diag& x, const DiagCase& c) {
  const int n = static_cast<int>(c.p[0]), ops = static_cast<int>(c.p[1]), warps = static_cast<int>(c.p[2]),
            mode = static_cast<int>(c.p[3]);
  const int S = x.d.sms, tiles = x.quick ? 4 : 2048, groups = mode == kMmaAlone ? (x.quick ? 8 : 4096) : kPdChainCap;
  Result r;
  r.c = &c;
  PdSweepKernel k = pd_sweep_of(n, ops, warps, mode);
  occupy(k);
  uint32_t* steps = x.scratch + (size_t{1} << 23);
  std::vector<Sample> t = timed(x, S, [&] {
    k<<<S, kPdThreads, kDiagOccupy>>>(tiles, groups, x.d.sums, steps, x.scratch, x.stamps, x.err, x.d.spans);
  }, kDiagRepeats, true);
  std::vector<uint32_t> got(static_cast<size_t>(S) * kPdThreads), took(S, 0);
  if (mode != kMmaAlone) {
    CK(cudaMemcpy(got.data(), x.d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
    long long wrong = 0, checked = 0;
    for (int w = 0; w < warps; ++w)
      for (int l = 0; l < 32; ++l) {
        const int row = 32 * (w % 4) + l, cb = 256 * (w / 4);
        int m = -1000, sum = 0;
        for (int col = cb; col < cb + 256; ++col) {
          m = std::max(m, pd_logit(row, col));
          sum += pd_logit(row, col);
        }
        const uint32_t each = ops == 3 ? pd_bits(static_cast<float>(m)) + 3u * pd_bits(static_cast<float>(sum)) +
                                             5u * pd_bits(0.5f * static_cast<float>(sum))
                                       : pd_bits(static_cast<float>(m)) + 3u * pd_bits(0.0f) + 5u * pd_bits(0.0f);
        for (int cta = 0; cta < S; ++cta, ++checked)
          wrong += got[static_cast<size_t>(cta) * kPdThreads + w * 32 + l] != each * static_cast<uint32_t>(tiles);
      }
    r.check(counted(wrong, checked, "solver threads' checksums of their rows' max and sums, x the sweeps"));
  }
  if (mode != kSweepAlone) {
    CK(cudaMemcpy(took.data(), steps, S * 4, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * 256);
    CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
    long long wrong = 0;
    for (int cta = 0; cta < S; ++cta)
      for (int l = 0; l < 128; ++l) {
        const uint32_t want = pd_bits(16.0f * static_cast<float>(took[cta]) * static_cast<float>(a_value(0, l)));
        for (int col = 0; col < 256; ++col) wrong += d[(static_cast<size_t>(cta) * 128 + l) * 256 + col] != want;
      }
    r.check(counted(wrong, static_cast<long long>(d.size()), "the chain's accumulator words (16 x its steps x A's lane value)"));
  }
  r.check(waits_check(x, S));
  const double ghz = card_ghz(x);
  if (mode != kMmaAlone) {
    const double logits = 128.0 * 256.0 * (warps / 4) * tiles;
    std::vector<double> lpc, cpt, cyc;
    for (const Sample& a : t) {
      lpc.push_back(logits / (a.stamps[0] * ghz));
      cpt.push_back(a.stamps[0] * ghz / tiles);
      cyc.push_back(a.ns * ghz);
    }
    r.add("logits_per_cycle", "logits a cycle an SM, the solvers' last end", lpc);
    r.add("cycles_per_tile", "cycles a sweep of the solvers' tiles (a 128 x 256 tile; two on 8 warps)", cpt);
    r.add("span_cycles", "the span's cycles", cyc);
  }
  if (mode != kSweepAlone) {
    double steps_mean = 0;
    for (uint32_t v : took) steps_mean += static_cast<double>(v) / S;
    std::vector<double> spc;
    for (const Sample& a : t) spc.push_back(steps_mean / (a.stamps[1] * ghz));
    r.add("steps_per_cycle", "the chain's M128 N256 K16 steps a cycle an SM, to its end", spc);
    r.member("chain_steps", json_number(steps_mean));
  }
  write_result(x, r);
}

// ---- the supply: tile-mode loads

//: a tile case's shape, every size a power of two given by its log: its rows, a row's bytes, its boxes (1, or 4 of 128 bytes at a
//: 512-byte row swizzled), its swizzle, the table's rows, whether a CTA reads its own tiles (the 32 MiB table) or every CTA all
//: of the 2 MiB table (shifts and masks: no division in the consumer's loop)
struct PdTileArgs {
  int tiles, rows_log, row_bytes_log, boxes_log, swizzle, table_rows_log, own;
};

//: a tile's first row in the table: the 2 MiB table's every CTA in turn (tile t of CTA c at c + t), the 32 MiB table's a
//: distinct tile a CTA (t S + c)
__host__ __device__ inline uint32_t pd_tile_row(const PdTileArgs& q, uint32_t cta, uint32_t t, uint32_t ctas) {
  const uint32_t i = q.own ? t * ctas + cta : cta + t;
  return (i << q.rows_log) & ((1u << q.table_rows_log) - 1);
}

//: where byte `b` of a tile's row `row` lands in shared memory: row-major in its box, a box of 128-byte rows after another, the
//: 16-byte chunk XORed with the row's low 3 bits where swizzled (the 128B pattern of a 1,024-byte-aligned box)
__host__ __device__ inline uint32_t pd_tile_place(const PdTileArgs& q, uint32_t row, uint32_t b) {
  const int box_log = q.row_bytes_log - q.boxes_log;
  const uint32_t box = b >> box_log, in = b & ((1u << box_log) - 1);
  const uint32_t chunk = (in >> 4) ^ (q.swizzle ? row & 7u : 0u);
  return (box << (q.rows_log + box_log)) + (row << box_log) + (chunk << 4) + (in & 15u);
}

//: the word a consumer lane reads of tile t: its row (32 rows apart over the tile) and a byte that moves with the tile
__host__ __device__ inline void pd_tile_probe(const PdTileArgs& q, uint32_t t, uint32_t lane, uint32_t& row, uint32_t& b) {
  row = (lane << (q.rows_log - 5)) + (t & ((1u << (q.rows_log - 5)) - 1));
  b = ((t * 5 + lane * 3) & ((1u << (q.row_bytes_log - 2)) - 1)) << 2;
}

template <int STAGES, int BOXES>
__global__ void __launch_bounds__(kPdThreads, 1) pd_tile(const __grid_constant__ CUtensorMap map, PdTileArgs q, uint32_t* sums,
                                                         uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ __align__(8) uint64_t full[STAGES], empty[STAGES];
  const int bytes = 1 << (q.rows_log + q.row_bytes_log);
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
    for (int t = 0; t < q.tiles; ++t) {
      const int st = t % STAGES, n = t / STAGES;
      if (n > 0) dwait(smem_of(&empty[st]), (n - 1) & 1, err);
      const uint32_t bar = smem_of(&full[st]), dst = smem_of(dyn + st * bytes), row = pd_tile_row(q, blockIdx.x, t, gridDim.x);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
#pragma unroll
      for (int b = 0; b < BOXES; ++b)
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     ::"r"(dst + b * (bytes / BOXES)), "l"(&map), "r"(b * 64), "r"(row), "r"(bar) : "memory");
    }
  } else if (w == 1) {
#pragma unroll 1
    for (int t = 0; t < q.tiles; ++t) {
      const int st = t % STAGES, n = t / STAGES;
      dwait(smem_of(&full[st]), n & 1, err);
      uint32_t row, b;
      pd_tile_probe(q, t, lane, row, b);
      sum += *reinterpret_cast<const volatile uint32_t*>(dyn + st * bytes + pd_tile_place(q, row, b));
      __syncwarp();
      bar_arrive_first(smem_of(&empty[st]));
    }
  }
  span_end(s);
  sums[blockIdx.x * kPdThreads + threadIdx.x] = sum;
#endif
}

//: a 2D bf16 table's tensor map: `cols` elements a row (contiguous), `rows` rows, a box of `box_cols` x `box_rows`, swizzle 128B
//: or none
inline CUtensorMap pd_map(void* base, uint64_t cols, uint64_t rows, uint32_t box_cols, uint32_t box_rows, bool swizzle) {
  void* entry = nullptr;
  cudaDriverEntryPointQueryResult found{};
  CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &found));
  CUtensorMap map{};
  const cuuint64_t dims[2] = {cols, rows}, strides[1] = {cols * 2};
  const cuuint32_t box[2] = {box_cols, box_rows}, element[2] = {1, 1};
  const CUresult r = reinterpret_cast<EncodeTiled>(entry)(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, element,
                                                            CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                            swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                                                            CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    std::fprintf(stderr, "pd_map: cuTensorMapEncodeTiled refused the map (%d)\n", static_cast<int>(r));
    std::exit(2);
  }
  return map;
}

using PdTileKernel = void (*)(const CUtensorMap, PdTileArgs, uint32_t*, uint32_t*, Span*);

//: A TILE CASE: p = {tile bytes, rows, swizzle, stages, own, boxes}. The consumer lanes' sums held to the table's words at the
//: places they read (the swizzle's layout held), every wait completed
inline void pd_tile_case(Diag& x, const DiagCase& c) {
  const int bytes = static_cast<int>(c.p[0]), rows = static_cast<int>(c.p[1]), swizzle = static_cast<int>(c.p[2]),
            stages = static_cast<int>(c.p[3]), own = static_cast<int>(c.p[4]), boxes = static_cast<int>(c.p[5]);
  const int S = x.d.sms, row_bytes = bytes / rows;
  const int table = own ? (32 << 20) : (2 << 20);
  const auto lg = [](int v) { return 31 - __builtin_clz(static_cast<unsigned>(v)); };
  PdTileArgs q{x.quick ? 4 : 2048, lg(rows), lg(row_bytes), lg(boxes), swizzle, lg(table / row_bytes), own};
  Result r;
  r.c = &c;
  const CUtensorMap map = pd_map(x.d.src, row_bytes / 2, static_cast<uint64_t>(table / row_bytes), static_cast<uint32_t>(row_bytes / 2 / boxes),
                                 static_cast<uint32_t>(rows), swizzle != 0);
  PdTileKernel k = stages == 1 ? (boxes == 1 ? pd_tile<1, 1> : pd_tile<1, 4>) : (boxes == 1 ? pd_tile<2, 1> : pd_tile<2, 4>);
  const int dynamic = std::max(kDiagOccupy, stages * bytes);
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, kPdThreads, dynamic>>>(map, q, x.d.sums, x.err, x.d.spans); });
  std::vector<uint32_t> got(static_cast<size_t>(S) * kPdThreads);
  CK(cudaMemcpy(got.data(), x.d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int lane = 0; lane < 32; ++lane, ++checked) {
      uint32_t want = 0;
      for (int tt = 0; tt < q.tiles; ++tt) {
        uint32_t row, b;
        pd_tile_probe(q, tt, lane, row, b);
        want += word_of((static_cast<uint64_t>(pd_tile_row(q, cta, tt, S)) + row) * (row_bytes / 4) + b / 4);
      }
      wrong += got[static_cast<size_t>(cta) * kPdThreads + 32 + lane] != want;
    }
  r.check(counted(wrong, checked, "consumer lanes' sums of the landed tiles' words, each read at its swizzled place"));
  r.check(waits_check(x, S));
  const double total = static_cast<double>(S) * q.tiles * bytes;
  std::vector<double> bw;
  for (const Sample& a : t) bw.push_back(total / a.span_ns);
  r.add("bytes_per_ns", "the tiles' bytes a nanosecond, every SM at once", bw);
  r.add("cycles_per_tile", "cycles a consumer-ready tile an SM (the card's clock)", span_cycles(x, t, q.tiles));
  write_result(x, r);
}

// ---- the fed step

//: the operands' values: A(r, k) = a(r) u(k), B(r, k) = b(r) v(k), small integers exact in bf16; u varies along a 16-byte chunk's
//: elements and between chunks, v between chunks, so a chunk read at another's place moves the product
__host__ __device__ constexpr int pd_a_row(uint64_t r) { return 1 + static_cast<int>(r % 3); }
__host__ __device__ constexpr int pd_b_row(uint64_t r) { return 1 + static_cast<int>(r % 4); }
__host__ __device__ constexpr int pd_u(int k) { return 1 + ((k / 8) % 4) * (k % 2); }
__host__ __device__ constexpr int pd_v(int k) { return 1 + (k / 8) % 3; }

//: a table of `rows` rows of 2^k_log bf16 (A's values, or B's): a CTA a row at a time, a thread an element
__global__ void pd_fill(uint16_t* t, uint32_t rows, int k_log, int is_b) {
  const uint32_t K = 1u << k_log;
#pragma unroll 1
  for (uint32_t r = blockIdx.x; r < rows; r += gridDim.x)
#pragma unroll 1
    for (uint32_t k = threadIdx.x; k < K; k += blockDim.x) {
      const int v = is_b ? pd_b_row(r) * pd_v(static_cast<int>(k)) : pd_a_row(r) * pd_u(static_cast<int>(k));
      t[(static_cast<uint64_t>(r) << k_log) + k] = static_cast<uint16_t>(__float_as_uint(static_cast<float>(v)) >> 16);
    }
}

//: a shared tile's descriptor, K-major with the 128B swizzle: 8-row atoms of 1,024 bytes (SBO), LBO unused (1), version 1, the
//: swizzle mode 2 at bits 61 to 63; a K16 step's operand 32 bytes further along the atom (`+ 2`: the address >> 4)
__device__ __forceinline__ uint64_t pd_sw128(uint32_t addr) {
  return (static_cast<uint64_t>(addr >> 4) & 0x3FFF) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) | (1ull << 46) |
         (2ull << 61);
}

//: the fed step's arguments: tiles a CTA, the B table's blocks of N rows (a power of two: its mask) and whether a CTA's tiles
//: spread over them (t S + c) or every CTA reads each in turn (c + t), the A table's tiles of 128 rows (a distinct tile a CTA:
//: its mask). A tile's stages (K 64 each) are the kernel's constant: 4 resident (K 256), 64 streamed (K 4,096)
struct PdFedArgs {
  int tiles;
  uint32_t b_mask, b_spread, a_mask;
};

__host__ __device__ inline uint32_t pd_fed_brow(const PdFedArgs& q, uint32_t n, uint32_t cta, uint32_t t, uint32_t ctas) {
  return ((q.b_spread ? t * ctas + cta : cta + t) & q.b_mask) * n;
}

__host__ __device__ inline uint32_t pd_fed_arow(const PdFedArgs& q, uint32_t cta, uint32_t t, uint32_t ctas) {
  return ((t * ctas + cta) & q.a_mask) * 128;
}

//: THE FED STEP: warp 1's first lane the producer, warp 0 the issuer (one lane elected once), DEPTH stages; RESIDENT's A loaded
//: before the span. Stamps (ns): word 0 the producer's last load issued, 1 the issuer's end (its last commit completed)
template <int N, int DEPTH, bool RESIDENT>
__global__ void __launch_bounds__(kPdThreads, 1) pd_fed(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap,
                                                        PdFedArgs q, uint32_t* dump, unsigned long long* st, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t full[DEPTH], empty[DEPTH], a_bar, done;
  constexpr int a_stage = RESIDENT ? 0 : 128 * 128, b_stage = N * 128, slot = a_stage + b_stage;
  constexpr int resident = RESIDENT ? 4 * 128 * 128 : 0, KS = RESIDENT ? 4 : 64;
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < DEPTH; ++i) {
      bar_init(smem_of(&full[i]), 1);
      bar_init(smem_of(&empty[i]), 1);
    }
    bar_init(smem_of(&a_bar), 1);
    bar_init(smem_of(&done), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (RESIDENT) {
    if (threadIdx.x == 32) {
      const uint32_t bar = smem_of(&a_bar);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(resident) : "memory");
#pragma unroll
      for (int b = 0; b < 4; ++b)
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     ::"r"(smem_of(dyn + b * 128 * 128)), "l"(&amap), "r"(b * 64), "r"(0), "r"(bar) : "memory");
    }
    dwait(smem_of(&a_bar), 0, err);
  }
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int stages = q.tiles * KS;
  if (threadIdx.x == 32) {
#pragma unroll 1
    for (int g = 0; g < stages; ++g) {
      const int sl = g % DEPTH, n = g / DEPTH, t = g / KS, kq = g % KS;
      if (n > 0) dwait(smem_of(&empty[sl]), (n - 1) & 1, err);
      const uint32_t bar = smem_of(&full[sl]), at = smem_of(dyn + resident + sl * slot);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(slot) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(at + a_stage), "l"(&bmap), "r"(64 * kq), "r"(pd_fed_brow(q, N, blockIdx.x, t, gridDim.x)), "r"(bar) : "memory");
      if constexpr (!RESIDENT)
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     ::"r"(at), "l"(&amap), "r"(64 * kq), "r"(pd_fed_arow(q, blockIdx.x, t, gridDim.x)), "r"(bar) : "memory");
    }
    stamp_ns(st, 0, s);
  } else if (w == 0) {
    const uint32_t d = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    constexpr uint32_t id = idesc_f16(128, N);
#pragma unroll 1
    for (int g = 0; g < stages; ++g) {
      const int sl = g % DEPTH, n = g / DEPTH, kq = g % KS;
      dwait(smem_of(&full[sl]), n & 1, err);
      asm volatile("tcgen05.fence::after_thread_sync;");
      const uint32_t at = smem_of(dyn + resident + sl * slot);
      const uint64_t ad = RESIDENT ? pd_sw128(smem_of(dyn + kq * 128 * 128)) : pd_sw128(at), bd = pd_sw128(at + a_stage);
#pragma unroll
      for (int j = 0; j < 4; ++j) dmma_warp_ss(d, ad + 2 * j, bd + 2 * j, id, (kq > 0 || j > 0) ? 1u : 0u, one);
      tc_commit_warp(smem_of(&empty[sl]), one);
    }
    tc_commit_warp(smem_of(&done), one);
    dwait(smem_of(&done), 0, err);
    if (lane == 0) stamp_ns(st, 1, s);
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, N, dump);
  tm_free(base);
#endif
}

using PdFedKernel = void (*)(const CUtensorMap, const CUtensorMap, PdFedArgs, uint32_t*, unsigned long long*, uint32_t*, Span*);

inline PdFedKernel pd_fed_of(int n, int depth, bool resident) {
  if (resident) return pd_fed<256, 2, true>;
  if (n == 256) return depth == 2 ? pd_fed<256, 2, false> : depth == 3 ? pd_fed<256, 3, false> : pd_fed<256, 4, false>;
  return depth == 2 ? pd_fed<128, 2, false> : depth == 3 ? pd_fed<128, 3, false> : pd_fed<128, 4, false>;
}

//: THE FED STEP'S TABLES, made once a process: A resident (128 rows x K 256), B resident (2 MiB: 4,096 rows x K 256), A streamed
//: (512 MiB: 65,536 rows x K 4,096), B from the L2 (16 MiB: 2,048 rows x K 4,096) and past it (512 MiB: 65,536 rows x K 4,096)
struct PdTables {
  uint16_t *a_res = nullptr, *b_res = nullptr, *a_big = nullptr, *b_l2 = nullptr, *b_big = nullptr;
};

inline PdTables& pd_tables() {
  static PdTables t;
  if (!t.a_res) {
    CK(cudaMalloc(&t.a_res, 128ull * 256 * 2));
    CK(cudaMalloc(&t.b_res, 4096ull * 256 * 2));
    CK(cudaMalloc(&t.a_big, 65536ull * 4096 * 2));
    CK(cudaMalloc(&t.b_l2, 2048ull * 4096 * 2));
    CK(cudaMalloc(&t.b_big, 65536ull * 4096 * 2));
    pd_fill<<<128, 256>>>(t.a_res, 128, 8, 0);
    pd_fill<<<4096, 256>>>(t.b_res, 4096, 8, 1);
    pd_fill<<<8192, 256>>>(t.a_big, 65536, 12, 0);
    pd_fill<<<2048, 256>>>(t.b_l2, 2048, 12, 1);
    pd_fill<<<8192, 256>>>(t.b_big, 65536, 12, 1);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
  }
  return t;
}

//: A FED CASE: p = {N, depth, resident, b_source (0: the L2's 16 MiB, 1: the 512 MiB past it; the resident case's 2 MiB)}. The
//: last tile's accumulator held word for word: a(A's row) b(B's row) x the sum over K of u v
inline void pd_fed_case(Diag& x, const DiagCase& c) {
  const int n = static_cast<int>(c.p[0]), depth = static_cast<int>(c.p[1]), resident = static_cast<int>(c.p[2]),
            big = static_cast<int>(c.p[3]);
  const int S = x.d.sms;
  PdTables& tb = pd_tables();
  const int K = resident ? 256 : 4096;
  PdFedArgs q{};
  q.tiles = x.quick ? 1 : resident ? 1024 : 8;
  q.b_mask = static_cast<uint32_t>((resident ? 4096 / n : big ? 65536 / n : 2048 / n) - 1);
  q.b_spread = resident ? 0 : static_cast<uint32_t>(big);
  q.a_mask = resident ? 0 : 511;
  const CUtensorMap amap = resident ? pd_map(tb.a_res, 256, 128, 64, 128, true) : pd_map(tb.a_big, 4096, 65536, 64, 128, true);
  const CUtensorMap bmap = resident ? pd_map(tb.b_res, 256, 4096, 64, static_cast<uint32_t>(n), true)
                                    : pd_map(big ? tb.b_big : tb.b_l2, 4096, big ? 65536 : 2048, 64, static_cast<uint32_t>(n), true);
  PdFedKernel k = pd_fed_of(n, depth, resident != 0);
  const int slot = (resident ? 0 : 128 * 128) + n * 128;
  const int dynamic = std::max(kDiagOccupy, (resident ? 4 * 128 * 128 : 0) + depth * slot);
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
  Result r;
  r.c = &c;
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, kPdThreads, dynamic>>>(amap, bmap, q, x.scratch, x.stamps, x.err, x.d.spans); },
                                kDiagRepeats, true);
  long long uv = 0;
  for (int kk = 0; kk < K; ++kk) uv += static_cast<long long>(pd_u(kk)) * pd_v(kk);
  std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * n);
  CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0;
  for (int cta = 0; cta < S; ++cta) {
    const uint32_t arow = resident ? 0 : pd_fed_arow(q, cta, q.tiles - 1, S), brow = pd_fed_brow(q, n, cta, q.tiles - 1, S);
    for (int l = 0; l < 128; ++l)
      for (int col = 0; col < n; ++col) {
        const long long want = static_cast<long long>(pd_a_row(arow + l)) * pd_b_row(brow + col) * uv;
        wrong += d[(static_cast<size_t>(cta) * 128 + l) * n + col] != pd_bits(static_cast<float>(want));
      }
  }
  r.check(counted(wrong, static_cast<long long>(d.size()), "the last tile's accumulator words (a(row) b(row) x the sum of u v over K)"));
  r.check(waits_check(x, S));
  const double ghz = card_ghz(x), steps = 4.0 * q.tiles * (K / 64), loaded = static_cast<double>(S) * q.tiles * (K / 64) * slot;
  std::vector<double> spc, bw, cps;
  for (const Sample& a : t) {
    spc.push_back(steps / (a.stamps[1] * ghz));
    cps.push_back(a.stamps[1] * ghz / steps);
    bw.push_back(loaded / a.span_ns);
  }
  r.add("steps_per_cycle", "M128 N" + std::to_string(n) + " K16 steps a cycle an SM, to the issuer's end", spc);
  r.add("cycles_per_step", "cycles a step an SM", cps);
  r.add("bytes_per_ns", "the loaded operands' bytes a nanosecond, every SM at once", bw);
  r.member("bytes_a_step", std::to_string(slot / 4));
  write_result(x, r);
}

// ---- the output stores

enum PdStore : int { kStDirect = 0, kStDirectFfma = 1, kStLane = 2, kStStaged = 3 };
constexpr const char* kPdStoreNames[] = {"direct", "direct_ffma", "lane", "staged"};
//: a block's bytes (16 rows of 1 KiB), and its words
constexpr int kPdBlock = 16384, kPdBlockWords = kPdBlock / 4;

//: a word of the destination: its index xor the launch's salt
__host__ __device__ constexpr uint32_t pd_word(uint64_t i, uint32_t salt) { return static_cast<uint32_t>(i) ^ salt; }

__device__ __forceinline__ void pd_st4(uint32_t* dst, uint64_t i, uint32_t salt) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst + i), "r"(pd_word(i, salt)), "r"(pd_word(i + 1, salt)),
               "r"(pd_word(i + 2, salt)), "r"(pd_word(i + 3, salt)) : "memory");
}

//: THE STORES of MODE on WARPS warps: the CTA's `blocks` blocks from word blockIdx.x x blocks x 4,096; the FFMA beside (4 chains,
//: 8 a chain a store) written to `fout`
template <int MODE, int WARPS>
__global__ void __launch_bounds__(kPdThreads, 1) pd_store(uint32_t* dst, int blocks, uint32_t salt, float* fout, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  span_begin(s);
  //: the warp's index and its role made the warp's own (a shuffle, a vote), so its loop's control is uniform: no join in a trip
  const int w = __shfl_sync(0xFFFFFFFFu, static_cast<int>(threadIdx.x / 32), 0), lane = threadIdx.x % 32;
  const uint64_t cw = static_cast<uint64_t>(blockIdx.x) * blocks * kPdBlockWords;
  float f[4] = {0.0f, 1.0f, 2.0f, 3.0f};
  if (__all_sync(0xFFFFFFFFu, w < WARPS)) {
    if constexpr (MODE == kStDirect || MODE == kStDirectFfma) {
#pragma unroll 1
      for (int u = w; u < 2 * blocks; u += WARPS) {
        const uint64_t at = cw + static_cast<uint64_t>(u / 2) * kPdBlockWords + (u % 2) * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          pd_st4(dst, at + i * 256, salt);
          if constexpr (MODE == kStDirectFfma) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
              for (int k = 0; k < 4; ++k) asm volatile("fma.rn.f32 %0, %0, 0f3F800000, 0f3F800000;" : "+f"(f[k]));
          }
        }
      }
    } else if constexpr (MODE == kStLane) {
#pragma unroll 1
      for (int u = w; u < 4 * blocks; u += WARPS) {
        const uint64_t at = cw + static_cast<uint64_t>(u / 4) * kPdBlockWords + lane * 128 + (u % 4) * 32;
#pragma unroll
        for (int j = 0; j < 8; ++j) pd_st4(dst, at + j * 4, salt);
      }
    } else {
      const uint32_t buf = smem_of(dyn + w * kPdBlock);
#pragma unroll 1
      for (int u = w; u < blocks; u += WARPS) {
        //: the block's last bulk copy has read the buffer before it is staged again (the first lane's, predicated: no branch)
        asm volatile("{.reg .pred p; setp.eq.u32 p, %0, 0; @p cp.async.bulk.wait_group.read 0;}" ::"r"(lane) : "memory");
        __syncwarp();
        const uint64_t at = cw + static_cast<uint64_t>(u) * kPdBlockWords;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          const uint64_t word = at + i * 128 + lane * 4;
          asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(buf + i * 512 + lane * 16), "r"(pd_word(word, salt)),
                       "r"(pd_word(word + 1, salt)), "r"(pd_word(word + 2, salt)), "r"(pd_word(word + 3, salt)) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        asm volatile("{.reg .pred p; setp.eq.u32 p, %2, 0;\n\t@p cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %3;\n\t"
                     "@p cp.async.bulk.commit_group;}" ::"l"(dst + at), "r"(buf), "r"(lane), "n"(kPdBlock) : "memory");
      }
      asm volatile("{.reg .pred p; setp.eq.u32 p, %0, 0; @p cp.async.bulk.wait_group 0;}" ::"r"(lane) : "memory");
    }
  }
  span_end(s);
  if constexpr (MODE == kStDirectFfma)
#pragma unroll
    for (int k = 0; k < 4; ++k) fout[(blockIdx.x * kPdThreads + threadIdx.x) * 4 + k] = f[k];
#endif
}

//: the destination's words not equal to their index xor the salt, of the CTAs' ranges
__global__ void pd_store_check(const uint32_t* dst, uint64_t words, uint32_t salt, unsigned long long* wrong) {
  unsigned long long n = 0;
  for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < words; i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
    n += dst[i] != pd_word(i, salt);
  if (n) atomicAdd(wrong, n);
}

using PdStoreKernel = void (*)(uint32_t*, int, uint32_t, float*, Span*);

inline PdStoreKernel pd_store_of(int mode, int warps) {
  if (warps == 4)
    return mode == kStDirect ? pd_store<kStDirect, 4> : mode == kStDirectFfma ? pd_store<kStDirectFfma, 4>
         : mode == kStLane   ? pd_store<kStLane, 4>
                             : pd_store<kStStaged, 4>;
  return mode == kStDirect ? pd_store<kStDirect, 8> : mode == kStDirectFfma ? pd_store<kStDirectFfma, 8>
       : mode == kStLane   ? pd_store<kStLane, 8>
                           : pd_store<kStStaged, 8>;
}

//: A STORE CASE: p = {mode, warps}. Every word of every CTA's range held after the last launch (its salt), the FFMA chains at
//: their counts
inline void pd_store_case(Diag& x, const DiagCase& c) {
  const int mode = static_cast<int>(c.p[0]), warps = static_cast<int>(c.p[1]), S = x.d.sms;
  const int blocks = x.quick ? 8 : static_cast<int>((kUnits * 16 / static_cast<uint64_t>(S)) / kPdBlock);
  PdStoreKernel k = pd_store_of(mode, warps);
  const int dynamic = std::max(kDiagOccupy, mode == kStStaged ? warps * kPdBlock : 0);
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
  uint32_t salt = 0x9E3779B9u;
  float* fout = reinterpret_cast<float*>(x.scratch);
  Result r;
  r.c = &c;
  std::vector<Sample> t = timed(x, S, [&] {
    ++salt;
    k<<<S, kPdThreads, dynamic>>>(reinterpret_cast<uint32_t*>(x.d.dst), blocks, salt, fout, x.d.spans);
  });
  unsigned long long* wrong_d = reinterpret_cast<unsigned long long*>(x.scratch + (size_t{1} << 23));
  CK(cudaMemset(wrong_d, 0, 8));
  const uint64_t words = static_cast<uint64_t>(S) * blocks * kPdBlockWords;
  pd_store_check<<<S * 4, 256>>>(reinterpret_cast<const uint32_t*>(x.d.dst), words, salt, wrong_d);
  CK(cudaDeviceSynchronize());
  unsigned long long wrong = 0;
  CK(cudaMemcpy(&wrong, wrong_d, 8, cudaMemcpyDeviceToHost));
  r.check(counted(static_cast<long long>(wrong), static_cast<long long>(words), "stored words of every CTA's range (index xor the last launch's salt)"));
  //: a warp's units (the most any warp takes) and its instructions each: 16 stores, 8, or 32 shared stores and its bulk copy
  const int units = mode == kStLane ? 4 * blocks : mode == kStStaged ? blocks : 2 * blocks;
  const int per_unit = mode == kStLane ? 8 : mode == kStStaged ? 33 : 16;
  const double instr = static_cast<double>((units + warps - 1) / warps) * per_unit;
  if (mode == kStDirectFfma) {
    std::vector<float> got(static_cast<size_t>(S) * kPdThreads * 4);
    CK(cudaMemcpy(got.data(), fout, got.size() * 4, cudaMemcpyDeviceToHost));
    long long bad = 0, checked = 0;
    for (int cta = 0; cta < S; ++cta)
      for (int th = 0; th < warps * 32; ++th) {
        const int mine = (2 * blocks - th / 32 + warps - 1) / warps;
        for (int kk = 0; kk < 4; ++kk, ++checked)
          bad += got[(static_cast<size_t>(cta) * kPdThreads + th) * 4 + kk] != static_cast<float>(kk) + 8.0f * 16.0f * mine;
      }
    r.check(counted(bad, checked, "the FFMA chains at their counts (8 a chain a store)"));
  }
  const double bytes = static_cast<double>(S) * blocks * kPdBlock;
  std::vector<double> bw;
  for (const Sample& a : t) bw.push_back(bytes / a.span_ns);
  r.add("bytes_per_ns", "the stored bytes a nanosecond, every SM at once", bw);
  r.add("cycles_per_instruction", "cycles a warp's store instruction (a staged block's 32 shared stores and its bulk copy) a warp",
        span_cycles(x, t, instr));
  if (mode == kStDirectFfma) {
    std::vector<double> fr;
    const double ffma = 2.0 * blocks * 16 * 32;
    for (const Sample& a : t) fr.push_back(ffma / (a.ns * card_ghz(x)));
    r.add("ffma_per_cycle", "the FFMA warp instructions a cycle an SM beside the stores (`issue.float` alone: 3.80 at the lock)", fr);
  }
  r.member("bytes_a_launch", json_number(bytes));
  write_result(x, r);
}

}  // namespace probes
