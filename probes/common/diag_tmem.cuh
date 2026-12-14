// probes/common/diag_tmem.cuh -- TENSOR MEMORY'S TRANSFERS AND THEIR OVERLAP WITH THE TENSOR STEP (docs/specs/probes/diagnostics.md#tensor-memory),
// sm_100a's alone.
//
// `tmem_xfer<OP, BATCH>`: a warp's register <-> tensor memory transfers alone, BATCH instructions a trip: `tcgen05.st` and
// `tcgen05.ld` of `.16x256b.x1` (a warp's 16 lanes x 8 columns, 4 words a thread: 512 bytes an instruction; successive
// instructions alternate the quarter's low and high 16 lanes), the loads DEPENDENT (each address reads the sum so far, the
// existing loop's form) or an INDEPENDENT burst (BATCH loads into distinct registers a trip, each trip's registers folded by
// the NEXT trip, after its one wait: no add of a trip reads a load of its own trip, so the assembler can schedule none between
// the burst's loads and a warp holds the burst's BATCH loads in flight; the listing's loop holds no read of a load's value in
// its trip, sm_100a.declarations.json's `load_in_trip`); and the 32-lane `.32x32b.x8` independent burst, the control. A warp reaches its own lane quarter (warp % 4); the warps sharing a quarter take its columns
// in quarters (warp / 4). The fragment's layout is held to PTX Figure 189 as read here (HYPOTHESIS H: thread t's words 0, 1 at
// lane t / 4, columns 2 (t % 4) and + 1; words 2, 3 at lane t / 4 + 8), by every word's own tag read back through `.32x32b`
// (thread t lane t, register j column j): the layout each case observed is written beside the check.
//
// `overlap`: ROLES of one CTA an SM run at once from one start to one end, each its own stream: the issuer (warp 0 whole, one
// lane elected once: no per-step election on the sub-core warps 4, 8 and 12 share) a tcgen05 MMA sequence; four store warps (4-7) `.16x256b` stores; four load warps (8-11) `.16x256b` independent loads of a
// prefilled region; four math warps (12-15) f32 multiply-adds, a warp reduction and reciprocal and root steps; the other warps
// parked at the end's barrier (the loads' 8 a trip folded by the next trip, as the transfers' independent burst). No role waits
// for another inside the span; each stamps its own end. `handoff_chain<STAGES>`: a
// TRUE DEPENDENT HAND-OFF: four producer warps store A (their quarter's 16 lanes x 8 columns each, `.16x256b`), the issuer
// consumes it in one M64 N72 step, four consumer warps read D back; mbarriers `full`, `done` (the commit) and `free` at
// STAGES independent stages.
#pragma once
#include <string>

#include "diag_tensor.cuh"
#include "diagnose.cuh"

namespace probes {

enum XferOp : int { kSt16 = 0, kLd16Dep = 1, kLd16Ind = 2, kLd32Ind = 3 };

//: HYPOTHESIS H, a `.16x256b` thread's word r: its lane (0 to 15 of the 16) and column (0 to 7)
__host__ __device__ constexpr int h_lane(int t, int r) { return t / 4 + (r >= 2 ? 8 : 0); }
__host__ __device__ constexpr int h_col(int t, int r) { return 2 * (t % 4) + (r & 1); }

//: a transfer's address: warp `w`'s instruction `k` (a `.16x256b`'s quarter half alternating, its 8 columns stepping; a
//: `.32x32b.x8`'s 8 columns stepping), the region's columns [region, region + 64) of its quarter of the columns
__host__ __device__ constexpr uint32_t xfer_lane(int op, int w, int k) { return 32u * (w % 4) + (op == kLd32Ind ? 0u : 16u * (k & 1)); }
__host__ __device__ constexpr uint32_t xfer_col(int op, int w, int k) { return 128u * (w / 4) + (op == kLd32Ind ? 8u * k : 8u * (k / 2)); }

//: a prefilled word: its own place (lane, column)
__host__ __device__ constexpr uint32_t place_word(uint32_t lane, int col) { return lane << 16 | static_cast<uint32_t>(col); }
//: a stored word: its writer (warp, instruction, thread, register) and a count (1)
__host__ __device__ constexpr uint32_t store_word(int w, int k, int t, int r, int trips) {
  return static_cast<uint32_t>(((w * 16 + k) * 32 + t) * 4 + r) << 13 | static_cast<uint32_t>(trips);
}

__device__ __forceinline__ void st16(uint32_t at, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.st.sync.aligned.16x256b.x1.b32 [%0], {%1, %2, %3, %4};" ::"r"(at), "r"(a), "r"(b), "r"(c), "r"(d));
#endif
}

__device__ __forceinline__ void ld16(uint32_t at, uint32_t (&r)[4]) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
#endif
}

__device__ __forceinline__ void ld32x8(uint32_t at, uint32_t (&r)[8]) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
               : "r"(at));
#endif
}

__device__ __forceinline__ void wait_ld() {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#endif
}

//: A TRANSFER LOOP: the first `warps` warps, `iters` trips of BATCH instructions of OP. A store's words are its writer's tags
//: (warp, thread, register), made before the loop so the loop is the stores and their waits alone, each instruction's place
//: its own (the last trip's read back whole: `dump`); a load's words are their place (prefilled), summed (`sums`, a thread's);
//: `probe` (one trip) writes each word a load returned, in order (`words`, BATCH x 8 a thread), instead
template <int OP, int BATCH>
__global__ void __launch_bounds__(kThreads, 1) tmem_xfer(int iters, int warps, int probe, uint32_t* dump, uint32_t* sums,
                                                         uint32_t* words, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ uint32_t base_s;
  tm_alloc(&base_s);
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, 512, [](uint32_t lane, int col) { return OP == kSt16 ? 0xFFFFFFFFu : place_word(lane, col); });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int w = threadIdx.x / 32, t = threadIdx.x % 32;
  const uint32_t no_bits = static_cast<uint32_t>(iters) >> 30;
  uint32_t sum = 0;
  //: an independent burst's registers, BATCH instructions of XW words, carried from a trip's loads to the next trip's fold (0
  //: before the first)
  constexpr int XW = OP == kLd32Ind ? 8 : 4;
  uint32_t burst[BATCH][XW] = {};
  //: a store's four words, its thread's tags (the same for each of its instructions: their places tell them apart)
  const uint32_t word[4] = {store_word(w, 0, t, 0, 1), store_word(w, 0, t, 1, 1), store_word(w, 0, t, 2, 1), store_word(w, 0, t, 3, 1)};
  if (w < warps) {
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
      if constexpr (OP == kSt16) {
#pragma unroll
        for (int k = 0; k < BATCH; ++k) st16(base + (xfer_lane(OP, w, k) << 16) + xfer_col(OP, w, k), word[0], word[1], word[2], word[3]);
        tm_wait_st();
      } else if constexpr (OP == kLd16Dep) {
#pragma unroll
        for (int k = 0; k < BATCH; ++k) {
          uint32_t r[4];
          ld16(base + (xfer_lane(OP, w, k) << 16) + xfer_col(OP, w, k) + (sum & no_bits), r);
          wait_ld();
          if (probe) {
#pragma unroll
            for (int j = 0; j < 4; ++j) words[(blockIdx.x * kThreads + threadIdx.x) * (BATCH * 8) + k * 8 + j] = r[j];
          }
          sum += r[0] + r[1] + r[2] + r[3];
        }
      } else {
        //: THE BURST, its fold a trip late: the previous trip's registers waited for (one wait::ld) and folded, then this
        //: trip's BATCH loads issued into them; nothing of this trip reads them, so its BATCH loads are in flight at once
        wait_ld();
#pragma unroll
        for (int k = 0; k < BATCH; ++k)
#pragma unroll
          for (int j = 0; j < XW; ++j) sum += burst[k][j];
#pragma unroll
        for (int k = 0; k < BATCH; ++k) {
          if constexpr (OP == kLd16Ind) ld16(base + (xfer_lane(OP, w, k) << 16) + xfer_col(OP, w, k), burst[k]);
          else ld32x8(base + (xfer_lane(OP, w, k) << 16) + xfer_col(OP, w, k), burst[k]);
        }
      }
    }
    if constexpr (OP == kLd16Ind || OP == kLd32Ind) {
      //: the last trip's registers: waited for, folded, and (the probe launch, one trip) each word written in order
      wait_ld();
#pragma unroll
      for (int k = 0; k < BATCH; ++k)
#pragma unroll
        for (int j = 0; j < XW; ++j) {
          sum += burst[k][j];
          if (probe) words[(blockIdx.x * kThreads + threadIdx.x) * (BATCH * 8) + k * 8 + j] = burst[k][j];
        }
    }
  }
  span_end(s);
  sums[blockIdx.x * kThreads + threadIdx.x] = sum;
  tm_sync();
  if (OP == kSt16) tm_dump(base, 0, 512, dump);
  tm_free(base);
#endif
}

using XferKernel = void (*)(int, int, int, uint32_t*, uint32_t*, uint32_t*, Span*);

inline XferKernel xfer_kernel(int op, int batch) {
  if (op == kSt16) return batch == 4 ? tmem_xfer<kSt16, 4> : batch == 8 ? tmem_xfer<kSt16, 8> : tmem_xfer<kSt16, 16>;
  if (op == kLd16Dep) return batch == 4 ? tmem_xfer<kLd16Dep, 4> : batch == 8 ? tmem_xfer<kLd16Dep, 8> : tmem_xfer<kLd16Dep, 16>;
  if (op == kLd16Ind) return batch == 4 ? tmem_xfer<kLd16Ind, 4> : batch == 8 ? tmem_xfer<kLd16Ind, 8> : tmem_xfer<kLd16Ind, 16>;
  return batch == 4 ? tmem_xfer<kLd32Ind, 4> : tmem_xfer<kLd32Ind, 8>;
}

//: the place (lane, column) the PTX's layout puts a transfer's word `j` of thread `t` at (a `.16x256b` by H, a `.32x32b` lane t
//: column j), of warp `w`'s instruction `k`
inline std::pair<uint32_t, int> xfer_place(int op, int w, int k, int t, int j) {
  if (op == kLd32Ind) return {xfer_lane(op, w, k) + t, static_cast<int>(xfer_col(op, w, k)) + j};
  return {xfer_lane(op, w, k) + h_lane(t, j), static_cast<int>(xfer_col(op, w, k)) + h_col(t, j)};
}

//: A TRANSFER CASE: p = {op, batch, warps}. Loads: the probe launch (one trip, every word written) held to the layout, then the
//: timed launches' sums held to the words the probe launch observed; stores: the last launch's tensor memory read back whole
inline void xfer_case(Diag& x, const DiagCase& c) {
  const int op = static_cast<int>(c.p[0]), batch = static_cast<int>(c.p[1]), warps = static_cast<int>(c.p[2]);
  const int S = x.d.sms, iters = x.quick ? 8 : 4096;
  const int per_thread = op == kLd32Ind ? 8 : 4;
  Result r;
  r.c = &c;
  XferKernel k = xfer_kernel(op, batch);
  occupy(k);
  //: a load's probe words (BATCH x 8 a thread) take the general buffer from its start: a load writes no dump
  uint32_t* words = x.scratch;
  std::string observed;
  std::vector<uint32_t> probe(static_cast<size_t>(S) * kThreads * batch * 8);
  if (op != kSt16) {
    k<<<S, kThreads, kDiagOccupy>>>(1, warps, 1, x.scratch, x.d.sums, words, x.d.spans);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    CK(cudaMemcpy(probe.data(), words, probe.size() * 4, cudaMemcpyDeviceToHost));
    long long wrong = 0, checked = 0;
    for (int cta = 0; cta < S; ++cta)
      for (int w = 0; w < warps; ++w)
        for (int t = 0; t < 32; ++t)
          for (int kk = 0; kk < batch; ++kk)
            for (int j = 0; j < per_thread; ++j, ++checked) {
              const uint32_t got = probe[((static_cast<size_t>(cta) * kThreads + w * 32 + t) * batch + kk) * 8 + j];
              const auto [lane, col] = xfer_place(op, w, kk, t, j);
              wrong += got != place_word(lane, col);
              if (cta == 0 && w == 0 && kk == 0 && t < 4)
                observed += (observed.empty() ? "" : ", ") + std::string("{\"thread\": ") + std::to_string(t) + ", \"word\": " +
                            std::to_string(j) + ", \"lane\": " + std::to_string(got >> 16) + ", \"column\": " + std::to_string(got & 0xFFFF) + "}";
            }
    r.check(counted(wrong, checked, op == kLd32Ind ? "words loaded at the .32x32b layout" : "words loaded at the .16x256b layout (H)"));
  }
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, kThreads, kDiagOccupy>>>(iters, warps, 0, x.scratch, x.d.sums, words, x.d.spans); });
  if (op == kSt16) {
    std::vector<uint32_t> got(static_cast<size_t>(S) * 128 * 512);
    CK(cudaMemcpy(got.data(), x.scratch, got.size() * 4, cudaMemcpyDeviceToHost));
    long long wrong = 0, checked = 0;
    for (int cta = 0; cta < S; ++cta)
      for (int w = 0; w < warps; ++w)
        for (int kk = 0; kk < batch; ++kk)
          for (int tt = 0; tt < 32; ++tt)
            for (int j = 0; j < 4; ++j, ++checked) {
              const auto [lane, col] = xfer_place(op, w, kk, tt, j);
              const uint32_t g = got[(static_cast<size_t>(cta) * 128 + lane) * 512 + col];
              wrong += g != store_word(w, 0, tt, j, 1);
              if (cta == 0 && w == 0 && kk == 0 && tt < 4 && g != store_word(w, 0, tt, j, 1))
                observed += (observed.empty() ? "" : ", ") + std::string("{\"lane\": ") + std::to_string(lane) + ", \"column\": " +
                            std::to_string(col) + ", \"holds\": " + std::to_string(g) + "}";
            }
    r.check(counted(wrong, checked, "words of the last trip read back at the .16x256b layout (H)"));
  } else {
    std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads);
    CK(cudaMemcpy(got.data(), x.d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
    long long wrong = 0, checked = 0;
    for (int cta = 0; cta < S; ++cta)
      for (int th = 0; th < warps * 32; ++th, ++checked) {
        uint32_t want = 0;
        for (int kk = 0; kk < batch; ++kk)
          for (int j = 0; j < per_thread; ++j) want += probe[((static_cast<size_t>(cta) * kThreads + th) * batch + kk) * 8 + j];
        wrong += got[static_cast<size_t>(cta) * kThreads + th] != want * static_cast<uint32_t>(iters);
      }
    r.check(counted(wrong, checked, "threads' sums of the words loaded (the probe launch's words x the trips)"));
  }
  const double bytes = (op == kLd32Ind ? 1024.0 : 512.0) * batch * iters * warps;
  std::vector<double> rate;
  for (const Sample& a : t) rate.push_back(bytes / (a.ns * card_ghz(x)));
  r.add("bytes_per_cycle", "bytes a cycle an SM (the card's clock)", rate);
  r.add("cycles_per_instruction", "cycles a warp instruction a warp", span_cycles(x, t, static_cast<double>(batch) * iters));
  r.member("observed_layout", "[" + observed + "]");
  r.member("dependency", json_text(op == kLd16Dep ? "dependent: each load's address reads the sum so far, a wait after each"
                                   : op == kSt16 ? "stores: one wait::st a trip of BATCH"
                                                 : "independent: BATCH loads a trip into distinct registers, folded by the next trip after its one wait::ld "
                                                   "(no add of a trip reads its own loads: BATCH in flight at once)"));
  write_result(x, r);
}

// ---- the overlap of roles

//: THE ROLES' WORK of an overlap launch: which roles run (bit 0 the issuer, 1 the stores, 2 the loads, 3 the math), the issuer's
//: steps (a multiple of 8) and descriptor, M and N, A in tensor memory or not, the store and load warps' trips (8 instructions
//: each) and the math warps' trips
struct Roles {
  int on;
  int steps;
  uint32_t idesc;
  int m, n;
  int st_iters, ld_iters, math_iters;
  float one, zero;
};

template <bool ATMEM>
__global__ void __launch_bounds__(kThreads, 1) overlap(Roles q, uint32_t* dump, float* math_out, uint32_t* sums, uint32_t* err,
                                                       unsigned long long* st, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint8_t a_tile[4096];
  __shared__ __align__(1024) uint8_t b_tile[8192];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bars[2];
  tc_tiles<kF16>(a_tile, b_tile, sizeof(b_tile), 0, q.m);
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bars[0]), 1);
    bar_init(smem_of(&bars[1]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  //: D [0, 128) and the stores' [128, 256): the sentinel; A at 256; the loads' [320, 448): 1 each
  tm_fill(base, 0, 256, [](uint32_t, int) { return sentinel(kF16); });
  tm_fill(base, 256, 8, [](uint32_t lane, int) { return a_word(kF16, 0, lane); });
  tm_fill(base, 320, 128, [](uint32_t, int) { return 1u; });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  //: the role's warp index made the warp's own (a shuffle from its first lane), so the math role's butterfly is a converged
  //: warp's: no divergence guard inside its loop
  const int w = __shfl_sync(0xFFFFFFFFu, static_cast<int>(threadIdx.x / 32), 0), t = threadIdx.x % 32;
  uint32_t sum = 0;
  if (w == 0 && (q.on & 1)) {
    //: THE WARP'S ISSUE (tc_seq's ISSUE 1): warp 0 whole, one lane elected once, each step the warp's own instruction, no
    //: per-step election and branch on the sub-core the other roles' warps 4, 8 and 12 share
    const uint32_t wbase = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    const uint64_t ad = tc_desc(smem_of(a_tile)), bd = tc_desc(smem_of(b_tile));
    const uint32_t b0 = smem_of(&bars[0]), b1 = smem_of(&bars[1]);
    const int groups = q.steps / 8;
#pragma unroll 1
    for (int g = 0; g < groups; ++g) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint32_t acc = static_cast<uint32_t>(g != 0 || k != 0);
        if constexpr (ATMEM) dmma_warp(wbase, wbase + 256, bd, q.idesc, acc, one);
        else dmma_warp_ss(wbase, ad, bd, q.idesc, acc, one);
      }
      tc_commit_warp((g & 1) ? b1 : b0, one);
      if (g >= 1) dwait((g & 1) ? b0 : b1, ((g - 1) >> 1) & 1, err);
    }
    dwait(((groups - 1) & 1) ? b1 : b0, ((groups - 1) >> 1) & 1, err);
    if (t == 0) stamp(st, 0);
  } else if (w >= 4 && w < 8 && (q.on & 2)) {
#pragma unroll 1
    for (int it = 0; it < q.st_iters; ++it) {
      const uint32_t v = static_cast<uint32_t>(it + 1);
#pragma unroll
      for (int k = 0; k < 8; ++k) st16(base + ((32u * (w % 4) + 16u * (k & 1)) << 16) + 128 + 8 * (k / 2), v, v, v, v);
      tm_wait_st();
    }
    if (t == 0) stamp(st, w);
  } else if (w >= 8 && w < 12 && (q.on & 4)) {
    //: 8 loads a trip, folded by the next trip after its one wait (the transfers' burst): the 8 in flight at once
    uint32_t r[8][4] = {};
#pragma unroll 1
    for (int it = 0; it < q.ld_iters; ++it) {
      wait_ld();
#pragma unroll
      for (int k = 0; k < 8; ++k) sum += r[k][0] + r[k][1] + r[k][2] + r[k][3];
#pragma unroll
      for (int k = 0; k < 8; ++k) ld16(base + ((32u * (w % 4) + 16u * (k & 1)) << 16) + 320 + 8 * (k / 2), r[k]);
    }
    wait_ld();
#pragma unroll
    for (int k = 0; k < 8; ++k) sum += r[k][0] + r[k][1] + r[k][2] + r[k][3];
    if (t == 0) stamp(st, w);
  } else if (w >= 12 && (q.on & 8)) {
    //: 8 independent multiply-add chains (each x * one + one), a warp reduction (a five-step xor butterfly of a[0] + a[1] over
    //: the warp, its sum carried into the next trip's first chain through a runtime zero, so no step of it leaves the loop) and a
    //: reciprocal and a reciprocal root of one (their fixed point) a trip
    float a[8], red = 0, root = q.one;
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = static_cast<float>(i);
#pragma unroll 1
    for (int it = 0; it < q.math_iters; ++it) {
#pragma unroll
      for (int i = 0; i < 8; ++i) a[i] = fmaf(a[i], q.one, q.one);
      red = a[0] + a[1];
#pragma unroll
      for (int lane = 1; lane < 32; lane *= 2) red += __shfl_xor_sync(0xFFFFFFFFu, red, lane);
      a[0] = fmaf(red, q.zero, a[0]);
      asm volatile("rcp.approx.ftz.f32 %0, %0;" : "+f"(root));
      asm volatile("rsqrt.approx.ftz.f32 %0, %0;" : "+f"(root));
    }
    float* o = math_out + (blockIdx.x * 128 + (threadIdx.x - 384)) * 10;
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = a[i];
    o[8] = red;
    o[9] = root;
    if (t == 0) stamp(st, w);
  }
  span_end(s);
  sums[blockIdx.x * kThreads + threadIdx.x] = sum;
  tm_sync();
  tm_dump(base, 0, 256, dump);
  tm_free(base);
#endif
}

//: the roles' names, their stamp words and their work's unit
constexpr const char* kRoleNames[] = {"mma", "stores", "loads", "math"};

struct OverlapRun {
  std::vector<Sample> samples;
  double role_ns[4] = {0, 0, 0, 0};
  double whole_ns = 0;
};

//: an overlap launch's checks: D (16 x the steps x A's lane value where the issuer ran, else the sentinel), the stores' last
//: trip, the loads' sums, the math's values
inline void overlap_checks(Diag& x, Result& r, const Roles& q, int S) {
  r.check(dump_check(x, S, 0, 256,
                     [&](int l, int col) -> uint32_t {
                       if (col >= 128 && col < 160) return (q.on & 2) ? static_cast<uint32_t>(q.st_iters) : sentinel(kF16);
                       const bool lanes = q.m == 128 || (l % 32) < 16;
                       if (!(q.on & 1) || col >= q.n || !lanes) return sentinel(kF16);
                       const float f = static_cast<float>(16LL * q.steps * a_value(0, l));
                       uint32_t u;
                       std::memcpy(&u, &f, 4);
                       return u;
                     },
                     "words of D and of the stores' region"));
  std::vector<uint32_t> sums(static_cast<size_t>(S) * kThreads);
  CK(cudaMemcpy(sums.data(), x.d.sums, sums.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (int c = 0; c < S; ++c)
    for (int th = 256; th < 384; ++th, ++checked)
      wrong += sums[static_cast<size_t>(c) * kThreads + th] != ((q.on & 4) ? 32u * static_cast<uint32_t>(q.ld_iters) : 0u);
  r.check(counted(wrong, checked, "load threads' sums"));
  if (q.on & 8) {
    std::vector<float> m(static_cast<size_t>(S) * 128 * 10);
    CK(cudaMemcpy(m.data(), x.scratch + (size_t{1} << 23), m.size() * 4, cudaMemcpyDeviceToHost));
    long long bad = 0;
    for (size_t i = 0; i < m.size(); i += 10) {
      for (int j = 0; j < 8; ++j) bad += m[i + j] != static_cast<float>(j + q.math_iters);
      bad += m[i + 8] != static_cast<float>(32 * (1 + 2 * q.math_iters));
      bad += std::fabs(m[i + 9] - 1.0f) > 1e-6f;
    }
    r.check(counted(bad, static_cast<long long>(m.size()), "math values (chains exact, the root within 1e-6 of 1)"));
  }
  r.check(waits_check(x, S));
}

template <bool ATMEM>
OverlapRun overlap_run(Diag& x, const Roles& q, Result* checks) {
  const int S = x.d.sms;
  occupy(overlap<ATMEM>);
  OverlapRun o;
  o.samples = timed(x, S, [&] {
    overlap<ATMEM><<<S, kThreads, kDiagOccupy>>>(q, x.scratch, reinterpret_cast<float*>(x.scratch + (size_t{1} << 23)), x.d.sums,
                                                 x.err, x.stamps, x.d.spans);
  });
  for (const Sample& a : o.samples) {
    o.whole_ns += a.ns / o.samples.size();
    const int first[4] = {0, 4, 8, 12}, count[4] = {1, 4, 4, 4};
    for (int role = 0; role < 4; ++role) {
      double end = 0;
      for (int i = 0; i < count[role]; ++i)
        if (!std::isnan(a.stamps[first[role] + i])) end = std::max(end, a.stamps[first[role] + i]);
      o.role_ns[role] += end / o.samples.size();
    }
  }
  if (checks) overlap_checks(x, *checks, q, S);
  return o;
}

//: AN OVERLAP CASE: p = {roles (a mask of 1 issuer, 2 stores, 4 loads, 8 math), M, N, A in tensor memory}. A CALIBRATION in the
//: case itself: each role alone at a base amount of work, then each role's work scaled so its time alone is the issuer's
//: (a role not run is not scaled); then each role alone at its calibrated work (A, B, C), then every combination of them: each
//: combination's whole span and each role's own end, its ratio to max(A, B, C) and to A + B + C of the roles it holds
template <bool ATMEM>
void overlap_case(Diag& x, const DiagCase& c) {
  const int roles = static_cast<int>(c.p[0]), m = static_cast<int>(c.p[1]), n = static_cast<int>(c.p[2]);
  Result r;
  r.c = &c;
  Roles base{0, x.quick ? 16 : 4096, idesc_f16(m, n), m, n, x.quick ? 4 : 512, x.quick ? 4 : 512, x.quick ? 16 : 2048, 1.0f, 0.0f};
  //: calibration: each role alone at the base work
  double alone[4] = {0, 0, 0, 0};
  for (int role = 0; role < 4; ++role) {
    if (!(roles >> role & 1)) continue;
    Roles q = base;
    q.on = 1 << role;
    alone[role] = overlap_run<ATMEM>(x, q, nullptr).role_ns[role];
  }
  Roles cal = base;
  const double target = alone[0] > 0 ? alone[0] : alone[1] > 0 ? alone[1] : alone[2];
  if (!x.quick && target > 0) {
    if (alone[1] > 0) cal.st_iters = std::max(1, static_cast<int>(base.st_iters * target / alone[1]));
    if (alone[2] > 0) cal.ld_iters = std::max(1, static_cast<int>(base.ld_iters * target / alone[2]));
    //: the math's sum stays exact in f32 (32 (1 + 2 trips) below 2^24)
    if (alone[3] > 0) cal.math_iters = std::clamp(static_cast<int>(base.math_iters * target / alone[3]), 1, 1 << 17);
  }
  std::string combos;
  double solo[4] = {0, 0, 0, 0};
  for (int on = 1; on <= roles; ++on) {
    if ((on & roles) != on) continue;
    Roles q = cal;
    q.on = on;
    OverlapRun o = overlap_run<ATMEM>(x, q, &r);
    const int bits = __builtin_popcount(on);
    if (bits == 1)
      for (int role = 0; role < 4; ++role)
        if (on == 1 << role) solo[role] = o.role_ns[role];
    std::string name;
    double most = 0, total = 0;
    for (int role = 0; role < 4; ++role)
      if (on >> role & 1) {
        name += (name.empty() ? "" : "+") + std::string(kRoleNames[role]);
        most = std::max(most, solo[role]);
        total += solo[role];
      }
    const double ghz = card_ghz(x);
    std::string each;
    for (int role = 0; role < 4; ++role)
      if (on >> role & 1) each += (each.empty() ? "" : ", ") + json_text(kRoleNames[role]) + ": " + json_number(o.role_ns[role] * ghz);
    r.add(name + ".whole_cycles", "cycles of the combination's whole span an SM (the card's clock)", span_cycles(x, o.samples));
    combos += (combos.empty() ? "" : ", ") + json_text(name) + ": {\"role_cycles\": {" + each + "}, \"whole_cycles\": " +
              json_number(o.whole_ns * ghz) + (bits > 1 ? ", \"over_max_alone\": " + json_number(o.whole_ns / most) +
                                                               ", \"over_sum_alone\": " + json_number(o.whole_ns / total)
                                                         : std::string()) + "}";
  }
  r.member("calibrated", "{\"mma_steps\": " + std::to_string(cal.steps) + ", \"store_trips\": " + std::to_string(cal.st_iters) +
                             ", \"load_trips\": " + std::to_string(cal.ld_iters) + ", \"math_trips\": " + std::to_string(cal.math_iters) + "}");
  r.member("combinations", "{" + combos + "}");
  write_result(x, r);
}

// ---- the dependent hand-off

//: THE HAND-OFF CHAIN: `tx` transactions, each: the four producer warps (4-7) store A (their quarter's low 16 lanes x 8 columns,
//: every word bf16 (v, v), v = 1 + tx % 7) and arrive on `full`; the issuer waits, steps once (M64 N72, A from tensor memory, a
//: fresh accumulator) and commits to `done`; the four consumer warps (8-11) wait, read D back (9 `.16x256b` loads: the
//: quarter's low 16 lanes x 72 columns), count the words not 16 v and arrive on `free`, which the producers wait for before
//: they store that stage's A again. STAGES stages, each its own A (column 256 + 8 stage) and D (column 128 stage)
template <int STAGES>
__global__ void __launch_bounds__(kThreads, 1) handoff_chain(int txs, uint32_t idesc, uint32_t* wrong, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint8_t b_tile[4096];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t full[STAGES], done[STAGES], freed[STAGES];
  tc_b_tile<kF16>(b_tile, sizeof(b_tile), 0);
  tc_tiles_done();
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < STAGES; ++i) {
      bar_init(smem_of(&full[i]), 4);
      bar_init(smem_of(&done[i]), 1);
      bar_init(smem_of(&freed[i]), 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int w = threadIdx.x / 32, t = threadIdx.x % 32;
  uint32_t bad = 0;
  if (w >= 4 && w < 8) {
    const uint32_t quarter = (32u * (w % 4)) << 16;
#pragma unroll 1
    for (int i = 0; i < txs; ++i) {
      const int st = i % STAGES, n = i / STAGES;
      if (n > 0) dwait(smem_of(&freed[st]), (n - 1) & 1, err);
      const uint32_t v = bf16_pair(static_cast<float>(1 + i % 7));
      st16(base + quarter + 256 + 8 * st, v, v, v, v);
      tm_wait_st();
      asm volatile("tcgen05.fence::before_thread_sync;");
      __syncwarp();
      bar_arrive_first(smem_of(&full[st]));
    }
  } else if (w == 0) {
    if (t == 0) {
      const uint64_t bd = tc_desc(smem_of(b_tile));
      const uint32_t none[4] = {0, 0, 0, 0};
#pragma unroll 1
      for (int i = 0; i < txs; ++i) {
        const int st = i % STAGES, n = i / STAGES;
        dwait(smem_of(&full[st]), n & 1, err);
        asm volatile("tcgen05.fence::after_thread_sync;");
        dmma<kF16, true, false>(base + 128 * st, base + 256 + 8 * st, 0, bd, idesc, 0, none);
        tc_commit(smem_of(&done[st]));
      }
    }
  } else if (w >= 8 && w < 12) {
    const uint32_t quarter = (32u * (w % 4)) << 16;
#pragma unroll 1
    for (int i = 0; i < txs; ++i) {
      const int st = i % STAGES, n = i / STAGES;
      dwait(smem_of(&done[st]), n & 1, err);
      asm volatile("tcgen05.fence::after_thread_sync;");
      uint32_t r[9][4];
#pragma unroll
      for (int k = 0; k < 9; ++k) ld16(base + quarter + 128 * st + 8 * k, r[k]);
      wait_ld();
      const float want = 16.0f * (1 + i % 7);
#pragma unroll
      for (int k = 0; k < 9; ++k)
#pragma unroll
        for (int j = 0; j < 4; ++j) bad += __uint_as_float(r[k][j]) != want;
      asm volatile("tcgen05.fence::before_thread_sync;");
      __syncwarp();
      bar_arrive_first(smem_of(&freed[st]));
    }
  }
  span_end(s);
  wrong[blockIdx.x * kThreads + threadIdx.x] = bad;
  tm_free(base);
#endif
}

//: A HAND-OFF CASE: p = {stages (1 or 2)}
inline void handoff_case(Diag& x, const DiagCase& c) {
  const int stages = static_cast<int>(c.p[0]), S = x.d.sms, txs = x.quick ? 16 : 4096;
  Result r;
  r.c = &c;
  const auto k = stages == 1 ? handoff_chain<1> : handoff_chain<2>;
  occupy(k);
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, kThreads, kDiagOccupy>>>(txs, idesc_f16(64, 72), x.d.sums, x.err, x.d.spans); });
  std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads);
  CK(cudaMemcpy(got.data(), x.d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0;
  for (uint32_t g : got) wrong += g;
  r.check(counted(wrong, static_cast<long long>(S) * 128 * 36 * txs, "words of D the consumers read (16 x the producers' A)"));
  r.check(waits_check(x, S));
  r.add("cycles_per_transaction", "cycles a completed transaction an SM (store A, step, read D; the card's clock)",
        span_cycles(x, t, txs));
  r.member("transactions", std::to_string(txs));
  write_result(x, r);
}

}  // namespace probes
