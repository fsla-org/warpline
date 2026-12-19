// probes/common/diag_cluster_hand.cuh -- GROUP 10's SMALL KERNELS (docs/specs/probes/diagnostics.md#the-groups-sm_100a): THE PRIMITIVES' CHECK
// (`cx_prim`: every store form of `cluster.cuh` into every peer, every landed byte held, `mapa` and `getctarank` held by round trip and
// linearity), THE LATENCY OF ONE PIECE (`cx_lat`: 512 bytes by a warp's 32 `v4.b32` stores, ping and pong between ranks 0 and 1, half the
// round trip) and THE HAND-OFFS BETWEEN CTAS (`cx_hand`: a remote arrive's rate and latency by peer, the cluster fences' rate, the
// receiver's `arrive.expect_tx` and wait when the bytes have landed and when they land later).
#pragma once
#include "diag_cluster_cases.cuh"

namespace probes {

//: the forms `cx_prim` stores by: the plain store a width, then st.async, then the bulk copy
enum CxPrim : int { kPrimB32 = 0, kPrimB64 = 1, kPrimV2 = 2, kPrimV4 = 3, kPrimAB32 = 4, kPrimAB64 = 5, kPrimAV2 = 6, kPrimAV4 = 7, kPrimBulk = 8 };
constexpr const char* kPrimNames[] = {"st.shared::cluster.b32", "st.shared::cluster.b64", "st.shared::cluster.v2.b32", "st.shared::cluster.v4.b32",
                                      "st.async.b32", "st.async.b64", "st.async.v2.b32", "st.async.v4.b32", "cp.async.bulk.shared::cluster"};
__host__ __device__ constexpr uint32_t prim_word(uint32_t sender, uint32_t receiver, uint32_t i) { return (sender * 131u + receiver * 17u + i) * 2654435761u + 7u; }

//: every CTA stores a 512-byte slot of every peer by FORM, the peer's barrier completing (plain: the sender's fence and arrive; async and
//: bulk: the receiver's expectation of (C - 1) x 512 bytes); out: [0] the ranks `getctarank(mapa(a, r))` returned wrongly, [1] the
//: addresses where mapa(a + 8, r) - mapa(a, r) was not 8, then the landed slots
template <int FORM>
__global__ void __launch_bounds__(kThreads, 1) cx_prim(uint32_t* out, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint32_t slots[16 * 128];
  __shared__ __align__(1024) uint32_t stage[128];
  __shared__ __align__(8) uint64_t bar;
  const uint32_t rank = cl_rank(), C = cl_size();
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (uint32_t i = threadIdx.x; i < 16 * 128; i += kThreads) slots[i] = 0xFFFFFFFFu;
  for (uint32_t i = threadIdx.x; i < 128; i += kThreads) stage[i] = prim_word(rank, 0, i);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bar), FORM < kPrimAB32 ? C - 1 : 1);
    if (FORM >= kPrimAB32) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_of(&bar)), "r"((C - 1) * 512) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  cl_sync();
  span_begin(s);
  if (w == 0) {
    uint32_t wrong_rank = 0, wrong_lin = 0;
    for (uint32_t r = 0; r < C; ++r) {
      const uint32_t m = cl_map(smem_of(slots), r);
      wrong_rank += cl_rank_of(m) != r;
      wrong_lin += cl_map(smem_of(slots) + 8, r) - m != 8;
    }
    if (lane == 0) {
      out[blockIdx.x * (2 + 16 * 128) + 0] = wrong_rank;
      out[blockIdx.x * (2 + 16 * 128) + 1] = wrong_lin;
    }
    for (uint32_t r = 0; r < C; ++r) {
      if (r == rank) continue;
      const uint32_t dst = cl_map(smem_of(slots + 128 * rank), r), rbar = cl_map(smem_of(&bar), r);
      if (FORM == kPrimBulk) {
        if (lane == 0) cl_bulk_s2c(dst, smem_of(stage), 512, rbar);
      } else {
        constexpr uint32_t esz = FORM % 4 == 0 ? 4 : FORM % 4 == 1 ? 8 : FORM % 4 == 2 ? 8 : 16;
#pragma unroll 1
        for (uint32_t i = lane; i < 512 / esz; i += 32) {
          const uint32_t a = dst + i * esz, wi = i * esz / 4;
          const uint32_t x0 = prim_word(rank, r, wi), x1 = prim_word(rank, r, wi + 1), x2 = prim_word(rank, r, wi + 2), x3 = prim_word(rank, r, wi + 3);
          if constexpr (FORM == kPrimB32) cl_st_b32(a, x0);
          if constexpr (FORM == kPrimB64) cl_st_b64(a, static_cast<uint64_t>(x1) << 32 | x0);
          if constexpr (FORM == kPrimV2) cl_st_v2(a, x0, x1);
          if constexpr (FORM == kPrimV4) cl_st_v4(a, x0, x1, x2, x3);
          if constexpr (FORM == kPrimAB32) cl_st_async_b32(a, x0, rbar);
          if constexpr (FORM == kPrimAB64) cl_st_async_b64(a, static_cast<uint64_t>(x1) << 32 | x0, rbar);
          if constexpr (FORM == kPrimAV2) cl_st_async_v2(a, x0, x1, rbar);
          if constexpr (FORM == kPrimAV4) cl_st_async_v4(a, x0, x1, x2, x3, rbar);
        }
        if constexpr (FORM < kPrimAB32) {
          cl_fence_release();
          __syncwarp();
          if (lane == 0) cl_arrive_remote(rbar);
        }
      }
    }
  }
  if (w == 1 && lane == 0 && C > 1) dwait(smem_of(&bar), 0, err);
  span_end(s);
  cl_sync();
  for (uint32_t i = threadIdx.x; i < 16 * 128; i += kThreads) out[blockIdx.x * (2 + 16 * 128) + 2 + i] = slots[i];
  cl_sync();
#endif
}

using CxPrimKernel = void (*)(uint32_t*, uint32_t*, Span*);
inline CxPrimKernel cx_prim_of(int f) {
  switch (f) {
    case kPrimB32: return cx_prim<kPrimB32>;
    case kPrimB64: return cx_prim<kPrimB64>;
    case kPrimV2: return cx_prim<kPrimV2>;
    case kPrimV4: return cx_prim<kPrimV4>;
    case kPrimAB32: return cx_prim<kPrimAB32>;
    case kPrimAB64: return cx_prim<kPrimAB64>;
    case kPrimAV2: return cx_prim<kPrimAV2>;
    case kPrimAV4: return cx_prim<kPrimAV4>;
    default: return cx_prim<kPrimBulk>;
  }
}

//: THE PRIMITIVES' CHECK: p = {form, cluster}
inline void cx_case_prim(Diag& x, const DiagCase& c) {
  const int form = static_cast<int>(c.p[0]), C = static_cast<int>(c.p[1]);
  Result r;
  r.c = &c;
  CxPrimKernel k = cx_prim_of(form);
  CxLaunch l = cx_launch_config(x, k, C, kThreads, 0, C > 8);
  if (!l.refused.empty()) return cx_refused(x, r, l, C);
  std::vector<Sample> t = timed(x, l.S, [&] { CK(cudaLaunchKernelEx(&l.cfg, k, x.scratch, x.err, x.d.spans)); }, kDiagRepeats, true);
  std::vector<uint32_t> got(static_cast<size_t>(l.S) * (2 + 16 * 128));
  CK(cudaMemcpy(got.data(), x.scratch, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0, bad_rank = 0, bad_lin = 0;
  for (int cta = 0; cta < l.S; ++cta) {
    const uint32_t* o = got.data() + static_cast<size_t>(cta) * (2 + 16 * 128);
    bad_rank += o[0];
    bad_lin += o[1];
    const int rank = cta % C;
    for (int s = 0; s < C; ++s)
      for (int i = 0; i < 128; ++i, ++checked) {
        const uint32_t want = s == rank ? 0xFFFFFFFFu : form == kPrimBulk ? prim_word(s, 0, i) : prim_word(s, rank, i);
        wrong += o[2 + s * 128 + i] != want;
      }
  }
  r.check(counted(wrong, checked, std::string("words landed by ") + kPrimNames[form] + " in every peer's slots"));
  r.check(counted(bad_rank, static_cast<long long>(l.S) * C, "getctarank(mapa(a, r)) = r for every rank"));
  r.check(counted(bad_lin, static_cast<long long>(l.S) * C, "mapa(a + 8, r) - mapa(a, r) = 8 for every rank (the kernels' bar + 8 t)"));
  r.check(waits_check(x, l.S));
  r.add("cycles", "cycles of the span (every store form's launch), at the card's clock", span_cycles(x, t));
  r.member("ctas", std::to_string(l.S));
  write_result(x, r);
}

//: THE LATENCY OF ONE PIECE: ranks 0 and 1 ping-pong 64 times a 512-byte piece (32 lanes' v4 stores, plain with a fence and an arrive or
//: st.async); out[0] the round trips' cycles on rank 0. Bars: 2 x 64
template <bool ASYNC>
__global__ void __launch_bounds__(kThreads, 1) cx_lat(uint32_t* out, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint32_t buf[128];
  __shared__ __align__(8) uint64_t ping[64], pong[64];
  const uint32_t rank = cl_rank();
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (uint32_t i = threadIdx.x; i < 128; i += kThreads) buf[i] = 0xFFFFFFFFu;
  if (threadIdx.x == 0)
    for (int i = 0; i < 64; ++i) {
      bar_init(smem_of(&ping[i]), 1);
      bar_init(smem_of(&pong[i]), 1);
      if (ASYNC) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 512;" ::"r"(smem_of(&ping[i])) : "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 512;" ::"r"(smem_of(&pong[i])) : "memory");
      }
    }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  cl_sync();
  span_begin(s);
  if (w == 0 && rank < 2) {
    const uint32_t other = rank ^ 1, dst = cl_map(smem_of(buf), other);
    const uint32_t v = prim_word(rank, other, 4 * lane);
    unsigned long long t0 = clock64();
#pragma unroll 1
    for (int i = 0; i < 64; ++i) {
      if (rank == 1) {
        if (lane == 0) dwait(smem_of(&ping[i]), 0, err);
        __syncwarp();
      }
      const uint32_t rb = cl_map(smem_of(rank == 0 ? &ping[i] : &pong[i]), other);
      if (ASYNC) {
        cl_st_async_v4(dst + 16 * lane, v, v + 1, v + 2, v + 3, rb);
      } else {
        cl_st_v4(dst + 16 * lane, v, v + 1, v + 2, v + 3);
        cl_fence_release();
        __syncwarp();
        if (lane == 0) cl_arrive_remote(rb);
      }
      if (rank == 0) {
        if (lane == 0) dwait(smem_of(&pong[i]), 0, err);
        __syncwarp();
      }
    }
    if (rank == 0 && lane == 0) out[blockIdx.x] = static_cast<uint32_t>(clock64() - t0);
    __syncwarp();
    (void)t0;
  }
  span_end(s);
  cl_sync();
  for (uint32_t i = threadIdx.x; i < 128; i += kThreads) out[1024 + blockIdx.x * 128 + i] = buf[i];
  cl_sync();
#endif
}

using CxLatKernel = void (*)(uint32_t*, uint32_t*, Span*);

//: p = {async, cluster}: the one-way latency of a piece, cycles (half the round trip), and the landed words held
inline void cx_case_lat(Diag& x, const DiagCase& c) {
  const int async = static_cast<int>(c.p[0]), C = static_cast<int>(c.p[1]);
  Result r;
  r.c = &c;
  CxLatKernel k = async ? cx_lat<true> : cx_lat<false>;
  CxLaunch l = cx_launch_config(x, k, C, kThreads, 0, C > 8, 1);
  if (!l.refused.empty()) return cx_refused(x, r, l, C);
  std::vector<Sample> t = timed(x, l.S, [&] { CK(cudaLaunchKernelEx(&l.cfg, k, x.scratch, x.err, x.d.spans)); }, kDiagRepeats, true);
  std::vector<uint32_t> got(1024 + static_cast<size_t>(l.S) * 128);
  CK(cudaMemcpy(got.data(), x.scratch, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (int rank = 0; rank < 2; ++rank)
    for (int lane = 0; lane < 32; ++lane)
      for (int j = 0; j < 4; ++j, ++checked) wrong += got[1024 + static_cast<size_t>(rank) * 128 + lane * 4 + j] != prim_word(rank ^ 1, rank, 4 * lane) + j;
  r.check(counted(wrong, checked, "words of the last piece landed at each of the two CTAs"));
  r.check(waits_check(x, l.S));
  std::vector<double> lat;
  for (const Sample& s : t) lat.push_back(static_cast<double>(got[0]) / 128.0);
  (void)t;
  r.add("latency_cycles", "cycles from a piece's issue to the receiving warp's wait returning, half a round trip of 64 (rank 0's own counter)", lat);
  r.member("ctas", std::to_string(l.S));
  write_result(x, r);
}

//: THE HAND-OFFS: mode 0 remote arrive rate, 1 remote arrive latency by peer, 2 fence.release.cluster, 3 fence.acq_rel.cluster, 4 expect_tx and wait with the
//: bytes landed, 5 with them landing later; out[rank * 32 + n]: rank 0's counters
template <int MODE>
__global__ void __launch_bounds__(kThreads, 1) cx_hand(int warps, int n, uint32_t* out, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(8) uint64_t bar[32], back[32];
  __shared__ __align__(16) uint32_t buf[128];
  const uint32_t rank = cl_rank(), C = cl_size();
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (threadIdx.x == 0) {
    for (int i = 0; i < 32; ++i) {
      bar_init(smem_of(&bar[i]), 1);
      bar_init(smem_of(&back[i]), 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cl_sync();
  span_begin(s);
  unsigned long long t0 = 0;
  if constexpr (MODE == 0) {
    if (rank == 0 && w < warps && lane == 0) {
      const uint32_t rb = cl_map(smem_of(&bar[w]), 1);
      t0 = clock64();
#pragma unroll 1
      for (int i = 0; i < n; ++i) cl_arrive_remote(rb);
      out[w] = static_cast<uint32_t>(clock64() - t0);
    }
  } else if constexpr (MODE == 1) {
    if (rank == 0 && w == 0 && lane == 0) {
      for (uint32_t p = 1; p < C; ++p) {
        const uint32_t rb = cl_map(smem_of(&bar[0]), p);
        t0 = clock64();
#pragma unroll 1
        for (int i = 0; i < n; ++i) {
          cl_arrive_remote(rb);
          dwait(smem_of(&back[0]), (static_cast<uint32_t>(i) + (p - 1) * n) & 1, err);
        }
        out[p] = static_cast<uint32_t>(clock64() - t0);
      }
    } else if (rank > 0 && w == 0 && lane == 0) {
      const uint32_t rb = cl_map(smem_of(&back[0]), 0);
#pragma unroll 1
      for (int i = 0; i < n; ++i) {
        dwait(smem_of(&bar[0]), i & 1, err);
        cl_arrive_remote(rb);
      }
    }
  } else if constexpr (MODE == 2 || MODE == 3) {
    if (rank == 0 && w < warps) {
      t0 = clock64();
#pragma unroll 1
      for (int i = 0; i < n; ++i) {
        if (MODE == 2) cl_fence_release();
        else cl_fence_acq_rel();
      }
      if (lane == 0) out[w] = static_cast<uint32_t>(clock64() - t0);
    }
  } else {
    // 16 pieces, one a barrier: rank 1's warp 0 sends 512 bytes by st.async to rank 0's bar[i]; rank 0 expects them and waits
#pragma unroll 1
    for (int i = 0; i < 16; ++i) {
      cl_sync();
      if (rank == 1 && w == 0) {
        if (MODE == 5) {
          const unsigned long long d0 = clock64();
          while (clock64() - d0 < 8000) {}
        }
        cl_st_async_v4(cl_map(smem_of(buf), 0) + 16 * lane, i, i, i, i, cl_map(smem_of(&bar[i]), 0));
      }
      if (rank == 0 && w == 0) {
        if (MODE == 4) {
          const unsigned long long d0 = clock64();
          while (clock64() - d0 < 20000) {}
        }
        t0 = clock64();
        if (lane == 0) {
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 512;" ::"r"(smem_of(&bar[i])) : "memory");
          dwait(smem_of(&bar[i]), 0, err);
          out[32 + i] = static_cast<uint32_t>(clock64() - t0);
        }
        __syncwarp();
      }
    }
  }
  span_end(s);
  cl_sync();
  if (MODE >= 4 && rank == 0)
    for (uint32_t i = threadIdx.x; i < 128; i += kThreads) out[64 + i] = buf[i];
  cl_sync();
#endif
}

//: p = {mode, cluster, warps}: the hand-off's counters; the landed words held for the receiver's modes
inline void cx_case_hand(Diag& x, const DiagCase& c) {
  const int mode = static_cast<int>(c.p[0]), C = static_cast<int>(c.p[1]), warps = static_cast<int>(c.p[2]);
  Result r;
  r.c = &c;
  using K = void (*)(int, int, uint32_t*, uint32_t*, Span*);
  K k = mode == 0 ? cx_hand<0> : mode == 1 ? cx_hand<1> : mode == 2 ? cx_hand<2> : mode == 3 ? cx_hand<3> : mode == 4 ? cx_hand<4> : cx_hand<5>;
  CxLaunch l = cx_launch_config(x, k, C, kThreads, 0, C > 8, 1);
  if (!l.refused.empty()) return cx_refused(x, r, l, C);
  const int n = x.quick ? 64 : mode == 1 ? 64 : 4096;
  std::vector<Sample> t = timed(x, l.S, [&] { CK(cudaMemset(x.scratch, 0, 4096 * 4)); CK(cudaLaunchKernelEx(&l.cfg, k, warps, n, x.scratch, x.err, x.d.spans)); },
                                kDiagRepeats, true);
  std::vector<uint32_t> got(256);
  CK(cudaMemcpy(got.data(), x.scratch, got.size() * 4, cudaMemcpyDeviceToHost));
  r.check(waits_check(x, l.S));
  if (mode >= 4) {
    long long wrong = 0;
    for (int i = 0; i < 128; ++i) wrong += got[64 + i] != 15u;
    r.check(counted(wrong, 128, "words of the last piece landed at the receiver"));
    double sum = 0;
    for (int i = 0; i < 16; ++i) sum += got[32 + i];
    r.add("cycles", "cycles of the receiver's arrive.expect_tx and blocking wait, the mean of 16 pieces (rank 0's own counter)", std::vector<double>(t.size(), sum / 16));
    if (mode == 5) r.member("sender_delay_cycles", "8000");
    if (mode == 4) r.member("receiver_delay_cycles", "20000");
  } else if (mode == 1) {
    for (int p = 1; p < C; ++p)
      r.add("latency_cycles.peer" + std::to_string(p), "cycles from an arrive's issue to the peer's wait returning and its arrive back to rank 0's wait: half a round trip",
            std::vector<double>(t.size(), got[p] / (2.0 * n)));
    r.check(counted(0, 1, "every peer answered its pings within the bound"));
  } else {
    double cyc = 0;
    for (int w = 0; w < warps; ++w) cyc = std::max<double>(cyc, got[w]);
    r.check(counted(cyc > 0 ? 0 : 1, 1, "the loop ran (a nonzero counter)"));
    r.add("operations_per_cycle", "operations (warp instructions) a cycle an SM over the slowest warp's loop", std::vector<double>(t.size(), static_cast<double>(warps) * n / cyc));
    r.add("cycles_per_operation", "cycles a warp's operation, the slowest warp's loop over its operations", std::vector<double>(t.size(), cyc / n));
  }
  r.member("ctas", std::to_string(l.S));
  write_result(x, r);
}

}  // namespace probes
