// probes/common/diag_cluster_roll.cuh -- GROUP 10's ROLLING EXCHANGE (docs/specs/probes/diagnostics.md#the-groups-sm_100a): the carry's window on one SM and its
// cluster. A CTA holds 8 BLOCKS of 64 lanes x 72 f32 columns in tensor memory (block 2m the low 16 lanes of each lane quarter at columns 72 m, block
// 2m + 1 the high 16: the M64 step's HALVES), a WINDOW (a trip) folding 10 M64 N72 K16 steps (A ones, B a ones slab: +160) into each block and
// publishing the state as the IMAGE (bf16, 512 leaves x 144 bytes), which the cluster's CTAs exchange: CAPTURE (four warps, a lane quarter each, a block
// pair a step: nine `tcgen05.ld.32x32b.x8` of 72 columns, the lane a leaf, then packed to bf16 and 9 stores of 16 bytes, a chunk of 8 channels each);
// FOLD (the issuer's 10 steps a block, once the block's load has completed); READ (32 steps M64 N72 K16 into two 64-lane partial blocks, A ones, B
// the image's slab k MN-major, a step issued once its sender's bytes have landed). THE IMAGE: reader r's image is the 512 leaves of the 16 / C lines it
// reads from every sender (sender s's 32 leaves of a line at leaf index (s 16 / C + line) 32 + j), slab k = leaf / 16, chunk c (channels 8 c to 8 c + 7)
// 256 bytes at slab offset 256 c, a leaf's 16 bytes at 16 (leaf % 16). THE LANE MAPS (`g4`, `g2`, `g1`): a warp's 16-lane half (a block's quarter) holds 4 / 2 / 1
// K-neighbouring leaves of each of 4 / 8 / 16 lines. IN PLACE: one image, a sender storing into reader r's image only after r's read group of the trip before has
// committed (r's credit: a remote arrive on the sender's barrier); TWO IMAGES alternate by trip. The control is a cluster of one CTA: every store local.
// THE FOLD PHASE'S LENGTH (the carry's second request): the issuer stamps the issue of a trip's first fold step, a warp of the CTA the completion of the trip's last
// fold commit, and a second warp the completion of every sender's landing at this CTA (the trip's last barrier), so a trip's fold phase is read apart from the push's
// landing: `fold_push` is capture and fold (the push stores on, no read) and `fold_nopush` the same with the push's stores removed (the captured rows discarded after
// the convert, folded into a register no store reads but the result's word), the difference being the push's own added time. A CTA that pushed and read nothing waits
// every landing of every trip before the span ends (a st.async is complete for its sender only at the receiver's barrier: a receiver that left first took the store
// to a CTA that was gone).
// What the request leaves open and this file fixed: a credit is returned once a trip, after the whole read group's commit (not a slab group's); a CTA's
// warps wait the credits of the readers a block pair stores to; the capture's loads are the lane-a-leaf `32x32b` form (the `16x256b` form of
// `g6.tmem.n72.ld` gives a thread two columns of two lanes, not a leaf's channels); a capture warp's next block pair is loaded after its stores are issued.
#pragma once
#include <map>
#include <utility>

#include "diag_cluster_mix.cuh"

namespace probes {

constexpr int kRollT = 8, kRollImage = kCxImage;
enum RollMap : int { kRollG4 = 0, kRollG2 = 1, kRollG1 = 2 };
constexpr const char* kRollMapNames[] = {"g4", "g2", "g1"};

struct RollArgs {
  int cluster, form, images, mask, fold_steps, slow_rank, fold_slow, trips;
};
//: mask bits: capture 1, fold 2, read 4
//: and bit 8: the capture's stores removed (the rows converted and discarded; no landing, no credit, no signal)
constexpr uint32_t kRollCapture = 1, kRollFold = 2, kRollRead = 4, kRollDiscard = 8;
//: a CTA's words of `out`: 0-2 the issuer's, 3-6 the capture warp's, 7 the span, 8 the discarded rows' fold, 16 + t the trip's fold phase (issue of the first step to the
//: last commit's completion, cycles), 24 + t the trip's last landing (from the span's start), 32 + t the trip's first fold step issued (the same origin)
constexpr int kRollOut = 64;

//: the tables of a lane map and cluster size: [half u = 4 b + w][lane] -> reader << 24 | offset of chunk 0 of the leaf for sender 0
inline std::vector<uint32_t> cx_roll_tab(int map, int C) {
  const int nl = map == kRollG4 ? 4 : map == kRollG2 ? 8 : 16, lpl = 16 / nl, L = 16 / C;
  std::vector<uint32_t> tab(32 * 16);
  for (int u = 0; u < 32; ++u) {
    const int a = u / (2 * nl), sl = u % (2 * nl);
    for (int m = 0; m < 16; ++m) {
      const int line = a * nl + m / lpl, j = sl * lpl + m % lpl, reader = line / L, i = (line % L) * 32 + j;
      tab[u * 16 + m] = static_cast<uint32_t>(reader) << 24 | static_cast<uint32_t>((i / 16) * 2304 + 16 * (i % 16));
    }
  }
  return tab;
}

__device__ __forceinline__ void roll_wait(uint32_t bar, uint32_t parity, uint32_t* err) { dwait(bar, parity, err); }

template <int FORM>
__global__ void __launch_bounds__(kThreads, 1) cx_roll(const __grid_constant__ RollArgs q, const uint32_t* tab, const uint32_t* preload, uint32_t* land, uint32_t* out,
                                                       uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ __align__(8) uint64_t bars_in[kRollT * 16], loaded[kRollT * 4], folded[kRollT * 8], rdone[kRollT], credit[16], fin;
  __shared__ __align__(1024) uint32_t fold_slab[576];
  __shared__ uint32_t tab_s[32 * 16], tbase, fold_end[kRollT], land_end[kRollT], fold_start[kRollT];
  //: a logical cluster of one launched inside a larger cluster (the control that exchanges nothing): its rank is 0 and every remote operand it makes is its own CTA's, by its
  //: cluster rank `me`
  const uint32_t me = cl_rank(), C = q.cluster, rank = C == 1 ? 0u : me, L = 16 / C;
  const auto at = [&](uint32_t target) { return C == 1 ? me : target; };
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint32_t img0 = smem_of(dyn);
  const bool cap = q.mask & kRollCapture, fold = q.mask & kRollFold, read = q.mask & kRollRead, discard = q.mask & kRollDiscard;
  uint32_t sink = 0;
  for (uint32_t i = threadIdx.x; i < 2 * kRollImage / 4; i += kThreads) reinterpret_cast<uint32_t*>(dyn)[i] = preload ? preload[static_cast<size_t>(blockIdx.x) * kRollImage / 4 + i % (kRollImage / 4)] : 0xFFFFFFFFu;
  for (uint32_t i = threadIdx.x; i < 32 * 16; i += kThreads) tab_s[i] = tab[i];
  for (uint32_t i = threadIdx.x; i < 576; i += kThreads) fold_slab[i] = kTcOnes;
  tm_alloc(&tbase);
  if (threadIdx.x == 0) {
    for (int t = 0; t < kRollT; ++t) {
      for (uint32_t sd = 0; sd < C; ++sd)
        bar_init(smem_of(&bars_in[t * 16 + sd]), sd == rank || FORM == kCxPlain ? 4 : 1);
      for (int m = 0; m < 4; ++m) bar_init(smem_of(&loaded[t * 4 + m]), 4);
      for (int b = 0; b < 8; ++b) bar_init(smem_of(&folded[t * 8 + b]), 1);
      bar_init(smem_of(&rdone[t]), 1);
    }
    for (int r = 0; r < 16; ++r) bar_init(smem_of(&credit[r]), 1);
    bar_init(smem_of(&fin), 1);
    if (FORM == kCxAsync && cap && !discard)
      for (int t = 0; t < kRollT; ++t)
        for (uint32_t sd = 0; sd < C; ++sd)
          if (sd != rank) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_of(&bars_in[t * 16 + sd])), "r"(L * 4608) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  tm_sync();
  tm_fill(tbase, 0, 288, [&](uint32_t lane2, int col) { return __float_as_uint(32.0f * static_cast<float>((lane2 + static_cast<uint32_t>(col) + rank) & 7u)); });
  tm_fill(tbase, 288, 72, [](uint32_t, int) { return 0u; });
  tm_fill(tbase, 432, 16, [](uint32_t, int) { return kTcOnes; });
  tm_sync();
  cl_sync();
  span_begin(s);
  const unsigned long long w0 = clock64();
  unsigned long long c_load = 0, c_conv = 0, c_store = 0, c_block = 0, c_fold = 0, c_read = 0, c_land = 0;
  if (w < 4 && cap) {
    const uint32_t quarter = tbase + ((32u * w) << 16);
#pragma unroll 1
    for (int t = 0; t < q.trips; ++t) {
      const uint32_t imgoff = q.images ? (t & 1) * kRollImage : 0;
#pragma unroll 1
      for (int m = 0; m < 4; ++m) {
        const unsigned long long a0 = clock64();
        if (t > 0 && fold) {
          if (lane == 0) {
            dwait(smem_of(&folded[(t - 1) * 8 + 2 * m]), 0, err);
            dwait(smem_of(&folded[(t - 1) * 8 + 2 * m + 1]), 0, err);
          }
          __syncwarp();
        }
        asm volatile("tcgen05.fence::after_thread_sync;");
        uint32_t v[72];
#pragma unroll
        for (int i = 0; i < 9; ++i)
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                       : "=r"(v[8 * i]), "=r"(v[8 * i + 1]), "=r"(v[8 * i + 2]), "=r"(v[8 * i + 3]), "=r"(v[8 * i + 4]), "=r"(v[8 * i + 5]), "=r"(v[8 * i + 6]),
                         "=r"(v[8 * i + 7]) : "r"(quarter + 72 * m + 8 * i));
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;");
        if (lane == 0) bar_arrive(smem_of(&loaded[t * 4 + m]));
        const unsigned long long a1 = clock64();
        uint32_t pk[36];
#pragma unroll
        for (int i = 0; i < 36; ++i) asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pk[i]) : "r"(v[2 * i + 1]), "r"(v[2 * i]));
        const unsigned long long a2 = clock64();
        const uint32_t e = tab_s[((2 * m + (lane >> 4)) * 4 + w) * 16 + (lane & 15)];
        const uint32_t reader = e >> 24, off = (e & 0xFFFFFF) + rank * L * 2 * 2304;
        // the credits of the readers this block pair stores to (in place): their read group of the trip before has committed
        if (t > 0 && !q.images && read && !discard) {
          uint32_t need = __reduce_or_sync(0xFFFFFFFFu, 1u << reader);
          if (lane == 0)
#pragma unroll 1
            for (uint32_t r = 0; r < C; ++r)
              if (need >> r & 1) dwait(smem_of(&credit[r]), (t - 1) & 1, err);
          __syncwarp();
        }
        const unsigned long long a3 = clock64();
        const uint32_t local = img0 + imgoff + off, remote = cl_map(img0 + imgoff + off, reader);
        const uint32_t rbar = cl_map(smem_of(&bars_in[t * 16 + rank]), reader);
#pragma unroll
        for (int c = 0; c < 9; ++c) {
          if (discard) {
            sink ^= pk[4 * c] ^ pk[4 * c + 1] ^ pk[4 * c + 2] ^ pk[4 * c + 3];
          } else if (reader == rank) {
            asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(local + 256 * c), "r"(pk[4 * c]), "r"(pk[4 * c + 1]), "r"(pk[4 * c + 2]), "r"(pk[4 * c + 3]) : "memory");
          } else if (FORM == kCxAsync) {
            cl_st_async_v4(remote + 256 * c, pk[4 * c], pk[4 * c + 1], pk[4 * c + 2], pk[4 * c + 3], rbar);
          } else {
            cl_st_v4(remote + 256 * c, pk[4 * c], pk[4 * c + 1], pk[4 * c + 2], pk[4 * c + 3]);
          }
        }
        const unsigned long long a4 = clock64();
        if (w == 0 && lane == 0) {
          c_load += a1 - a0;
          c_conv += a2 - a1;
          c_block += a3 - a2;
          c_store += a4 - a3;
        }
      }
      // the trip's signals: every warp arrives once on each reader's barrier of its sender (4 a barrier), after the fence the plain stores need and the
      // generic proxy's stores (the local ones, the plain remote ones) made visible to the reader's tensor pipe, which reads them as the async proxy
      if (!discard) {
        asm volatile("fence.proxy.async.shared::cluster;" ::: "memory");
        if (C > 1) cl_fence_release();
        __syncwarp();
        if (lane < static_cast<int>(C) && (FORM == kCxPlain || lane == static_cast<int>(rank)))
          cl_arrive_remote(cl_map(smem_of(&bars_in[t * 16 + rank]), at(lane)));
        else if (lane == static_cast<int>(rank)) bar_arrive(smem_of(&bars_in[t * 16 + rank]));
      }
    }
  } else if (w == 4 && (fold || read)) {
    const uint32_t one = elect_one(), base = tbase;
    constexpr uint32_t idf = tc_idesc(64, 72);
    const uint32_t idr = tc_mn_idesc(64, 72);
    const uint32_t steps = (q.slow_rank == static_cast<int>(rank) ? q.fold_slow : q.fold_steps);
#pragma unroll 1
    for (int t = 0; t < q.trips; ++t) {
      if (fold) {
        const unsigned long long f0 = clock64();
#pragma unroll 1
        for (int m = 0; m < 4; ++m) {
          if (cap && lane == 0) {
            dwait(smem_of(&loaded[t * 4 + m]), 0, err);
          }
          __syncwarp();
          asm volatile("tcgen05.fence::after_thread_sync;");
          if (m == 0 && lane == 0) fold_start[t] = static_cast<uint32_t>(clock64() - w0);
#pragma unroll 1
          for (int hf = 0; hf < 2; ++hf) {
            const uint32_t lo = hf ? (16u << 16) : 0u;
#pragma unroll 1
            for (uint32_t k = 0; k < steps; ++k) dmma_warp(base + lo + 72 * m, base + lo + 440, tc_desc(smem_of(fold_slab)), idf, 1u, one);
            tc_commit_warp(smem_of(&folded[t * 8 + 2 * m + hf]), one);
          }
        }
        c_fold += clock64() - f0;
      }
      if (read) {
        const unsigned long long r0 = clock64();
        const uint32_t imgoff = q.images ? (t & 1) * kRollImage : 0;
        asm volatile("tcgen05.fence::after_thread_sync;");
#pragma unroll 1
        for (int k = 0; k < 32; ++k) {
          if (k % (2 * L) == 0 && cap) {
            const unsigned long long l0 = clock64();
            if (lane == 0) dwait(smem_of(&bars_in[t * 16 + k / (2 * L)]), 0, err);
            __syncwarp();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            c_land += clock64() - l0;
            asm volatile("tcgen05.fence::after_thread_sync;");
          }
          const uint32_t lo = (k & 1) ? (16u << 16) : 0u;
          dmma_warp(base + lo + 288, base + lo + 432, tc_desc(img0 + imgoff + 2304 * k), idr, 1u, one);
        }
        tc_commit_warp(smem_of(&rdone[t]), one);
        if (lane == 0) dwait(smem_of(&rdone[t]), 0, err);
        __syncwarp();
        c_read += clock64() - r0;
        if (cap && !q.images && lane < static_cast<int>(C)) cl_arrive_remote(cl_map(smem_of(&credit[rank]), at(lane)));
      }
    }
    //: every step of the issuer's (the last window's fold, where no read follows it) done before the span's end and the state's dump
    tc_commit_warp(smem_of(&fin), one);
    if (lane == 0) dwait(smem_of(&fin), 0, err);
    __syncwarp();
    if (lane == 0) {
      out[blockIdx.x * kRollOut + 0] = static_cast<uint32_t>(c_fold);
      out[blockIdx.x * kRollOut + 1] = static_cast<uint32_t>(c_read);
      out[blockIdx.x * kRollOut + 2] = static_cast<uint32_t>(c_land);
    }
  } else if (w == 5 && fold && lane == 0) {
    //: THE FOLD PHASE'S END: each trip's last fold commit, the moment its wait returns
#pragma unroll 1
    for (int t = 0; t < q.trips; ++t) {
      dwait(smem_of(&folded[t * 8 + 7]), 0, err);
      fold_end[t] = static_cast<uint32_t>(clock64() - w0);
    }
  } else if (w == 6 && cap && !discard && lane == 0 && (FORM == kCxAsync || read)) {
    //: THE PUSH'S LANDING: every sender's barrier of each trip complete (this CTA's own senders' pieces and the peers'), the moment the last wait returns. A CTA that reads
    //: nothing waits them all as well: a st.async is complete for its sender at the receiver's barrier alone
#pragma unroll 1
    for (int t = 0; t < q.trips; ++t) {
      for (uint32_t sd = 0; sd < C; ++sd) dwait(smem_of(&bars_in[t * 16 + sd]), 0, err);
      land_end[t] = static_cast<uint32_t>(clock64() - w0);
    }
  }
  if (w == 0 && lane == 0 && cap) {
    out[blockIdx.x * kRollOut + 3] = static_cast<uint32_t>(c_load);
    out[blockIdx.x * kRollOut + 4] = static_cast<uint32_t>(c_conv);
    out[blockIdx.x * kRollOut + 5] = static_cast<uint32_t>(c_store);
    out[blockIdx.x * kRollOut + 6] = static_cast<uint32_t>(c_block);
  }
  if (w < 4 && lane == 0 && discard) atomicXor(&out[blockIdx.x * kRollOut + 8], sink);
  if (threadIdx.x == 0) out[blockIdx.x * kRollOut + 7] = static_cast<uint32_t>(clock64() - w0);
  span_end(s);
  __syncthreads();
  for (int t = threadIdx.x; t < kRollT; t += kThreads) {
    const bool live = t < q.trips;
    out[blockIdx.x * kRollOut + 16 + t] = fold && live ? fold_end[t] - fold_start[t] : 0u;
    out[blockIdx.x * kRollOut + 24 + t] = cap && live && !discard && (FORM == kCxAsync || read) ? land_end[t] : 0u;
    out[blockIdx.x * kRollOut + 32 + t] = fold && live ? fold_start[t] : 0u;
  }
  cl_sync();
  for (uint32_t i = threadIdx.x; i < 2 * kRollImage / 4; i += kThreads) land[static_cast<size_t>(blockIdx.x) * 2 * kRollImage / 4 + i] = reinterpret_cast<uint32_t*>(dyn)[i];
  tm_sync();
  tm_dump(tbase, 0, 440, land + static_cast<size_t>(gridDim.x) * 2 * kRollImage / 4);
  tm_free(tbase);
#endif
}


//: the host's leaf values of reader r's image at window `tau`: [leaf][channel], the sender's state (lane, column) as `cx_roll` folds it
inline std::vector<float> cx_roll_leaves(const std::vector<uint32_t>& tab, int C, int r, int tau, const std::vector<int>& dm) {
  const int L = 16 / C;
  std::vector<float> v(512 * 72, std::nanf(""));
  for (int s = 0; s < C; ++s)
    for (int u = 0; u < 32; ++u)
      for (int m = 0; m < 16; ++m) {
        const uint32_t e = tab[u * 16 + m];
        if (static_cast<int>(e >> 24) != r) continue;
        const uint32_t off0 = e & 0xFFFFFF;
        const int i = static_cast<int>(off0 / 2304 * 16 + off0 % 2304 / 16) + s * L * 32, b = u / 4, w = u % 4;
        const int lane = 32 * w + 16 * (b & 1) + m;
        for (int n = 0; n < 72; ++n) v[i * 72 + n] = 32.0f * static_cast<float>(((lane + 72 * (b >> 1) + n + s) & 7) + dm[s] * tau);
      }
  return v;
}

inline uint32_t cx_f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u >> 16;
}

//: THE ROLLING EXCHANGE: p = {map, cluster, images (0 in place, 1 two), form (kCxPlain, kCxAsync), groups (0 all, 1 the 4,096-token window's six, 2 the whole alone), launch cluster (0:
//: the cluster; the control may be launched in clusters of 8 or 16, or as 128 CTAs of no cluster at 1)}; cluster 1 is the control (every store local)
inline void cx_case_roll(Diag& x, const DiagCase& c) {
  const int map = static_cast<int>(c.p[0]), C = static_cast<int>(c.p[1]), images = static_cast<int>(c.p[2]), form = static_cast<int>(c.p[3]);
  const int set = static_cast<int>(c.p[4]), LC = c.p[5] ? static_cast<int>(c.p[5]) : C;
  Result r;
  r.c = &c;
  const std::vector<uint32_t> tab = cx_roll_tab(map, C);
  uint32_t* dtab = nullptr;
  CK(cudaMalloc(&dtab, tab.size() * 4));
  CK(cudaMemcpy(dtab, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice));
  using K = void (*)(const RollArgs, const uint32_t*, const uint32_t*, uint32_t*, uint32_t*, uint32_t*, Span*);
  K k = form == kCxAsync ? cx_roll<kCxAsync> : cx_roll<kCxPlain>;
  const int dyn = 2 * kRollImage + 1024;
  const int limit = set == 2 && LC == 1 ? 128 : LC == 8 ? 16 : LC == 16 ? 8 : 0;
  CxLaunch l = cx_launch_config(x, k, LC, kThreads, dyn, LC > 8, limit);
  if (!l.refused.empty()) return cx_refused(x, r, l, C);
  const int T = x.quick ? 3 : kRollT;
  //: the first group is the whole; `fold_push` and `fold_nopush` are the fold phase with the push's stores on and removed (no read); `all_at_20` the fold doubled (a
  //: 4,096-token window's fold, the image unchanged)
  const struct Group { const char* name; uint32_t mask; int slow, fold_slow, fold_steps; } groups[] = {
      {"full", 7, -1, 10, 10}, {"capture_alone", 1, -1, 10, 10}, {"fold_alone", 2, -1, 10, 10}, {"read_alone", 4, -1, 10, 10},
      {"one_slow_cta", 7, 0, 20, 10}, {"all_at_20", 7, -1, 20, 20}, {"fold_push", 3, -1, 10, 10}, {"fold_nopush", 3 | kRollDiscard, -1, 10, 10},
      {"fold_push_at_20", 3, -1, 20, 20}, {"fold_nopush_at_20", 3 | kRollDiscard, -1, 20, 20}};
  uint32_t* land = x.scratch;
  uint32_t* out = x.scratch + 14000000;
  std::map<std::string, double> fold_phase;  //: each group's fold phase, cycles (mean over CTAs and trips of the last launch)
  uint32_t* preload = nullptr;
  const size_t image_words = kRollImage / 4;
  double full_trip = 0;
  //: the groups a case runs: all ten; the 4,096-token window's six (the whole, the whole at 20, the fold with and without the push at 10 and 20); the whole alone
  const unsigned set_mask = set == 1 ? 0x3E1u : set == 2 ? 0x1u : 0x3FFu;
  unsigned gi = 0;
  for (const Group& g : groups) {
    if (!(set_mask >> gi++ & 1)) continue;
    RollArgs a{C, form, images, static_cast<int>(g.mask), g.fold_steps, g.slow, g.fold_slow, T};
    std::vector<int> dm(C);
    for (int s = 0; s < C; ++s) dm[s] = (g.mask & kRollFold) ? (s == g.slow ? g.fold_slow : g.fold_steps) / 2 : 0;
    if (!(g.mask & kRollCapture) && (g.mask & kRollRead)) {
      if (!preload) CK(cudaMalloc(&preload, static_cast<size_t>(l.S) * kRollImage));
      std::vector<uint32_t> host(static_cast<size_t>(l.S) * image_words);
      for (int cta = 0; cta < l.S; ++cta) {
        const int rank = cta % C;
        const std::vector<float> lv = cx_roll_leaves(tab, C, rank, 0, dm);
        for (int i = 0; i < 512; ++i)
          for (int ch = 0; ch < 9; ++ch)
            for (int j = 0; j < 4; ++j) {
              const int n = 8 * ch + 2 * j;
              host[static_cast<size_t>(cta) * image_words + (i / 16) * 576 + ch * 64 + (i % 16) * 4 + j] = cx_f2bf(lv[i * 72 + n]) | cx_f2bf(lv[i * 72 + n + 1]) << 16;
            }
      }
      CK(cudaMemcpy(preload, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
    }
    const uint32_t* pre = ((g.mask & kRollCapture) || !(g.mask & kRollRead)) ? nullptr : preload;
    std::vector<Sample> t = timed(x, l.S, [&] { CK(cudaLaunchKernelEx(&l.cfg, k, a, dtab, pre, land, out, x.err, x.d.spans)); }, kDiagRepeats, true);
    r.check(waits_check(x, l.S));
    const std::string pre_name = std::string(g.name) + ".";
    const double ghz = card_ghz(x);
    std::vector<double> trip, pushed;
    for (const Sample& s : t) {
      trip.push_back(s.span_ns * ghz / T);
      pushed.push_back((g.mask & kRollCapture) && !(g.mask & kRollDiscard) ? kCxImage * (C - 1.0) / C * T / (s.span_ns * ghz) : 0.0);
    }
    r.add(pre_name + "cycles_per_trip", "cycles a trip (a window): the launch's span over its trips", trip);
    if ((g.mask & kRollCapture) && !(g.mask & kRollDiscard) && C > 1) r.add(pre_name + "bytes_pushed_per_cycle", "bytes a cycle an SM pushed to peers ((C - 1) / C of an image a trip)", pushed);
    std::vector<uint32_t> o(static_cast<size_t>(l.S) * kRollOut), dump(static_cast<size_t>(l.S) * (2 * image_words + 128 * 440));
    CK(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dump.data(), land, dump.size() * 4, cudaMemcpyDeviceToHost));
    double fold = 0, read = 0, land_w = 0, ld = 0, cv = 0, st = 0, bl = 0, slow_c = 0, peer_c = 0;
    int slow_n = 0, peer_n = 0;
    for (int cta = 0; cta < l.S; ++cta) {
      fold += o[cta * kRollOut] / static_cast<double>(l.S);
      read += o[cta * kRollOut + 1] / static_cast<double>(l.S);
      land_w += o[cta * kRollOut + 2] / static_cast<double>(l.S);
      ld += o[cta * kRollOut + 3] / static_cast<double>(l.S);
      cv += o[cta * kRollOut + 4] / static_cast<double>(l.S);
      st += o[cta * kRollOut + 5] / static_cast<double>(l.S);
      bl += o[cta * kRollOut + 6] / static_cast<double>(l.S);
      if (cta % C == (g.slow >= 0 ? g.slow : -1)) slow_c += o[cta * kRollOut + 7], ++slow_n;
      else peer_c += o[cta * kRollOut + 7], ++peer_n;
    }
    if (g.mask & kRollFold) r.add(pre_name + "fold_issue_cycles_per_step", "the issuer's cycles to issue a trip's fold steps (4 block pairs x 2 blocks x steps), per step", std::vector<double>(t.size(), fold / (T * 8.0 * g.fold_steps)));
    if (g.mask & kRollRead) {
      r.add(pre_name + "read_cycles_per_step", "a trip's read group, issue of its first step to its commit's wait, over its 32 steps", std::vector<double>(t.size(), read / (T * 32.0)));
      r.add(pre_name + "issuer_cycles_waiting_on_landings", "the issuer's cycles a trip waiting on its senders' barriers", std::vector<double>(t.size(), land_w / T));
    }
    if (g.mask & kRollCapture) {
      r.add(pre_name + "capture_load_cycles_per_block_pair", "warp 0's cycles a block pair: loads issued to their wait", std::vector<double>(t.size(), ld / (T * 4.0)));
      r.add(pre_name + "capture_convert_cycles_per_block_pair", "warp 0's cycles a block pair converting fp32 to packed bf16", std::vector<double>(t.size(), cv / (T * 4.0)));
      r.add(pre_name + "capture_store_issue_cycles_per_block_pair", "warp 0's cycles a block pair issuing its 9 stores", std::vector<double>(t.size(), st / (T * 4.0)));
      r.add(pre_name + "capture_blocked_cycles_per_block_pair", "warp 0's cycles a block pair waiting on its readers' credits (in place) and the fold of the trip before", std::vector<double>(t.size(), bl / (T * 4.0)));
    }
    if (g.slow >= 0 && slow_n && peer_n) {
      r.add(pre_name + "slow_cta_cycles_per_trip", "the slow CTA's own cycles a trip (rank 0 of each cluster)", std::vector<double>(t.size(), slow_c / slow_n / T));
      r.add(pre_name + "peer_cta_cycles_per_trip", "the other CTAs' cycles a trip", std::vector<double>(t.size(), peer_c / peer_n / T));
    }
    if (g.mask == 7 && g.slow < 0 && g.fold_steps == 10) full_trip = trip.empty() ? 0 : cx_median(trip);
    // ---- the fold phase and the push's landing, a trip at a time (the last launch's: every CTA's trip t, averaged over the CTAs)
    if (g.mask & kRollFold) {
      std::vector<double> phase(T, 0.0), landing(T, 0.0), past(T, 0.0);
      for (int tt = 0; tt < T; ++tt)
        for (int cta = 0; cta < l.S; ++cta) {
          const double ph = o[cta * kRollOut + 16 + tt], fend = o[cta * kRollOut + 32 + tt] + ph, le = o[cta * kRollOut + 24 + tt];
          phase[tt] += ph / l.S;
          landing[tt] += (le ? le - o[cta * kRollOut + 32 + tt] : 0.0) / l.S;
          past[tt] += (le ? le - fend : 0.0) / l.S;
        }
      double sum = 0;
      for (double v : phase) sum += v / T;
      fold_phase[g.name] = sum;
      r.add(pre_name + "fold_phase_cycles", "the fold phase's length: the issue of a trip's first fold step to the completion of its last fold commit (mean over the CTAs and trips of the last launch)", std::vector<double>(t.size(), sum));
      r.member(pre_name + "fold_phase_cycles_by_trip", json_list(phase));
      if ((g.mask & kRollCapture) && !(g.mask & kRollDiscard) && (form == kCxAsync || (g.mask & kRollRead))) {
        r.member(pre_name + "push_landed_after_fold_start_cycles_by_trip", json_list(landing));
        r.member(pre_name + "push_landed_after_fold_end_cycles_by_trip", json_list(past));
      }
    }
    // ---- the checks: images, the state, the partials
    long long wrong = 0, checked = 0, bad_state = 0, n_state = 0, bad_d = 0, n_d = 0;
    //: where the wrong words are (a race has a place and a window; a layout has neither): by rank of the CTA, by sender, by chunk, by the window of the leaf's words they equal
    //: (index 0 the sentinel of a store that never landed, 1 a value of no window, then window 0 to T - 1), the fold's by lane quarter and half and by block
    std::vector<double> img_by_reader(C, 0.0), img_by_sender(C, 0.0), img_by_chunk(9, 0.0), img_window(T + 2, 0.0), st_by_rank(C, 0.0), st_by_half(8, 0.0), st_by_block(4, 0.0), st_window(T + 2, 0.0);
    std::string img_first, st_first;
    std::map<std::pair<int, int>, std::vector<float>> leaves;
    const auto leaf = [&](int rank, int tau) -> const std::vector<float>& {
      auto it = leaves.find({rank, tau});
      if (it == leaves.end()) it = leaves.emplace(std::make_pair(rank, tau), cx_roll_leaves(tab, C, rank, tau, dm)).first;
      return it->second;
    };
    const size_t tm0 = static_cast<size_t>(l.S) * 2 * image_words;
    for (int cta = 0; cta < l.S; ++cta) {
      const int rank = cta % C;
      if ((g.mask & kRollCapture) && !(g.mask & kRollDiscard)) {
        for (int img = 0; img < 2; ++img) {
          int tau = -1;
          if (images) {
            for (int t2 = 0; t2 < T; ++t2)
              if ((t2 & 1) == img) tau = t2;
          } else if (img == 0) {
            tau = T - 1;
          }
          if (tau < 0) continue;
          const std::vector<float>& lv = leaf(rank, tau);
          for (int i = 0; i < 512; ++i)
            for (int ch = 0; ch < 9; ++ch)
              for (int j = 0; j < 4; ++j, ++checked) {
                const int n = 8 * ch + 2 * j;
                const uint32_t want = cx_f2bf(lv[i * 72 + n]) | cx_f2bf(lv[i * 72 + n + 1]) << 16;
              {
                const uint32_t got = dump[static_cast<size_t>(cta) * 2 * image_words + img * image_words + (i / 16) * 576 + ch * 64 + (i % 16) * 4 + j];
                if (got != want) {
                  ++wrong;
                  ++img_by_reader[rank];
                  ++img_by_sender[std::min(C - 1, (i / 16) / (2 * (16 / C)))];
                  ++img_by_chunk[ch];
                  if (!img_first.size()) img_first = "{\"cta\": " + std::to_string(cta) + ", \"image\": " + std::to_string(img) + ", \"leaf\": " + std::to_string(i) + ", \"chunk\": " + std::to_string(ch) + ", \"word\": " + std::to_string(j) + ", \"got\": " + std::to_string(got) + ", \"want\": " + std::to_string(want) + "}";
                  //: which window's words these are: the leaf's words at another window, or the sentinel of a store that never landed
                  int slot = got == 0xFFFFFFFFu ? 0 : 1;
                  for (int tt = 0; tt < T && slot == 1; ++tt) {
                    const std::vector<float>& lv2 = leaf(rank, tt);
                    if ((cx_f2bf(lv2[i * 72 + n]) | cx_f2bf(lv2[i * 72 + n + 1]) << 16) == got) slot = tt + 2;
                  }
                  ++img_window[slot];
                }
              }
              }
        }
      }
      if (g.mask & kRollFold)
        for (int lane = 0; lane < 128; ++lane)
          for (int col = 0; col < 288; ++col, ++n_state) {
            const float want = 32.0f * static_cast<float>(((lane + col + rank) & 7) + dm[rank] * T);
            uint32_t got = dump[tm0 + (static_cast<size_t>(cta) * 128 + lane) * 440 + col];
            float f;
            std::memcpy(&f, &got, 4);
            if (f != want) {
              ++bad_state;
              ++st_by_rank[rank];
              ++st_by_half[(lane / 32) * 2 + (lane % 32) / 16];
              ++st_by_block[col / 72];
              if (st_first.empty()) st_first = "{\"cta\": " + std::to_string(cta) + ", \"lane\": " + std::to_string(lane) + ", \"column\": " + std::to_string(col) + ", \"got\": " + json_number(f) + ", \"want\": " + json_number(want) + "}";
              //: the windows folded when it was read: (got / 32 - the fill's k) over the fold's steps a window
              const float k = static_cast<float>((lane + col + rank) & 7), per = static_cast<float>(dm[rank]);
              const float w2 = per > 0 ? (f / 32.0f - k) / per : -1.0f;
              const int nw = static_cast<int>(w2);
              ++st_window[(w2 >= 0 && w2 == static_cast<float>(nw) && nw <= T) ? nw + 2 : 1];
            }
          }
      if (g.mask & kRollRead) {
        for (int par = 0; par < 2; ++par) {
          std::vector<double> want(72, 0.0);
          for (int tau = 0; tau < T; ++tau) {
            const std::vector<float>& lv = leaf(rank, (g.mask & kRollCapture) ? tau : 0);
            for (int i = 0; i < 512; ++i)
              if (((i / 16) & 1) == par)
                for (int n = 0; n < 72; ++n) want[n] += lv[i * 72 + n];
          }
          for (int q4 = 0; q4 < 4; ++q4)
            for (int m = 0; m < 16; ++m)
              for (int n = 0; n < 72; ++n, ++n_d) {
                const uint32_t got = dump[tm0 + (static_cast<size_t>(cta) * 128 + 32 * q4 + 16 * par + m) * 440 + 288 + n];
                float f;
                std::memcpy(&f, &got, 4);
                bad_d += f != static_cast<float>(want[n]);
              }
        }
      }
    }
    if (wrong) {
      r.member(pre_name + "image_wrong_by_reader", json_list(img_by_reader));
      r.member(pre_name + "image_wrong_by_sender", json_list(img_by_sender));
      r.member(pre_name + "image_wrong_by_chunk", json_list(img_by_chunk));
      r.member(pre_name + "image_wrong_by_window_of_its_words", json_list(img_window));
      r.member(pre_name + "image_first_wrong_word", img_first);
    }
    if (bad_state) {
      r.member(pre_name + "fold_wrong_by_rank", json_list(st_by_rank));
      r.member(pre_name + "fold_wrong_by_lane_quarter_and_half", json_list(st_by_half));
      r.member(pre_name + "fold_wrong_by_block", json_list(st_by_block));
      r.member(pre_name + "fold_wrong_by_windows_folded", json_list(st_window));
      r.member(pre_name + "fold_first_wrong_word", st_first);
    }
    if (checked) r.check(counted(wrong, checked, std::string(g.name) + ": image words of every reader against the state its senders captured (the last window's, and the one before in two images)"));
    if (n_state) r.check(counted(bad_state, n_state, std::string(g.name) + ": words of the fold's blocks (each its known sum after every window)"));
    if (n_d) r.check(counted(bad_d, n_d, std::string(g.name) + ": words of the read group's partial blocks (the image's leaves summed over every window, by the design's MN-major layout)"));
  }
  //: THE PUSH'S ADDED TIME in the fold phase (the request's column): the fold phase with the push running, over the same fold with the push's stores removed
  for (const char* tail : {"", "_at_20"}) {
    const auto with = fold_phase.find(std::string("fold_push") + tail), without = fold_phase.find(std::string("fold_nopush") + tail);
    if (with != fold_phase.end() && without != fold_phase.end()) {
      r.member(std::string("fold_phase_cycles_with_push") + tail, json_number(with->second));
      r.member(std::string("fold_phase_cycles_without_push") + tail, json_number(without->second));
      r.member(std::string("push_added_to_fold_phase_cycles") + tail, json_number(with->second - without->second));
    }
  }
  if (fold_phase.count("full") && fold_phase.count("fold_nopush")) r.member("read_and_push_added_to_fold_phase_cycles", json_number(fold_phase["full"] - fold_phase["fold_nopush"]));
  if (fold_phase.count("all_at_20") && fold_phase.count("fold_nopush_at_20")) r.member("read_and_push_added_to_fold_phase_cycles_at_20", json_number(fold_phase["all_at_20"] - fold_phase["fold_nopush_at_20"]));
  r.member("ctas", std::to_string(l.S));
  r.member("launch_cluster", std::to_string(LC));
  r.member("remote_arrives_per_trip", std::to_string(C > 1 ? (form == kCxPlain ? 4 * C + C : C) : 0));
  r.member("full_cycles_per_trip_median", json_number(full_trip));
  CK(cudaFree(dtab));
  if (preload) CK(cudaFree(preload));
  write_result(x, r);
}

}  // namespace probes
