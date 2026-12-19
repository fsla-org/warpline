// probes/common/diag_cluster_cases.cuh -- GROUP 10's CASES of the push kernel (`diag_cluster.cuh`): the launch of a cluster (the portable
// sizes, and 16 by the non-portable opt-in, a refusal being the case's result), the exact checks, and the cases: THE PRIMITIVES
// (`cx_prim`), A WARP'S STORES INTO ITS PEERS alone (`cx_case_push`), the latency of one piece (`cx_case_lat`), the hand-offs between
// CTAs (`cx_case_hand`), WHAT THE PUSH TAKES FROM ITS SENDER and what the arrival takes from its receiver (`cx_case_obs`,
// `cx_case_recv`), the staged bulk copy among them.
#pragma once
#include "diag_cluster.cuh"

namespace probes {

//: a cluster launch: the grid (as many whole clusters as the card places at once, at most `limit` CTAs where nonzero), or the runtime's refusal
struct CxLaunch {
  cudaLaunchConfig_t cfg{};
  cudaLaunchAttribute attr[2]{};
  int S = 0, clusters = 0, max_potential = -1;
  std::string refused;
};

template <class K>
CxLaunch cx_launch_config(Diag& x, K kernel, int cluster, int block, int dynamic, bool nonportable, int limit_clusters = 0) {
  CxLaunch l;
  cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic);
  if (e == cudaSuccess && nonportable) e = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  l.cfg.blockDim = dim3(block);
  l.cfg.dynamicSmemBytes = dynamic;
  l.attr[0].id = cudaLaunchAttributeClusterDimension;
  l.attr[0].val.clusterDim.x = cluster;
  l.attr[0].val.clusterDim.y = 1;
  l.attr[0].val.clusterDim.z = 1;
  l.cfg.attrs = l.attr;
  l.cfg.numAttrs = cluster > 1 ? 1 : 0;
  l.cfg.gridDim = dim3(x.d.sms / cluster * cluster);
  if (cluster == 1) {
    //: no cluster: one CTA an SM (the dynamic shared memory more than half an SM's), every SM
    l.clusters = x.d.sms;
  } else if (e == cudaSuccess) {
    e = cudaOccupancyMaxActiveClusters(&l.clusters, kernel, &l.cfg);
  }
  if (e == cudaSuccess && cluster > 1) {
    int p = 0;
    if (cudaOccupancyMaxPotentialClusterSize(&p, kernel, &l.cfg) == cudaSuccess) l.max_potential = p;
    cudaGetLastError();
  }
  if (e != cudaSuccess || l.clusters == 0) {
    l.refused = e != cudaSuccess ? std::string(cudaGetErrorName(e)) + ": " + cudaGetErrorString(e)
                                 : "cudaOccupancyMaxActiveClusters places no cluster of " + std::to_string(cluster);
    cudaGetLastError();
    return l;
  }
  const int n = std::min(x.d.sms / cluster, l.clusters);
  l.S = cluster * (limit_clusters ? std::min(n, limit_clusters) : n);
  l.cfg.gridDim = dim3(l.S);
  return l;
}

//: a refused cluster's result: its message and what the occupancy API answered; the check that the launch's refusal was observed
inline void cx_refused(Diag& x, Result& r, const CxLaunch& l, int cluster) {
  r.check(counted(0, 1, "the cluster of " + std::to_string(cluster) + "'s launch configuration was answered"));
  r.member("refused", json_text(l.refused));
  r.member("max_active_clusters", std::to_string(l.clusters));
  write_result(x, r);
}

//: the device buffers the push kernel reads: its plan, a rank's 1,280 words (the instructions' destinations, 640 words each side of the staged offsets)
inline uint32_t* cx_plan_buffer() {
  static uint32_t* p = nullptr;
  if (!p) CK(cudaMalloc(&p, 16 * 1280 * 4));
  return p;
}

inline void cx_upload(const CxPlan& p) {
  std::vector<uint32_t> h(16 * 1280, 0xFFFFFFFFu);
  for (size_t r = 0; r < p.ent.size(); ++r) {
    for (size_t i = 0; i < p.ent[r].size(); ++i) h[r * 1280 + i] = p.ent[r][i];
    for (size_t i = 0; i < p.src[r].size(); ++i) h[r * 1280 + 640 + i] = p.src[r][i];
  }
  CK(cudaMemcpy(cx_plan_buffer(), h.data(), h.size() * 4, cudaMemcpyHostToDevice));
}

inline CxArgs cx_args(const CxShape& s, const CxPlan& p, int trips, int warps, int pw0) {
  CxArgs a{};
  for (int l = 0; l < 32; ++l) a.lane_off[l] = s.form == kCxBulk ? 0 : cx_lane_off(s, l);
  for (int r = 0; r < s.cluster; ++r) a.K[r] = static_cast<uint32_t>(p.K[r]);
  a.send_mask = s.send_mask;
  a.recv_mask = s.recv_mask;
  a.cluster = s.cluster;
  a.trips = trips;
  a.warps = warps;
  a.pw0 = pw0;
  a.form = s.form;
  a.d = p.d;
  a.lg = 0;
  for (int per = 32 / p.d; per > 1; per >>= 1) ++a.lg;
  a.chunk = s.chunk;
  a.piece = p.piece;
  return a;
}

//: every sender's piece bytes a trip to its peers, and a receiver's from its senders
inline int cx_peers(const CxShape& s, int rank) {
  int n = 0;
  for (int r = 0; r < s.cluster; ++r) n += r != rank && (s.recv_mask >> r & 1);
  return n;
}
inline int cx_senders(const CxShape& s, int rank) {
  int n = 0;
  for (int r = 0; r < s.cluster; ++r) n += r != rank && (s.send_mask >> r & 1);
  return n;
}

//: what a launch group returns: its samples, the landed words and the observers' words
struct CxRun {
  std::vector<Sample> t;
  std::vector<uint32_t> land, out;
  int S = 0;
};

using CxKernel = void (*)(const CxArgs, const uint32_t*, const uint8_t*, uint32_t*, uint32_t*, unsigned long long*, uint32_t*, Span*);
inline CxKernel cx_kernel_of(int obs) {
  switch (obs) {
    case kObsBfly: return cx_push<kObsBfly>;
    case kObsLds: return cx_push<kObsLds>;
    case kObsIdx0: return cx_push<kObsIdx0>;
    case kObsIdx8: return cx_push<kObsIdx8>;
    case kObsIdx24: return cx_push<kObsIdx24>;
    case kCxCp: return cx_push<kCxCp>;
    case kCxSt: return cx_push<kCxSt>;
    case kCxMma: return cx_push<kCxMma>;
    case kCxSts: return cx_push<kCxSts>;
    case kCxMix: return cx_push<kCxMix>;
    default: return cx_push<kCxNone>;
  }
}

//: one launch group (the timed launches) of a push kernel; false where the cluster is refused (the result written)
inline bool cx_exec(Diag& x, Result& r, const CxShape& sh, const CxPlan& plan, CxArgs a, int obs, bool nonportable, CxRun& run, int limit_clusters = 0) {
  CxKernel k = cx_kernel_of(obs);
  CxLaunch l = cx_launch_config(x, k, sh.cluster, kThreads, kCxDynamic, nonportable, limit_clusters);
  if (!l.refused.empty()) {
    cx_refused(x, r, l, sh.cluster);
    return false;
  }
  cx_upload(plan);
  const uint32_t* pd = cx_plan_buffer();
  uint32_t* land = x.scratch;
  uint32_t* out = x.scratch + 12000000;
  const uint8_t* table = reinterpret_cast<const uint8_t*>(x.d.src);
  run.S = l.S;
  run.t = timed(x, l.S, [&] {
    if (a.rows) {
      CK(cudaMemset(a.rows, 0, 65536ull * 64 * 4));
      CK(cudaMemset(a.mass, 0, 65536ull * 4));
    }
    if (a.rr_warps) CK(cudaMemset(a.rr_table, 0, static_cast<size_t>(l.S) * a.rr_warps * a.rr_sets * kObsElements * 8));
    CK(cudaLaunchKernelEx(&l.cfg, k, a, pd, table, land, out, x.stamps, x.err, x.d.spans));
  }, kDiagRepeats, true);
  run.land.resize(static_cast<size_t>(l.S) * 2 * kCxImage / 4 + static_cast<size_t>(l.S) * 128 * 256);
  CK(cudaMemcpy(run.land.data(), land, run.land.size() * 4, cudaMemcpyDeviceToHost));
  run.out.resize(static_cast<size_t>(l.S) * kThreads * 2);
  CK(cudaMemcpy(run.out.data(), out, run.out.size() * 4, cudaMemcpyDeviceToHost));
  return true;
}

//: THE LANDING HELD: every CTA's two images against the plan's (the sender's own slot as the observer wrote it, where the observer is the
//: receiver's own stores)
inline void cx_check_landing(Result& r, const CxShape& sh, const CxPlan& plan, const CxRun& run, int obs, uint32_t obs_mask, int trips) {
  std::vector<std::vector<uint32_t>> want(sh.cluster);
  for (int rank = 0; rank < sh.cluster; ++rank) {
    want[rank] = cx_expected(sh, plan, rank);
    if (obs == kCxSts && (obs_mask >> rank & 1))
      for (int i = 0; i < plan.piece / 16; ++i)
        for (int j = 0; j < 4; ++j) want[rank][(rank * plan.piece) / 4 + 4 * i + j] = cx_word(rank, i & 31, j);
  }
  long long wrong = 0, checked = 0;
  const int images = trips >= 2 ? 2 : 1;
  for (int cta = 0; cta < run.S; ++cta) {
    const int rank = cta % sh.cluster;
    for (int img = 0; img < images; ++img)
      for (int i = 0; i < kCxImage / 4; ++i, ++checked)
        wrong += run.land[static_cast<size_t>(cta) * 2 * (kCxImage / 4) + img * (kCxImage / 4) + i] != want[rank][i];
  }
  r.check(counted(wrong, checked, "landed words of every CTA's image(s) (the plan's words by their places, the sentinel where nothing lands)"));
}

//: the host's expectation of a tensor-memory dump (the observers' D and stores)
inline float cx_bf16_of(uint32_t half) {
  const uint32_t u = half << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

//: THE OBSERVERS' WORDS HELD (every observer lane, word and accumulator): `slab` the B slab's 576 words the step read
inline void cx_check_observers(Result& r, const CxShape& sh, const CxPlan& plan, const CxRun& run, int obs, uint32_t obs_mask, int obs_trips,
                               int slab_offset) {
  long long wrong = 0, checked = 0;
  const size_t tm0 = static_cast<size_t>(run.S) * 2 * kCxImage / 4;
  for (int cta = 0; cta < run.S; ++cta) {
    const int rank = cta % sh.cluster;
    if (!(obs_mask >> rank & 1) || obs == kCxNone || obs == kCxSts) continue;
    if (obs <= kObsIdx24) {
      for (int w = 0; w < 4; ++w) {
        std::vector<uint32_t> x0(32);
        for (int l = 0; l < 32; ++l) x0[l] = word_of(32 * w + l);
        const std::vector<uint32_t> hx = obs_host(obs, static_cast<long long>(obs_trips) * kObsSteps, x0, w);
        const std::vector<uint32_t> hz = obs_host_gap(obs, static_cast<long long>(obs_trips) * kObsSteps, w);
        for (int l = 0; l < 32; ++l, checked += 2) {
          wrong += run.out[(static_cast<size_t>(cta) * kThreads + 32 * w + l) * 2] != hx[l];
          wrong += run.out[(static_cast<size_t>(cta) * kThreads + 32 * w + l) * 2 + 1] != hz[l];
        }
      }
    } else if (obs == kCxCp) {
      for (int w = 0; w < 4; ++w)
        for (int l = 0; l < 32; ++l, ++checked) {
          uint32_t sum = 0;
          for (int j = 0; j < 8; ++j) {
            const size_t e = (static_cast<size_t>(cta) * 4 + w) * 8192 + (((static_cast<size_t>(obs_trips) - 1) * 8 + j) * 32 + l) % 8192;
            sum += word_of(4 * e) + word_of(4 * e + 3);
          }
          wrong += run.out[(static_cast<size_t>(cta) * kThreads + 32 * w + l) * 2] != sum;
        }
    } else if (obs == kCxSt) {
      for (int w = 0; w < 4; ++w)
        for (int k = 0; k < 8; ++k)
          for (int t = 0; t < 32; ++t)
            for (int j = 0; j < 4; ++j, ++checked) {
              const uint32_t lane = xfer_lane(kSt16, w, k) + h_lane(t, j), col = xfer_col(kSt16, w, k) + h_col(t, j);
              wrong += run.land[tm0 + (static_cast<size_t>(cta) * 128 + lane) * 256 + col] != store_word(w, k, t, j, obs_trips);
            }
    } else if (obs == kCxMma) {
      std::vector<uint32_t> slab(576);
      if (slab_offset) {
        const std::vector<uint32_t> img = cx_expected(sh, plan, rank);
        for (int i = 0; i < 576; ++i) slab[i] = img[slab_offset / 4 + i];
      } else {
        for (int i = 0; i < 576; ++i) slab[i] = 0x3F803F80u + ((i & 3) << 7) + (((i >> 2) & 3) << 23);
      }
      for (int n = 0; n < 72; ++n) {
        float sum = 0;
        for (int k = 0; k < 16; ++k) {
          const int byte = (n / 8) * 256 + (k / 8) * 128 + (n % 8) * 16 + (k % 8) * 2;
          const uint32_t word = slab[byte / 4];
          sum += cx_bf16_of(byte % 4 ? word >> 16 : word & 0xFFFF);
        }
        const float want = sum * 32 * obs_trips;
        for (int m = 0; m < 64; ++m, ++checked) {
          float got;
          //: an M64 step's row m is at lane (m / 16) 32 + m % 16 (`lane_of_row`), the other 16 lanes of each quarter untouched
          const uint32_t g = run.land[tm0 + (static_cast<size_t>(cta) * 128 + lane_of_row(m, 64)) * 256 + n];
          std::memcpy(&got, &g, 4);
          wrong += got != want;
        }
      }
    }
  }
  if (checked) r.check(counted(wrong, checked, std::string("words the observer ") + kCxObsNames[obs] + " produced, each against the host's"));
}

//: the observer's trips (a stretch of about 40 us alone) and the work of a trip
inline int cx_obs_trips(int obs, bool quick) {
  const int full = obs == kObsBfly ? 64 : obs == kObsLds ? 64 : obs == kObsIdx0 ? 48 : obs == kObsIdx8 ? 32 : obs == kObsIdx24 ? 24 : obs == kCxCp ? 256
                   : obs == kCxSt ? 256 : obs == kCxMma ? 64 : 256;
  return quick ? 4 : full;
}
inline int cx_obs_steps(int obs) { return obs <= kObsIdx24 ? kObsSteps : obs == kCxCp ? 8 : obs == kCxSt ? 8 : obs == kCxMma ? 32 : 1; }

inline double cx_median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? std::nan("") : v[v.size() / 2];
}

//: the samples' series of a push: the bytes a cycle an SM sent and landed, a pushing warp's cycles an instruction, cycles a trip
inline void cx_push_series(Diag& x, Result& r, const std::string& pre, const CxShape& sh, const CxPlan& plan, const CxRun& run, int trips, int warps,
                           int pw0, bool observe) {
  const double ghz = card_ghz(x);
  int sender = -1, receiver = -1;
  for (int k = 0; k < sh.cluster; ++k) {
    if (sender < 0 && (sh.send_mask >> k & 1)) sender = k;
    if (receiver < 0 && (sh.recv_mask >> k & 1) && cx_senders(sh, k)) receiver = k;
  }
  const double sent = static_cast<double>(cx_peers(sh, sender)) * plan.piece * trips, landed = static_cast<double>(cx_senders(sh, receiver)) * plan.piece * trips;
  const int k0 = (plan.K[sender] + warps - 1) / warps, pe = observe ? kCxStampPush : 0;
  std::vector<double> s_rate, l_rate, w_cyc, t_cyc;
  for (const Sample& a : run.t) {
    const double cyc = a.span_ns * ghz;
    s_rate.push_back(sent / cyc);
    l_rate.push_back(landed / cyc);
    t_cyc.push_back(cyc / trips);
    w_cyc.push_back(a.stamps[pe] * ghz / (static_cast<double>(trips) * k0));
  }
  (void)pw0;
  r.add(pre + "bytes_sent_per_cycle", "bytes a cycle a sending SM over the launch's span (first start to last end)", s_rate);
  r.add(pre + "bytes_landed_per_cycle", "bytes a cycle a receiving SM over the same span", l_rate);
  r.add(pre + "cycles_per_trip", "cycles a trip, the launch's span over its trips", t_cyc);
  r.add(pre + "warp_cycles_per_instruction", "a sending warp's (the first's) cycles an instruction, its end over its trips' instructions", w_cyc);
}

//: A WARP'S STORES INTO ITS PEERS ALONE: p = {cluster, run, dests, sched, form, warps, link_peer + 1 (0: all), chunk x 2 + bar_owner}
inline void cx_case_push(Diag& x, const DiagCase& c) {
  CxShape sh;
  sh.cluster = static_cast<int>(c.p[0]);
  sh.run = static_cast<int>(c.p[1]);
  sh.dests = static_cast<int>(c.p[2]);
  sh.sched = static_cast<int>(c.p[3]);
  sh.form = static_cast<int>(c.p[4]);
  const int warps = static_cast<int>(c.p[5]), link = static_cast<int>(c.p[6]) - 1;
  sh.chunk = static_cast<int>(c.p[7] >> 1);
  const int owner = static_cast<int>(c.p[7] & 1), full = (1u << sh.cluster) - 1;
  sh.send_mask = link >= 0 ? 1u : static_cast<uint32_t>(full);
  sh.recv_mask = link >= 0 ? 1u << link : static_cast<uint32_t>(full);
  Result r;
  r.c = &c;
  CxPlan plan;
  std::string why;
  if (!cx_plan(sh, plan, why)) {
    r.check(counted(1, 1, "the shape tiles: " + why));
    write_result(x, r);
    return;
  }
  long long checked = 0;
  const long long bad = cx_plan_check(sh, plan, &checked);
  r.check(counted(bad, checked, "units of every piece written exactly once by the plan (the host's cover of every sender's slots)"));
  const int trips = x.quick ? 4 : 32;
  CxArgs a = cx_args(sh, plan, trips, warps, 0);
  a.bar_owner = owner;
  CxRun run;
  if (!cx_exec(x, r, sh, plan, a, kCxNone, sh.cluster > 8, run)) return;
  cx_check_landing(r, sh, plan, run, kCxNone, 0, trips);
  r.check(waits_check(x, run.S));
  cx_push_series(x, r, "", sh, plan, run, trips, warps, 0, false);
  r.member("ctas", std::to_string(run.S));
  r.member("pitch_bytes", std::to_string(cx_geom(sh.run).pitch * 16));
  write_result(x, r);
}

}  // namespace probes
