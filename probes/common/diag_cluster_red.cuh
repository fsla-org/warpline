// probes/common/diag_cluster_red.cuh -- GROUP 10's REDUCTION CASES (the carry's second round, parts B3(c) and B4; docs/specs/probes/diagnostics.md#the-groups-sm_100a):
// THE ROWS8 REDUCTIONS (`red.global.add.v2.f32`, a warp instruction's 32 lanes eight groups of 4 adjacent lanes, each group one aligned 32-byte sector, the 8 groups 1,024
// bytes apart: group 8's `rows8`) as warps of the PUSH KERNEL (`cx_push`'s reduction role, warps 4 to 7), where the mma and the cp.async observers live:
//   B3(c) `cx_case_b3c`: the observer alone and beside the reductions, unpaced and paced to 0.01 warp instructions a cycle an SM, cluster 8, nothing pushed;
//   B4    `cx_case_b4`:  the push in pairs (the design's lane map, ordered, st.async) at 0.75 of its own unpaced rate and the reductions at 0.01 together on one SM,
//                        cluster 8, the SHFL.BFLY or LDS-chase observers on the rest, against each traffic alone with the same observers.
// THE REDUCTIONS' CHECKS: every word of every warp's window after the last launch (the table zeroed before it) is the count of the warp's accesses that reached its element
// (`cx_red_window_wrong`), and a paced warp's least spacing is at least the pace.
#pragma once
#include "diag_cluster_mix.cuh"

namespace probes {

//: the reductions' windows: 4 warps an SM, 16 sets of 8 KiB a warp (512 KiB an SM, group 8's), the table and the warps' spacing words
constexpr int kCxRedWarps = 4, kCxRedFirst = 4, kCxRedSets = 16;
inline uint8_t* cx_red_table(size_t bytes) {
  static uint8_t* p = nullptr;
  static size_t have = 0;
  if (have < bytes) {
    if (p) CK(cudaFree(p));
    CK(cudaMalloc(&p, bytes));
    have = bytes;
  }
  return p;
}
inline unsigned long long* cx_red_stats() {
  static unsigned long long* p = nullptr;
  if (!p) CK(cudaMalloc(&p, 256ull * kCxRedWarps * 2 * 8));
  return p;
}
inline size_t cx_red_bytes(int ctas) { return static_cast<size_t>(ctas) * kCxRedWarps * kCxRedSets * kObsElements * 8; }

//: the wrong words of ONE warp's window `w` (sets x 1,024 elements x 2 words) after it ran `n` batches of 8 reductions: access k of the warp (t = k % 32, set (k / 32) & (sets - 1)) adds 1.0 to
//: both words of the element lane group g, lane l4 reached: (g 128 + 4 t + l4); the host's count is made by running the accesses (the device's reach, element by element), not by a formula;
//: `seen` the words compared
inline long long cx_red_window_wrong(const float* window, uint32_t n, int sets, long long& seen) {
  std::vector<float> want(static_cast<size_t>(sets) * kObsElements * 2, 0.0f);
  for (uint32_t k = 0; k < 8 * n; ++k) {
    const uint32_t t = k % 32, set = (k / 32) & static_cast<uint32_t>(sets - 1);
    for (int lane = 0; lane < 32; ++lane) {
      const size_t elem = static_cast<size_t>((lane >> 2) * 128 + t * 4 + (lane & 3));
      want[(set * kObsElements + elem) * 2] += 1.0f;
      want[(set * kObsElements + elem) * 2 + 1] += 1.0f;
    }
  }
  long long bad = 0;
  for (size_t i = 0; i < want.size(); ++i, ++seen) bad += window[i] != want[i];
  return bad;
}

//: THE REDUCTIONS' CHECKS and series of a run whose reduction warps ran `pace` cycles apart (0: unpaced): the windows against the counts (exact), the pace held, the instructions a cycle an SM and
//: the warps' mean spacing. Prefix `pre`
inline void cx_red_report(Diag& x, Result& r, const std::string& pre, const CxRun& run, long long pace, uint8_t* table) {
  const int S = run.S;
  const size_t words = cx_red_bytes(S) / 4;
  std::vector<float> sums(words);
  CK(cudaMemcpy(sums.data(), table, words * 4, cudaMemcpyDeviceToHost));
  std::vector<unsigned long long> st(static_cast<size_t>(S) * kCxRedWarps * 2);
  CK(cudaMemcpy(st.data(), cx_red_stats(), st.size() * 8, cudaMemcpyDeviceToHost));
  long long bad = 0, seen = 0, early = 0, warps = 0;
  double batches = 0, spaced = 0, gaps = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int tw = 0; tw < kCxRedWarps; ++tw, ++warps) {
      const uint32_t n = run.out[(static_cast<size_t>(cta) * kThreads + 32 * (kCxRedFirst + tw)) * 2 + 1];
      const size_t window = (static_cast<size_t>(cta) * kCxRedWarps + tw) * kCxRedSets * kObsElements * 2;
      bad += cx_red_window_wrong(&sums[window], n, kCxRedSets, seen) + (n == 0);
      batches += n;
      const size_t i = (static_cast<size_t>(cta) * kCxRedWarps + tw) * 2;
      early += pace > 0 && (n < 2 || st[i] < static_cast<unsigned long long>(pace));
      spaced += static_cast<double>(st[i + 1]);
      gaps += pace > 0 ? (n > 0 ? 8.0 * n - 1 : 0) : 0;
    }
  r.check(counted(bad, seen, "words of the reductions' windows after the last launch, each the count of its warp's accesses that reached its element (every warp ran a batch)"));
  if (pace > 0) {
    r.check(counted(early, warps, "paced reduction warps whose smallest spacing was below the pace of " + std::to_string(pace) + " cycles (or that ran fewer than two batches)"));
    r.member(pre + "pace_cycles", std::to_string(pace));
    r.member(pre + "mean_spacing_cycles", json_number(gaps > 0 ? spaced / gaps : 0.0));
  }
  const double ghz = card_ghz(x);
  std::vector<double> rate;
  for (const Sample& a : run.t) {
    const double ns = a.stamps[kCxStampRedEnd] - a.stamps[kCxStampRedStart];
    rate.push_back(ns > 0 ? (batches / S) * 8.0 / (ns * ghz) : std::nan(""));
  }
  r.add(pre + "reduction_warp_instructions_per_cycle", "the reduction warps' red.global.add.v2.f32 warp instructions a cycle an SM (the last launch's batches over each launch's reduction span)", rate);
}

//: a run's reduction arguments: warps 4 to 7, the windows, the pace (cycles an instruction a warp, the warps over the rate: rate micro-instructions a cycle an SM)
inline void cx_red_args(CxArgs& a, int ctas, long long rate_micro) {
  a.rr_warps = kCxRedWarps;
  a.rr_w0 = kCxRedFirst;
  a.rr_sets = kCxRedSets;
  a.rr_pace = rate_micro ? static_cast<long long>(kCxRedWarps / (static_cast<double>(rate_micro) * 1e-6) + 0.5) : 0;
  a.rr_table = cx_red_table(cx_red_bytes(ctas));
  a.rr_stats = cx_red_stats();
}

//: B3(c): p = {observer, rate in millionths (0: unpaced)}. Cluster 8, nothing pushed (the cluster is the carry's CTA's own), the observer alone, then beside the reductions
inline void cx_case_b3c(Diag& x, const DiagCase& c) {
  const int obs = static_cast<int>(c.p[0]);
  const long long rate = c.p[1];
  const int C = 8, full = (1 << C) - 1;
  CxShape idle = cx_all_to_all(C, 512, 1, kCxPlain, 0);
  idle.send_mask = 0;
  Result r;
  r.c = &c;
  CxPlan none;
  std::string why;
  if (!cx_plan(idle, none, why)) {
    r.check(counted(1, 1, "the shape tiles: " + why));
    write_result(x, r);
    return;
  }
  const int obs_trips = cx_obs_trips(obs, x.quick);
  for (int with : {0, 1}) {
    const std::string pre = with ? "beside_rows8." : "alone.";
    CxArgs a = cx_args(idle, none, 2, 0, 8);
    a.obs_mask = full;
    a.observe = 1;
    a.obs_trips = obs_trips;
    if (with) cx_red_args(a, (x.d.sms / C) * C, rate);
    CxRun run;
    if (!cx_exec(x, r, idle, none, a, obs, false, run)) return;
    cx_check_observers(r, idle, none, run, obs, full, obs_trips, 0);
    r.check(waits_check(x, run.S));
    cx_obs_series(x, r, pre, run, obs, obs_trips, none.piece);
    if (with) cx_red_report(x, r, pre, run, a.rr_pace, a.rr_table);
  }
  r.member("reductions", "{\"form\": \"red.global.add.v2.f32\", \"spread\": \"rows8\", \"warps\": 4, \"first_warp\": 4, \"sets_a_warp\": 16}");
  write_result(x, r);
}

//: B4: p = {observer (BFLY or LDS)}. Cluster 8; the push in pairs (4 warps, ordered, st.async) at 0.75 of its unpaced rate and the rows8 reductions (4 warps, 0.01) together, the observers
//: beside each alone and both
inline void cx_case_b4(Diag& x, const DiagCase& c) {
  const int obs = static_cast<int>(c.p[0]);
  const int C = 8, full = (1 << C) - 1;
  CxShape sh = cx_all_to_all(C, kCxRunPair, 1, kCxAsync, 0);
  CxShape idle = sh;
  idle.send_mask = 0;
  Result r;
  r.c = &c;
  CxPlan plan, none;
  std::string why;
  if (!cx_plan(sh, plan, why) || !cx_plan(idle, none, why)) {
    r.check(counted(1, 1, "the shape tiles: " + why));
    write_result(x, r);
    return;
  }
  const int trips = x.quick ? 8 : 64, obs_trips = cx_obs_trips(obs, x.quick), warps = 4, ctas = (x.d.sms / C) * C;
  const long long rate = 10000;
  //: the unpaced push alone's rate (4 warps): the pace 0.75 of it
  double base_rate = 0;
  {
    CxArgs a = cx_args(sh, plan, trips, warps, 4);
    CxRun run;
    if (!cx_exec(x, r, sh, plan, a, kCxNone, false, run)) return;
    cx_check_landing(r, sh, plan, run, kCxNone, 0, trips);
    r.check(waits_check(x, run.S));
    std::vector<double> rates;
    const double ghz = card_ghz(x);
    for (const Sample& s : run.t) rates.push_back(static_cast<double>(cx_peers(sh, 0)) * plan.piece * trips / (s.span_ns * ghz));
    base_rate = cx_median(rates);
    r.member("pace_base_bytes_per_cycle", json_number(base_rate));
  }
  const struct { const char* name; bool push, red; } runs[] = {{"observer_alone.", false, false}, {"push_075.", true, false}, {"rows8_001.", false, true}, {"push_075_and_rows8_001.", true, true}};
  for (const auto& rn : runs) {
    const std::string pre = rn.name;
    const CxShape& s = rn.push ? sh : idle;
    const CxPlan& p = rn.push ? plan : none;
    CxArgs a = cx_args(s, p, rn.push ? trips : 2, rn.push ? warps : 0, 8);
    a.obs_mask = full;
    a.observe = 1;
    a.obs_trips = obs_trips;
    if (rn.push) a.pace = std::max(1, static_cast<int>(16.0 * 512.0 / (base_rate * 0.75)));
    if (rn.red) cx_red_args(a, ctas, rate);
    CxRun run;
    if (!cx_exec(x, r, s, p, a, obs, false, run)) return;
    if (rn.push) cx_check_landing(r, s, p, run, obs, 0, trips);
    cx_check_observers(r, s, p, run, obs, full, obs_trips, 0);
    r.check(waits_check(x, run.S));
    cx_obs_series(x, r, pre, run, obs, obs_trips, p.piece);
    if (rn.push) cx_beside_series(x, r, pre, s, p, run, warps, trips, false);
    if (rn.red) cx_red_report(x, r, pre, run, a.rr_pace, a.rr_table);
  }
  r.member("push", "{\"form\": \"pair\", \"store\": \"async\", \"schedule\": \"ordered\", \"warps\": 4, \"pace\": \"0.75 of the unpaced rate of the same warp count\"}");
  r.member("reductions", "{\"form\": \"red.global.add.v2.f32\", \"spread\": \"rows8\", \"warps\": 4, \"first_warp\": 8, \"rate_warp_instructions_per_cycle_an_sm\": 0.01}");
  write_result(x, r);
}

}  // namespace probes
