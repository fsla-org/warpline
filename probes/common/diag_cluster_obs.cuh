// probes/common/diag_cluster_obs.cuh -- GROUP 10's OBSERVER AND RECEIVER CASES (docs/specs/probes/diagnostics.md#the-groups-sm_100a): WHAT THE PUSH
// TAKES FROM ITS SENDER (`cx_case_obs`: group 8's observers and the carry's three more beside the push of case 1, at 1 and 4 pushing
// warps, unpaced and PACED) and WHAT ARRIVING STORES TAKE FROM THEIR RECEIVER (`cx_case_recv`: one receiver CTA of a cluster whose peers all
// push to it, or one peer does, beside the tensor steps, its own stores, the landings and the chase).
// THE PACE: a case first runs its push alone, unpaced; the pace is that run's own rate (the form's and the shape's: the request names
// "case 1's rate for that form", which no run of another case reaches at run time), P = 512 bytes an instruction over that rate in cycles,
// and then P over 0.25, 0.5, 0.75 and 1 of it (the pushing warps taking tickets and spinning on the SM's counter until their instruction's time), the unpaced rate being
// that of the same number of pushing warps; each paced run reports its rate over the unpaced one.
#pragma once
#include "diag_cluster_hand.cuh"

namespace probes {

//: the observer's work a trip, in bytes (the receiver's stores and landings are bandwidths)
inline double cx_obs_bytes(int obs, int piece) { return obs == kCxCp ? 4.0 * 8 * 512 : obs == kCxSts ? piece : obs == kCxSt ? 4.0 * 8 * 512 : 0; }

//: the observer's series of a launch group: cycles a step, and bytes a cycle where it moves bytes; prefix `pre`
inline void cx_obs_series(Diag& x, Result& r, const std::string& pre, const CxRun& run, int obs, int obs_trips, int piece) {
  const double ghz = card_ghz(x);
  const int nobs = obs == kCxMma ? 1 : 4;
  std::vector<double> step, byte;
  for (const Sample& a : run.t) {
    double m = 0;
    for (int w = 0; w < nobs; ++w) m += (a.stamps[kCxStampObsEnd + w] - a.stamps[kCxStampObsStart]) / nobs;
    const double cyc = m * ghz;
    step.push_back(cyc / (static_cast<double>(obs_trips) * cx_obs_steps(obs)));
    byte.push_back(cx_obs_bytes(obs, piece) * obs_trips / cyc);
  }
  r.add(pre + "obs_cycles_per_step", std::string("cycles a step of ") + kCxObsNames[obs] + " (an observer warp's span over its trips' steps)", step);
  if (cx_obs_bytes(obs, piece) > 0) r.add(pre + "obs_bytes_per_cycle", "bytes a cycle the observer moved", byte);
}

//: a push's rate beside the observers: the bytes the pushing CTAs sent up to the trip they were at when the observers ended, over that time
inline void cx_beside_series(Diag& x, Result& r, const std::string& pre, const CxShape& sh, const CxPlan& plan, const CxRun& run, int warps, int trips,
                             bool receiver_side) {
  const double ghz = card_ghz(x);
  int ref = 0;
  for (int k = 0; k < sh.cluster; ++k)
    if (receiver_side ? (sh.recv_mask >> k & 1) : (sh.send_mask >> k & 1)) { ref = k; break; }
  const double per_trip = receiver_side ? static_cast<double>(cx_senders(sh, ref)) * plan.piece : static_cast<double>(cx_peers(sh, ref)) * plan.piece;
  const int ns_word = receiver_side ? kCxStampRecvNote : kCxStampPushNote;
  std::vector<double> rate, ended;
  for (const Sample& a : run.t) {
    const double ns = a.stamps[ns_word], tr = a.stamps[ns_word + 1];
    rate.push_back(std::isfinite(ns) ? per_trip * tr / (ns * ghz) : std::nan(""));
    ended.push_back(std::isfinite(ns) ? 1.0 : 0.0);
  }
  r.add(pre + (receiver_side ? "bytes_landed_per_cycle_beside" : "push_bytes_per_cycle_beside"),
        "bytes a cycle until the observers ended (the trips done when they did, over that time; null: the observers outlasted the push)", rate);
  r.add(pre + "observers_ended_before_push", "1 where the observers ended with trips of the push still to run", ended);
  (void)warps;
  (void)trips;
}

inline CxShape cx_all_to_all(int C, int run, int dests, int form, int chunk) {
  CxShape s;
  s.cluster = C;
  s.run = run;
  s.dests = dests;
  s.form = form;
  s.chunk = chunk;
  s.sched = kCxOrdered;
  s.send_mask = s.recv_mask = (1u << C) - 1;
  return s;
}

//: p = {obs, cluster, config (0 r512 d1, 1 r64 d2, 2 r16 d1), form, chunk, bar_owner}
inline void cx_case_obs(Diag& x, const DiagCase& c) {
  const int obs = static_cast<int>(c.p[0]), C = static_cast<int>(c.p[1]), cfg = static_cast<int>(c.p[2]), form = static_cast<int>(c.p[3]);
  const int chunk = static_cast<int>(c.p[4]), owner = static_cast<int>(c.p[5]);
  const int run = cfg == 0 ? 512 : cfg == 1 ? 64 : cfg == 2 ? 16 : kCxRunPair, dests = cfg == 1 ? 2 : 1, full = (1 << C) - 1;
  CxShape sh = cx_all_to_all(C, run, dests, form, chunk);
  Result r;
  r.c = &c;
  CxPlan plan, none;
  std::string why;
  CxShape idle = sh;
  idle.send_mask = 0;
  if (!cx_plan(sh, plan, why) || !cx_plan(idle, none, why)) {
    r.check(counted(1, 1, "the shape tiles: " + why));
    write_result(x, r);
    return;
  }
  const int trips = x.quick ? 8 : 64, obs_trips = cx_obs_trips(obs, x.quick);
  // the observer alone
  {
    CxArgs a = cx_args(idle, none, 2, 0, 4);
    a.obs_mask = full;
    a.observe = 1;
    a.obs_trips = obs_trips;
    CxRun run0;
    if (!cx_exec(x, r, idle, none, a, obs, C > 8, run0)) return;
    cx_check_observers(r, idle, none, run0, obs, full, obs_trips, 0);
    r.check(waits_check(x, run0.S));
    cx_obs_series(x, r, "alone.", run0, obs, obs_trips, plan.piece);
  }
  for (int warps : {1, 4}) {
    const std::string w = "w" + std::to_string(warps) + ".";
    double base_rate = 0;
    for (int pace_i = 0; pace_i < 5; ++pace_i) {
      //: the paces are fractions of the unpaced rate of THE SAME WARP COUNT (this loop's `base_rate`): an instruction every 512 bytes over fraction x rate
      const double f[] = {0, 0.25, 0.5, 0.75, 1.0};
      const std::string pre = w + (pace_i == 0 ? std::string("unpaced.") : "pace" + std::to_string(f[pace_i]).substr(0, 4) + ".");
      CxArgs a = cx_args(sh, plan, trips, warps, 4);
      a.bar_owner = owner;
      if (pace_i) a.pace = std::max(1, static_cast<int>(16.0 * 512.0 / (base_rate * f[pace_i])));
      // the push alone
      {
        CxRun run1;
        if (!cx_exec(x, r, sh, plan, a, kCxNone, C > 8, run1)) return;
        cx_check_landing(r, sh, plan, run1, kCxNone, 0, trips);
        r.check(waits_check(x, run1.S));
        cx_push_series(x, r, pre + "push_alone.", sh, plan, run1, trips, warps, 4, false);
        if (pace_i == 0) {
          std::vector<double> rates;
          const double ghz = card_ghz(x);
          for (const Sample& s : run1.t) rates.push_back(static_cast<double>(cx_peers(sh, 0)) * plan.piece * trips / (s.span_ns * ghz));
          base_rate = cx_median(rates);
          r.member(w + "pace_base_bytes_per_cycle", json_number(base_rate));
        } else {
          r.member(pre + "pace_cycles", json_number(a.pace / 16.0));
          //: the pace's own check, a measurement: the push alone's rate over the unpaced rate of the same warp count (the fraction asked)
          std::vector<double> got;
          const double ghz = card_ghz(x);
          for (const Sample& s : run1.t) got.push_back(static_cast<double>(cx_peers(sh, 0)) * plan.piece * trips / (s.span_ns * ghz) / base_rate);
          r.add(pre + "push_alone.rate_over_unpaced_rate", "the paced push alone's bytes a cycle over the unpaced push's at the same warp count (the fraction asked: " + std::to_string(f[pace_i]).substr(0, 4) + ")", got);
        }
      }
      // the observers beside it
      {
        a.obs_mask = full;
        a.observe = 1;
        a.obs_trips = obs_trips;
        CxRun run2;
        if (!cx_exec(x, r, sh, plan, a, obs, C > 8, run2)) return;
        cx_check_landing(r, sh, plan, run2, obs, 0, trips);
        cx_check_observers(r, sh, plan, run2, obs, full, obs_trips, 0);
        r.check(waits_check(x, run2.S));
        cx_obs_series(x, r, pre + "beside.", run2, obs, obs_trips, plan.piece);
        cx_beside_series(x, r, pre + "beside.", sh, plan, run2, warps, trips, false);
        const double ghz = card_ghz(x);
        std::vector<double> wc;
        const int k0 = (plan.K[0] + warps - 1) / warps;
        for (const Sample& s : run2.t) wc.push_back(s.stamps[kCxStampPush] * ghz / (static_cast<double>(trips) * k0));
        r.add(pre + "beside.warp_cycles_per_instruction", "a pushing warp's (the first's) cycles an instruction with the observers running", wc);
      }
    }
  }
  r.member("pitch_bytes", std::to_string(cx_geom(sh.run).pitch * 16));
  write_result(x, r);
}

//: p = {act (kObsLds, kCxCp, kCxSts, kCxMma), landing slab (the mma's: 0 resident, 1 landed), cluster, run, form, chunk, bar_owner}
inline void cx_case_recv(Diag& x, const DiagCase& c) {
  const int act = static_cast<int>(c.p[0]), landed = static_cast<int>(c.p[1]), C = static_cast<int>(c.p[2]), run = static_cast<int>(c.p[3]);
  const int form = static_cast<int>(c.p[4]), chunk = static_cast<int>(c.p[5]), owner = static_cast<int>(c.p[6]);
  Result r;
  r.c = &c;
  const uint32_t others = ((1u << C) - 1) & ~1u;
  CxShape all = cx_all_to_all(C, run, 1, form, chunk), one = all, idle = all;
  all.send_mask = others;
  all.recv_mask = 1;
  one.send_mask = 2;
  one.recv_mask = 1;
  idle.send_mask = 0;
  idle.recv_mask = 1;
  CxPlan pa, p1, p0;
  std::string why;
  if (!cx_plan(all, pa, why) || !cx_plan(one, p1, why) || !cx_plan(idle, p0, why)) {
    r.check(counted(1, 1, "the shape tiles: " + why));
    write_result(x, r);
    return;
  }
  const int trips = x.quick ? 8 : 64, obs_trips = cx_obs_trips(act, x.quick);
  const int slab = landed ? pa.piece : 0;
  const struct { const char* name; const CxShape* sh; const CxPlan* pl; } arrivals[] = {{"alone", &idle, &p0}, {"all_peers", &all, &pa}, {"one_peer", &one, &p1}};
  for (const auto& ar : arrivals) {
    for (int with_act : {0, 1}) {
      if (!with_act && ar.sh == &idle) continue;
      if (landed && ar.sh == &idle) continue;
      const std::string pre = std::string(ar.name) + (with_act ? ".beside." : ".arrival_only.");
      CxArgs a = cx_args(*ar.sh, *ar.pl, ar.sh == &idle ? 2 : trips, 4, 4);
      a.bar_owner = owner;
      a.obs_mask = 1;
      a.observe = with_act;
      a.obs_trips = obs_trips;
      a.obs_arg = slab;
      CxRun rn;
      if (!cx_exec(x, r, *ar.sh, *ar.pl, a, with_act ? act : kCxNone, C > 8, rn)) return;
      cx_check_landing(r, *ar.sh, *ar.pl, rn, with_act ? act : kCxNone, 1, a.trips);
      if (with_act) cx_check_observers(r, *ar.sh, *ar.pl, rn, act, 1, obs_trips, slab);
      r.check(waits_check(x, rn.S));
      const double ghz = card_ghz(x);
      if (with_act) {
        cx_obs_series(x, r, pre, rn, act, obs_trips, ar.pl->piece);
        if (ar.sh != &idle) cx_beside_series(x, r, pre, *ar.sh, *ar.pl, rn, 4, trips, true);
      } else {
        std::vector<double> rate;
        for (const Sample& s : rn.t) rate.push_back(static_cast<double>(cx_senders(*ar.sh, 0)) * ar.pl->piece * trips / (s.stamps[kCxStampRecvEnd] * ghz));
        r.add(pre + "bytes_landed_per_cycle", "bytes a cycle landed at the receiver over the whole arrival (to its last wait)", rate);
      }
    }
  }
  write_result(x, r);
}

}  // namespace probes
