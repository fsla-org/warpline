// probes/common/diag_cluster_list.cuh -- GROUP 10's CASES (docs/specs/probes/diagnostics.md#the-groups-sm_100a): the cluster exchange's manifest, every case isolated
// (each form is new to the probes), a shape that does not tile or a size the hardware cannot place listed `supported: false` with its reason. Included by
// `sm100a.cu`, which lists every group's cases.
#pragma once
#include "diag_cluster_roll.cuh"
#include "diag_cluster_red.cuh"

namespace probes {

inline std::string cx_num(long long v) { return std::to_string(v); }

//: the group's cases, appended to `v`
inline void cx_add_cases(std::vector<DiagCase>& v) {
  const auto add = [&](const std::string& id, DiagRun run, std::initializer_list<long long> p, const std::string& params, const std::string& about, double seconds,
                       Tier tier = Tier::core, const std::string& omit = std::string()) {
    v.push_back(diag_case(id, 10, tier, omit.empty() ? run : nullptr, p, params, omit.empty() ? about : "omitted: not implemented: " + omit, omit.empty() ? seconds : 0, omit.empty()));
    v.back().isolated = omit.empty();
  };
  const char* stores[] = {"plain", "async"};
  const char* scheds[] = {"ordered", "converge", "spread"};
  const std::string pitch = "; the run's pitch (two runs apart, r16's 144 bytes) is recorded as pitch_bytes";
  // the shape's tiling decides whether a case runs: a shape that does not tile is listed with its reason
  const auto tiles = [&](int C, int run, int d, int sched, int form, int chunk, std::string& why) {
    CxShape sh = cx_all_to_all(C, run, d, form, chunk);
    sh.sched = sched;
    CxPlan pl;
    return cx_plan(sh, pl, why);
  };
  // ---- the primitives
  for (int f = 0; f <= kPrimBulk; ++f)
    for (int C : {2, 8, 16})
      add("g10.prim." + std::string(kPrimNames[f]) + ".c" + cx_num(C), cx_case_prim, {f, C}, "\"op\": \"" + std::string(kPrimNames[f]) + "\", \"cluster\": " + cx_num(C),
          std::string(kPrimNames[f]) + " of 512-byte slots into every peer of a cluster of " + cx_num(C) + ", getctarank(mapa(a, r)) = r and mapa linear in the offset; every landed word held", 0.5);
  // ---- case 1: a warp's stores into its peers alone
  const auto push = [&](int C, int run, int d, int sched, int store, int warps, int link, const std::string& group) {
    std::string why;
    const bool ok = tiles(C, run, d, sched, store, 0, why);
    const std::string rname = run == kCxRunPair ? std::string("pair") : "r" + cx_num(run);
    const std::string id = "g10.push.c" + cx_num(C) + "." + stores[store] + "." + rname + ".d" + cx_num(d) + "." + scheds[sched] + ".w" + cx_num(warps) +
                           (link >= 0 ? ".link" + cx_num(link) : std::string());
    for (const DiagCase& e : v)
      if (e.id == id) return;
    add(id, cx_case_push, {C, run, d, sched, store, warps, link + 1, 0},
        "\"cluster\": " + cx_num(C) + ", \"store\": \"" + stores[store] + "\", \"run\": " + (run == kCxRunPair ? std::string("\"pair\"") : cx_num(run)) + ", \"destinations\": " + cx_num(d) + ", \"schedule\": \"" +
            scheds[sched] + "\", \"warps\": " + cx_num(warps) + ", \"link_peer\": " + cx_num(link),
        std::string(link >= 0 ? "one sender (rank 0) to one receiver (rank " + cx_num(link) + ")" : "every CTA to its peers") + ", st." + (store ? "async" : "shared::cluster") +
            ".v4.b32, " + (run == kCxRunPair ? std::string("PAIRS: 16 aligned 32-byte sectors an instruction (lane i of each half of the warp the two halves of a sector), each on a line of its own, 288 bytes apart") : "runs of " + cx_num(run) + " bytes") + " to " + cx_num(d) + " destination(s), " + scheds[sched] + ", " + cx_num(warps) + " sending warp(s): bytes a cycle an SM sent and landed, a sending warp's cycles an instruction, cycles a trip" + pitch + " [" + group + "]",
        1.5, Tier::core, ok ? std::string() : why);
  };
  for (int C : {2, 4, 8, 16})
    for (int store : {0, 1})
      for (int run : {16, 32, 64, 128, 512}) push(C, run, 1, kCxOrdered, store, 4, -1, "every run at one destination");
  for (int C : {8, 16})
    for (int store : {0, 1})
      for (int run : {64, 512})
        for (int d : {1, 2, 4})
          for (int sched : {kCxOrdered, kCxConverge, kCxSpread}) push(C, run, d, sched, store, 4, -1, "every destinations and schedule");
  for (int C : {2, 8, 16})
    for (int store : {0, 1})
      for (int run : {64, 512})
        for (int warps : {1, 8}) push(C, run, 1, kCxOrdered, store, warps, -1, "the warps axis");
  //: THE PUSH IN PAIRS (the design's lane map) beside r16, r32 and r512 at the same clusters and warps
  for (int C : {2, 4, 8, 16})
    for (int warps : {4, 8}) {
      push(C, kCxRunPair, 1, kCxOrdered, 1, warps, -1, "the push in pairs (the design's lane map), beside r16, r32 and r512 at the same clusters and warps");
      for (int run : {16, 32, 512}) push(C, run, 1, kCxOrdered, 1, warps, -1, "the pair's comparison: r16, r32 and r512 at the same clusters and warps");
    }
  for (int C : {8, 16})
    for (int store : {0, 1})
      for (int peer = 1; peer < C; ++peer) push(C, 512, 1, kCxOrdered, store, 4, peer, "the per-peer link");
  for (int C : {2, 4, 8, 16})
    for (int store : {0, 1})
      add("g10.piece.c" + cx_num(C) + "." + stores[store], cx_case_lat, {store, C}, "\"cluster\": " + cx_num(C) + ", \"store\": \"" + stores[store] + "\"",
          "the latency of one 512-byte piece alone (a warp's 32 v4 stores and " + std::string(store ? "the receiver's bytes by st.async" : "a fence.release.cluster and a remote arrive") +
              "), rank 0 to rank 1 and back: half the round trip",
          0.5);
  // ---- the hand-offs
  const char* hands[] = {"arrive_rate", "arrive_latency", "fence_release", "fence_acq_rel", "expect_landed", "expect_later"};
  const char* hand_about[] = {"mbarrier.arrive.release.cluster on a peer's barrier: operations a cycle an SM", "the latency from a remote arrive's issue to the peer's blocking wait returning (and its arrive back), by which peer",
                              "fence.release.cluster: operations a cycle an SM", "fence.acq_rel.cluster: operations a cycle an SM",
                              "the receiver's mbarrier.arrive.expect_tx and blocking wait when the st.async bytes have already landed",
                              "the receiver's mbarrier.arrive.expect_tx and blocking wait when the st.async bytes land later (the sender delays 8,000 cycles)"};
  for (int C : {2, 8, 16})
    for (int mode = 0; mode < 6; ++mode)
      for (int warps : (mode == 0 || mode == 2 || mode == 3) ? std::initializer_list<int>{1, 16} : std::initializer_list<int>{1}) {
        add("g10.hand." + std::string(hands[mode]) + ".c" + cx_num(C) + ((mode == 0 || mode == 2 || mode == 3) ? ".w" + cx_num(warps) : std::string()), cx_case_hand, {mode, C, warps},
            "\"hand_off\": \"" + std::string(hands[mode]) + "\", \"cluster\": " + cx_num(C) + ", \"warps\": " + cx_num(warps), std::string(hand_about[mode]), 0.5);
      }
  // ---- case 2: what the push takes from its sender
  const int obs_list[] = {kObsBfly, kObsLds, kObsIdx0, kObsIdx8, kObsIdx24, kCxCp, kCxSt, kCxMma};
  const char* cfgs[] = {"r512.d1", "r64.d2", "r16.d1", "pair.d1"};
  for (int obs : obs_list)
    for (int C : {16, 8, 2})
      for (int cfg = 0; cfg < 3; ++cfg)
        for (int store : {0, 1}) {
          std::string why;
          const int run = cfg == 0 ? 512 : cfg == 1 ? 64 : cfg == 2 ? 16 : kCxRunPair, d = cfg == 1 ? 2 : 1;
          const bool ok = tiles(C, run, d, kCxOrdered, store, 0, why);
          add("g10.obs." + std::string(kCxObsNames[obs]) + ".c" + cx_num(C) + "." + cfgs[cfg] + "." + stores[store], cx_case_obs, {obs, C, cfg, store, 0, 0},
              "\"observer\": \"" + std::string(kCxObsNames[obs]) + "\", \"cluster\": " + cx_num(C) + ", \"push\": \"" + cfgs[cfg] + "\", \"store\": \"" + stores[store] + "\"",
              std::string(kCxObsNames[obs]) + " alone and beside the push (" + cfgs[cfg] + ", ordered, " + stores[store] + ") by 1 and 4 pushing warps on warps 4 and on, unpaced and paced at 0.25, 0.5, 0.75 and 1 of the push's own rate (the same warp count's unpaced rate): the observer's cycles a step, the push's bytes a cycle alone and beside, a pushing warp's cycles an instruction",
              6, Tier::core, ok ? std::string() : why);
        }
  //: THE PAIR beside the SHFL.BFLY and LDS-chase observers (st.async), at every cluster
  for (int obs : {kObsBfly, kObsLds})
    for (int C : {16, 8, 4, 2}) {
      std::string why;
      const bool ok = tiles(C, kCxRunPair, 1, kCxOrdered, 1, 0, why);
      add("g10.obs." + std::string(kCxObsNames[obs]) + ".c" + cx_num(C) + ".pair.d1.async", cx_case_obs, {obs, C, 3, 1, 0, 0},
          "\"observer\": \"" + std::string(kCxObsNames[obs]) + "\", \"cluster\": " + cx_num(C) + ", \"push\": \"pair.d1\", \"store\": \"async\"",
          std::string(kCxObsNames[obs]) + " alone and beside the push in pairs (the design's lane map, ordered, async) by 1 and 4 pushing warps, unpaced and paced at 0.25, 0.5, 0.75 and 1 of the push's own rate: the observer's cycles a step, the push's bytes a cycle alone and beside",
          6, Tier::core, ok ? std::string() : why);
    }
  // ---- case 3: what arriving stores take from their receiver
  const struct { int act, landed; const char* name; } recvs[] = {{kObsLds, 0, "chase"}, {kCxCp, 0, "cp_async"}, {kCxSts, 0, "stores"}, {kCxMma, 0, "mma_resident"}, {kCxMma, 1, "mma_landed"}};
  for (const auto& a : recvs)
    for (int C : {8, 16})
      for (int run : {512, 64})
        for (int store : {0, 1}) {
          std::string why;
          const bool ok = tiles(C, run, 1, kCxOrdered, store, 0, why);
          add("g10.recv." + std::string(a.name) + ".c" + cx_num(C) + ".r" + cx_num(run) + "." + stores[store], cx_case_recv, {a.act, a.landed, C, run, store, 0, 0},
              "\"receiver\": \"" + std::string(a.name) + "\", \"cluster\": " + cx_num(C) + ", \"run\": " + cx_num(run) + ", \"store\": \"" + stores[store] + "\"",
              "one receiver CTA (rank 0) of a cluster of " + cx_num(C) + " running " + a.name + " alone, beside " + cx_num(C - 1) + " peers pushing to it (r" + cx_num(run) + ", 4 warps, " + stores[store] + ") and beside one peer",
              3, Tier::core, ok ? std::string() : why);
        }
  // ---- case 5a: the staged bulk copy
  for (int C : {8, 16})
    for (int chunk : {2304, 4608, 9216})
      for (int owner : {0, 1}) {
        std::string why;
        const bool ok = tiles(C, 512, 1, kCxOrdered, kCxBulk, chunk, why);
        add("g10.bulk.c" + cx_num(C) + ".chunk" + cx_num(chunk) + (owner ? ".sender_barrier" : ".receiver_barrier"), cx_case_push, {C, 512, 1, kCxOrdered, kCxBulk, 4, 0, chunk * 2 + owner},
            "\"cluster\": " + cx_num(C) + ", \"chunk\": " + cx_num(chunk) + ", \"barrier\": \"" + (owner ? "sender" : "receiver") + "\"",
            "the staged image pushed as cp.async.bulk.shared::cluster.shared::cta pieces of " + cx_num(chunk) + " bytes, one lane a warp issuing, ordered, 4 warps; the copy completes on the " + (owner ? "sender's own barrier (a sender's staging chunk is its own to protect)" : "receiver's barrier"),
            1.5, Tier::core, ok ? std::string() : why);
      }
  for (int obs : obs_list) {
    add("g10.bulk.obs." + std::string(kCxObsNames[obs]) + ".c8.chunk9216", cx_case_obs, {obs, 8, 0, kCxBulk, 9216, 0},
        "\"observer\": \"" + std::string(kCxObsNames[obs]) + "\", \"cluster\": 8, \"chunk\": 9216, \"store\": \"bulk\"",
        std::string(kCxObsNames[obs]) + " alone and beside the staged bulk copy of 9,216-byte pieces (1 and 4 warps, unpaced and paced)", 6);
  }
  for (const auto& a : recvs)
    for (int chunk : {2304, 9216})
      add("g10.bulk.recv." + std::string(a.name) + ".c8.chunk" + cx_num(chunk), cx_case_recv, {a.act, a.landed, 8, 512, kCxBulk, chunk, 0},
          "\"receiver\": \"" + std::string(a.name) + "\", \"cluster\": 8, \"chunk\": " + cx_num(chunk) + ", \"store\": \"bulk\"",
          "one receiver CTA running " + std::string(a.name) + " alone and beside 7 peers (and one) pushing to it by the staged bulk copy of " + cx_num(chunk) + "-byte pieces", 3);
  // ---- case 4: the rolling exchange
  for (int map = 0; map < 3; ++map)
    for (int C : {16, 8, 4, 2})
      for (int images : {0, 1})
        for (int store : {0, 1})
          add("g10.roll." + std::string(kRollMapNames[map]) + ".c" + cx_num(C) + (images ? ".two_images." : ".in_place.") + stores[store], cx_case_roll, {map, C, images, store},
              "\"lane_map\": \"" + std::string(kRollMapNames[map]) + "\", \"cluster\": " + cx_num(C) + ", \"image\": \"" + (images ? "two" : "in_place") + "\", \"store\": \"" + stores[store] + "\"",
              "the rolling pipeline (capture, fold, read) over 8 windows in clusters of " + cx_num(C) + (C >= 8 ? ", on the kernel's grid of " + cx_num(128 / C) + " clusters" : "") + ", lane map " + kRollMapNames[map] + ", " + (images ? "two images" : "in place") +
                  ", the image stored by " + stores[store] + "; the whole, each part alone, one slow CTA and all at 20 fold steps",
              20);
  for (int map = 0; map < 3; ++map)
    for (int images : {0, 1})
      add("g10.roll." + std::string(kRollMapNames[map]) + ".control." + (images ? "two_images" : "in_place"), cx_case_roll, {map, 1, images, 0},
          "\"lane_map\": \"" + std::string(kRollMapNames[map]) + "\", \"cluster\": 1, \"image\": \"" + (images ? "two" : "in_place") + "\", \"store\": \"local\"",
          "the control: the same pipeline with every image store local (a cluster of one)", 10);
  //: THE ROLLING EXCHANGE AT A 4,096-TOKEN WINDOW (the design's form, in place and st.async, clusters 8 and 16): the fold doubled (20 steps a block, the image unchanged) beside the 2,048
  //: form: the whole and the fold with and without the push at 10 and at 20 steps
  for (int map = 0; map < 3; ++map)
    for (int C : {8, 16})
      add("g10.roll.w4096." + std::string(kRollMapNames[map]) + ".c" + cx_num(C) + ".in_place.async", cx_case_roll, {map, C, 0, 1, 1, 0},
          "\"lane_map\": \"" + std::string(kRollMapNames[map]) + "\", \"cluster\": " + cx_num(C) + ", \"image\": \"in_place\", \"store\": \"async\", \"window\": 4096",
          "the rolling pipeline in clusters of " + cx_num(C) + ", lane map " + kRollMapNames[map] + ", in place, st.async, the fold at 10 steps a block (a 2,048-token window) and at 20 (4,096): the whole, then the fold phase with and without the push, and when the push's landing ends against the fold phase's end",
          10);
  //: A CLUSTER LAUNCH THAT EXCHANGES NOTHING: the control (every store local, in place, lane map g1) launched as 128 CTAs of no cluster and as the clusters of 8 and 16 the card places
  for (int LC : {1, 8, 16})
    add(std::string("g10.roll.launch.g1.") + (LC == 1 ? "no_cluster" : "c" + cx_num(LC)) + ".in_place", cx_case_roll, {kRollG1, 1, 0, 0, 2, LC},
        "\"lane_map\": \"g1\", \"cluster\": 1, \"launch_cluster\": " + cx_num(LC) + ", \"image\": \"in_place\", \"store\": \"local\"",
        std::string("the rolling control (every image store local, a cluster of one's logic) launched ") + (LC == 1 ? "as 128 CTAs of no cluster" : "in clusters of " + cx_num(LC) + " (as many as the card places)") + ": cycles a trip, whether the cluster launch itself costs anything when the group is 1",
        3);
  add("g10.image.layout.mn_major", cx_case_layout, {}, "\"b\": \"mn_major\", \"m\": 64, \"n\": 72, \"k\": 16",
      "the layout the step reads B with when it is MN-major (bit 16 of the instruction descriptor), every element tagged: against the design's (a chunk of 8 channels, 16 leaves x 16 bytes, 256 bytes a chunk)", 1);
  // ---- case 5b: through global memory
  for (int form : {0, 1})
    add(std::string("g10.global.") + (form ? "st_global" : "bulk_store"), cx_case_glob, {form}, std::string("\"store\": \"") + (form ? "st.global.v4.b32" : "cp.async.bulk.global.shared::cta") + "\"",
        std::string("every SM stores its image (4,608-byte pieces") + (form ? ", st.global.v4.b32 from registers" : " by cp.async.bulk.global.shared::cta from the staged image") + ") into its slice of a region rewritten every trip and a trip later loads the 8 pieces of 9,216 bytes the 8 next CTAs hold by cp.async.bulk.shared::cta.global: bytes a cycle each way and the device's bytes a nanosecond",
        3);
  // ---- case 6: the grid
  const struct { int cx, cy, n, opt; } grids[] = {{8, 1, 16, 0}, {8, 1, 18, 0}, {16, 1, 8, 1}, {16, 1, 9, 1}, {4, 4, 8, 1}, {4, 4, 9, 1}, {16, 1, 8, 0}};
  for (const auto& g : grids)
    add("g10.grid.c" + cx_num(g.cx) + "x" + cx_num(g.cy) + ".n" + cx_num(g.n) + (g.opt ? "" : (g.cx == 16 ? ".no_opt_in" : "")), cx_case_grid, {g.cx, g.cy, g.n, g.opt},
        "\"cluster\": \"" + cx_num(g.cx) + "x" + cx_num(g.cy) + "x1\", \"clusters\": " + cx_num(g.n) + ", \"opt_in\": " + (g.opt ? "true" : "false") + ", \"warps\": 16, \"shared_bytes\": 163840",
        "clusters of " + cx_num(g.cx) + " x " + cx_num(g.cy) + " x 1, " + cx_num(g.n) + " of them, CTAs of 16 warps and 160 KiB of shared memory" + (g.opt ? " with the non-portable cluster size opt-in" : " without the opt-in") +
            ": whether it launches (the message where not), whether every CTA is resident at once, the occupancy API's answers, the SMs",
        1);
  //: HOW MANY CLUSTERS FIT (the carry's CTA: 16 warps, 160 KiB, 512 columns of tensor memory allocated): the occupancy API's answer and the CTAs resident at once in a grid of one more cluster
  for (int C : {2, 4, 8, 16})
    add("g10.occupancy.c" + cx_num(C), cx_case_occupancy, {C}, "\"cluster\": " + cx_num(C) + ", \"warps\": 16, \"shared_bytes\": 163840, \"tensor_memory_columns\": 512",
        "clusters of " + cx_num(C) + " of the carry's CTA (16 warps, 160 KiB of shared memory, all 512 columns of tensor memory allocated): `cudaOccupancyMaxActiveClusters` and the CTAs resident at once in a grid of that many clusters plus one (no timed launch)",
        1);
  //: THE ROWS8 REDUCTIONS BESIDE THE MMA AND THE CP.ASYNC OBSERVERS (the carry's second round, B3(c)): in the push kernel (cluster 8, nothing pushed), the observer alone and beside the reductions
  //: unpaced and at 0.01 warp instructions a cycle an SM
  for (int obs : {kCxMma, kCxCp})
    for (int rate : {0, 10000})
      add(std::string("g10.red.rows8.") + (rate ? "paced0p01" : "unpaced") + ".obs." + kCxObsNames[obs] + ".c8", cx_case_b3c, {obs, rate},
          std::string("\"observer\": \"") + kCxObsNames[obs] + "\", \"cluster\": 8, \"reductions\": \"red.global.add.v2.f32 rows8, 4 warps\", \"rate\": " + (rate ? "0.01" : "null"),
          std::string(kCxObsNames[obs]) + " alone and beside 4 warps of red.global.add.v2.f32 rows8 (a warp instruction's 32 lanes eight groups of 4 adjacent lanes, each one aligned 32-byte sector, the groups on 8 lines "
              "1,024 bytes apart), " + (rate ? "paced to 0.01 warp instructions a cycle an SM by independent register arithmetic" : "unpaced") + ", every word of the reductions' windows held",
          4);
  //: THE PUSH AND THE REDUCTIONS TOGETHER (B4)
  for (int obs : {kObsBfly, kObsLds})
    add(std::string("g10.red.b4.obs.") + kCxObsNames[obs] + ".c8", cx_case_b4, {obs}, std::string("\"observer\": \"") + kCxObsNames[obs] + "\", \"cluster\": 8, \"push\": \"pair, st.async, 4 warps, 0.75\", \"reductions\": \"rows8, 4 warps, 0.01\"",
        std::string("on one SM of a cluster of 8: the push in pairs (4 warps, ordered, st.async) at 0.75 of its unpaced rate and 4 warps of red.global.add.v2.f32 rows8 at 0.01 a cycle together, the ") + kCxObsNames[obs] +
            " observers on the rest, against each traffic alone with the same observers and the observers alone",
        6);
  //: TWO PENDING GRIDS (B7)
  add("g10.pdl.two_grids.c8", cx_case_pdl, {}, "\"long\": \"32 clusters of 8, 200 us\", \"short\": \"4096 CTAs of 128 threads, 20 us\", \"launch\": \"programmatic dependent launch\"",
      "a grid of 32 clusters of 8 of the carry's CTA (a 200 us spin each) and, launched on the same stream with programmatic dependent launch (the long CTAs releasing it at their entry), 4,096 short CTAs (20 us, "
      "128 threads, no cluster, no shared memory): the start of each cluster, the SMs the short CTAs held at each start and the time each later wave's cluster waited past the end of the cluster whose SMs it took",
      3);
  // ---- case 7: tensor steps and reductions at partial rates
  for (int pct : {30, 50, 100})
    for (int rows : {32, 64, 128, 256, -1})
      for (int share : {4, 32})
        add("g10.mix.step" + cx_num(pct) + ".red" + (rows < 0 ? std::string("_flat") : cx_num(rows)) + ".x" + cx_num(share), cx_case_mix, {pct, rows, share},
            "\"step_percent\": " + cx_num(pct) + ", \"rows_per_period\": " + (rows < 0 ? std::string("\"flat\"") : cx_num(rows)) + ", \"period_cycles\": 12000, \"ctas_per_row\": " + cx_num(share),
            "warp-issued M64 N72 K16 steps at " + cx_num(pct) + "% of their own rate beside the reductions (" + (rows < 0 ? std::string("flat out") : cx_num(rows) + " rows a 12,000-cycle period") + ", each row added by " + cx_num(share) +
                " CTAs): alone, together, and with the push (r64, clusters 8 and 16, plain and st.async)",
            4);
}

}  // namespace probes
