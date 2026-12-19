"""THE DIAGNOSTICS BEFORE A CARD (docs/specs/probes/diagnostics.md), no GPU: the sm_100a program's case manifest (`--cases`) holds every
case once, each dispatch once, every group's core cases, the hand-off's widths run (M128 at N8, N40 and N72 isolated, their
neighbour beside), the issuer's floor, and every omitted item listed with its reason; the runner, rehearsed on a stand-in
probe, runs the pass (its isolated cases first, each a process) and the run in their order, keeps a line for every case (a
crash, a timeout and the deadline each written, the cases after a crash run in a new process) and sums them up; the reader
turns a result's lines (`fixtures/diagnostics.jsonl`: lines of observations, and lines before them that state their own
verdicts, read as they are) into its tables, R at the same N beside M128's two chains, every line judged (a failed check, a
wait that gave up, a throttled clock, a light load) and its own flags added, the tables and flags of valid full-run lines alone.

THE PROFILED PASS: its runner, on a stand-in run layer (`warpline run`, whose task is a stand-in probe), runs each case in a run of
its own, the profiler's home its CUDA_HOME, a lost case costing only itself; its reader reads a saved export of the pinned
profiler's form (`fixtures/profiled`); every case `//probes/record:b200_profile` names is a case of the manifest.

Arguments: the sm_100a program (`//probes:sm100a`), the reader's fixture, the profiled pass's summary in its fixture, the record
package's BUILD file."""
import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import diagnose
import sample

PROBE = Path(sys.argv[1])
FIXTURE = Path(sys.argv[2])
PROFILED = Path(sys.argv[3]).parent
RECORD_BUILD = Path(sys.argv[4])
sys.argv = sys.argv[:1]


class Manifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out = Path(tempfile.mkdtemp()) / "cases.json"
        subprocess.run([str(PROBE), "--cases", str(out)], check=True)
        cls.doc = json.loads(out.read_text())
        cls.cases = cls.doc["cases"]
        cls.ids = {c["case"] for c in cls.cases}

    def test_every_case_once(self):
        self.assertEqual(len(self.ids), len(self.cases))

    def test_identities_are_unique_within_a_group(self):
        seen = {(c["group"], json.dumps(c["params"], sort_keys=True)) for c in self.cases}
        self.assertEqual(len(seen), len(self.cases))

    def test_every_group_has_core_cases(self):
        self.assertEqual({c["group"] for c in self.cases if c["tier"] == "core"}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10})

    def test_an_omitted_item_says_why_and_is_never_run(self):
        omitted = [c for c in self.cases if not c["supported"]]
        self.assertTrue(omitted)
        for c in omitted:
            self.assertTrue(c["about"].startswith("omitted: not implemented:"), c["case"])
            self.assertFalse(c["isolated"], c["case"])

    def test_the_comparison_is_whole_at_the_same_width(self):
        """Group 1: every width, depth and placement of M64 has its M128 reference at the same N, a thread's issue and (at
        depths 8, 16 and 32) the warp's, M128's two-chain control (Columns at M128) at depths 8 and 32 for both issues, and the
        issuer's floor at every depth, one chain and (at depths 8 and 32; the warp's at 8, 16, 32) two."""
        for n in (40, 64, 72):
            for depth in (4, 8, 16, 32):
                for mode in ("fixed", "columns", "halves"):
                    self.assertIn(f"g1.m64.{mode}.n{n}.d{depth}", self.ids)
                self.assertIn(f"g1.m128.full.n{n}.d{depth}", self.ids)
                self.assertIn(f"g1.m64.fixed.n8.d{depth}", self.ids)
            for depth in (8, 16, 32):
                for head in ("m64.fixed", "m64.columns", "m64.halves", "m128.full"):
                    self.assertIn(f"g1.warp.{head}.n{n}.d{depth}", self.ids)
                self.assertIn(f"g1.warp.m64.halves.n8.d{depth}", self.ids)
            for depth in (8, 32):
                self.assertIn(f"g1.m128.columns.n{n}.d{depth}", self.ids)
                self.assertIn(f"g1.warp.m128.columns.n{n}.d{depth}", self.ids)
                self.assertIn(f"g1.m64.halves.n8.d{depth}", self.ids)

    def test_the_widths_cutlass_refuses_run_isolated_with_their_neighbour(self):
        """M128 kind::f16 at N not a multiple of 16 (PTX-legal: N 8 to 256 in steps of 8): each such case runs, isolated,
        and the width 8 columns wider runs beside the comparison's and the burst's."""
        for c in self.cases:
            if c["group"] > 6:
                continue
            p = c["params"]
            f16_n = int(p["f16"].split("n")[1].split("k")[0]) if "f16" in p else None
            restricted = (p.get("m") == 128 and p.get("dtype") == "bf16.f32" and p.get("burst") != 0 and p.get("n", 16) % 16) or \
                         (f16_n is not None and f16_n % 16 and p.get("schedule") != "i8_alone") or \
                         p.get("path") in ("tmem.red_v4", "tmem.bulk", "smem.bulk")
            self.assertEqual(bool(c["isolated"]), bool(restricted), c["case"])
            if restricted:
                self.assertTrue(c["supported"], c["case"])
        for id_ in ("g1.m128.ts.n8.d8", "g1.burst.m128.n72.b8", "g3.mixed.interleaved", "g1.m128.full.n80.d8", "g1.burst.m128.n80.b8",
                    "g3.mixed.n80.interleaved"):
            self.assertIn(id_, self.ids)

    def test_the_bulk_row_reduction_beside_the_reductions(self):
        """The copy engine's non-tensor bulk reduction beside the per-thread reductions, on the same row lists (in phase and
        rotated, 1,024 rows of 64 channels): the whole path from tensor memory each way, and the staging and the bulk reduction
        apart; its new forms isolated."""
        for start in ("in_phase", "rotated"):
            self.assertIn(f"g5.red.{start}", self.ids)
            for path in ("tmem.red_v2", "tmem.red_v4", "tmem.bulk", "tmem.stage", "smem.bulk"):
                case = next(c for c in self.cases if c["case"] == f"g5.bulk_red.{path}.{start}")
                self.assertEqual((case["tier"], case["params"]["rows"], case["params"]["channels"]), ("core", 1024, 64))

    def test_the_register_carry_is_whole(self):
        """Group 6: the bf16 warp MMA at 1, 4, 8 and 12 warps, one chain and nine groups at K16 and K32 (core), five groups and the
        f16 control beside (sweep); the N72 round trip's load, store, update and MMA burst, one live stripe and the prefetch, and
        the dependent pair's first use (core), N40 beside (sweep); the fold and the readout, sparse and dense, local and reduced
        (core), every CTA's rows one (sweep)."""
        tier = {c["case"]: c["tier"] for c in self.cases if c["group"] == 6}
        for warps in (1, 4, 8, 12):
            for head in ("bf16.chain", "bf16.n72.k16", "bf16.n72.k32"):
                self.assertEqual(tier[f"g6.rmma.{head}.w{warps}"], "core")
            for head in ("bf16.n40.k16", "bf16.n40.k32", "f16.chain", "f16.n72.k16"):
                self.assertEqual(tier[f"g6.rmma.{head}.w{warps}"], "sweep")
        for n, t in ((72, "core"), (40, "sweep")):
            for mode in ("ld", "ld.prefetch", "st", "trip", "trip_mma", "trip_mma.prefetch", "first_use"):
                self.assertEqual(tier[f"g6.tmem.n{n}.{mode}"], t)
        for mix in ("sparse", "dense"):
            for epilogue in ("local", "red"):
                self.assertEqual(tier[f"g6.mix.{mix}.{epilogue}"], "core")
            self.assertEqual(tier[f"g6.mix.{mix}.red.shared_rows"], "sweep")
        self.assertEqual(len(tier), 4 * 7 + 2 * 7 + 6)
        self.assertFalse(any(c["isolated"] for c in self.cases if c["group"] == 6))

    def test_the_intras_request_is_whole(self):
        """Group 7: four i8 accumulators at N32 and N64, SS and TS, at every depth (N128 listed with why); the commit group's
        three forms, each body and 1 and 2 in flight, isolated where its bf16 steps run (M128 at N72 or N136); the fragment's
        two forms on 4, 8 and 16 warps, 1 and 2 in flight, alone and beside WIDE (beside isolated); the drain's every path alone
        and beside; the bulk copies of 1 to 64 KiB, 16 of 1 KiB a slot, beside the steps and the steps alone, and the tensor
        map's box; the bf16 Gram optional; tcgen05.cp listed with why."""
        by = {c["case"]: c for c in self.cases if c["group"] == 7}
        for n in (32, 64):
            for a in ("ss", "ts"):
                for depth in (16, 32, 64, 128, 256, 512):
                    self.assertTrue(by[f"g7.u8.c4.m128.n{n}.{a}.d{depth}"]["supported"])
        for a in ("ss", "ts"):
            self.assertFalse(by[f"g7.u8.c4.m128.n128.{a}"]["supported"])
        for form in ("wide", "wide_n32", "narrow"):
            for body in ("both", "i8_alone", "bf16_alone"):
                for f in (1, 2):
                    case = by[f"g7.group.{form}.{body}.f{f}"]
                    self.assertEqual((case["tier"], case["isolated"]), ("core", body != "i8_alone"))
        for side in ("per_level", "pairwise"):
            for w in (4, 8, 16):
                for f in (1, 2):
                    for where in ("alone", "beside"):
                        self.assertEqual(by[f"g7.fragment.{side}.w{w}.f{f}.{where}"]["isolated"], where == "beside")
        for drain in ("bulk32768", "bulk4096", "bulk256", "red_v2", "red_v4", "stage", "reduce"):
            for where in ("alone", "beside"):
                self.assertIn(f"g7.drain.{drain}.{where}", by)
        for copy in ("bulk.1k", "bulk.2k", "bulk.16k", "bulk.32k", "bulk.64k", "bulk.1k.x16", "beside_steps.16k", "steps_alone.16k",
                     "tensor_map.64x128.sw128"):
            self.assertEqual(by[f"g7.copy.{copy}"]["tier"], "core")
        # a copy's latency one at a time and the engine's service at 1 to 16 in flight, each on a slot of its own (a count whose slots do not fit a CTA listed with its reason)
        for form, kib in (("bulk.2k", 2), ("bulk.8k", 8), ("bulk.16k", 16), ("bulk.32k", 32), ("tensor_map.8k", 8)):
            self.assertEqual((by[f"g7.copy.latency.{form}"]["tier"], by[f"g7.copy.latency.{form}"]["supported"]), ("core", True))
            for n in (1, 2, 4, 8, 16):
                self.assertEqual(by[f"g7.copy.service.{form}.n{n}"]["supported"], n * kib <= 200, (form, n))
        for fill in ("all255", "mixed"):
            self.assertEqual(by[f"g7.bf16_gram.{fill}"]["tier"], "optional")
        shapes = [c for c in by if c.startswith("g7.tcgen05_cp.shape.")]
        self.assertEqual(sorted(shapes), sorted(f"g7.tcgen05_cp.shape.{k}" for k in ("128x256b", "4x256b", "128x128b", "64x128b_warpx2_02_13", "64x128b_warpx2_01_23", "32x128b_warpx4")))
        for case in shapes:
            self.assertEqual((by[case]["tier"], by[case]["supported"], by[case]["isolated"]), ("core", True, True), case)
        self.assertNotIn("g7.tcgen05_cp.u8", by)
        self.assertEqual((by["g7.copy.read_block.16x2k"]["tier"], by["g7.copy.read_block.16x2k"]["isolated"]), ("core", True))

    def test_the_intras_second_request_is_whole(self):
        """Group 7, the second request: the tile pair's pipeline in its nine named cases, the read block's routes (tcgen05.cp alone and
        beside the kernel's pipeline every tile pair and every 32, the tensor map alone and beside the SS pipeline), the drain's binding
        (4, 8 and 12 warps, 8, 16 and 32 columns a load, the whole and its two halves, alone and beside the pipeline, the beside forms'
        halves sweeps), its two added axes (row first at 72 and 136, one SM in eight draining) and the score loop's twelve cases: every
        case run and isolated; the drain beside the pipeline and the fragment listed with why."""
        by = {c["case"]: c for c in self.cases if c["group"] == 7}
        ids = [f"g7.pipe.{k}" for k in ("ts.resident.n72", "ss.resident.n72", "ts.staged.n72.s2.own", "ts.staged.n72.s3.own", "ts.staged.n72.s2.shared",
                                        "ss.staged.n72.s2.own", "ts.staged.n136.s2.own", "narrow.ts.staged.s2.own", "ts.staged.n72.s2.own.beside_fragment")]
        # the third request's ring depth: 4 and 5 stages, the narrow form at 4 and 8, the coefficients as one tile-mode copy (6 stages do not fit a CTA)
        ids += ["g7.pipe.ts.staged.n72.s4.own", "g7.pipe.ts.staged.n72.s5.own", "g7.pipe.narrow.ts.staged.s4.own", "g7.pipe.narrow.ts.staged.s8.own",
                "g7.pipe.ts.staged.n72.s4.own.coef_map"]
        self.assertFalse(by["g7.pipe.ts.staged.n72.s6.own"]["supported"])
        self.assertEqual(len([c for c in by if c.startswith("g7.pipe.")]), len(ids) + 1)
        ids += ["g7.route.tcgen05_cp.alone", "g7.route.tcgen05_cp.beside_ts.every1", "g7.route.tcgen05_cp.beside_ts.every32",
                "g7.route.tensor_map.alone", "g7.route.tensor_map.beside_ss"]
        self.assertEqual(len([c for c in by if c.startswith("g7.route.")]), 5)
        ids += [f"g7.score.{c}.a{a}.{k}" for c in ("pair", "level") for a in (1, 2) for k in ("bare", "fragment", "chain")]
        for case in ids:
            self.assertEqual((by[case]["tier"], by[case]["supported"], by[case]["isolated"]), ("core", True, True), case)
        drains = [c for c in by if c.startswith("g7.drain.w") and not c.endswith("sm8")]
        self.assertEqual(len(drains), 2 * 3 * 3 * 3)
        for beside in ("alone", "beside_ts"):
            for part in ("whole", "loads", "reductions"):
                for w in (4, 8, 12):
                    for cols in (8, 16, 32):
                        case = by[f"g7.drain.w{w}.c{cols}.{part}.{beside}"]
                        want = "core" if beside == "alone" or part == "whole" else "sweep"
                        self.assertEqual((case["tier"], case["supported"], case["isolated"]), (want, True, True), case["case"])
        rows = [c for c in by if c.startswith("g7.drain.row_first.")]
        self.assertEqual(len(rows), 9)
        for n, where in (("72", "alone"), ("72", "beside_ts"), ("136", "alone")):
            for part in ("whole", "loads", "reductions"):
                self.assertTrue(by[f"g7.drain.row_first.n{n}.{part}.{where}"]["supported"])
        self.assertEqual((by["g7.drain.w4.c32.whole.alone.sm8"]["tier"], by["g7.drain.w4.c32.whole.alone.sm8"]["isolated"]), ("core", True))
        self.assertFalse(by["g7.drain.beside_ts_fragment"]["supported"])
        for gone in ("g7.route.ld_st.alone", "g7.route.ld_st_ca.alone", "g7.cpair.ts.staged.s2", "g7.pipe.ss.staged.s2.n72"):
            self.assertNotIn(gone, by)

    def test_the_intras_third_request_is_whole(self):
        """Group 7, the third request: the score loop with every latency a series of its own (serial, rotated, rotated on 16 scale warps; fragment and
        chain, one and two weight sets), the tile pair whole (serial and rotated, Grams one and two ahead) and the read block through registers (alone and
        beside the pipeline at every hint, the kernel's form loaded and in place, one and nine slices every tile pair): every case run and isolated."""
        by = {c["case"]: c for c in self.cases if c["group"] == 7}
        ids = ["g7.score.pass.serial.w8.a1.fragment", "g7.score.pass.serial.w8.a1.chain.sets1", "g7.score.pass.serial.w8.a1.chain.sets2",
               "g7.score.pass.rotated.w8.a2.chain.sets1", "g7.score.pass.rotated.w8.a2.chain.sets2"]
        ids += [f"g7.score.pass.rotated.{w}.a1.{k}" for w in ("w8", "w16") for k in ("fragment", "chain.sets1", "chain.sets2")]
        ids += [f"g7.whole.score.{f}.sets2.a{a}" for f in ("serial", "rotated") for a in (1, 2)]
        ids += [f"g7.rb.regs.{b}.{h}" for b in ("alone", "beside_ts_s4") for h in ("nohint", "cg", "ca")]
        ids += ["g7.rb.regs.kernel_form.loaded", "g7.rb.regs.kernel_form.in_place", "g7.rb.regs.slices1_every_pair.beside_ts_s4",
                "g7.rb.regs.slices9_every_pair.beside_ts_s4"]
        for case in ids:
            self.assertEqual((by[case]["tier"], by[case]["supported"], by[case]["isolated"]), ("core", True, True), case)

    def test_the_producers_third_request_is_whole(self):
        """Group 9: the CTA pair's step (the layout, both streamed at depths 2, 3 and 4 from both tables, A resident, beside the
        sweep), the TS step by tcgen05.cp, the cp.async supplies on 4 warps, the 16-wide rows and the hand-off to registers at W 96, 128
        and 160 on 8 warps and on 4 and at 200 (twelve x16 loads and one x8), the two N224 accumulators and the whole kernel's traffic: run and
        isolated; the A slab listed."""
        by = {c["case"]: c for c in self.cases if c["group"] == 9}
        ids = ["g9.pair.layout.own_half", "g9.pair.layout.full_b_in_cta0", "g9.pair.resident.d2", "g9.pair.resident.d3",
               "g9.pair.stream.d4.beside_sweep", "g9.pair.resident.d3.beside_sweep"]
        ids += [f"g9.pair.stream.d{d}.{b}.{a}" for d in (2, 3, 4) for b in ("b16m", "b512m") for a in ("a32m", "a512m")]
        ids += [f"g9.ts.cp.d{d}.a32m" for d in (2, 4)]
        ids += [f"g9.cpa.w4.d{d}" for d in (2, 3, 4)] + ["g9.cpa.resident.d2", "g9.cpa.resident.d3"]
        ids += [f"g9.rows16.{k}.{w}{s}" for k in ("ffma", "ex2") for w in ("alone", "beside_chain") for s in ("", ".w4")]
        ids += [f"g9.handoff.w{w}{s}" for w in (96, 128, 160, 200) for s in ("", ".w4")]
        ids += [f"g9.ts.cp.two_n224.b{d}.a32m" for d in (4, 6)]
        ids += [f"g9.traffic.b{d}.sw{w}.r{r}" for d in (4, 6) for w in (4, 8) for r in (3000, 5000)]
        for case in ids:
            self.assertEqual((by[case]["tier"], by[case]["supported"], by[case]["isolated"]), ("core", True, True), case)
        self.assertFalse(by["g9.second_wave.a_slab"]["supported"])
        for gone in ("g9.second_wave.traffic",):
            self.assertNotIn(gone, by)
        for gone in ("g9.clu.c4x1.d4.hbm", "g9.ts.cg.d2.a32m", "g9.ts.ca.d2.a32m", "g9.cpa.w8.d2", "g9.fed.cluster.n256.d4.hbm", "g9.mcast.32k.s2.each",
                     "g9.fed.resident512.n256.d2", "g9.fed.resident.n256.d3", "g9.fed.two_a.n128.d2", "g9.fed.one_load"):
            self.assertNotIn(gone, by)

    def test_the_observer_under_load_is_whole(self):
        """Group 8: the four matched L1-bypass cells (16-byte cp.async .cg and .ca, adjacent and scattered) on both working sets
        with the idle and arithmetic controls, under the BFLY and LDS observers (core); 8 and 12 traffic warps, the 4-byte copy,
        LDG, REDG, the same-address and colliding controls and the IDX observers (sweep); S2R, the counters and REDG's source
        lifetime listed with why."""
        by = {c["case"]: c for c in self.cases if c["group"] == 8}
        for obs in ("shfl.bfly", "lds.chase"):
            self.assertEqual(by[f"g8.{obs}.idle.t0"]["tier"], "core")
            self.assertEqual(by[f"g8.{obs}.arith.t4"]["tier"], "core")
            for policy in ("cg", "ca"):
                for spread in ("adjacent", "scattered"):
                    for ws in ("l2", "l1"):
                        self.assertEqual(by[f"g8.{obs}.cp.async.{policy}.16.{spread}.{ws}.t4"]["tier"], "core")
                    for t in (8, 12):
                        self.assertEqual(by[f"g8.{obs}.cp.async.{policy}.16.{spread}.l2.t{t}"]["tier"], "sweep")
            for traffic in ("cp.async.ca.4", "ldg.4", "redg.f32x2"):
                for spread in ("adjacent", "scattered"):
                    self.assertIn(f"g8.{obs}.{traffic}.{spread}.l2.t4", by)
            self.assertIn(f"g8.{obs}.ldg.4.same.l2.t4", by)
            self.assertIn(f"g8.{obs}.redg.f32x2.adjacent.l2.collide.t4", by)
            # the second request's paced reductions: three patterns at four paces, ROWS8 unpaced, and 8 warps staggered against together
            for spread in ("adjacent", "scattered", "rows8"):
                for rate in (5, 10, 20, 40):
                    self.assertEqual((by[f"g8.{obs}.redg.f32x2.{spread}.l2.spin{rate}e-3.t4"]["tier"], by[f"g8.{obs}.redg.f32x2.{spread}.l2.spin{rate}e-3.t4"]["supported"]), ("core", True))
            self.assertIn(f"g8.{obs}.redg.f32x2.rows8.l2.t4", by)
            for rate in (10, 40):
                self.assertIn(f"g8.{obs}.redg.f32x2.rows8.l2.spin{rate}e-3.staggered.t8", by)
                self.assertIn(f"g8.{obs}.redg.f32x2.rows8.l2.spin{rate}e-3.together.t8", by)
        for gap in (0, 8, 24):
            for t in (4, 8, 12):
                self.assertIn(f"g8.shfl.idx_pair.gap{gap}.cp.async.cg.16.scattered.l2.t{t}", by)
        for obs in ("shfl.bfly", "lds.chase"):
            for policy in ("cg", "ca"):
                for spread in ("adjacent", "scattered"):
                    for t in (8, 12):
                        self.assertEqual(by[f"g8.{obs}.cp.async.{policy}.16.{spread}.l1.t{t}"]["tier"], "sweep")
                    for tail in ("l2.remote.t4", "l2.paced25.t4", "l2.remote.paced25.t4"):
                        self.assertEqual(by[f"g8.{obs}.cp.async.{policy}.16.{spread}.{tail}"]["tier"], "core")
            for spread in ("adjacent", "scattered"):
                for tail in ("l2.t4", "l2.paced25.t4"):
                    self.assertEqual(by[f"g8.{obs}.gather4.16.{spread}.{tail}"]["tier"], "core")
            self.assertEqual(by[f"g8.{obs}.arith.paced25.t4"]["tier"], "core")
        for omitted in ("g8.s2r.tid", "g8.redg_lifetime"):
            self.assertFalse(by[omitted]["supported"])
        self.assertNotIn("g8.counters.l1_bypass", by)   # the profiled pass's (`b200_profile`), no case

    def test_the_producers_request_is_whole(self):
        """Group 9: the drain's .32x32b loads at x16, x32 and x64, 2 and 4 in flight, on 4 and 8 warps (a batch past the registers
        listed with why, x128 too); the sweep's max and its three instructions on 4 warps alone and beside the M128 N256 chain, on 8
        warps over two tiles, and the chain alone (the spilling x64 three-instruction sweep listed with why); the tile-mode supply at
        16 to 128 KiB, both swizzles, 1 and 2 stages, both tables (a 512-byte row at 128B as four boxes; the single box and two
        128 KiB stages listed with why); the fed step, A resident, and both streamed at N256 and N128, ring depth 2 to 4, B from the
        L2 and past it, each isolated; the stores' four forms on 4 and 8 warps (the bulk store isolated; the profiler's DRAM reads
        listed); the optional row-pair loads isolated, and the whole fragment listed."""
        by = {c["case"]: c for c in self.cases if c["group"] == 9}
        for warps in (4, 8):
            for n in (16, 32, 64):
                for batch in (2, 4):
                    case = by[f"g9.ld.32x32b.x{n}.b{batch}.w{warps}"]
                    self.assertEqual(case["supported"], n * batch <= 128, case["case"])
        self.assertFalse(by["g9.ld.32x32b.x128"]["supported"])
        for name in ("max", "three"):
            for n in (16, 32, 64):
                if name == "three" and n == 64:
                    continue
                for tail in ("w4.alone", "w4.beside"):
                    self.assertEqual(by[f"g9.sweep.{name}.n{n}.{tail}"]["tier"], "core")
                self.assertEqual(by[f"g9.sweep.{name}.n{n}.w8.alone"]["tier"], "sweep")
        self.assertFalse(by["g9.sweep.three.n64"]["supported"])
        self.assertEqual(by["g9.sweep.chain_alone"]["tier"], "core")
        for size in ("16k", "32k", "64k", "128k"):
            sw = "sw128x4" if size in ("64k", "128k") else "sw128"
            for form in ("none", sw):
                for stages in (1, 2) if size != "128k" else (1,):
                    for table in ("shared", "own"):
                        self.assertEqual(by[f"g9.tile.{size}.{form}.s{stages}.{table}"]["tier"], "core")
        for omitted in ("g9.tile.64k.sw128", "g9.tile.128k.sw128", "g9.tile.128k.s2", "g9.fragment.whole", "g9.ld.16x128b.x64",
                        "g9.fed.stream_a2.n256.d3.l2"):
            self.assertFalse(by[omitted]["supported"], omitted)
        self.assertNotIn("g9.store.dram_reads", by)   # the profiled pass's
        for case in ("g9.fed.port.32k.s2", "g9.fed.port.64k.s2", "g9.fed.stream.n256.k128.d2.l2", "g9.fed.stream.n256.k32.d4.l2",
                     "g9.fed.stream.n256.k32.d8.l2", "g9.fed.resident.n256.k128.d2", "g9.fed.two_a.n256.d2", "g9.fed.stream_a2.n256.d2.l2",
                     "g9.store.token_staged.w4"):
            self.assertEqual((by[case]["tier"], by[case]["supported"], by[case]["isolated"]), ("core", True, True), case)
        self.assertTrue(by["g9.fed.resident.n256.d2"]["isolated"])
        for n in (256, 128):
            for depth in (2, 3, 4):
                for source in ("l2", "hbm"):
                    case = by[f"g9.fed.stream.n{n}.d{depth}.{source}"]
                    self.assertEqual((case["tier"], case["isolated"]), ("core", True))
        for store in ("direct", "direct_ffma", "lane", "staged"):
            for warps in (4, 8):
                self.assertEqual(by[f"g9.store.{store}.w{warps}"]["isolated"], store == "staged")
        for shape, ns in (("16x64b", (16, 32, 64)), ("16x128b", (16, 32))):
            for n in ns:
                case = by[f"g9.ld.{shape}.x{n}.b2.w4"]
                self.assertEqual((case["tier"], case["isolated"]), ("optional", True))

    def test_the_cluster_exchange_group(self):
        """Group 10: the carry's seven cluster-exchange cases, every supported one isolated (each form is new), clusters 2, 4, 8 and 16 wherever a
        case names a cluster size, a shape that does not tile listed with its reason, and the grid launch check's seven launches."""
        by = {c["case"]: c for c in self.cases if c["group"] == 10}
        for c in by.values():
            self.assertEqual(c["isolated"], c["supported"], c["case"])
            if not c["supported"]:
                self.assertTrue(c["about"].startswith("omitted: not implemented:"), c["case"])
        # the primitives, each form at 2, 8 and 16
        for form in ("st.shared::cluster.b32", "st.shared::cluster.b64", "st.shared::cluster.v2.b32", "st.shared::cluster.v4.b32", "st.async.b32",
                     "st.async.b64", "st.async.v2.b32", "st.async.v4.b32", "cp.async.bulk.shared::cluster"):
            for cluster in (2, 8, 16):
                self.assertIn(f"g10.prim.{form}.c{cluster}", by)
        # case 1: every run at one destination, ordered, 4 warps, each store, each cluster
        for cluster in (2, 4, 8, 16):
            for store in ("plain", "async"):
                for run in (16, 32, 64, 128, 512):
                    self.assertIn(f"g10.push.c{cluster}.{store}.r{run}.d1.ordered.w4", by)
                self.assertIn(f"g10.piece.c{cluster}.{store}", by)
        # destinations and schedules at r64 and r512, clusters 8 and 16; a run of 512 bytes cannot be divided among peers
        for sched in ("ordered", "converge", "spread"):
            for d in (1, 2, 4):
                self.assertIn(f"g10.push.c8.plain.r64.d{d}.{sched}.w4", by)
        self.assertFalse(by["g10.push.c8.plain.r512.d2.ordered.w4"]["supported"])
        # the per-peer link: 7 and 15 peers
        self.assertEqual(len([i for i in by if i.startswith("g10.push.c8.plain.r512.d1.ordered.w4.link")]), 7)
        self.assertEqual(len([i for i in by if i.startswith("g10.push.c16.async.r512.d1.ordered.w4.link")]), 15)
        # the hand-offs, the observers, the receivers, the carriers, the rolling exchange, the mix and the grid
        for cluster in (2, 8, 16):
            for hand in ("arrive_rate.c{c}.w1", "arrive_rate.c{c}.w16", "arrive_latency.c{c}", "fence_release.c{c}.w16", "fence_acq_rel.c{c}.w1",
                         "expect_landed.c{c}", "expect_later.c{c}"):
                self.assertIn("g10.hand." + hand.format(c=cluster), by)
        self.assertEqual(len([i for i in by if i.startswith("g10.obs.")]), 8 * 3 * 3 * 2 + 2 * 4)
        self.assertEqual(len([i for i in by if i.startswith("g10.recv.")]), 5 * 2 * 2 * 2)
        for map_ in ("g4", "g2", "g1"):
            for cluster in (16, 8, 4, 2):
                for image in ("in_place", "two_images"):
                    for store in ("plain", "async"):
                        self.assertIn(f"g10.roll.{map_}.c{cluster}.{image}.{store}", by)
            self.assertIn(f"g10.roll.{map_}.control.in_place", by)
        self.assertIn("g10.image.layout.mn_major", by)
        # the second round: the push in pairs beside r16, r32 and r512 (clusters 2 to 16, 4 and 8 warps) and the observers beside it, the 4,096-token window's roll,
        # the launch that exchanges nothing and how many clusters fit
        for cluster in (2, 4, 8, 16):
            for warps in (4, 8):
                for run in ("pair", "r16", "r32", "r512"):
                    # a run of 32 bytes at a pitch of 64 does not tile a cluster of 16's piece of 288 units: listed with its reason
                    self.assertEqual(by[f"g10.push.c{cluster}.async.{run}.d1.ordered.w{warps}"]["supported"], (cluster, run) != (16, "r32"), (cluster, warps, run))
            for obs in ("shfl.bfly", "lds.chase"):
                self.assertTrue(by[f"g10.obs.{obs}.c{cluster}.pair.d1.async"]["supported"])
            self.assertIn(f"g10.occupancy.c{cluster}", by)
        for map_ in ("g4", "g2", "g1"):
            for cluster in (8, 16):
                self.assertTrue(by[f"g10.roll.w4096.{map_}.c{cluster}.in_place.async"]["supported"])
        for launch in ("no_cluster", "c8", "c16"):
            self.assertTrue(by[f"g10.roll.launch.g1.{launch}.in_place"]["supported"])
        self.assertEqual(len([i for i in by if i.startswith("g10.mix.")]), 3 * 5 * 2)
        self.assertEqual(sorted(i for i in by if i.startswith("g10.grid.")),
                         sorted(["g10.grid.c8x1.n16", "g10.grid.c8x1.n18", "g10.grid.c16x1.n8", "g10.grid.c16x1.n9", "g10.grid.c4x4.n8", "g10.grid.c4x4.n9",
                                 "g10.grid.c16x1.n8.no_opt_in"]))
        self.assertIn("g10.global.bulk_store", by)
        self.assertIn("g10.global.st_global", by)
        # the carry's rows8 reductions beside the mma and cp.async observers (unpaced and at 0.01), the push and the reductions together, two pending grids
        for obs in ("mma.m64n72k16.d32", "cp.async.cg.16"):
            for pace in ("unpaced", "paced0p01"):
                self.assertTrue(by[f"g10.red.rows8.{pace}.obs.{obs}.c8"]["supported"])
        for obs in ("shfl.bfly", "lds.chase"):
            self.assertTrue(by[f"g10.red.b4.obs.{obs}.c8"]["supported"])
        self.assertTrue(by["g10.pdl.two_grids.c8"]["supported"])
        # a pace of the paced cases is the push's own rate: it is in the manifest's text
        self.assertIn("paced", by["g10.obs.shfl.bfly.c8.r512.d1.plain"]["about"])

    def test_a_case_says_what_it_measures_and_its_time(self):
        for c in self.cases:
            self.assertTrue(c["about"], c["case"])
            if c["supported"]:
                self.assertGreater(c["seconds"], 0, c["case"])


#: A STAND-IN PROBE, the program's protocol: its manifest five cases; `--diagnose` writes a `case NAME` line on its standard
#: error at each case's start and a line a case to its file, but dies at `crash.*` and hangs at `hang.*`; it writes where its
#: standard input is (`stdin.txt`)
STAND_IN = textwrap.dedent('''\
    #!{python}
    import json, os, sys, time
    CASES = [{{"case": "core.a", "group": 1, "tier": "core", "supported": True, "seconds": 0.1, "params": {{"x": 1}}, "about": "a"}},
             {{"case": "crash.b", "group": 1, "tier": "core", "supported": True, "seconds": 0.1, "params": {{"x": 2}}, "about": "b"}},
             {{"case": "core.c", "group": 1, "tier": "core", "supported": True, "seconds": 0.1, "params": {{"x": 3}}, "about": "c"}},
             {{"case": "hang.d", "group": 2, "tier": "sweep", "supported": True, "seconds": 0.1, "params": {{"x": 4}}, "about": "d"}},
             {{"case": "core.e", "group": 2, "tier": "core", "supported": True, "seconds": 0.1, "params": {{"x": 5}}, "about": "e"}}]
    if sys.argv[1] == "--cases":
        open(sys.argv[2], "w").write(json.dumps({{"format": "warpline-diagnostic-cases/1", "program": "stand-in", "cases": CASES}}))
        sys.exit(0)
    out, quick = sys.argv[2], "--quick" in sys.argv
    with open("{order}", "a") as o:
        o.write(" ".join(a for a in sys.argv[4:] if a != "--quick") + "\\n")
    open("{order}".replace("order.txt", "stdin.txt"), "w").write(os.path.realpath("/proc/self/fd/0"))
    for case in [a for a in sys.argv[4:] if a != "--quick"]:
        print("case " + case, file=sys.stderr, flush=True)
        c = next(x for x in CASES if x["case"] == case)
        if case.startswith("crash") and not quick:
            sys.exit(134)
        if case.startswith("hang") and not quick:
            time.sleep(600)
        with open(out, "a") as f:
            f.write(json.dumps({{"case": case, "group": c["group"], "tier": c["tier"], "device": "stand-in", "params": c["params"],
                                 "quick": quick, "checks": [{{"what": "word", "checked": 1, "wrong": 0}}], "waits_gave_up": 0,
                                 "stopped": False, "series": {{}},
                                 "clock": {{"card_mhz": 1500.0, "counter_ghz": [1.5], "locked_mhz": 1500}}}}) + "\\n")
    ''')


class Processes(unittest.TestCase):
    def test_an_isolated_case_runs_alone_and_first_in_the_pass(self):
        cases = [{"case": "a", "group": 1}, {"case": "b", "group": 1, "isolated": True}, {"case": "c", "group": 1},
                 {"case": "d", "group": 2}]
        self.assertEqual([[c["case"] for c in run] for run in diagnose.processes(cases)], [["a"], ["b"], ["c", "d"]])
        files = diagnose.ordered([{**c, "tier": "core"} for c in cases], "check")
        self.assertEqual([(name, [c["case"] for c in cs]) for name, cs in files],
                         [("check-isolated.jsonl", ["b"]), ("check-g1.jsonl", ["a", "c"]), ("check-g2.jsonl", ["d"])])


class Runner(unittest.TestCase):
    def setUp(self):
        diagnose.PROCESS_SLACK_S = 3

    @staticmethod
    def stand_in(where: Path) -> Path:
        probe = where / "probe.py"
        probe.write_text(STAND_IN.format(python=sys.executable, order=where / "order.txt"))
        probe.chmod(probe.stat().st_mode | stat.S_IEXEC)
        return probe

    def test_the_pass_then_the_run_keep_a_line_for_every_case(self):
        where = Path(tempfile.mkdtemp())
        probe = self.stand_in(where)
        check, full = where / "check", where / "full"
        self.assertEqual(diagnose.run(probe, check, "c0ffee", "check", None, 60), 0)
        self.assertEqual(json.loads((check / "diagnostics.json").read_text())["written"], 5)
        os.environ.pop("FSLA_GPU_CLOCK_MHZ", None)
        #: the hang costs the run its process's budget (the slack and 6 x its seconds), then the process is killed
        self.assertEqual(diagnose.run(probe, full, "c0ffee", "full", check, 75), 0)
        summary = json.loads((full / "diagnostics.json").read_text())
        self.assertEqual(summary["written"], 5)
        self.assertEqual(summary["missing"], [])
        how = {k: s["how"] for k, s in summary["states"].items() if "how" in s}
        self.assertTrue(how["crash.b"].startswith("crashed"), how)
        self.assertTrue(how["hang.d"].startswith("timed out"), how)
        self.assertNotIn("valid", summary)   # the runner judges nothing: the reader does
        judged = [diagnose.judged(x)[0] for p in full.glob("*.jsonl") for x in diagnose.lines(p)]
        self.assertEqual(sum(judged), 3)
        order = (where / "order.txt").read_text().split("\n")
        #: the pass group by group; the run's core cases of every group before any sweep; after the crash, a new process
        self.assertEqual(order[:2], ["core.a crash.b core.c", "hang.d core.e"])
        self.assertEqual(order[2:5], ["core.a crash.b core.c", "core.c", "core.e"])
        self.assertEqual(order[5], "hang.d")

    def test_a_case_the_pass_lost_is_not_run_again(self):
        """The pass's own output, as the runner writes it: a case that crashes in the pass too is lost there (`how`), and the
        full run behind it writes it `not run` and starts no process with it."""
        where = Path(tempfile.mkdtemp())
        probe = self.stand_in(where)
        probe.write_text(probe.read_text().replace('if case.startswith("crash") and not quick:', 'if case.startswith("crash"):'))
        check, full = where / "check", where / "full"
        diagnose.run(probe, check, "c0ffee", "check", None, 60)
        passed = [x for p in check.glob("*.jsonl") for x in diagnose.lines(p) if x["case"] == "crash.b"]
        self.assertTrue(passed[0]["how"].startswith("crashed"), passed)
        self.assertEqual(set(diagnose.crashed_in(check)), {"crash.b"})
        (where / "order.txt").unlink()
        diagnose.run(probe, full, "c0ffee", "full", check, 75)
        lines = [x for p in full.glob("*.jsonl") for x in diagnose.lines(p) if x["case"] == "crash.b"]
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0]["how"].startswith("not run: the correctness pass lost it (crashed"), lines)
        self.assertNotIn("crash.b", (where / "order.txt").read_text())

    def test_a_process_that_cannot_be_reaped_starts_no_other(self):
        """A hang whose kill does not take (the kill made a no-op: a process the driver holds): the hung case is written timed
        out and unkillable, every case after it skipped without a process, and the run ends with its summary."""
        where = Path(tempfile.mkdtemp())
        probe = self.stand_in(where)
        probe.write_text(probe.read_text().replace("time.sleep(600)", "time.sleep(8)")
                         .replace('if case.startswith("hang") and not quick:', 'if case.startswith("hang"):'))
        kill, reap = subprocess.Popen.kill, diagnose.REAP_S
        subprocess.Popen.kill, diagnose.REAP_S = lambda self: None, 1
        try:
            self.assertEqual(diagnose.run(probe, where / "check", "c0ffee", "check", None, 75), 0)
        finally:
            subprocess.Popen.kill, diagnose.REAP_S = kill, reap
        summary = json.loads((where / "check" / "diagnostics.json").read_text())
        how = {k: s.get("how", "") for k, s in summary["states"].items()}
        self.assertIn("unkillable", how["hang.d"])
        self.assertTrue(how["core.e"].startswith("skipped: a probe process could not be reaped"), how)
        self.assertTrue(summary["stopped"].startswith("a probe process could not be reaped"))
        self.assertEqual(summary["missing"], [])
        #: the pass group by group: the hung process (hang.d, then core.e) the last started
        self.assertEqual((where / "order.txt").read_text().split("\n")[:3], ["core.a crash.b core.c", "hang.d core.e", ""])

    def test_a_process_that_starts_no_case_starts_no_other(self):
        """A process that has not begun its first case START_S after it started (the card held by an earlier process): its
        case written `not started`, every case left skipped without a process, the run ended with its summary."""
        where = Path(tempfile.mkdtemp())
        probe = self.stand_in(where)
        probe.write_text(probe.read_text().replace('for case in [a for a in', 'time.sleep(30)\nfor case in [a for a in'))
        start = diagnose.START_S
        diagnose.START_S = 1
        try:
            self.assertEqual(diagnose.run(probe, where / "check", "c0ffee", "check", None, 75), 0)
        finally:
            diagnose.START_S = start
        summary = json.loads((where / "check" / "diagnostics.json").read_text())
        how = {k: s.get("how", "") for k, s in summary["states"].items()}
        self.assertTrue(how["core.a"].startswith("not started"), how)
        for case in ("crash.b", "core.c", "hang.d", "core.e"):
            self.assertTrue(how[case].startswith("skipped: a probe process did not start its first case"), how)
        self.assertTrue(summary["stopped"].startswith("a probe process did not start its first case"), summary)
        self.assertEqual((where / "order.txt").read_text().split("\n"), ["core.a crash.b core.c", ""])

    def test_a_session_of_its_groups_alone(self):
        """`--groups`: the pass and the run take the manifest's cases of those groups alone; the summary names the groups and
        misses no case of another."""
        where = Path(tempfile.mkdtemp())
        probe = self.stand_in(where)
        self.assertEqual(diagnose.run(probe, where / "check", "c0ffee", "check", None, 60, [2]), 0)
        summary = json.loads((where / "check" / "diagnostics.json").read_text())
        self.assertEqual((summary["groups"], summary["cases"], summary["missing"]), ([2], 2, []))
        self.assertEqual(set(summary["states"]), {"hang.d", "core.e"})
        self.assertEqual((where / "order.txt").read_text().split("\n"), ["hang.d core.e", ""])

    def test_a_session_of_named_cases_alone(self):
        """`--cases`: the run takes the named cases alone, with no pass behind it; the summary names a case the manifest lacks and misses no other."""
        where = Path(tempfile.mkdtemp())
        probe = self.stand_in(where)
        self.assertEqual(diagnose.run(probe, where / "full", "c0ffee", "full", None, 60, None, ["core.e", "no.such"]), 0)
        summary = json.loads((where / "full" / "diagnostics.json").read_text())
        self.assertEqual((summary["cases"], summary["missing"], summary["unknown_cases"]), (1, [], ["no.such"]))
        self.assertEqual(set(summary["states"]), {"core.e"})

    def test_the_probe_reads_no_input(self):
        where = Path(tempfile.mkdtemp())
        diagnose.run(self.stand_in(where), where / "check", "c0ffee", "check", None, 60)
        self.assertEqual((where / "stdin.txt").read_text(), "/dev/null")

    def test_the_deadline_skips_the_rest(self):
        where = Path(tempfile.mkdtemp())
        diagnose.run(self.stand_in(where), where / "full", "c0ffee", "full", None, 0)
        summary = json.loads((where / "full" / "diagnostics.json").read_text())
        self.assertEqual(summary["written"], 5)
        self.assertTrue(all(s["how"].startswith("skipped") for s in summary["states"].values()))

    def test_no_manifest_still_ends_with_a_summary(self):
        where = Path(tempfile.mkdtemp())
        self.assertEqual(diagnose.run(where / "no-probe", where / "full", "c0ffee", "full", None, 60), 0)
        summary = json.loads((where / "full" / "diagnostics.json").read_text())
        self.assertTrue(summary["stopped"].startswith("no case manifest"))

    def test_a_process_that_fails_after_its_last_line_is_named(self):
        where = Path(tempfile.mkdtemp())
        probe = self.stand_in(where)
        text = probe.read_text() + "sys.exit(3)\n"
        probe.write_text(text)
        diagnose.run(probe, where / "check", "c0ffee", "check", None, 60)
        summary = json.loads((where / "check" / "diagnostics.json").read_text())
        self.assertTrue(summary["process_failures"])
        self.assertIn("exited 3", summary["process_failures"][0]["how"])

    def test_the_store_lays_out_the_directories(self):
        where = Path(tempfile.mkdtemp())
        probe = self.stand_in(where)
        diagnose.run(probe, where / "b200_check", "c0ffee", "check", None, 60)
        out = sample.build_diagnostics("@warpline//probes/record:b200_check", [where / "b200_check"], where / "sample")
        doc = json.loads((out / "sample.json").read_text())
        self.assertIn("b200_check/check-g1.jsonl", doc["parts"])
        self.assertEqual(json.loads((out / "recording.json").read_text())["card"], "stand-in")


class ReaderOverRuns(unittest.TestCase):
    def test_a_full_runs_lost_line_keeps_the_pass_observation(self):
        """The runner's own output: a pass that observed every case, then a full run past its deadline (every case written
        skipped): the reader keeps each pass line, the full run's loss named beside it."""
        where = Path(tempfile.mkdtemp())
        probe = Runner.stand_in(where)
        diagnose.run(probe, where / "check", "c0ffee", "check", None, 60)
        diagnose.run(probe, where / "full", "c0ffee", "full", where / "check", 0)
        text = diagnose.read([where / "check", where / "full"])
        line = next(x for x in text.splitlines() if x.startswith("core.a:"))
        self.assertIn("core.a: valid (quick)", line)
        self.assertIn("THE FULL RUN LOST IT: skipped", line)
        #: the directories in either order
        self.assertEqual(diagnose.read([where / "full", where / "check"]), text)


class Reader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        where = Path(tempfile.mkdtemp())
        (where / "full-g1.jsonl").write_bytes(FIXTURE.read_bytes())
        cls.text = diagnose.read([where])

    def test_the_comparison_table(self):
        row = next(line for line in self.text.splitlines() if line.split()[:2] == ["72", "8"])
        cells = row.split()
        self.assertEqual(cells[5], "66")                 # Full at N72 itself
        self.assertEqual(cells[6], "60")                 # M128's two chains (Columns at M128), beside
        self.assertEqual(cells[7], "70")                 # Full 8 columns wider, beside
        self.assertAlmostEqual(float(cells[8]), 1.0, 2)  # R = 2 x 33 / 66, at the same N
        self.assertEqual(cells[10], "11")                # the issuer's floor at the depth: the least of one chain (12) and two (11)
        self.assertNotIn("ISSUE-BOUND", row)

    def test_every_flag_is_kept(self):
        for flag in ("omitted", "check failed", "throttled", "crashed", "skipped"):
            self.assertIn(flag, self.text)
        self.assertIn("g5.tile.16k.s2: INVALID", self.text)

    def test_a_line_of_observations_is_judged_by_the_reader(self):
        lines = {line.split(":")[0]: line for line in self.text.splitlines() if line.startswith("g")}
        ld = lines["g2.ld.16x256b.w4.b8"]
        self.assertIn(": INVALID", ld)
        for flag in ("check failed: 2 of 10 words loaded", "1 waits gave up; its launches stopped", "throttled: the card ran at 1380",
                     "light load"):
            self.assertIn(flag, ld)
        self.assertIn("g1.m128.columns.n72.d8: valid", self.text)
        #: the intra's and the observer's groups read as any other: their series and checks
        self.assertIn("g7.group.wide.both.f2: valid", self.text)
        self.assertIn("g8.shfl.bfly.cp.async.cg.16.scattered.l2.t4: valid", self.text)
        #: the producer's group: a line of observations judged, a store that lost words invalid
        self.assertIn("g9.fed.stream.n256.d3.l2: valid", self.text)
        self.assertIn("g9.store.direct.w4: INVALID", self.text)

    def test_the_readers_flags(self):
        lines = {line.split(":")[0]: line for line in self.text.splitlines() if line.startswith("g")}
        self.assertIn("READER: issue-bound", lines["g1.m128.ts.n16.d8"])         # 15 < 1.5 x 12
        self.assertIn("unsaturated: depth 16 is 9% faster", lines["g1.m64.halves.n72.d8"])
        self.assertIn("unsaturated: still 9% faster than depth 8 at the deepest", lines["g1.m64.halves.n72.d16"])
        self.assertNotIn("READER", lines["g1.m64.fixed.n8.d8"])
        self.assertNotIn("READER", lines["g1.m64.halves.n8.d8"])                  # the floor's own: exempt
        self.assertIn("READER: issue-bound", lines["g1.m128.ts.n8.d8"])           # N8 but no floor: 11.5 < 1.5 x 11


class ReaderTakes(unittest.TestCase):
    """The tables, R, the issuer's floor and the reader's flags take cycles from valid full-run lines alone: a line judged
    invalid, the pass's quick line kept over a full run's loss, or a throttled one is `-` and why, never a number."""

    @staticmethod
    def read(change: dict[str, dict]) -> dict[str, str]:
        where = Path(tempfile.mkdtemp())
        with (where / "full-g1.jsonl").open("w") as f:
            for text in FIXTURE.read_text().splitlines():
                x = json.loads(text)
                f.write(json.dumps({**x, **change.get(x["case"], {})}) + "\n")
        text = diagnose.read([where])
        rows = {tuple(line.split()[:2]): line.split() for line in text.splitlines() if line[:4].strip().isdigit()}
        return {"text": text, "72 8": rows[("72", "8")], "lines": {line.split(":")[0]: line for line in text.splitlines()
                                                                   if line.startswith("g")}}

    def test_an_invalid_halves_and_a_quick_full_give_no_R(self):
        wrong = {"valid": False, "flags": ["check failed: 5 of 10 words of D after the tags' launch differ"]}
        got = self.read({"g1.m64.halves.n72.d8": wrong, "g1.m128.full.n72.d8": {"quick": True}})
        cells = got["72 8"]
        self.assertEqual(cells[4], "-i")                 # Halves: invalid
        self.assertEqual(cells[5], "-q")                 # Full: the pass's line
        self.assertEqual(cells[8], "-iq")                # R: neither taken
        self.assertEqual(cells[9], "-iq")
        self.assertEqual(cells[11], "-")                 # no share of a Full not taken
        self.assertEqual(cells[2], "64")                 # the taken cells stand
        self.assertIn("i invalid, q quick, t throttled", got["text"])
        self.assertIn("g1.m64.halves.n72.d8: INVALID", got["text"])  # the line itself, listed whole

    def test_a_throttled_line_is_not_taken(self):
        throttled = {"valid": True, "flags": ["throttled: the card ran at 1380 MHz under a lock of 1500"]}
        cells = self.read({"g1.m128.full.n72.d8": throttled})["72 8"]
        self.assertEqual((cells[5], cells[8]), ("-t", "-t"))

    def test_the_floor_and_the_flags_take_valid_full_lines(self):
        #: the two-chain floor case (11) invalid: X is the one-chain's (12); the floor's own line, invalid, is neither
        #: flagged nor compared, and a quick line gets no issue-bound
        got = self.read({"g1.m64.halves.n8.d8": {"valid": False, "flags": ["check failed"]},
                         "g1.m128.ts.n16.d8": {"quick": True}})
        self.assertEqual(got["72 8"][10], "12")
        self.assertNotIn("READER", got["lines"]["g1.m128.ts.n16.d8"])
        self.assertIn("READER: issue-bound", got["lines"]["g1.m128.ts.n8.d8"])  # 11.5 < 1.5 x 12, still


if __name__ == "__main__":
    unittest.main()


#: THE PROFILED PASS'S STAND-INS: a probe that writes a profiled case's line (and dies at `crash.*`), and a run layer whose `run`
#: makes its directory, runs the task, records its profile specs and its CUDA_HOME, and lays out the saved export's two pages
PROFILED_PROBE = textwrap.dedent('''\
    #!{python}
    import json, sys
    out, case = sys.argv[2], sys.argv[-1]
    print("case " + case, file=sys.stderr, flush=True)
    assert "--profiled" in sys.argv
    if case.startswith("crash"):
        sys.exit(134)
    with open(out, "a") as f:
        f.write(json.dumps({{"case": case, "group": 8, "tier": "core", "device": "stand-in", "params": {{}}, "quick": False,
                             "profiled": True, "checks": [{{"what": "word", "checked": 1, "wrong": 0}}], "waits_gave_up": 0,
                             "stopped": False, "series": {{}}, "clock": {{"card_mhz": 1500.0, "counter_ghz": [1.5], "locked_mhz": 1500}}}}) + "\\n")
    ''')
STAND_IN_RUN = textwrap.dedent('''\
    #!{python}
    import json, os, shutil, subprocess, sys
    args = sys.argv[1:]
    assert args[0] == "run"
    cut = args.index("--")
    head, task = args[:cut], args[cut + 1:]
    out = head[head.index("-o") + 1]
    os.makedirs(out)
    specs = [head[i + 1] for i, a in enumerate(head) if a == "--profile"]
    done = subprocess.run(task)
    with open("{log}", "a") as f:
        f.write(json.dumps({{"out": os.path.basename(out), "specs": specs, "cuda_home": os.environ.get("CUDA_HOME"),
                             "code": done.returncode}}) + "\\n")
    if done.returncode:
        sys.exit(2)
    pages = "{pages}"
    for name in ("details.csv", "source.0.csv"):
        shutil.copy(os.path.join(pages, name), os.path.join(out, name))
    ''')


class Profiled(unittest.TestCase):
    CASE = "g8.shfl.bfly.cp.async.cg.16.scattered.l2.t4"

    def test_each_case_is_a_run_of_its_own_and_a_lost_one_costs_itself(self):
        where = Path(tempfile.mkdtemp())
        probe, run = where / "probe.py", where / "warpline"
        probe.write_text(PROFILED_PROBE.format(python=sys.executable))
        run.write_text(STAND_IN_RUN.format(python=sys.executable, log=where / "runs.jsonl", pages=PROFILED / self.CASE))
        for f in (probe, run):
            f.chmod(f.stat().st_mode | stat.S_IEXEC)
        specs = ["SourceCounters,clock-control=none,cache-control=none", "dram__bytes_read.sum"]
        home = where / "ncu"
        home.mkdir()
        self.assertEqual(diagnose.run_profile(probe, where / "b200_profile", "c0ffee", ["core.a", "crash.b", "core.c"], run, home,
                                              specs, 600), 0)
        summary = json.loads((where / "b200_profile" / "diagnostics.json").read_text())
        self.assertEqual((summary["phase"], summary["written"], summary["profile"]), ("profile", 2, specs))
        self.assertEqual(summary["states"]["core.a"], {"dir": "core.a"})
        self.assertTrue(summary["states"]["crash.b"]["how"].startswith("crashed"), summary["states"]["crash.b"])
        runs = [json.loads(x) for x in (where / "runs.jsonl").read_text().splitlines()]
        self.assertEqual([r["out"] for r in runs], ["core.a", "crash.b", "core.c"])
        self.assertTrue(all(r["specs"] == specs and r["cuda_home"] == str(home) for r in runs), runs)
        line = diagnose.lines(where / "b200_profile" / "core.c" / "case.jsonl")
        self.assertTrue(line and line[0]["profiled"])
        #: the store lays the runs' directories out beneath the pass's
        out = sample.build_diagnostics("@warpline//probes/record:b200_profile", [where / "b200_profile"], where / "sample")
        self.assertIn("b200_profile/core.a/details.csv", json.loads((out / "sample.json").read_text())["parts"])

    def test_the_reader_reads_the_saved_export(self):
        text = diagnose.read_profile([PROFILED])
        self.assertIn(f"{self.CASE}: valid", text)
        self.assertIn("g9.store.direct.w4: LOST (crashed", text)
        self.assertIn("DRAM bytes read 1.835e+06", text)
        self.assertIn("no eligible % 73.1", text)
        traffic = [x for x in text.splitlines() if "LDGSTS.E.BYPASS.128" in x]
        self.assertEqual(len(traffic), 8)
        #: executed, lanes, tag requests and their count a warp instruction, wavefronts, the theoretical sectors and their excess
        self.assertEqual(traffic[0].split()[2:10], ["355200", "11366400", "11366400", "32", "1420800", "0", "11366400", "5683200"])
        self.assertIn("observer", text)
        self.assertIn("long_sb", text)

    def test_the_profiled_set_is_the_manifests(self):
        """Every case `b200_profile` names is a case the program runs."""
        text = RECORD_BUILD.read_text()
        block = text[text.index('name = "b200_profile"'):]
        block = block[block.index("cases = [") + len("cases = ["):block.index("]")]
        named = [c.strip().strip('",') for c in block.split("\n") if c.strip()]
        out = Path(tempfile.mkdtemp()) / "cases.json"
        subprocess.run([str(PROBE), "--cases", str(out)], check=True)
        cases = {c["case"]: c for c in json.loads(out.read_text())["cases"]}
        self.assertTrue(named)
        for case in named:
            self.assertTrue(cases.get(case, {}).get("supported"), case)
