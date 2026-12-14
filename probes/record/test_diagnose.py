"""THE DIAGNOSTICS BEFORE A CARD (docs/specs/probes/diagnostics.md), no GPU: the sm_100a program's case manifest (`--cases`) holds every
case once, each dispatch once, every group's core cases, the hand-off's widths run (M128 at N8, N40 and N72 isolated, their
neighbour beside), the issuer's floor, and every omitted item listed with its reason; the runner, rehearsed on a stand-in
probe, runs the pass (its isolated cases first, each a process) and the run in their order, keeps a line for every case (a
crash, a timeout and the deadline each written, the cases after a crash run in a new process) and sums them up; the reader
turns a result's lines (`fixtures/diagnostics.jsonl`: lines of observations, and lines before them that state their own
verdicts, read as they are) into its tables, R at the same N beside M128's two chains, every line judged (a failed check, a
wait that gave up, a throttled clock, a light load) and its own flags added.

Arguments: the sm_100a program (`//probes:sm100a`), the reader's fixture."""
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
        self.assertEqual({c["group"] for c in self.cases if c["tier"] == "core"}, {1, 2, 3, 4, 5})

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
            p = c["params"]
            f16_n = int(p["f16"].split("n")[1].split("k")[0]) if "f16" in p else None
            restricted = (p.get("m") == 128 and p.get("dtype") == "bf16.f32" and p.get("burst") != 0 and p.get("n", 16) % 16) or \
                         (f16_n is not None and f16_n % 16 and p.get("schedule") != "i8_alone")
            self.assertEqual(bool(c["isolated"]), bool(restricted), c["case"])
            if restricted:
                self.assertTrue(c["supported"], c["case"])
        for id_ in ("g1.m128.ts.n8.d8", "g1.burst.m128.n72.b8", "g3.mixed.interleaved", "g1.m128.full.n80.d8", "g1.burst.m128.n80.b8",
                    "g3.mixed.n80.interleaved"):
            self.assertIn(id_, self.ids)

    def test_a_case_says_what_it_measures_and_its_time(self):
        for c in self.cases:
            self.assertTrue(c["about"], c["case"])
            if c["supported"]:
                self.assertGreater(c["seconds"], 0, c["case"])


#: A STAND-IN PROBE: its manifest four cases; `--diagnose` writes a line a case, but dies at `crash.*` and hangs at `hang.*`
STAND_IN = textwrap.dedent('''\
    #!{python}
    import json, sys, time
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
    for case in [a for a in sys.argv[4:] if a != "--quick"]:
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

    def stand_in(self, where: Path) -> Path:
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
        where = Path(tempfile.mkdtemp())
        probe = self.stand_in(where)
        check = where / "check"
        check.mkdir()
        (check / "check-g1.jsonl").write_text(json.dumps({"case": "crash.b", "flags": ["crashed: the process exited 139"]}) + "\n")
        full = where / "full"
        diagnose.run(probe, full, "c0ffee", "full", check, 75)
        lines = [x for p in full.glob("*.jsonl") for x in diagnose.lines(p) if x["case"] == "crash.b"]
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0]["how"].startswith("not run: the correctness pass lost it"))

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
        out = sample.build_diagnostics("@warpline//probes/record:b200_diagnostics", [where / "b200_check"], where / "sample")
        doc = json.loads((out / "sample.json").read_text())
        self.assertIn("b200_check/check-g1.jsonl", doc["parts"])
        self.assertEqual(json.loads((out / "recording.json").read_text())["card"], "stand-in")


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

    def test_the_readers_flags(self):
        lines = {line.split(":")[0]: line for line in self.text.splitlines() if line.startswith("g")}
        self.assertIn("READER: issue-bound", lines["g1.m128.ts.n16.d8"])         # 15 < 1.5 x 12
        self.assertIn("unsaturated: depth 16 is 9% faster", lines["g1.m64.halves.n72.d8"])
        self.assertIn("unsaturated: still 9% faster than depth 8 at the deepest", lines["g1.m64.halves.n72.d16"])
        self.assertNotIn("READER", lines["g1.m64.fixed.n8.d8"])
        self.assertNotIn("READER", lines["g1.m64.halves.n8.d8"])                  # the floor's own: exempt
        self.assertIn("READER: issue-bound", lines["g1.m128.ts.n8.d8"])           # N8 but no floor: 11.5 < 1.5 x 11


if __name__ == "__main__":
    unittest.main()
