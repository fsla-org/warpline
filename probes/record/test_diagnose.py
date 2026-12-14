"""THE DIAGNOSTICS BEFORE A CARD (docs/specs/probes/diagnostics.md), no GPU: the sm_100a program's case manifest (`--cases`) holds every
case once, each dispatch once, every group's core cases, and every unsupported shape beside the legal one run in its place;
the runner, rehearsed on a stand-in probe, runs the pass and the run in their order, keeps a line for every case (a crash, a
timeout and the deadline each written, the cases after a crash run in a new process) and sums them up; the reader turns a
result's lines (`fixtures/diagnostics.jsonl`) into its tables, every flag kept.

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

    def test_an_unsupported_shape_names_the_case_run_beside_it(self):
        unsupported = [c for c in self.cases if not c["supported"]]
        self.assertTrue(unsupported)
        for c in unsupported:
            self.assertTrue(c["about"].startswith("unsupported:"), c["case"])
            instead = c["about"].split("; ")[-1].split(" is run beside it")[0]
            prefix = instead.split("*")[0].split(" at ")[0]
            self.assertTrue(any(i.startswith(prefix) for i in self.ids), (c["case"], instead))

    def test_the_comparison_is_whole(self):
        """Group 1: every width, depth and placement of M64 has its M128 reference (the width itself, or the nearest legal)."""
        for n in (40, 64, 72):
            for depth in (4, 8, 16, 32):
                for mode in ("fixed", "columns", "halves"):
                    self.assertIn(f"g1.m64.{mode}.n{n}.d{depth}", self.ids)
                self.assertIn(f"g1.m128.full.n{n if n % 16 == 0 else n + 8}.d{depth}", self.ids)

    def test_no_illegal_shape_runs(self):
        """kind::f16 with A in tensor memory at M128 takes N a multiple of 16: no such case is supported otherwise."""
        for c in self.cases:
            p = c["params"]
            if c["supported"] and p.get("m") == 128 and p.get("a") == "tmem" and p.get("dtype") == "bf16.f32":
                self.assertEqual(p["n"] % 16, 0, c["case"])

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
                                 "quick": quick, "valid": True, "checks": ["exact: 1 word"], "flags": [], "series": {{}},
                                 "clock": {{"card_mhz": 1500.0, "counter_ghz": [1.5], "locked_mhz": 1500}}}}) + "\\n")
    ''')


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
        flags = {f["case"]: f["flags"][0] for f in summary["flagged"]}
        self.assertTrue(flags["crash.b"].startswith("crashed"), flags)
        self.assertTrue(flags["hang.d"].startswith("timed out"), flags)
        self.assertEqual(summary["valid"], 3)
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
        self.assertTrue(lines[0]["flags"][0].startswith("not run: the correctness pass lost it"))

    def test_the_deadline_skips_the_rest(self):
        where = Path(tempfile.mkdtemp())
        diagnose.run(self.stand_in(where), where / "full", "c0ffee", "full", None, 0)
        summary = json.loads((where / "full" / "diagnostics.json").read_text())
        self.assertEqual(summary["written"], 5)
        self.assertTrue(all(f["flags"][0].startswith("skipped") for f in summary["flagged"]))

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
        self.assertEqual(cells[5], "80")                 # M128's nearest legal width
        self.assertAlmostEqual(float(cells[7]), 1.0, 2)  # R = 2 x 33 / 66

    def test_every_flag_is_kept(self):
        for flag in ("unsupported", "check failed", "throttled", "crashed", "skipped"):
            self.assertIn(flag, self.text)
        self.assertIn("g5.tile.16k.s2: INVALID", self.text)


if __name__ == "__main__":
    unittest.main()
