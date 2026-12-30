"""THE RUN'S FLOOR (docs/specs/floor/floor.md#the-runs-floor): what one launch executed (its source page, its counters), priced at a
card's best rates as a run manifest's `floor` part (`run-manifest --rates`), and compared with a measured time (`floor --run`). The
profile is the checker's usage fixture (`tests/checker/fixtures/usage/`: its source page, line listing, marked source and a details
page of the counters), the rates a synthetic card's and the H100's (the shipped card, and `tests/run_floor/h100-issue-rows.card.json`,
the shipped card with the issue rows its probes' recording measured), a real cut of an H100 session's page
(`tests/checker/fixtures/usage_real/`, placed in four neutral regions), and a real sm_100a kernel's listing whose tensor steps'
instruction descriptor is one of two constants chosen at run time (`tests/checker/fixtures/descriptor_listing/`). A KERNEL'S TIME against it is a timing session's output
(`tests/run_floor/timing/`: synthetic data in fsla-devtools' `device_session` sample format) and the
run's floor a real session's (`tests/run_floor/session/`: a priced session's run manifest, its floor part alone, on the H100);
a priced session's summary is a stub run's (`tests/run_stub.py`). No GPU."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_run import Run, STUB, call
from warpline import facts, floor, manifest, session
from warpline.checker import ncu, tcgen05, usage as usage_mod

HERE = Path(__file__).parent
USAGE = HERE / "checker" / "fixtures" / "usage"
REAL = HERE / "checker" / "fixtures" / "usage_real"
#: a real sm_100a kernel's listing (`<address> <instruction>` a line): eight TS kind::f16 steps whose descriptor a USEL chooses
#: at run time between two constants, 0x04130490 (m64n72k16) and 0x08130490 (m128n72k16), bf16.f32, B MN-major
SELECTED = HERE / "checker" / "fixtures" / "descriptor_listing" / "selected.txt"
ISSUE_ROWS = HERE / "run_floor" / "h100-issue-rows.card.json"
#: a timing session's output (its sample directory) and a priced session's directory, cut from real ones
TIMING = HERE / "run_floor" / "timing"
SESSION = HERE / "run_floor" / "session"
PLACE = "sample::usage_kernel(Params)"
#: the tests' card: an SM's own streams a cycle an SM, the device's a nanosecond (its 4 SMs at once: a launch on 2 of them
#: reads at half the rate, the pricing primitive's)
CARD = {"format": "warpline-rates/2", "device": "test card", "sms": 4, "source": {"kind": "spec", "from": "the tests' card"},
        "rows": [{"stream": "issue", "rate": 4}, {"stream": "issue.integer_address", "rate": 1},
                 {"stream": "shared.read", "rate": 128}, {"stream": "shared.write", "rate": 128},
                 {"stream": "l2.shared", "footprint": 131072, "rate": 512}, {"stream": "hbm.read", "rate": 256},
                 {"stream": "hbm.write", "rate": 256},
                 {"stream": "tensor", "shape": "m64n64k16", "dtype": "bf16.f32", "rate": 0.125}],
        "costs": [{"cost": "shared.port", "op": "cp.async.cg", "cycles": 1.0}]}


class Written(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def card(self, rows=None) -> str:
        path = self.tmp / "card.json"
        path.write_text(json.dumps(CARD if rows is None else {**CARD, "rows": rows}))
        return str(path)

    def written(self, *extra, details=True, lines=True, rates=None, expect=0):
        out = self.tmp / "run.manifest.json"
        argv = ["run-manifest", "--profile", str(USAGE / "source.csv"), "--place", PLACE, "-o", str(out),
                "--rates", rates or self.card(), *extra]
        argv += ["--profile", str(USAGE / "details.csv")] if details else []
        argv += ["--lines", str(USAGE / "kernel.lines"), "--source-root", str(USAGE)] if lines else []
        code, _, err = call(argv)
        self.assertEqual(code, expect, err)
        return (manifest.loads(out.read_text()), out) if code == 0 else err


class Part(Written):
    def test_the_launch_is_priced_at_the_runs_clock_over_its_grids_sms(self):
        made, path = self.written("--unit", "window=2")
        self.assertEqual(json.loads(path.read_text())["format"], "warpline-run-manifest/2")
        part = made.places[0].figures["floor"]
        #: the profile's clock (1.5e9 cycles a second) and grid (2 CTAs: 2 SMs of the card's 4)
        self.assertEqual((part["clock_ghz"], part["sms"]), (1.5, 2))
        #: the launch's counters in place of the page's: the HBM's bytes exist there alone
        self.assertEqual(part["usage"]["hbm"], {"read": 65536, "write": 8192})
        self.assertEqual(part["usage"]["l2"], {"bytes": 1600 * 32})
        #: the counter of shared writes counts the store's wavefronts, never the async copy's landing: its bytes are the
        #: page's, its threads times its access, at the card's shared-memory port (32768 bytes, a cycle a 128, over 2 SMs)
        self.assertEqual(part["usage"]["shared"], {"read": 128 * 128, "write": 64 * 128})
        self.assertEqual(part["usage"]["shared_port"], {"cp.async.cg": 2048 * 16})
        self.assertEqual(part["sources"], {"issue": "sm__inst_executed.sum", "tensor": "page",
                                           "shared": "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum, "
                                                     "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
                                           "shared_port": "page", "l2": "lts__t_sectors_srcunit_tex.sum",
                                           "hbm": "dram__bytes_read.sum, dram__bytes_write.sum"})
        self.assertEqual(part["page"], {"instructions": 960, "retries": 0, "copies": {"wavefronts": 256, "ideal": 256}})
        streams = part["streams"]
        #: every instruction at the cap (the counter's 960 over 2 SMs at 4 a cycle), the integer class at its own row (128 over
        #: 2 at 1)
        self.assertEqual(streams["issue"]["cycles"], 120)
        self.assertEqual(streams["issue.integer_address"]["cycles"], 64)
        self.assertEqual(streams["shared.write"]["cycles"], 32)
        self.assertEqual(streams["shared.port cp.async.cg"]["cycles"], 128)
        #: HBM's read: 65536 bytes at 128 a nanosecond (2 SMs of 4), 768 cycles at 1.5 GHz; the tensor pipe binds: 256 MMAs over 2
        #: SMs at 0.125
        self.assertEqual(streams["hbm.read"]["cycles"], 768)
        self.assertEqual((part["cycles"], part["binding"]), (1024, "tensor m64n64k16 bf16.f32"))
        self.assertEqual(part["per"]["window"]["instructions"], 480)
        self.assertEqual(part["per"]["window"]["issue"]["global"], 96)
        self.assertEqual(part["regions"]["fold"]["binding"], "tensor m64n64k16 bf16.f32")
        self.assertEqual(part["regions"]["load"]["usage"]["issue"], {"global": 128})
        self.assertNotIn("kinds", part["usage"])
        said = "\n".join(made.said)
        self.assertIn("the launch's issue, shared, l2, hbm from its counters", said)
        self.assertIn("the hardware's count, sm__inst_executed.sum 960; its source page counted 960 (+0.0%), 0 of them", said)
        self.assertIn("landings are shared_port bytes (cp.async.cg 32768)", said)
        self.assertIn("no issue row of its own for control, float, global, other, shared_load, shared_store, shuffle", said)
        self.assertNotIn("asked", said)
        #: a field each number, the binding rows notes
        fields = manifest.fields(made.places[0])
        self.assertEqual(fields["floor/streams/issue/cycles"], 120)
        self.assertNotIn("floor/binding", fields)
        self.assertNotIn("floor/sources/issue", fields)

    def test_what_the_profile_did_not_measure_is_asked_and_said(self):
        err = self.written(details=False, expect=2)
        self.assertIn("priced at the run's SM clock", err)
        made, _ = self.written("--clock", "2.0", "--grid", "8", details=False, lines=False)
        part = made.places[0].figures["floor"]
        self.assertEqual((part["clock_ghz"], part["sms"]), (2.0, 4))
        self.assertNotIn("hbm", part["usage"])
        self.assertNotIn("regions", part)
        said = "\n".join(made.said)
        self.assertIn("priced at the SM clock asked, 2 GHz", said)
        self.assertIn("4 SMs of test card's 4 (the grid asked, 8 CTAs)", said)
        self.assertIn("every stream from its source page's instructions; no HBM bytes", said)
        code, _, err = call(["run-manifest", "--profile", str(USAGE / "source.csv"), "--place", PLACE, "--unit", "w=1"])
        self.assertEqual(code, 2)
        self.assertIn("give --rates", err)

    def test_a_kind_no_row_prices_is_left_out_and_said(self):
        rows = [r for r in CARD["rows"] if r["stream"] != "tensor"]
        made, _ = self.written(rates=self.card(rows))
        part = made.places[0].figures["floor"]
        self.assertNotIn("tensor m64n64k16 bf16.f32", part["streams"])
        self.assertEqual(part["binding"], "hbm.read")
        self.assertIn("tensor/m64n64k16.bf16.f32 is priced by no row of test card's", "\n".join(made.said))

    def test_an_earlier_run_manifest_is_read_as_its_equal_and_holds_no_floor(self):
        made, path = self.written()
        doc = json.loads(path.read_text())
        old = json.loads(json.dumps({**doc, "format": "warpline-run-manifest/1"}))
        with self.assertRaisesRegex(manifest.ManifestError, "has no run's floor"):
            manifest.loads(json.dumps(old))
        del old["places"][0]["figures"]["floor"]
        self.assertEqual(manifest.loads(json.dumps(old)).format, manifest.RUN_FORMAT)
        doc["places"][0]["figures"]["floor"]["binding"] = 3
        with self.assertRaisesRegex(manifest.ManifestError, "floor/binding is a name"):
            manifest.loads(json.dumps(doc))


class Issue(unittest.TestCase):
    """THE LAUNCH'S ISSUE, a measured lower bound: the hardware's count of every instruction where the profile collected it, the
    classes the page's with a wait's retries left out and held under that count."""

    KERNEL = {"issue": {"integer_address": 600, "control": 300, "other": 100}, "tensor": {}, "shared": {"read": 0, "write": 0},
              "page": {"instructions": 1400, "retries": 400, "copies": {"wavefronts": 0, "ideal": 0}}}
    COUNTERS = {"sm__cycles_elapsed.avg.per_second": 1e9, "launch__grid_size": 4}

    def floor(self, **counters):
        return floor.run_floor(self.KERNEL, None, {**self.COUNTERS, **counters}, facts.load_rates(json.dumps(CARD)))

    def test_the_hardwares_count_holds_the_cap_and_the_classes_stay_under_it(self):
        #: the hardware ran 1100: the page's 1000 outside its retries, and 100 the classes do not hold (its own retries)
        part, said = self.floor(**{"sm__inst_executed.sum": 1100})
        self.assertEqual(part["usage"]["issue"], {"integer_address": 600, "control": 300, "other": 100, floor.UNCLASSED: 100})
        self.assertEqual(part["sources"]["issue"], "sm__inst_executed.sum")
        self.assertEqual(part["streams"]["issue"]["cycles"], 1100 / 4 / 4)
        self.assertIn("its source page counted 1400 (+27.3%), 400 of them a wait's retries", "\n".join(said))
        self.assertIn("the 100 of the hardware's count no class holds are held by the front end's cap alone", "\n".join(said))
        self.assertNotIn("unclassed", "\n".join(s for s in said if "no issue row of its own" in s))
        #: the hardware ran 900: the page's other instructions still count 100 over it, taken off each class
        part, said = self.floor(**{"sm__inst_executed.sum": 900})
        self.assertEqual(part["usage"]["issue"], {"integer_address": 500, "control": 200, "other": 0, floor.UNCLASSED: 200})
        self.assertEqual(part["streams"]["issue.integer_address"]["cycles"], 500 / 4)
        self.assertIn("less the 100 the rest still counts over the hardware's", "\n".join(said))

    def test_with_no_count_the_page_s_classes_its_retries_counted_none(self):
        part, said = self.floor()
        self.assertEqual(part["usage"]["issue"], self.KERNEL["issue"])
        self.assertEqual(part["sources"]["issue"], "page")
        self.assertIn("its 400 waits' retries counted none", "\n".join(said))


class BlackwellSteps(unittest.TestCase):
    """A Blackwell tensor step's usage keyed off its instruction descriptor with the situation it states (where its A comes
    from), priced at the matching points of its tensor row; one no row prices (a situation the row holds no point of, an
    unkeyed step) named unpriced, its warp instructions at the front end's cap all the same."""

    ROWS = [{"stream": "issue", "rate": 4},
            {"stream": "tensor", "shape": "m128n64k16", "dtype": "bf16.f32", "points": [{"a_tmem": True, "rate": 0.03125}]}]
    KERNEL = {"issue": {}, "tensor": {"m128n64k16.bf16.f32@a_tmem=true": 64, "m128n64k16.bf16.f32@a_tmem=false": 16,
                                      "UTCHMMA": 48},
              "shared": {"read": 0, "write": 0}, "page": {"instructions": 128, "retries": 0, "copies": {"wavefronts": 0, "ideal": 0}}}

    def test_a_keyed_step_at_its_situation_and_the_rest_named_and_issued(self):
        card = {**CARD, "rows": self.ROWS}
        part, said = floor.run_floor(self.KERNEL, None, {"sm__cycles_elapsed.avg.per_second": 1e9, "launch__grid_size": 4},
                                     facts.load_rates(json.dumps(card)))
        self.assertEqual(floor.tensor_key("m128n64k16.bf16.f32@a_tmem=true"), (("m128n64k16", "bf16.f32"), (("a_tmem", True),)))
        #: the TS steps at their row: 64 a 4 SMs at 1/32 a cycle; every step's warp instruction at the cap: 128 over 4 SMs at 4
        self.assertEqual(part["streams"]["tensor m128n64k16 bf16.f32"]["cycles"], 64 / 4 * 32)
        self.assertEqual(part["streams"]["issue"]["cycles"], 128 / 4 / 4)
        text = "\n".join(said)
        for path in ("tensor/m128n64k16.bf16.f32@a_tmem=false", "tensor/UTCHMMA"):
            self.assertIn(f"{path} is priced by no row of test card's: left out of the floor, its warp instructions counted at "
                          f"the front end's cap (issue)", text)


class SelectedSteps(unittest.TestCase):
    """A STEP WHOSE DESCRIPTOR IS A SET OF CONSTANTS (the real listing's eight UTCHMMA, M64 or M128 at N72 chosen by a USEL): keyed
    by the set, priced at the cheapest of its members' rows once the card holds a row of each (a lower bound whichever ran), the
    ambiguity named; a set one of whose members no row prices stays unpriced and named, its warp instructions at the cap."""

    SET = "m128n72k16.bf16.f32|m64n72k16.bf16.f32@a_tmem=true"
    COUNTERS = {"sm__cycles_elapsed.avg.per_second": 1e9, "launch__grid_size": 4}

    def kernel(self) -> dict:
        lines = [line.partition(" ") for line in SELECTED.read_text().splitlines()]
        rows = [ncu.SourceRow(int(a, 16), text, 2, "", 0, 0, 0, {}) for a, _, text in lines]
        return usage_mod.usage_of(rows, False, frozenset(), usage_mod.blackwell_steps(rows))

    def card(self, m64: float | None, m128: float | None):
        rows = [{"stream": "issue", "rate": 4}, {"stream": "tensor", "shape": "m16n8k16", "dtype": "bf16.f32", "rate": 0.5}]
        rows += [{"stream": "tensor", "shape": f"m{m}n72k16", "dtype": "bf16.f32",
                  "points": [{"a_tmem": True, "chain": c, "rate": r} for c in (True, False)]}
                 for m, r in ((64, m64), (128, m128)) if r is not None]
        return facts.load_rates(json.dumps({**CARD, "rows": rows}))

    def test_the_checker_and_the_floor_join_a_set_alike(self):
        self.assertEqual(tcgen05.SET, floor.TENSOR_SET)
        self.assertEqual([m for m, _ in floor.tensor_keys(self.SET)], ["m128n72k16.bf16.f32", "m64n72k16.bf16.f32"])
        self.assertEqual(floor.tensor_keys(self.SET)[1][1], (("m64n72k16", "bf16.f32"), (("a_tmem", True),)))

    def test_its_eight_steps_are_priced_at_the_cheapest_member_once_the_card_holds_both(self):
        kernel = self.kernel()
        self.assertEqual(kernel["tensor"][self.SET], 16)
        part, said = floor.run_floor(kernel, None, self.COUNTERS, self.card(m64=1 / 32, m128=1 / 40))
        text = "\n".join(said)
        #: 16 steps over 4 SMs at M64's 32 cycles a step, the cheaper; no row of M128 prices them
        self.assertEqual(part["streams"]["tensor m64n72k16 bf16.f32"]["cycles"], 16 / 4 * 32)
        self.assertNotIn("tensor m128n72k16 bf16.f32", part["streams"])
        self.assertNotIn(f"tensor/{self.SET} is priced by no row", text)
        self.assertIn(f"tensor/{self.SET}: its steps' instruction descriptor is one of 2 constants chosen at run time, each a "
                      f"shape: priced at the cheapest of their rows, m64n72k16.bf16.f32's", text)
        #: the cheaper member is the card's: M128 where it is the faster
        part, said = floor.run_floor(kernel, None, self.COUNTERS, self.card(m64=1 / 40, m128=1 / 36))
        self.assertEqual(part["streams"]["tensor m128n72k16 bf16.f32"]["cycles"], 16 / 4 * 36)
        self.assertIn("priced at the cheapest of their rows, m128n72k16.bf16.f32's", "\n".join(said))

    def test_a_set_a_member_of_which_no_row_prices_stays_unpriced_and_named(self):
        kernel = self.kernel()
        for card, missing in ((self.card(m64=None, m128=1 / 36), "m64n72k16.bf16.f32"), (CARD_OF_NONE, None)):
            part, said = floor.run_floor(kernel, None, self.COUNTERS, card)
            text = "\n".join(said)
            self.assertFalse(any("n72k16" in row for row in part["streams"]))
            self.assertIn(f"tensor/{self.SET} is priced by no row of test card's (no row prices its "
                          f"{missing or 'm128n72k16.bf16.f32, m64n72k16.bf16.f32'}: a set is priced only where a row prices "
                          f"each of its members): left out of the floor, its warp instructions counted at the front end's cap "
                          f"(issue)", text)
            #: every step's warp instruction at the cap all the same, beside every other instruction: 4 SMs at 4 a cycle
            issued = sum(kernel["issue"].values()) + sum(kernel["tensor"].values())
            self.assertEqual(part["streams"]["issue"]["cycles"], issued / 4 / 4)


#: a card with no tensor row of N72
CARD_OF_NONE = facts.load_rates(json.dumps({**CARD, "rows": [{"stream": "issue", "rate": 4}]}))


class RealCut(Written):
    """A real cut of an H100 session (`tests/checker/fixtures/usage_real/`): the regions sum to the launch on every stream both
    price from the page, and where the launch reads a counter instead no region claims more of it than the launch."""

    def test_the_regions_sum_to_the_launch(self):
        out = self.tmp / "real.run.manifest.json"
        code, _, err = call(["run-manifest", "--profile", str(REAL / "source.csv"), "--profile", str(REAL / "details.csv"),
                             "--place", "sample::carry_kernel(Args)", "--launch", "0", "--lines", str(REAL / "kernel.lines"),
                             "--source-root", str(REAL), "--rates", "h100-80gb-hbm3", "-o", str(out)])
        self.assertEqual(code, 0, err)
        part = manifest.loads(out.read_text()).places[0].figures["floor"]
        regions = [r["usage"] for r in part["regions"].values()]

        def summed(path: str) -> float:
            kind, _, key = path.partition("/")
            return sum(r.get(kind, {}).get(key, 0) for r in regions)
        paged = [k for k, v in part["sources"].items() if v == "page"]
        self.assertEqual(sorted(paged), ["shared_port", "tensor"])
        for kind in paged:
            for key, amount in part["usage"][kind].items():
                self.assertEqual(summed(f"{kind}/{key}"), amount, f"{kind}/{key}")
        self.assertGreater(part["usage"]["shared_port"]["cp.async.cg"], 0)
        #: the launch's shared memory is the counters' (the stores' wavefronts and the loads'): no region's, nor their sum, is
        #: above it; the L2's is the counter's too, where a region's is the page's theoretical sectors, which may exceed it
        for op in ("read", "write"):
            self.assertLessEqual(summed(f"shared/{op}"), part["usage"]["shared"][op])
            self.assertTrue(all(r["shared"][op] <= part["usage"]["shared"][op] for r in regions))
        self.assertEqual(part["sources"]["l2"], "lts__t_sectors_srcunit_tex.sum")
        self.assertEqual(part["regions"]["waits"]["page"]["retries"], part["page"]["retries"])
        code, text, _ = call(["floor", "--run", str(out), "--rates", "h100-80gb-hbm3"])
        self.assertEqual(code, 0)
        for said in ("measured by the profiler's counters: issue (sm__inst_executed.sum)", "from the source page: tensor, shared_port",
                     "18711486 of them a wait's retries", "[counted]", "[page]", "retries counted none"):
            self.assertIn(said, text)


class Judged(Written):
    def test_combined_streams_report_the_rate_that_priced_them(self):
        rows = [{"stream": "hbm", "rate": 200}, {"stream": "hbm.read", "rate": 256},
                {"stream": "hbm.write", "rate": 224}, {"stream": "shared", "rate": 96},
                {"stream": "shared.read", "rate": 64}, {"stream": "shared.write", "rate": 128}]
        rates = facts.rates_from({**CARD, "rows": rows})
        #: Two of four SMs. Device rates are quoted for the whole card, shared rates per SM.
        part = {"clock_ghz": 1.5, "sms": 2, "usage": {"hbm": {"read": 768, "write": 256},
                                                      "shared": {"read": 256, "write": 768}}}
        data = floor.judge_run(part, rates, ns=9, factor=1.15)
        streams = {s["row"]: s for s in data["streams"]}
        self.assertEqual((data["binding"], data["ns"], data["measured"]["within"]), ("hbm", 8, True))
        self.assertEqual(streams["hbm"]["rate"], 256)
        self.assertEqual(streams["hbm"]["rate_source"], "hbm.read")
        self.assertEqual((streams["shared"]["rate"], streams["shared"]["rate_source"]), (128, "shared.write"))
        self.assertEqual(streams["shared"]["cycles"], 4)
        text = floor.run_report(data)
        self.assertIn("at 256 a ns, every SM from hbm.read", text)
        self.assertIn("at 128 a cycle an SM from shared.write", text)

    def test_combined_row_keeps_its_own_rate_when_fastest_or_tied(self):
        for rate in (256, 300):
            rows = [{"stream": "hbm", "rate": rate}, {"stream": "hbm.read", "rate": 256}]
            part = {"clock_ghz": 1.5, "sms": 4, "usage": {"hbm": {"read": 1024}}}
            data = floor.judge_run(part, facts.rates_from({**CARD, "rows": rows}))
            stream = next(s for s in data["streams"] if s["row"] == "hbm")
            self.assertEqual(stream["rate"], rate)
            self.assertNotIn("rate_source", stream)
            self.assertNotIn("from hbm.read", floor.run_report(data))

    def test_a_stamped_run_of_another_build_is_refused(self):
        """`--run` and `--stamped` are ONE BUILD (`manifest.one_build`): two of different builds are refused, both named."""
        run, stamped = self.tmp / "priced", self.tmp / "stamped.json"
        run.mkdir()
        doc = json.loads((SESSION / manifest.RUN_MANIFEST).read_text())
        (run / manifest.RUN_MANIFEST).write_text(json.dumps({**doc, "build": "a" * 64}))
        stamped.write_text(json.dumps({"format": manifest.RUN_FORMAT, "build": "b" * 64, "said": [], "places": []}))
        code, _, err = call(["floor", "--run", str(run), "--rates", "h100-80gb-hbm3", "--stamped", str(stamped)])
        self.assertEqual(code, 2)
        self.assertIn(f"the run and the stamped run are of different builds, refused: --run {run} is of build sha256 {'a' * 64}; "
                      f"--stamped {stamped} is of build sha256 {'b' * 64}", err)

    def test_the_time_over_the_runs_floor_at_the_times_clock(self):
        _, path = self.written("--unit", "window=2")
        code, out, err = call(["floor", "--run", str(path), "--rates", self.card(), "--time", "2048", "--clock", "1.0",
                               "--json"])
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        #: at 1 GHz HBM's read is 512 cycles; the tensor pipe's 1024 cycles bind still: 2048 ns is twice the floor
        self.assertEqual((data["clock_ghz"], data["binding"], data["cycles"]), (1.0, "tensor m64n64k16 bf16.f32", 1024))
        self.assertEqual(data["measured"]["over_floor"], 2.0)
        row = next(s for s in data["streams"] if s["row"] == "issue.integer_address")
        self.assertEqual((row["usage"], row["rate"]), ({"issue/integer_address": 128}, 1.0))
        self.assertEqual(data["regions"]["fold"]["instructions"], 512)
        self.assertEqual(data["issue_rows"]["integer_address"], "issue.integer_address")
        code, out, _ = call(["floor", "--run", str(path), "--rates", self.card(), "--time", "2048", "--clock", "1.0"])
        self.assertIn("2 x the run's floor", out)
        self.assertIn("a window (2 in the launch): 480 warp instructions", out)
        self.assertEqual(call(["floor", "--run", str(path), "--rates", self.card(), "--time", "2048", "--clock", "1.0",
                               "--factor", "2.5"])[0], 0)
        self.assertEqual(call(["floor", "--run", str(path), "--rates", self.card(), "--time", "2048", "--clock", "1.0",
                               "--factor", "1.5"])[0], 1)
        #: no time: the run's floor at the run's own clock
        code, out, _ = call(["floor", "--run", str(path), "--rates", self.card(), "--json"])
        self.assertEqual((code, json.loads(out)["clock_ghz"]), (0, 1.5))

    def test_a_stamped_runs_time_and_its_clock(self):
        _, path = self.written()
        stamped = self.tmp / "stamped.json"
        stamped.write_text(json.dumps({"format": manifest.RUN_FORMAT, "said": [], "places": [{
            "place": PLACE, "kernel": True, "rules": {},
            "figures": {"launch": {"cycles": 4096, "ns": 2048, "clock_ghz": 2.0, "grid_ns": 2048, "scopes": 2}}}]}))
        code, out, err = call(["floor", "--run", str(path), "--rates", self.card(), "--stamped", str(stamped), "--json"])
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        self.assertEqual((data["clock_ghz"], data["measured"]["cycles"]), (2.0, 4096))

    def test_a_run_manifest_without_its_floor_is_refused(self):
        bare = self.tmp / "bare.json"
        code, _, _ = call(["run-manifest", "--profile", str(USAGE / "details.csv"), "--place", PLACE, "-o", str(bare)])
        self.assertEqual(code, 0)
        code, _, err = call(["floor", "--run", str(bare), "--rates", self.card()])
        self.assertEqual(code, 2)
        self.assertIn("has no `floor` part", err)
        code, _, err = call(["floor", "--rates", self.card(), "--clock", "1.0"])
        self.assertEqual(code, 2)
        self.assertIn("give the kernel's work (or --run)", err)


class Timed(unittest.TestCase):
    """A KERNEL'S TIME from a timing session's output (`floor.timed`), and the run's floor's test over it (`floor --run --timing
    --factor [--owed]`), at the real session's floor."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def timing(self, gpu_ms, sm_ghz) -> Path:
        """Set all calls in the synthetic session to the given time and clock."""
        doc = json.loads((TIMING / floor.TIMING_FILE).read_text())
        member = doc["members"][0]
        for sample in doc["samples"]:
            sample.update(gpu_ms=gpu_ms, sm_ghz=sm_ghz)
        for worker in member["workers"]:
            worker["gpu_ms"] = gpu_ms
        member["pooled"].update(processes=[gpu_ms, gpu_ms], gpu_ms=gpu_ms, sm_ghz=sm_ghz)
        out = self.tmp / "timing"
        out.mkdir(exist_ok=True)
        (out / floor.TIMING_FILE).write_text(json.dumps(doc))
        return out

    def test_worker_medians_have_equal_weight_despite_different_call_counts(self):
        got = floor.timed(str(TIMING))
        #: medians of 12 and 16 us give 14 us. The four calls together would give 13 us.
        self.assertEqual(got, {"ns": 14000.0, "clock_ghz": 2.0, "member": "//synthetic:entry", "run": "synthetic"})
        self.assertEqual(floor.timed(str(TIMING / floor.TIMING_FILE)), got)

    def test_what_is_no_kernels_time_is_refused_by_name(self):
        doc = json.loads((TIMING / floor.TIMING_FILE).read_text())
        member = doc["members"][0]
        workers = member["workers"]

        def changed(**fields):
            return dict(doc, members=[dict(member, **fields)])

        for bad, said in (({}, "independent/v1"),
                          (dict(doc, protocol="unknown"), "independent/v1"),
                          (dict(doc, members=None), "holds its `members`"),
                          (dict(doc, members=[member, member]), "timed 2 members"),
                          (changed(status="failed", error="e"), "failed: e"),
                          (changed(workers=workers[:1]), "one worker"),
                          (changed(workers=workers[:1] * 2), "timing worker 1"),
                          (changed(workers=[workers[0], dict(workers[1], status="failed")]), "timing worker 1"),
                          (changed(workers=[dict(workers[0], gpu_ms=0), workers[1]]), "invalid GPU time"),
                          (changed(workers=[dict(workers[0], gpu_ms=True), workers[1]]), "invalid GPU time"),
                          (changed(workers=[dict(workers[0], gpu_ms=float("inf")), workers[1]]), "invalid GPU time"),
                          (changed(pooled=None), "missing timing summary"),
                          (changed(pooled=dict(member["pooled"], gpu_ms=0.013)), "median of worker medians"),
                          (changed(pooled=dict(member["pooled"], sm_ghz=-1)), "invalid median SM clock"),
                          (dict(changed(pooled=dict(member["pooled"], sm_ghz=None)),
                                clock={"before": 2, "after": 2}), "invalid median SM clock")):
            path = self.tmp / "bad.json"
            path.write_text(json.dumps(bad))
            with self.subTest(said=said), self.assertRaisesRegex(floor.FloorError, said):
                floor.timed(str(path))
        with self.assertRaisesRegex(floor.FloorError, "not a timing session's output"):
            floor.timed(str(self.tmp))

    def test_the_time_against_the_runs_floor_printed_pass_or_fail_and_owed(self):
        base = ["floor", "--run", str(SESSION), "--rates", "h100-80gb-hbm3", "--factor", "1.15"]
        #: the synthetic time (14 us) is under this run's floor: refused, whatever is owed
        code, out, _ = call([*base, "--timing", str(TIMING)])
        self.assertEqual(code, 1)
        self.assertIn("TIME UNDER THE FLOOR: 14000.0 ns", out)
        self.assertIn("the rates or the run's counts are wrong", out)
        self.assertEqual(call([*base, "--timing", str(TIMING), "--owed", "why"])[0], 1)
        #: a synthetic time about 4x the run's floor at the given clock
        carry = self.timing(gpu_ms=0.35674, sm_ghz=1.9775)
        code, out, _ = call([*base, "--timing", str(carry)])
        self.assertEqual(code, 1)
        for said in ("the run's floor on NVIDIA H100 80GB HBM3 (128 SMs) at the SM clock 1.978 GHz", "BINDS",
                     "the run's floor: ", "(l2.shared@131072 binds)", "x the run's floor (stalls and missed overlap)", "by region",
                     "supply.table", "the timed session: //synthetic:entry, run synthetic",
                     "TIME OVER THE BOUND: 356740.0 ns = 4."):
            self.assertIn(said, out)
        code, out, _ = call([*base, "--timing", str(carry), "--owed", "the carry is restored as it was"])
        self.assertEqual(code, 0)
        self.assertIn("owed: TIME OVER THE BOUND", out)
        self.assertIn("the carry is restored as it was", out)
        wide = ["floor", "--run", str(SESSION), "--rates", "h100-80gb-hbm3", "--factor", "5", "--timing", str(carry)]
        code, out, _ = call(wide)
        self.assertEqual(code, 0)
        self.assertIn("time within the bound", out)
        code, out, _ = call([*wide, "--owed", "why"])
        self.assertEqual(code, 1)
        self.assertIn("OWED BOUND MET", out)
        code, out, _ = call([*wide, "--json"])
        self.assertEqual((code, json.loads(out)["verdict"]["passes"]), (0, True))
        code, _, err = call(["floor", "--run", str(SESSION), "--rates", "h100-80gb-hbm3", "--timing", str(carry), "--owed", "w"])
        self.assertEqual(code, 2)
        self.assertIn("--owed judges a time within --factor", err)
        code, _, err = call([*base, "--timing", str(carry), "--time", "5"])
        self.assertEqual(code, 2)
        self.assertIn("--timing gives the time and its clock", err)


class PricedSession(Run):
    def test_a_priced_sessions_summary_holds_its_runs_floor_and_regions(self):
        os.environ.update({"STUB_NCU_DETAILS": str(USAGE / "details.csv"), "STUB_NCU_SOURCE0": str(USAGE / "source.csv")})
        card = self.tmp / "card.json"
        card.write_text(json.dumps(CARD))
        spec = self.tmp / "counters.spec.json"
        spec.write_text(json.dumps({"format": session.FORMAT, "identity": "tests/sample@usage", "place": PLACE, "name": "counters",
                                    "binary": str(STUB), "command": [sys.executable, str(STUB), "task"], "profile": ["SourceCounters"],
                                    "lines": str(USAGE / "kernel.lines"), "source_root": str(USAGE), "launch": 0,
                                    "rates": str(card), "unit": {"name": "window", "count": 2}}))
        code, out, err = call(["session", str(spec), "-o", str(self.out)])
        self.assertEqual(code, 0, err)
        summary = (self.out / session.SUMMARY_FILE).read_text()
        self.assertIn(summary, out)
        self.assertIn("1 rep(s) under profile (SourceCounters; ", summary)
        self.assertIn("the run's floor:\n  the run's floor on test card (2 SMs) at the SM clock 1.5 GHz", summary)
        self.assertIn("(tensor m64n64k16 bf16.f32 binds)", summary)
        self.assertIn("by region", summary)
        self.assertIn("fold", summary)
        self.assertNotIn("stamps (", summary)


class Cards(unittest.TestCase):
    """The H100's issue rows: the shipped card, recorded with the class rows, and the test's card both price a class at its own
    pipe, and the kinds slower than their class's row are said."""

    def test_integer_code_binds_at_its_row_where_the_card_has_one(self):
        usage = {"issue": {"integer_address": 2.06e6}}
        shipped, rows = facts.rates_of("h100-80gb-hbm3"), facts.rates_of(str(ISSUE_ROWS))
        alone = floor.price_run(usage, shipped, 1, 1.98)
        self.assertEqual(alone.binding.label, "issue.integer_address")
        own = floor.price_run(usage, rows, 1, 1.98)
        self.assertEqual(own.binding.label, "issue.integer_address")
        self.assertAlmostEqual(own.cycles, 1e6, delta=1)
        said = floor._said_rows(usage, {"integer_address": {"POPC": 10, "IADD3": 10}}, rows, 1.98)
        self.assertEqual(len(said), 1)
        self.assertIn("POPC (integer_address, 10 executed) is priced at its class's row issue.integer_address", said[0])


class Spec(unittest.TestCase):
    def test_a_priced_session_collects_what_its_floor_reads(self):
        doc = {"format": session.FORMAT, "identity": "tests/sample@usage", "place": PLACE, "name": "counters", "binary": "k.so",
               "command": ["true"], "profile": ["SourceCounters"], "rates": "h100-80gb-hbm3", "unit": {"name": "window", "count": 64}}
        spec = session.read_spec(json.dumps(doc))
        self.assertEqual(spec.unit, ("window", 64.0))
        self.assertEqual(spec.profiled, ("SourceCounters", ",".join(floor.run_metrics())))
        self.assertIn("dram__bytes_read.sum", spec.profiled[1])
        self.assertIn("sm__cycles_elapsed.avg.per_second", spec.profiled[1])
        #: recorded for the reader, never priced: every shared write pass (the copies' landings among them) and the branches
        self.assertIn("l1tex__data_pipe_lsu_wavefronts_mem_shared_cmd_write.sum", spec.profiled[1])
        self.assertIn("smsp__inst_executed_op_branch.sum", spec.profiled[1])
        with self.assertRaisesRegex(session.SessionError, "with `profile`"):
            session.read_spec(json.dumps({**doc, "profile": [], "stamps": True}))
        with self.assertRaisesRegex(session.SessionError, "`unit` is"):
            session.read_spec(json.dumps({**doc, "rates": None}))
        self.assertEqual(session.read_spec(json.dumps({k: v for k, v in doc.items() if k not in ("rates", "unit")})).profiled,
                         ("SourceCounters",))


if __name__ == "__main__":
    unittest.main()
