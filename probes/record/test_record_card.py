"""THE PROBE RECORDS, THE WRITER JUDGES, AND A CARD HOLDS FACTS ONLY (docs/specs/floor/floor.md#the-probes): the table a probe writes
(`table_test.bin`, the probes' own writer over made-up sweeps) holds observations alone (runs, their clocks, checks'
comparisons, waits that gave up), and the card's writer judges it (`judged`) into a rates table, each row and cost `valid`
(every check held, no wait gave up, its sweep reached its plateau) or, invalid, why; the writer refuses each invalid output
(at one lock: at every lock), naming it, and writes the rest; a recording always ends with its table within its deadline,
a probe that dies or passes it run again a fact a process, its lost facts named; a card is written with each row its rate
or its points (`clock_ghz`, `rate`), a clocked cost or measure its points, no more (the runs, sweep, count, lock, probe's
words and check stay in the recordings). No GPU: the tables are made up.

Argument: the table writer's test program (`:table_test.bin`)."""
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import child_output
import record_card
import sample
from warpline import facts, pricing

WRITER = Path(sys.argv[1])
sys.argv = sys.argv[:1]
SHIPPED = Path(facts.__file__).parent / "cards" / "h100-80gb-hbm3.json"


def first(rows: list[dict]) -> dict:
    """A table's rows by stream, the first of each (the marginal point's tensor row comes after the made-up one)."""
    out: dict = {}
    for r in rows:
        out.setdefault(r["stream"], r)
    return out


class Written(unittest.TestCase):
    """The probes' own writer over made-up sweeps (`table_test.cu` says which reach their plateau)."""

    @classmethod
    def setUpClass(cls):
        out = Path(tempfile.mkdtemp()) / "rates.json"
        cls.run_ = subprocess.run([str(WRITER), str(out)], capture_output=True, text=True)
        cls.raw = json.loads(out.read_text())
        cls.table = record_card.judged(cls.raw)

    def test_the_probe_writes_observations_and_no_verdict(self):
        """THE PROBE RECORDS: every result its checks' comparisons, its waits that gave up, every count's runs with the clock each
        run's counter read and NVML's; no `valid`, `plateau`, taken rate or settled clock. The program exits 0 whatever it saw."""
        self.assertEqual((self.run_.returncode, self.raw["format"]), (0, "warpline-observations/1"), self.run_.stderr)
        for kind in ("rows", "costs", "measures"):
            for r in self.raw[kind]:
                self.assertFalse({"valid", "invalid", "plateau", "rate", "cycles", "in_flight", "runs"} & set(r), r)
                self.assertIn("checks", r)
                self.assertEqual(r["waits_gave_up"], 0)
        read = first(self.raw["rows"])["shared.read"]
        self.assertEqual([(c["checked"], c["wrong"]) for c in read["checks"]], [(1, 0), (1, 0), (1, 1), (1, 0)])
        light = {p["in_flight"]: p for p in first(self.raw["rows"])["issue.float"]["sweep"]}
        self.assertEqual((light[2]["run_clocks"], light[2]["nvml_sm_ghz"]), ([1.064, 1.064], 1.9))
        self.assertEqual(len(first(self.raw["rows"])["tensor"].get("earlier", [])), 2)

    def test_a_failed_count_fails_its_row_and_is_judged_invalid(self):
        by = first(self.table["rows"])
        self.assertIs(by["shared.read"]["valid"], False)
        self.assertIn("its check failed", by["shared.read"]["invalid"])
        self.assertIs(by["hbm.read"]["valid"], True)
        self.assertNotIn("invalid", by["hbm.read"])

    def test_it_reads_as_a_rates_table(self):
        self.assertEqual(self.table["format"], "warpline-rates/2")
        self.assertTrue(all("clock_ghz" not in r for r in self.table["rows"]) and "clock_ghz" not in self.table)
        rates = facts.rates_from(self.table)
        self.assertEqual([r.label for r in rates.rows],
                         ["hbm.read", "l2.shared@131072", "tensor m16n8k16 f16.f32", "issue", "shared.read",
                          "shared.write", "issue.float", "hbm.write", "issue.int", "issue.rise", "tensor m64n40k16 bf16.f32"])
        self.assertEqual(rates.row("hbm.read").rate, 12.0)
        self.assertEqual(rates.cost("global.reduce", "red.global.add.v2.f32", "spread").cycles, 11.5)

    def test_the_measures_are_written_beside_the_rows_and_read_with_their_key(self):
        """THE MEASURES (the schema's): a fact no floor prices, a row of `measures` with its key, its SMs and its sweep."""
        self.assertEqual([(m["measure"], m["valid"], m["in_flight"]) for m in self.table["measures"]],
                         [("hbm.scatter", True, 4), ("l2.atomic", True, 4), ("l2.atomic", True, 32), ("l2.atomic", False, 16)])
        rates = facts.rates_from(self.table)
        self.assertEqual(rates.measure("hbm.scatter", 16, 32).rate, 910.0)
        self.assertEqual(rates.measure("l2.atomic", "atom.global.add.u32", 32, 1, sms=66).rate, 1.6)
        self.assertEqual(record_card.invalid({"measures": [self.table["measures"][0]]}), [])

    def test_each_count_writes_the_cards_own_sm_clock_beside_the_probes(self):
        """THE LIGHT LOAD'S CLOCK (docs/specs/probes/clocks.md#light-load): a count that carries the SM clock NVML reported
        while its launches ran writes it (`nvml_sm_ghz`) beside the probe's own (`clock_ghz`), each count of each sweep."""
        by = first(self.table["rows"])
        for r in self.table["rows"]:
            for p in r["sweep"]:
                if r["stream"] in ("issue.int", "issue.rise"):  # the throttled sweeps: the card's own clock moved with the probe's
                    self.assertEqual(p["clock_ghz"], p["nvml_sm_ghz"], (r["stream"], p))
                    continue
                self.assertEqual((p["clock_ghz"], p["nvml_sm_ghz"]), (1.9, 1.9), (r["stream"], p))
                self.assertEqual(p.get("counter_ghz"), 1.064 if r["stream"] == "issue.float" and p["in_flight"] == 2 else None)

    def test_a_light_load_takes_the_cards_clock_where_the_cycle_counter_undercounted(self):
        """THE LIGHT LOAD'S CLOCK (docs/specs/probes/clocks.md#light-load, T300): a launch whose cycle counter read below 0.8 of the
        card's clock has the card's clock written (`clock_ghz`), the counter's own beside it (`counter_ghz`), and its rate a
        cycle the work a nanosecond over the card's clock (0.84 x 0.56); a count that agrees keeps its own."""
        sweep = {p["in_flight"]: p for p in first(self.table["rows"])["issue.float"]["sweep"]}
        self.assertEqual((sweep[2]["clock_ghz"], sweep[2]["counter_ghz"], sweep[2]["nvml_sm_ghz"]), (1.9, 1.064, 1.9))
        self.assertAlmostEqual(sweep[2]["per_cycle"], 0.84 * 0.56, places=3)
        self.assertEqual((sweep[4]["clock_ghz"], "counter_ghz" in sweep[4]), (1.9, False))
        evidence = record_card.clock_evidence([self.table])
        self.assertEqual([e for e in evidence if not e["agree"]], [])

    def test_a_row_at_its_resources_limit_is_valid_and_says_so(self):
        """A sweep to a resource's limit (`sweep_to_limit`: a warpgroup's registers hold no more accumulators), still rising
        there, is valid and written with its `limit`; the same sweep not at a limit is refused."""
        by = first(self.table["rows"])
        self.assertEqual((by["shared.write"]["plateau"], by["shared.write"]["limit"], by["shared.write"]["valid"]), (False, "registers", True))
        self.assertNotIn("limit", by["tensor"])

    def test_a_marginal_point_is_measured_again_and_a_rising_sweep_extended(self):
        """THE MARGINAL POINT (probes/common/core.cuh `sweep_with`, docs/specs/floor/floor.md#the-probes): the two sweeps the writer
        refused at 1350 MHz in sample 20261208T051422Z-461322-b2783584, as the program now judges them while the card is up.
        The test is the same 1%: the tensor sweep whose 4 count read 1% low passes when measured again (`retried` 1); the
        l2.atomic sweep still rising at 16 is extended by its one more count, 32 (`extended`); the same sweep with nothing to
        extend fails every retry and stays refused (`retried` 2)."""
        tensor = [r for r in self.table["rows"] if r.get("shape") == "m64n40k16"][0]
        self.assertEqual((tensor["valid"], tensor["plateau"], tensor["retried"], "extended" in tensor), (True, True, 1, False))
        self.assertEqual([p["rate"] for p in tensor["sweep"]], [0.1583, 0.2, 0.2])
        atomic = {m["counters"]: m for m in self.table["measures"] if m["measure"] == "l2.atomic"}
        self.assertEqual((atomic[64]["valid"], atomic[64]["extended"], atomic[64]["in_flight"], "retried" in atomic[64]),
                         (True, 32, 32, False))
        self.assertEqual([p["in_flight"] for p in atomic[64]["sweep"]], [2, 4, 8, 16, 32])
        self.assertEqual((atomic[128]["valid"], atomic[128]["retried"], "extended" in atomic[128]), (False, 2, False))
        self.assertNotIn("retried", first(self.table["rows"])["hbm.read"])

    def test_each_row_its_sweep_the_count_it_took_and_its_plateau(self):
        by = first(self.table["rows"])
        self.assertEqual([(p["in_flight"], p["rate"]) for p in by["hbm.read"]["sweep"]], [(2, 10), (4, 12), (8, 12)])
        self.assertEqual((by["hbm.read"]["in_flight"], by["hbm.read"]["plateau"]), (4, True))
        self.assertEqual([p["in_flight"] for p in by["l2.shared"]["sweep"]], [2, 4, 8])
        self.assertEqual((by["l2.shared"]["in_flight"], by["l2.shared"]["plateau"]), (4, True))
        self.assertEqual((by["tensor"]["in_flight"], by["tensor"]["plateau"]), (8, False))
        self.assertEqual((by["issue"]["in_flight"], by["issue"]["plateau"]), (8, True))
        self.assertEqual((by["hbm.write"]["in_flight"], by["hbm.write"]["plateau"]), (16, True))
        #: counts whose clocks differ by a throttle are judged in the rate a cycle too: flat there is a plateau, rising is not
        self.assertEqual((by["issue.int"]["plateau"], by["issue.rise"]["plateau"]), (True, False))
        self.assertEqual(by["tensor"]["runs"], by["tensor"]["sweep"][-1]["runs"])
        #: each count's clock evidence: the SM clock its launch ran at and its rate a cycle an SM there (a device's stream's
        #: rate a nanosecond over its clock and its SMs)
        self.assertEqual((by["tensor"]["sweep"][0]["clock_ghz"], by["tensor"]["sweep"][0]["per_cycle"]), (1.9, 0.3))
        self.assertAlmostEqual(by["hbm.read"]["sweep"][1]["per_cycle"], 12.0 / (1.9 * 132), places=5)
        cost = self.table["costs"][0]
        self.assertEqual((cost["in_flight"], cost["plateau"]), (16, False))
        self.assertNotIn("clock_ghz", cost["sweep"][0])

    def test_the_recording_states_each_output_valid_or_why_not(self):
        self.assertEqual([(r["stream"], r["valid"]) for r in self.table["rows"]],
                         [("hbm.read", True), ("l2.shared", True), ("tensor", False), ("issue", True), ("shared.read", False),
                          ("shared.write", True), ("issue.float", True), ("hbm.write", True), ("issue.int", True),
                          ("issue.rise", True), ("tensor", True)])
        self.assertEqual(self.table["rows"][2]["invalid"], "the sweep of the work in flight reached no plateau")
        self.assertEqual((self.table["costs"][0]["valid"], self.table["costs"][0]["invalid"]),
                         (False, "the sweep of the work in flight reached no plateau"))

    def test_the_card_writer_names_what_is_invalid(self):
        bad = record_card.invalid(self.table)
        self.assertEqual(len(bad), 4, bad)
        self.assertTrue(bad[3].startswith("l2.atomic atom.global.add.u32 32 128 132 (the sweep"), bad)
        self.assertTrue(bad[0].startswith("tensor m16n8k16 f16.f32 (the sweep of the work in flight reached no plateau)"), bad)
        self.assertTrue(bad[1].startswith("shared.read (its check failed"), bad)
        self.assertTrue(bad[2].startswith("global.reduce red.global.add.v2.f32 spread"), bad)
        self.assertEqual(record_card.invalid({"rows": [{"stream": "hbm.read"}]}),
                         ["hbm.read (the recording does not say it is valid)"])


def measured(read, grain, rate, **more):
    """A recording's `hbm.scatter` measure: its key, its rate, its probe's words (not the card's)."""
    return {"measure": "hbm.scatter", "read_bytes": read, "grain": grain, "grain_read_back": grain, "valid": True, "rate": rate,
            "sms": 132, "runs": [rate], "in_flight": 8, "plateau": True, "sweep": [], "probe": "made up", "check": "exact", **more}


#: the profiler's run around the probe: its `scatter-launch` lines and ncu's CSV (`--csv --print-units base`), in order
PROFILED = """scatter-launch 0 read_bytes 16 grain 32 reads 1000
scatter-launch 1 read_bytes 16 grain 64 reads 1000
==PROF== Connected to process 7
"ID","Process ID","Process Name","Kernel Name","Section Name","Metric Name","Metric Unit","Metric Value"
"0","7","probe","scatter_read","Command line profiler metrics","dram__bytes_read.sum","byte","32,000"
"1","7","probe","scatter_read","Command line profiler metrics","dram__bytes_read.sum","byte","64000"
"""


class Measures(unittest.TestCase):
    """THE MEASURES (`hbm.scatter`, `l2.atomic`): a card keeps each its key, its SMs and its rate (and the DRAM bytes a read
    moved, where the profiler's counter was read), no more."""

    def test_the_card_keeps_a_measures_key_rate_and_dram_bytes_only(self):
        table = recording(1980)
        table["measures"] = [measured(16, 32, 900.0), measured(16, 64, 800.0)]
        out = record_card.merged([table])
        self.assertEqual(out["measures"][0], {"measure": "hbm.scatter", "read_bytes": 16, "grain": 32, "sms": 132, "rate": 900.0})
        profiled = record_card.with_counters(table, PROFILED)
        out = record_card.merged([profiled])
        self.assertEqual([m["dram_bytes_per_read"] for m in out["measures"]], [32.0, 64.0])
        rates = facts.rates_from({**out, "rows": [{"stream": "hbm.read", "sms": 132, "rate": 1.0}]})
        self.assertEqual(rates.measure("hbm.scatter", 16, 64).value("dram_bytes_per_read"), 64.0)
        self.assertIsNone(rates.measure("hbm.scatter", 16, 32).value("nothing"))

    def test_the_instruction_measures_keep_their_keys(self):
        """The per-instruction measures (`issue.kind`, `issue.placed`, `issue.beside`, `branch.taken`, `handoff`): each key the
        schema names kept, the probe's count in flight, sweep and words not."""
        table = recording(1980)
        made = lambda **key: {**key, "valid": True, "sms": 132, "runs": [0.5], "in_flight": 1, "plateau": True,  # noqa: E731
                              "sweep": [{"in_flight": 1, "rate": 0.5, "clock_ghz": 1.83, "per_cycle": 0.5, "runs": [0.5]}],
                              "probe": "made up", "check": "exact", "rate": 0.5}
        given = [made(measure="issue.kind", op="POPC"), made(measure="issue.placed", op="IADD3", warps=1, subcores=1, chains=1),
                 made(measure="issue.beside", beside=3, subcore="same", age="youngest"),
                 made(measure="branch.taken", form="bssy", every=8, warps=4), made(measure="handoff", op="cp.async.bulk.128", warps=1, batch=64)]
        table["measures"] = given
        out = record_card.merged([table])
        dropped = {"valid", "runs", "in_flight", "plateau", "sweep", "probe", "check"}
        self.assertEqual(out["measures"], [{k: v for k, v in m.items() if k not in dropped} for m in given])
        rates = facts.rates_from({**out, "rows": [{"stream": "hbm.read", "sms": 132, "rate": 1.0}]})
        self.assertEqual(rates.measure("issue.placed", "IADD3", 1, 1, 1).rate, 0.5)
        self.assertEqual(rates.measure("branch.taken", "bssy", 8, 4).rate, 0.5)

    def test_the_dram_bytes_come_from_any_recording_at_any_lock(self):
        low, high = recording(1200), recording(1980)
        low["measures"] = [record_card.with_counters({"measures": [measured(16, 32, 1.0), measured(16, 64, 1.0)]}, PROFILED)["measures"][0],
                           record_card.with_counters({"measures": [measured(16, 32, 1.0), measured(16, 64, 1.0)]}, PROFILED)["measures"][1]]
        high["measures"] = [measured(16, 32, 900.0), measured(16, 64, 800.0)]
        out = record_card.merged([low, high])
        self.assertEqual([(m["rate"], m["dram_bytes_per_read"]) for m in out["measures"]], [(900.0, 32.0), (800.0, 64.0)])

    def test_the_profilers_run_pairs_launches_and_counters_one_to_one(self):
        self.assertEqual(record_card.dram_per_read(PROFILED), {(16, 32): 32.0, (16, 64): 64.0})
        with self.assertRaises(SystemExit) as e:
            record_card.dram_per_read(PROFILED.replace('"1","7","probe","scatter_read"', '"1","7","probe","other"'))
        self.assertIn("2 scatter launches and 1", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            record_card.with_counters({"measures": [measured(32, 32, 1.0)]}, PROFILED)
        self.assertIn("no counter for hbm.scatter read 32 grain 32", str(e.exception))


class Refused(unittest.TestCase):
    def test_an_invalid_output_is_refused_naming_it_and_the_rest_kept(self):
        out = Path(tempfile.mkdtemp())
        subprocess.run([str(WRITER), str(out / "rates.json")], capture_output=True, text=True)
        table = record_card.judged(json.loads((out / "rates.json").read_text()))
        (kept,), why = record_card.refused([table])
        self.assertTrue(any("tensor m16n8k16 f16.f32" in w for w in why), why)
        self.assertEqual(record_card.invalid(kept), [])
        self.assertTrue(kept["rows"])
        self.assertEqual(len(kept["rows"]), sum(r.get("valid") is True for r in table["rows"]))

    def test_a_row_refused_at_one_lock_is_refused_at_every_lock(self):
        bad = {**clocked("hbm.read", 2500.0, 1.2), "valid": False, "invalid": "its check failed: made up"}
        tables = [recording(1980, clocked("tensor", 0.665, 1.87, shape="m16n8k16", dtype="f16.f32"), clocked("hbm.read", 3300.0, 1.98),
                            clocked("hbm.write", 3000.0, 1.98)),
                  recording(1200, bad, clocked("hbm.write", 2400.0, 1.2)),
                  recording(900, clocked("hbm.read", 2000.0, 0.9), {**clocked("hbm.write", 1.0, 0.9), "stream": "l2.own"})]
        kept, why = record_card.refused(tables)
        self.assertTrue(any(w.startswith("1200 MHz: hbm.read") for w in why), why)
        self.assertTrue(any("missing at a lock" in w for w in why), why)   # hbm.write lacks 900, l2.own lacks 1980 and 1200
        by = {r["stream"]: r for r in record_card.merged(kept)["rows"]}
        self.assertEqual(set(by), {"tensor"})
        self.assertEqual(by["tensor"]["rate"], 0.665)

    def test_a_lost_fact_is_named(self):
        table = {**recording(1980, clocked("hbm.read", 3300.0, 1.98)), "lost": [{"fact": "tensor", "how": "the probe exited 2 with no table"}]}
        _, why = record_card.refused([table])
        self.assertIn("1980 MHz: tensor: lost (the probe exited 2 with no table)", why)


#: A STAND-IN PROBE, the program's protocol: a `fact NAME` line on the standard error at each fact's start, its table
#: (observations) written after each measure (`partial` inside a fact), `--facts=` and `--from-measure=`; `tensor` is three
#: measures (a row each). A row's check differs (`fails`, exit 0: the program judges nothing), or it dies (`dies`) or hangs
#: (`hangs`; `hangs_short` 8 s) in tensor's measure 1, its table of every measure before it written; `hangs_each`: tensor is
#: four measures and hangs in each from measure 1; `quiet`: it dies in tensor's measure 1 with no `fact tensor` line (its
#: output not read to the end); `no_start`: it starts no fact; every mode writes a line on its standard output, and `fails`
#: where its standard input is (`<out>.stdin`)
STAND_IN = """#!{python}
import json, os, sys, time
out, args = sys.argv[1], sys.argv[3:]
mode, every = "{mode}", {facts}
print("the stand-in's standard output", flush=True)
if mode == "fails":
    open(out + ".stdin", "w").write(os.path.realpath("/proc/self/fd/0"))
given = next((a[len("--facts="):].split(",") for a in args if a.startswith("--facts=")), None)
start = next((int(a[len("--from-measure="):]) for a in args if a.startswith("--from-measure=")), 0)
rows, done = [], []
def write(partial=None):
    doc = {{"format": "warpline-observations/1", "device": "NVIDIA B200", "sms": 148, "source": {{"kind": "measured", "card": "NVIDIA B200",
           "probe": "abc"}}, "rows": rows, "facts": {{"sm_count": {{"value": 148, "measured_by": "x"}}}} if "sm_count" in done else {{}},
           "measured": done, **({{"partial": partial}} if partial else {{}})}}
    json.dump(doc, open(out + ".part", "w"))
    os.replace(out + ".part", out)
if mode == "no_start":
    time.sleep(60)
for fact in given or every:
    if not (mode == "quiet" and fact == "tensor"):
        print("fact " + fact, file=sys.stderr, flush=True)
    count = (4 if mode == "hangs_each" else 3) if fact == "tensor" else 1
    for i in range(start, count):
        if fact == "tensor" and (i == 1 and mode in ("dies", "quiet", "hangs", "hangs_short") or i >= 1 and mode == "hangs_each"):
            if mode in ("dies", "quiet"):
                sys.exit(2)
            time.sleep(8 if mode == "hangs_short" else 60)
        if fact in ("hbm.read", "tensor"):
            rows.append({{"stream": fact, "sms": 148, **({{"shape": "m%d" % i}} if fact == "tensor" else {{}}),
                         "checks": [{{"what": "x", "checked": 1, "wrong": 1 if mode == "fails" else 0}}], "waits_gave_up": 0,
                         "sweep": [{{"in_flight": 4, "runs": [3300.0], "run_clocks": [1.9], "sms": 148}}], "probe": "x"}})
        if i + 1 < count:
            write({{"fact": fact, "next": i + 1}})
    done.append(fact)
    write()
"""


class Kept(unittest.TestCase):
    def stand_in(self, mode: str) -> Path:
        where = Path(tempfile.mkdtemp())
        probe = where / "probe.py"
        probe.write_text(STAND_IN.format(python=sys.executable, mode=mode, facts=json.dumps(record_card.all_facts())))
        probe.chmod(0o755)
        return probe

    def rows(self, table: dict) -> list[str]:
        return [r["stream"] + (" " + r["shape"] if "shape" in r else "") for r in table["rows"]]

    def test_a_failed_row_keeps_its_table_and_is_judged_by_the_writer(self):
        out = Path(tempfile.mkdtemp()) / "rates.json"
        table = record_card.probe_table(self.stand_in("fails"), out, "abc", [])
        self.assertNotIn("lost", table)
        self.assertEqual(table["rows"][0]["checks"][0]["wrong"], 1)
        self.assertIs(record_card.judged(table)["rows"][0]["valid"], False)

    def test_a_probe_that_dies_in_a_measure_loses_that_measure_alone(self):
        """A FAULT COSTS ITS MEASURE: the measures before it kept from the dying process's table, the fact run on from the
        measure after it, every fact after it measured."""
        out = Path(tempfile.mkdtemp()) / "rates.json"
        table = record_card.probe_table(self.stand_in("dies"), out, "abc", [])
        self.assertEqual([(x["fact"], x.get("measure")) for x in table["lost"]], [("tensor", 1)])
        self.assertEqual(self.rows(table), ["hbm.read", "tensor m0", "tensor m2"])
        self.assertEqual(table["facts"]["sm_count"]["value"], 148)
        self.assertEqual(sorted(table["measured"]), sorted(record_card.all_facts()))
        self.assertNotIn("partial", table)
        self.assertEqual(json.loads(out.read_text()), table)
        self.assertEqual(sorted(p.name for p in out.parent.iterdir()), ["rates.json"])
        self.assertIn("tensor measure 1: lost", " ".join(record_card.refused([{**table, "locked_mhz": 1950}])[1]))

    def test_a_probe_that_hangs_is_stopped_at_the_deadline_and_the_table_written(self):
        """A HANG NEVER COSTS THE LOCK: the probe stopped at the deadline, the measures it finished kept, every other written
        lost, the table written within the deadline."""
        out = Path(tempfile.mkdtemp()) / "rates.json"
        began = time.monotonic()
        table = record_card.probe_table(self.stand_in("hangs"), out, "abc", [], deadline_s=4)
        self.assertLess(time.monotonic() - began, 10)
        lost = {(x["fact"], x.get("measure")): x["how"] for x in table["lost"]}
        self.assertIn("passed its 4 s", lost[("tensor", 1)])
        self.assertEqual(self.rows(table), ["hbm.read", "tensor m0"])
        self.assertTrue({f for f, _ in lost} | set(table["measured"]) >= set(record_card.all_facts()))
        self.assertEqual(json.loads(out.read_text()), table)

    def test_a_fact_past_its_bound_is_stopped_and_the_facts_after_it_still_run(self):
        """A HANG COSTS ITS OWN FACT'S TIME: the fact stopped where the time left falls under the reserve of the facts after
        it, its measure lost and its measures after it (its bound passed: no process started for them), every later fact
        measured, well within the deadline."""
        out = Path(tempfile.mkdtemp()) / "rates.json"
        bounds = record_card.FACT_MIN_S, record_card.FACT_RESERVE_S
        record_card.FACT_MIN_S, record_card.FACT_RESERVE_S = 1, 1
        try:
            after = len(record_card.all_facts()) - 1 - record_card.all_facts().index("tensor")
            began = time.monotonic()
            table = record_card.probe_table(self.stand_in("hangs"), out, "abc", [], deadline_s=after + 6)
        finally:
            record_card.FACT_MIN_S, record_card.FACT_RESERVE_S = bounds
        self.assertLess(time.monotonic() - began, after + 6)
        self.assertEqual([(x["fact"], x.get("measure")) for x in table["lost"]], [("tensor", 1), ("tensor", 2)])
        self.assertIn("passed its bound", table["lost"][0]["how"])
        self.assertEqual(self.rows(table), ["hbm.read", "tensor m0"])
        self.assertEqual(sorted(table["measured"]), sorted(f for f in record_card.all_facts() if f != "tensor"))

    def test_a_process_that_cannot_be_reaped_starts_no_other(self):
        """A hung process whose kill does not take (the kill made a no-op: a process the driver holds) is left after REAP_S:
        no process starts after it, every fact left is written lost, and the table is still written."""
        out = Path(tempfile.mkdtemp()) / "rates.json"
        saved = record_card.FACT_MIN_S, record_card.FACT_RESERVE_S, record_card.REAP_S, subprocess.Popen.kill
        record_card.FACT_MIN_S, record_card.FACT_RESERVE_S, record_card.REAP_S = 1, 1, 1
        subprocess.Popen.kill = lambda self: None
        after = len(record_card.all_facts()) - 1 - record_card.all_facts().index("tensor")
        try:
            table = record_card.probe_table(self.stand_in("hangs_short"), out, "abc", [], deadline_s=after + 3)
        finally:
            record_card.FACT_MIN_S, record_card.FACT_RESERVE_S, record_card.REAP_S, subprocess.Popen.kill = saved
        lost = {(x["fact"], x.get("measure")): x["how"] for x in table["lost"]}
        self.assertIn("could not be reaped", lost[("tensor", 1)])
        later = record_card.all_facts()[record_card.all_facts().index("tensor") + 1:]
        for fact in later:
            self.assertTrue(lost[(fact, None)].startswith("not run: a probe process could not be reaped"), fact)
        self.assertEqual(self.rows(table), ["hbm.read", "tensor m0"])
        self.assertEqual(json.loads(out.read_text()), table)

    def test_a_fact_that_hangs_in_every_measure_has_one_bound_across_its_processes(self):
        """A FACT'S BOUND IS ONE ACROSS ITS PROCESSES: a fact hanging in each measure is stopped once, at its bound from its
        first start; its measures left are written lost without a process, and every later fact still runs."""
        out = Path(tempfile.mkdtemp()) / "rates.json"
        bounds = record_card.FACT_MIN_S, record_card.FACT_RESERVE_S
        record_card.FACT_MIN_S, record_card.FACT_RESERVE_S = 1, 1
        try:
            after = len(record_card.all_facts()) - 1 - record_card.all_facts().index("tensor")
            table = record_card.probe_table(self.stand_in("hangs_each"), out, "abc", [], deadline_s=after + 6)
        finally:
            record_card.FACT_MIN_S, record_card.FACT_RESERVE_S = bounds
        self.assertEqual([(x["fact"], x.get("measure")) for x in table["lost"]], [("tensor", 1), ("tensor", 2)])
        self.assertIn("passed its bound", table["lost"][0]["how"])
        self.assertTrue(table["lost"][1]["how"].startswith("not run: the fact's bound passed"), table["lost"][1])
        self.assertEqual(self.rows(table), ["hbm.read", "tensor m0"])
        self.assertEqual(sorted(table["measured"]), sorted(f for f in record_card.all_facts() if f != "tensor"))

    def test_a_probe_that_starts_no_fact_starts_no_other(self):
        """A PROCESS THAT DOES NOT REACH THE CARD: no `fact` line START_S after it began, it is stopped, no process is started
        after it, and every fact is written lost in its table."""
        out = Path(tempfile.mkdtemp()) / "rates.json"
        saved = record_card.START_S
        record_card.START_S = 1
        began = time.monotonic()
        try:
            table = record_card.probe_table(self.stand_in("no_start"), out, "abc", [], deadline_s=60)
        finally:
            record_card.START_S = saved
        self.assertLess(time.monotonic() - began, 10)
        self.assertEqual([x["fact"] for x in table["lost"]], record_card.all_facts())
        self.assertTrue(all(x["how"].startswith("not run: a probe process did not start its first fact") for x in table["lost"]))
        self.assertEqual(table["rows"], [])
        self.assertEqual(json.loads(out.read_text()), table)

    def test_the_measure_a_process_ended_in_is_read_from_its_table(self):
        """The output not read to its end (no `fact tensor` line): the table's `partial` names the fact and the measure the
        process died in, so that measure alone is lost and the fact resumes after it, no measure run twice."""
        out = Path(tempfile.mkdtemp()) / "rates.json"
        table = record_card.probe_table(self.stand_in("quiet"), out, "abc", [])
        self.assertEqual([(x["fact"], x.get("measure")) for x in table["lost"]], [("tensor", 1)])
        self.assertEqual(self.rows(table), ["hbm.read", "tensor m0", "tensor m2"])

    def test_the_probe_reads_no_input_and_writes_to_the_recordings_file(self):
        """The probe's standard input is empty and its standard output goes to the recording's file, never the action's own
        streams (a process the driver holds keeps a stream it inherited open)."""
        out = Path(tempfile.mkdtemp()) / "rates.json"
        with tempfile.TemporaryFile() as caught:
            fd = os.dup(1)
            os.dup2(caught.fileno(), 1)
            try:
                record_card.probe_table(self.stand_in("fails"), out, "abc", [])
            finally:
                os.dup2(fd, 1)
                os.close(fd)
            caught.seek(0)
            self.assertNotIn(b"stand-in's standard output", caught.read())
        self.assertEqual(Path(str(out) + ".stdin").read_text(), "/dev/null")

    def test_the_output_is_read_without_moving_the_childs_offset(self):
        """`child_output.Lines`: complete lines alone, a partial last line kept for the next read and given by a final one, and
        the file's offset (the child's, shared with the runner's descriptor) never moved by a read."""
        with tempfile.TemporaryFile() as f:
            lines = child_output.Lines(f, echo=None)
            os.write(f.fileno(), b"fact a\nfa")
            self.assertEqual(lines.read(), ["fact a"])
            self.assertEqual(os.lseek(f.fileno(), 0, os.SEEK_CUR), 9)
            os.write(f.fileno(), b"ct b\npart")
            self.assertEqual(lines.read(), ["fact b"])
            self.assertEqual(lines.read(final=True), ["part"])
            self.assertEqual(os.lseek(f.fileno(), 0, os.SEEK_CUR), 18)

    def test_no_table_at_all_is_still_a_table_of_lost_facts(self):
        out = Path(tempfile.mkdtemp()) / "rates.json"
        table = record_card.probe_table(Path("/nonexistent/probe"), out, "abc", ["hbm.read"])
        self.assertEqual((table["rows"], [x["fact"] for x in table["lost"]]), ([], ["hbm.read"]))
        self.assertTrue(out.exists())

    def test_report_names_what_the_writer_would_refuse_and_writes_nothing(self):
        out = Path(tempfile.mkdtemp())
        subprocess.run([str(WRITER), str(out / "rates.json")], capture_output=True, text=True)
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), mock.patch.object(record_card, "stale", return_value=[]):
            self.assertEqual(record_card.report([out], out), 0)
        self.assertIn("invalid", buf.getvalue())
        self.assertIn("tensor m16n8k16 f16.f32", buf.getvalue())
        self.assertIn("clock evidence:", buf.getvalue())


def clocked(stream, rate, clock, nvml=None, **key):
    """A probe's row of a recording: `rate` in the stream's native unit, its one count's evidence the clock its launch ran
    at (and, given, the card's own SM clock NVML reported during it)."""
    return {"stream": stream, **key, "valid": True, "rate": rate, "sms": 132, "runs": [rate], "in_flight": 4, "plateau": True,
            "sweep": [{"in_flight": 4, "rate": rate, "clock_ghz": clock, **({} if nvml is None else {"nvml_sm_ghz": nvml}),
                       "per_cycle": rate, "runs": [rate]}],
            "probe": "made up", "check": "exact: made up"}


def recording(mhz, *rows):
    return {"format": "warpline-rates/2", "device": "NVIDIA H100 80GB HBM3", "sms": 132, "locked_mhz": mhz,
            "source": {"kind": "measured", "card": "NVIDIA H100 80GB HBM3", "probe": "abc"}, "rows": list(rows),
            "costs": [{"cost": "shared.port", "op": "cp.async.cg", "valid": True, "cycles": 0.29 if mhz == 1980 else 0.3,
                       "runs": [0.3], "probe": "made up", "check": "exact: made up"}]}


class Points(unittest.TestCase):
    """The probe recorded at several locked SM clocks: each row of the card a list of points, the clock its taken launch
    actually ran at (the tensor rows' throttled below the lock) and its rate there in its native unit."""

    def setUp(self):
        self.tables = [recording(mhz, clocked("tensor", rate, clock, shape="m16n8k16", dtype="f16.f32"),
                                 clocked("hbm.read", 3228.0, mhz / 1000))
                       for mhz, rate, clock in ((1980, 0.665, 1.87), (1200, 0.84, 1.2), (1500, 0.80, 1.5))]

    def test_the_cards_own_clock_is_recorded_beside_the_probes_for_each_count(self):
        """Each sweep count that carries both clocks is evidence: the two clocks, their ratio, whether they agree (within
        `CLOCK_TOLERANCE`) and whether a point is taken from it. A taken count whose clocks disagree refuses the recording (the
        probe's clock measurement is the fault); a count not taken (a light load's, which the points never read) is the
        evidence of the question and refuses nothing."""
        light = clocked("tensor", 0.84, 1.02, nvml=1.9, shape="m16n8k16", dtype="f16.f32")
        light["sweep"] = [{"in_flight": 2, "rate": 0.84, "clock_ghz": 1.02, "nvml_sm_ghz": 1.9, "runs": [0.84]},
                          {"in_flight": 16, "rate": 0.6645, "clock_ghz": 1.83, "nvml_sm_ghz": 1.9, "runs": [0.66]}]
        ev = record_card.clock_evidence([recording(1980, light)])
        self.assertEqual([(e["in_flight"], e["agree"], e["taken"]) for e in ev], [(2, False, False), (16, True, True)])
        self.assertEqual(ev[0]["ratio"], round(1.02 / 1.9, 4))
        self.assertEqual(record_card.clock_disagreements(ev), [])
        taken = clocked("tensor", 0.8, 1.0, nvml=1.9, shape="m16n8k16", dtype="f16.f32")
        off = record_card.clock_disagreements(record_card.clock_evidence([recording(1980, taken)]))
        self.assertEqual(len(off), 1)
        self.assertIn("the probe read 1.0 GHz, the card reported 1.9 GHz", off[0])
        self.assertEqual(record_card.clock_evidence([recording(1980, clocked("tensor", 0.8, 1.0, shape="m16n8k16", dtype="f16.f32"))]), [])

    def test_each_row_its_points(self):
        out = record_card.merged(self.tables)
        by = {r["stream"]: r for r in out["rows"]}
        self.assertEqual([(p["clock_ghz"], p["rate"]) for p in by["tensor"]["points"]],
                         [(1.2, 0.84), (1.5, 0.8), (1.87, 0.665)])
        #: THE CARD RECORDS FACTS ONLY: a point is its clock and rate; a row no probe's words, runs, count or check
        self.assertTrue(all(set(p) == {"clock_ghz", "rate"} for p in by["tensor"]["points"]))
        self.assertEqual(set(by["tensor"]), {"stream", "shape", "dtype", "sms", "points"})
        self.assertEqual(out["costs"], [{"cost": "shared.port", "op": "cp.async.cg", "cycles": 0.29}])
        rates = facts.rates_from(out)
        tensor = rates.row("tensor", "m16n8k16", "f16.f32")
        #: at the mma test's 1.80 GHz the nearest two are 1.87 and 1.5: the faster, 0.8
        self.assertEqual((pricing.rate_at(rates, tensor, 1.8), pricing.rate_at(rates, tensor, 1.0), tensor.rate), (0.8, 0.84, 0.84))
        #: a fact that does not move with the clock is its value
        self.assertEqual(by["hbm.read"], {"stream": "hbm.read", "sms": 132, "rate": 3228.0})
        #: the costs are the highest lock's recording's; no lock is the card's
        self.assertEqual((rates.costs[0].cycles, "locked_mhz" in out), (0.29, False))
        one = record_card.merged(self.tables[:1])
        self.assertEqual(one["rows"][0], {"stream": "tensor", "shape": "m16n8k16", "dtype": "f16.f32", "sms": 132, "rate": 0.665})
        self.assertTrue(all(set(r) <= set(record_card.KEEP) | {"rate"} for r in one["rows"]))

    def test_each_lock_takes_its_count_in_time(self):
        """A count that keeps too little in flight reads a clock below the lock (its SM's cycle counter undercounts while its
        warps idle) and a rate a cycle above the others': the point is the count that did the most work in time, at the
        clock its launch ran at."""
        row = clocked("tensor", 0.84, 1.02, shape="m16n8k16", dtype="f16.f32")
        row["sweep"] = [{"in_flight": 2, "rate": 0.84, "clock_ghz": 1.02, "runs": [0.84]},
                        {"in_flight": 16, "rate": 0.6645, "clock_ghz": 1.83, "runs": [0.66, 0.6645]}]
        out = record_card.merged([recording(1980, row), recording(1200, clocked("tensor", 0.66, 1.2, shape="m16n8k16",
                                                                                 dtype="f16.f32"))])
        point = out["rows"][0]["points"][-1]
        self.assertEqual(point, {"clock_ghz": 1.83, "rate": 0.6645})

    def test_a_row_a_situation_is_the_cards_row_of_its_points(self):
        """A probe writes a row a situation (a tensor row's warpgroups issuing at once and whether its steps form a chain):
        the card one row a stream and key, its points each its situation and clock; a chain measured in the SM's own
        cycles alone, timed at no clock, is one rate of no clock where every lock reads it alike, and refused where not."""
        def chain(rate):
            return {"stream": "tensor", "shape": "m64n8k16", "dtype": "bf16.f32", "warpgroups": 1, "chain": True, "valid": True,
                    "rate": rate, "sms": 132, "runs": [rate], "probe": "made up", "check": "exact: made up"}

        def wide(rate, clock):
            return {**clocked("tensor", rate, clock, shape="m64n8k16", dtype="bf16.f32"), "warpgroups": 4, "chain": False}

        out = record_card.merged([recording(1980, wide(0.5, 1.83), chain(0.22)), recording(1200, wide(0.5, 1.2), chain(0.22)),
                                  recording(900, wide(0.48, 0.9), chain(0.22))])
        self.assertEqual(out["rows"], [{"stream": "tensor", "shape": "m64n8k16", "dtype": "bf16.f32", "sms": 132, "points": [
            {"warpgroups": 4, "chain": False, "clock_ghz": 0.9, "rate": 0.48},
            {"warpgroups": 4, "chain": False, "clock_ghz": 1.2, "rate": 0.5},
            {"warpgroups": 4, "chain": False, "clock_ghz": 1.83, "rate": 0.5},
            {"warpgroups": 1, "chain": True, "rate": 0.22}]}])
        rates = facts.rates_from(out)
        row = rates.row("tensor", "m64n8k16", "bf16.f32")
        self.assertEqual((pricing.rate_at(rates, row, 1.0, {"chain": True}), pricing.rate_at(rates, row, 1.0, {"warpgroups": 4})),
                         (0.22, 0.5))
        with self.assertRaises(SystemExit) as e:
            record_card.merged([recording(1980, chain(0.22)), recording(1200, chain(0.2))])
        self.assertIn("timed at no clock and its rates differ", str(e.exception))
        one = record_card.merged([recording(1980, wide(0.5, 1.83), chain(0.22))])
        self.assertEqual(one["rows"][0]["points"], [{"warpgroups": 4, "chain": False, "rate": 0.5},
                                                    {"warpgroups": 1, "chain": True, "rate": 0.22}])

    def test_the_integer_step_and_the_register_a_widths_are_rows_of_their_own(self):
        """The warpgroup MMA's integer step (m64n64k32, u8.s32, A from a shared tile) and its value step at widths with A from
        registers (m64n24k16 ...) are each a `tensor` row, their points the situations they were measured in."""
        def point(shape, dtype, rate, a_registers):
            return {**clocked("tensor", rate, 1.83, shape=shape, dtype=dtype), "warpgroups": 4, "chain": False,
                    "a_registers": a_registers}

        out = record_card.merged([recording(1980, point("m64n64k32", "u8.s32", 1.0, False), point("m64n24k16", "bf16.f32", 0.9, True)),
                                  recording(1200, point("m64n64k32", "u8.s32", 1.0, False), point("m64n24k16", "bf16.f32", 0.9, True))])
        self.assertEqual([(r["shape"], r["dtype"], r["points"][0]["a_registers"]) for r in out["rows"]],
                         [("m64n64k32", "u8.s32", False), ("m64n24k16", "bf16.f32", True)])
        rates = facts.rates_from(out)
        self.assertEqual(pricing.rate_at(rates, rates.row("tensor", "m64n64k32", "u8.s32"), 1.83, {"warpgroups": 4, "a_registers": False}), 1.0)

    def test_a_recording_before_situations_reads_as_its_probe_ran_it(self):
        """The H100's card's recordings (the probe at e6b937d) state no situation and hold `wgmma.step` costs: `--legacy`
        reads each tensor row in the situation that probe ran it and each step cost as a chain row, its 4 warp instructions
        over the step's cycles; a recording of another probe is refused."""
        old = {**recording(1980, {**clocked("tensor", 0.66, 1.83, shape="m16n8k16", dtype="f16.f32")}),
               "source": {"kind": "measured", "card": "NVIDIA H100 80GB HBM3", "probe": record_card.LEGACY[0]}}
        for r in old["rows"]:
            del r["valid"]
        old["costs"] = [{"cost": "wgmma.step", "shape": "m64n8k16", "dtype": "bf16.f32", "cycles": 18.0, "runs": [18.0, 18.5],
                         "probe": "made up", "check": "exact: made up"},
                        {"cost": "shared.port", "op": "cp.async.cg", "cycles": 0.29, "runs": [0.3], "probe": "made up",
                         "check": "exact: made up"}]
        read = record_card.legacy(old)
        self.assertEqual(record_card.invalid(read), [])
        self.assertEqual([(r["shape"], r["warpgroups"], r["chain"]) for r in read["rows"]],
                         [("m16n8k16", 4, False), ("m64n8k16", 1, True)])
        self.assertAlmostEqual(read["rows"][1]["rate"], 4 / 18)
        self.assertEqual([c["cost"] for c in read["costs"]], ["shared.port"])
        facts.rates_from(read)
        with self.assertRaises(SystemExit) as e:
            record_card.legacy(recording(1980))
        self.assertIn("--legacy reads recordings of the probe at", str(e.exception))

    def test_a_clock_independent_row_recorded_once_is_one_rate(self):
        """THE B200's RECORDING: every fact at the highest lock, below it the streams the SM clock moves alone (`clocked_facts`,
        the schema's clock-situated streams): a clock-independent row is the highest lock's one rate of no clock, a clocked
        row its points, and a clocked row a lock lacks is refused."""
        self.assertEqual(record_card.clocked_facts(), ["hbm.read", "hbm.write", "hbm", "l2.own", "l2.shared", "global.reduce",
                                                       "hbm.scatter", "l2.atomic", "bulk.rows", "handoff"])
        once = [recording(1980, clocked("tensor", 0.665, 1.87, shape="m16n8k16", dtype="f16.f32"), clocked("hbm.read", 3300.0, 1.98)),
                recording(1200, clocked("hbm.read", 2500.0, 1.2)), recording(900, clocked("hbm.read", 2000.0, 0.9))]
        by = {r["stream"]: r for r in record_card.merged(once)["rows"]}
        self.assertEqual(by["tensor"], {"stream": "tensor", "shape": "m16n8k16", "dtype": "f16.f32", "sms": 132, "rate": 0.665})
        self.assertEqual([(p["clock_ghz"], p["rate"]) for p in by["hbm.read"]["points"]], [(0.9, 2000.0), (1.2, 2500.0), (1.98, 3300.0)])
        with self.assertRaises(SystemExit) as e:
            record_card.merged([once[0], once[1], recording(900)])
        self.assertIn("holds no row", str(e.exception))

    def test_a_missing_row_and_a_lock_twice_are_refused(self):
        lacking = [*self.tables[:2], {**self.tables[2], "rows": self.tables[2]["rows"][1:]}]
        with self.assertRaises(SystemExit) as e:
            record_card.merged(lacking)
        self.assertIn("holds no row", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            record_card.merged([self.tables[0], self.tables[0]])
        self.assertIn("each a recording at its own locked clock", str(e.exception))



class Stored(unittest.TestCase):
    """THE RECORDING IN THE RESULTS STORE (T300, docs/specs/floor/floor.md#the-probes): `//probes/record:h100.sample` writes the 8 locks'
    tables as one sample directory (the store step's contract) at the label `@warpline//probes/record:h100`; stored, its folder's
    `h100_*` are what `record_card --from` reads, and the card cites the sample it was built from."""
    LABEL = "@warpline//probes/record:h100"

    def recordings(self, root):
        out = []
        for mhz in (1200, 1980):
            where = root / f"h100_{mhz:04d}"
            where.mkdir(parents=True)
            table = recording(mhz, clocked("hbm.read", 3228.0, mhz / 1000))
            table["source"]["probe"] = "a" * 40
            table["about"] = "probes/sm90a.cu: a made-up recording"
            (where / "rates.json").write_text(json.dumps(table))
            out.append(where)
        return out

    def test_the_sample_names_the_probe_the_card_the_locks_and_keeps_each_table_unchanged(self):
        root = Path(tempfile.mkdtemp())
        out = sample.build(self.LABEL, self.recordings(root / "rec"), root / "sample")
        doc = json.loads((out / "sample.json").read_text())
        self.assertEqual((doc["label"], doc["output"], doc["timing"], doc["error"]), (self.LABEL, "recording.json", True, None))
        self.assertEqual(doc["parts"], ["h100_1200/rates.json", "h100_1980/rates.json"])
        self.assertEqual(doc["semantics"]["locks_mhz"], [1200, 1980])
        self.assertEqual(doc["provenance"]["checkouts"]["warpline"]["git_sha"], "a" * 40)
        self.assertIsNone(doc["provenance"]["checkouts"]["warpline"]["diff_sha256"])
        manifest = json.loads((out / "recording.json").read_text())
        self.assertEqual(manifest["tables"], {"1200": "h100_1200/rates.json", "1980": "h100_1980/rates.json"})
        for name in ("h100_1200", "h100_1980"):
            self.assertEqual((out / name / "rates.json").read_bytes(), (root / "rec" / name / "rates.json").read_bytes())

    def test_a_lock_with_no_rows_or_no_table_is_stored_and_named_never_refused(self):
        """THE STORE JUDGES NOTHING: a lock whose table holds no row (its every fact lost) is stored and named `empty`, one with
        no table named `missing`; the rest stored as they are."""
        root = Path(tempfile.mkdtemp())
        rec = self.recordings(root / "rec")
        lost = {"format": "warpline-observations/1", "device": "", "sms": 0, "locked_mhz": 900, "rows": [],
                "source": {"kind": "measured", "card": "", "probe": "a" * 40}, "lost": [{"fact": "hbm.read", "how": "x"}]}
        (root / "rec" / "h100_0900").mkdir()
        (root / "rec" / "h100_0900" / "rates.json").write_text(json.dumps(lost))
        (root / "rec" / "h100_1050").mkdir()
        out = sample.build(self.LABEL, [*rec, root / "rec" / "h100_0900", root / "rec" / "h100_1050"], root / "sample")
        manifest = json.loads((out / "recording.json").read_text())
        self.assertEqual((manifest["empty"], manifest["missing"], manifest["lost"]), (["h100_0900"], ["h100_1050"], {"h100_0900": ["hbm.read"]}))
        self.assertEqual(manifest["locks_mhz"], [1200, 1980])
        self.assertIn("h100_0900/rates.json", json.loads((out / "sample.json").read_text())["parts"])

    def test_a_dirty_probe_or_two_commits_are_not_a_recording_the_store_keeps(self):
        root = Path(tempfile.mkdtemp())
        rec = self.recordings(root / "rec")
        table = json.loads((rec[0] / "rates.json").read_text())
        table["source"]["probe"] = "a" * 40 + "-dirty"
        (rec[0] / "rates.json").write_text(json.dumps(table))
        with self.assertRaises(SystemExit) as e:
            sample.build(self.LABEL, rec, root / "s")
        self.assertIn("not one", str(e.exception))
        table["source"]["probe"] = "a" * 40
        (rec[1] / "rates.json").write_text(json.dumps({**json.loads((rec[1] / "rates.json").read_text()),
                                                       "source": {**table["source"], "probe": "b" * 40 + "-dirty"}}))
        (rec[0] / "rates.json").write_text(json.dumps({**table, "source": {**table["source"], "probe": "b" * 40 + "-dirty"}}))
        with self.assertRaises(SystemExit) as e:
            sample.build(self.LABEL, rec, root / "s2")
        self.assertIn("dirty", str(e.exception))

    def test_the_card_cites_the_stored_sample_it_was_built_from_and_a_loose_directory_none(self):
        root = Path(tempfile.mkdtemp())
        folder = root / "records" / "warpline" / "probes" / "record" / "h100" / "20261202T000000Z-abcd1234"
        folder.mkdir(parents=True)
        (folder.parent / f"{folder.name}.json").write_text(json.dumps({"label": self.LABEL, "run": folder.name}))
        parts = [folder / "h100_1200", folder / "h100_1980"]
        self.assertEqual(record_card.recording_cited(parts),
                         f"{self.LABEL} sample {folder.name} (data:records/warpline/probes/record/h100/{folder.name})")
        loose = self.recordings(root / "loose")
        self.assertIsNone(record_card.recording_cited(loose))
        tables = [recording(1200, clocked("hbm.read", 3228.0, 1.2)), recording(1980, clocked("hbm.read", 3228.0, 1.98))]
        for t in tables:
            t["about"] = "probes/sm90a.cu: made up"
        self.assertIn("built from the recording " + self.LABEL, record_card.merged(tables, record_card.recording_cited(parts))["about"])
        self.assertNotIn("built from", record_card.merged(tables)["about"])

    def test_a_card_from_a_sample_a_lock_cites_each(self):
        """A STORE A LOCK (the B200's): each lock's table its own sample at its own label, the card citing every one."""
        root = Path(tempfile.mkdtemp())
        parts, want = [], []
        for lock, run in (("b200_1800", "20261215T000000Z-aaaa0001"), ("b200_1950", "20261215T001000Z-aaaa0002")):
            folder = root / "records" / "warpline" / "probes" / "record" / lock / run
            folder.mkdir(parents=True)
            label = f"@warpline//probes/record:{lock}"
            (folder.parent / f"{run}.json").write_text(json.dumps({"label": label, "run": run}))
            parts.append(folder / lock)
            want.append(f"{label} sample {run} (data:records/warpline/probes/record/{lock}/{run})")
        self.assertEqual(record_card.recording_cited(parts), "; ".join(want))
        self.assertIsNone(record_card.recording_cited([*parts, *self.recordings(root / "loose")]))

    def test_a_directory_with_no_table_is_refused_naming_it(self):
        """A `--from` directory that is no lock's recording (the diagnostics' `b200_check`, beside the locks in the store) is
        refused by name, before anything is read or written."""
        where = Path(tempfile.mkdtemp()) / "b200_check"
        where.mkdir()
        (where / "diagnostics.json").write_text("{}")
        with self.assertRaises(SystemExit) as e:
            record_card.written_from([where], where.parent)
        self.assertIn(f"{where} holds no table", str(e.exception))

    def test_a_set_whose_every_fact_lock_is_missing_is_refused(self):
        """The highest lock read must have measured every fact (or named it lost): the lower locks' `--clocked-only` tables
        alone are no card, never one of clocked rows with 1800 MHz as its top."""
        def lock(mhz, done, lost=()):
            return {"locked_mhz": mhz, "measured": list(done), "lost": [{"fact": f, "how": "x"} for f in lost]}
        clocked_only = record_card.clocked_facts()
        every = record_card.all_facts()
        with self.assertRaises(SystemExit) as e:
            record_card.holds_every_fact([lock(1650, clocked_only), lock(1800, clocked_only)])
        self.assertIn("the highest lock read, 1800 MHz, did not measure cc,", str(e.exception))
        self.assertIn("tensor", str(e.exception))
        record_card.holds_every_fact([lock(1800, clocked_only), lock(1950, every)])
        record_card.holds_every_fact([lock(1800, clocked_only), lock(1950, [f for f in every if f != "tensor"], ["tensor"])])
        record_card.holds_every_fact([recording(1200), recording(1980)])  # before observations: no `measured`, every fact

    def test_the_writer_refuses_the_lower_locks_alone(self):
        """Through `written_from`, on the probe's tables as written (the judged form keeps no `measured`): two
        `--clocked-only` locks are refused before anything is written."""
        root = Path(tempfile.mkdtemp())
        dirs = []
        for mhz in (1650, 1800):
            where = root / f"b200_{mhz}"
            where.mkdir()
            subprocess.run([str(WRITER), str(where / "rates.json")], capture_output=True, text=True)
            table = json.loads((where / "rates.json").read_text())
            table.update(locked_mhz=mhz, measured=record_card.clocked_facts(), source={**table.get("source", {}), "probe": "abc"})
            (where / "rates.json").write_text(json.dumps(table))
            dirs.append(where)
        with mock.patch.object(record_card, "probe_commit", return_value="abc"), self.assertRaises(SystemExit) as e:
            record_card.written_from(dirs, root)
        self.assertIn("the highest lock read, 1800 MHz, did not measure", str(e.exception))


THROTTLED = json.loads((Path(__file__).parent / "fixtures" / "clock_throttled.json").read_text())
#: the B200's stored locks (their headers, `l2.own` and `l2.shared` rows, and the 1950 MHz lock's tcgen05 tensor rows)
B200 = json.loads((Path(__file__).parent / "fixtures" / "b200_locks.json").read_text())
E287 = "e287ee71faf26289b7df7630d0c494179fc9e1a4"


class Judged(unittest.TestCase):
    """THE WRITER JUDGES THE PROBE'S OBSERVATIONS (`judged`): a hang, a cost at or below zero, an L2-bound cost or measure at
    every lock as its points."""

    @staticmethod
    def observed(kind_key: dict, runs, clock=1.9, checks=((1, 0),), gave_up=0, stopped=False, **more):
        return {**kind_key, "sms": 132, "checks": [{"what": "x", "checked": c, "wrong": w} for c, w in checks],
                "waits_gave_up": gave_up, **({"stopped": True} if stopped else {}),
                "sweep": [{"in_flight": n, "runs": r, "run_clocks": [clock] * len(r), "sms": 132, "nvml_sm_ghz": clock}
                          for n, r in runs], "probe": "made up", **more}

    def table(self, mhz, **kinds):
        return {"format": "warpline-observations/1", "device": "NVIDIA B200", "sms": 132, "locked_mhz": mhz,
                "source": {"kind": "measured", "card": "NVIDIA B200", "probe": "abc"}, "rows": [], **kinds}

    def test_a_hang_is_invalid_and_says_so(self):
        hung = self.observed({"stream": "tensor", "shape": "m128n64k16", "dtype": "bf16.f32"}, [(4, [0.5])], gave_up=3, stopped=True)
        (r,) = record_card.judged(self.table(1950, rows=[hung]))["rows"]
        self.assertEqual(r["valid"], False)
        self.assertIn("3 bounded waits gave up (a hang): its sweep stopped there", r["invalid"])
        (r,) = record_card.judged(self.table(1950, rows=[self.observed({"stream": "tensor"}, [(4, [])])]))["rows"]
        self.assertIn("no run was measured", r["invalid"])

    def test_a_cost_at_or_below_zero_is_invalid_not_a_crash(self):
        port = self.observed({"cost": "shared.port", "op": "cp.async.cg"}, [(0, [0.3, -0.01])], one_count=True)
        (c,) = record_card.judged(self.table(1950, costs=[port]))["costs"]
        self.assertEqual((c["valid"], c["cycles"]), (False, -0.01))
        self.assertIn("at or below zero", c["invalid"])

    def test_an_l2_bound_cost_and_measure_are_points_at_every_lock(self):
        def at(mhz, cycles, rate, clock):
            reduce = self.observed({"cost": "global.reduce", "op": "red.global.add.f32", "rows": "own"},
                                   [(4, [cycles * 1.1]), (8, [cycles]), (16, [cycles * 1.001])], clock=clock)
            copy = self.observed({"measure": "handoff", "op": "cp.async.landed", "warps": 1, "batch": 1}, [(1, [rate])], clock=clock,
                                 one_count=True)
            fence = self.observed({"measure": "handoff", "op": "fence.acq_rel.cta", "warps": 1, "batch": 8}, [(8, [0.25])],
                                  clock=clock, one_count=True)
            row = self.observed({"stream": "hbm.read"}, [(4, [3000.0]), (8, [3000.0])], clock=clock)
            return record_card.judged(self.table(mhz, rows=[row], costs=[reduce], measures=[copy, fence]))
        tables = [at(1950, 12.0, 0.01, 1.95), at(900, 6.0, 0.02, 0.9)]
        kept, why = record_card.refused(tables)
        self.assertEqual(why, [])
        out = record_card.merged(kept)
        self.assertEqual(out["costs"][0]["points"], [{"clock_ghz": 0.9, "cycles": 6.0}, {"clock_ghz": 1.95, "cycles": 12.0}])
        copy, fence = out["measures"]
        self.assertEqual(copy["points"], [{"clock_ghz": 0.9, "rate": 0.02}, {"clock_ghz": 1.95, "rate": 0.01}])
        self.assertEqual((fence["rate"], "points" in fence), (0.25, False))
        rates = facts.rates_from(out)
        cost = rates.cost("global.reduce", "red.global.add.f32", "own")
        self.assertEqual((cost.cycles, cost.points), (6.0, ((0.9, 6.0), (1.95, 12.0))))
        self.assertEqual([p.clock_ghz for p in cost.row(132).points], [0.9, 1.95])
        self.assertEqual(rates.measure("handoff", "cp.async.landed", 1, 1, sms=132).points, ((0.9, 0.02), (1.95, 0.01)))
        #: a clocked measure a lower lock lacks is refused at every lock
        tables[1]["measures"] = tables[1]["measures"][1:]
        kept, why = record_card.refused(tables + [at(1200, 9.0, 0.015, 1.2)])
        self.assertTrue(any("handoff cp.async.landed 1 1: missing at a lock" in w for w in why), why)
        self.assertEqual([m["op"] for m in record_card.merged(kept)["measures"]], ["fence.acq_rel.cta"])


class Saturation(unittest.TestCase):
    """THE CLOCK RULE (docs/specs/probes/clocks.md#saturation): a taken count that SATURATES its pipe (its counter did not undercount,
    its rate a cycle at its row's plateau) keeps the probe's clock, its disagreement with the card's logged as throttled; one that
    does not saturate still refuses the recording. The fixtures are the H100's stored recordings' throttled points."""

    def tables(self, name):
        return [dict(t, rows=[dict(r) for r in t["rows"]]) for t in THROTTLED["samples"][name]]

    def test_the_stored_throttled_points_are_taken_and_logged(self):
        taken = {"20261202T065901Z-f81d36bf": (1800, 3, True, 1), "20261202T122350Z-0d8479b3": (1980, 4, True, 1),
                 "20261208T030459Z-561478-37daa4c4": (1980, 2, False, 4)}
        for name in THROTTLED["samples"]:
            evidence = record_card.clock_evidence(self.tables(name))
            self.assertEqual(record_card.clock_disagreements(evidence), [], name)
            off = [e for e in evidence if e["taken"] and not e["agree"]]
            self.assertTrue(all(e["saturated"] for e in off), name)
            self.assertEqual([(e["locked_mhz"], e["warpgroups"], e["chain"], e["in_flight"]) for e in off],
                             [taken[name]] if name in taken else [], name)
            self.assertEqual(len(record_card.clock_throttled(evidence)), len(off), name)

    def test_an_unsaturated_disagreement_still_refuses(self):
        tables = self.tables("20261208T030459Z-561478-37daa4c4")
        #: the taken 1980 MHz count made unsaturated: its rate a cycle 6% under its row's plateau, its clock as recorded
        for t in tables:
            for r in t["rows"]:
                if t["locked_mhz"] == 1980 and r["warpgroups"] == 2 and r["chain"] is False:
                    r["sweep"] = [dict(p, per_cycle=p["per_cycle"] * 0.94) if p["in_flight"] == 4 else p for p in r["sweep"]]
        evidence = record_card.clock_evidence(tables)
        off = record_card.clock_disagreements(evidence)
        self.assertEqual(len(off), 1)
        self.assertIn("at 1980 MHz, 4 in flight", off[0])
        self.assertEqual(record_card.clock_throttled(evidence), [])

    def test_an_undercounted_count_never_saturates(self):
        tables = self.tables("20261208T030459Z-561478-37daa4c4")
        for t in tables:
            for r in t["rows"]:
                if t["locked_mhz"] == 1980 and r["warpgroups"] == 2 and r["chain"] is False:
                    r["sweep"] = [dict(p, counter_ghz=0.9) if p["in_flight"] == 4 else p for p in r["sweep"]]
        self.assertEqual(len(record_card.clock_disagreements(record_card.clock_evidence(tables))), 1)


def b200(mhz: int) -> dict:
    """A stored B200 lock's table as the probe wrote it (a copy)."""
    return copy.deepcopy(B200["locks"][str(mhz)])


class DeviceClock(unittest.TestCase):
    """A DEVICE STREAM'S CLOCK IS THE CARD'S (docs/specs/probes/clocks.md#device-streams), on the B200's stored locks: the SM's counter
    read the L2's counts at 0.87 to 0.99 of NVML's at every lock, 141 of 200 beyond 5%, each of those taking NVML's clock, its
    counter's beside it, its rate a nanosecond unchanged, and no point's clock disagrees; an SM's own stream keeps the check."""

    def tables(self):
        return [record_card.judged(b200(mhz)) for mhz in (900, 1050, 1200, 1350, 1500, 1650, 1800, 1950)]

    def test_every_l2_count_whose_counter_disagrees_takes_the_cards_clock(self):
        raw = {(t["locked_mhz"], i, p["in_flight"]): p for t in map(b200, (900, 1950))
               for i, r in enumerate(t["rows"]) if r["stream"].startswith("l2") for p in r["sweep"]}
        moved = kept = 0
        for t in (record_card.judged(b200(900)), record_card.judged(b200(1950))):
            for i, r in enumerate(t["rows"]):
                if not r["stream"].startswith("l2"):
                    continue
                for q in r["sweep"]:
                    p = raw[(t["locked_mhz"], i, q["in_flight"])]
                    best = max(range(len(p["runs"])), key=lambda k: p["runs"][k])
                    self.assertEqual(q["runs"], p["runs"])
                    if abs(p["run_clocks"][best] / p["nvml_sm_ghz"] - 1) > record_card.CLOCK_TOLERANCE:
                        moved += 1
                        self.assertEqual((q["clock_ghz"], q["counter_ghz"]), (p["nvml_sm_ghz"], round(sum(p["run_clocks"]) / len(p["run_clocks"]), 6)))
                    else:
                        kept += 1
                        self.assertEqual((q["clock_ghz"], "counter_ghz" in q), (round(p["run_clocks"][best], 6), False))
        self.assertGreater(moved, 0)
        self.assertGreater(kept, 0)

    def test_no_point_disagrees_and_each_l2_point_is_at_the_cards_clock(self):
        tables = self.tables()
        evidence = record_card.clock_evidence(tables)
        self.assertEqual(record_card.clock_disagreements(evidence), [])
        self.assertEqual([e for e in evidence if e["stream"].startswith("l2") and not e["agree"]], [])
        kept, _ = record_card.refused([dict(t, rows=[r for r in t["rows"] if r["stream"].startswith("l2")]) for t in tables])
        own = next(r for r in record_card.merged(kept)["rows"] if r["stream"] == "l2.own")
        self.assertEqual([p["clock_ghz"] for p in own["points"]], [0.9, 1.05, 1.2, 1.35, 1.5, 1.65, 1.8, 1.845])

    def test_an_sm_streams_disagreement_still_refuses(self):
        t = b200(1950)
        row = next(r for r in t["rows"] if r["stream"] == "tensor")
        for p in row["sweep"]:
            p["run_clocks"] = [c * 0.9 for c in p["run_clocks"]]
        evidence = record_card.clock_evidence([record_card.judged(t)])
        self.assertTrue(any(e["stream"] == "tensor" and e["taken"] and not e["agree"] for e in evidence))


class HeldToItsProbe(unittest.TestCase):
    """EACH FACT HELD TO ITS TABLE'S PROBE (docs/specs/floor/floor.md#the-probes), on the B200's stored locks (the probe at e287ee7):
    a fact whose measuring files changed since is refused, naming them, and the rest written; the tensor fact recorded alone at
    1950 MHz since is taken from its own table, in the lock's order, and cited by the card."""
    NEW = "f" * 40

    @staticmethod
    def moved(checkout, commit, descriptor, fact, at):
        """tcgen05.cuh changed since e287ee7: the tensor fact's and tmem.access's file."""
        return ["probes/common/tcgen05.cuh"] if commit == E287 and fact in ("tensor", "tmem.access") else []

    def tensor_alone(self):
        t = b200(1950)
        t["source"] = {**t["source"], "probe": self.NEW}
        t["rows"] = [dict(r, probe="warp 0 issuing") for r in t["rows"] if r["stream"] == "tensor"]
        t["measured"] = ["tensor"]
        return t

    def run_by_fact(self, *tables):
        with mock.patch.object(record_card, "stale", side_effect=self.moved):
            return record_card.by_fact([(Path(f"t{i}"), t) for i, t in enumerate(tables)], Path("."))

    def test_a_fact_whose_files_changed_is_refused_naming_them(self):
        (t1800, t1950), why = self.run_by_fact(b200(1950), b200(1800))
        self.assertEqual(why, [f"1950 MHz: tensor: its files changed since its table's probe {E287[:12]}: probes/common/tcgen05.cuh "
                               f"(record it again from this checkout)",
                               f"1950 MHz: tmem.access: its files changed since its table's probe {E287[:12]}: "
                               f"probes/common/tcgen05.cuh (record it again from this checkout)"])
        self.assertEqual({r["stream"] for r in t1950["rows"]}, {"l2.own", "l2.shared"})
        self.assertIn("tensor", t1950["measured"])
        self.assertEqual((t1800["locked_mhz"], "probes" in t1950), (1800, False))

    def test_a_fact_recorded_alone_since_is_taken_from_its_table_and_cited(self):
        old = b200(1950)
        (t1800, t1950), why = self.run_by_fact(b200(1800), old, self.tensor_alone())
        self.assertEqual([w.split(":")[1].strip() for w in why], ["tmem.access"])
        self.assertEqual([r["stream"] for r in t1950["rows"]], [r["stream"] for r in old["rows"]])
        self.assertEqual({r.get("probe") for r in t1950["rows"] if r["stream"] == "tensor"}, {"warp 0 issuing"})
        self.assertEqual(t1950["source"]["probe"], E287)
        self.assertEqual(t1950["probes"], {self.NEW: ["tensor"]})
        self.assertEqual(t1950["measured"], old["measured"])
        tables = [record_card.judged(t) for t in (t1800, t1950)]
        kept, _ = record_card.refused(tables)
        self.assertIn(f"; tensor measured by the probe at {self.NEW[:12]}", record_card.merged(kept)["about"])

    def test_a_fact_two_tables_hold_at_one_lock_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            self.run_by_fact(b200(1950), self.tensor_alone(), self.tensor_alone())
        self.assertIn("1950 MHz: tensor is measured at its probe by t1, t2: give one", str(e.exception))

    def test_stale_reads_the_files_and_the_descriptors_answer(self):
        root = Path(tempfile.mkdtemp())
        (root / "probes" / "common").mkdir(parents=True)
        (root / "probes" / "common" / "rate.cuh").write_text('#include "base.cuh"\nconstexpr Measure tc_rate(int n) { return {}; }\n')
        (root / "probes" / "common" / "base.cuh").write_text("// the base\n")
        answer = 'constexpr Answer kX[] = {\n    {"tensor", tc_rate(64)},  // a comment\n    {"cc", tc_rate(1)},\n};\n'
        (root / "probes" / "sm100a.cu").write_text(answer)
        self.assertEqual(record_card.measuring_files(root, "probes/sm100a.cu", "tensor"),
                         (sorted(["probes/common/base.cuh", "probes/common/rate.cuh", *record_card.PROGRAM_FILES]),
                          '{"tensor", tc_rate(64)}'))
        ok = subprocess.CompletedProcess([], 0, "", "")
        with mock.patch.object(record_card, "probe_commit", return_value="own"), \
                mock.patch.object(record_card, "_git", return_value=ok), \
                mock.patch.object(record_card, "changed_since", return_value=[]) as changed, \
                mock.patch.object(record_card, "descriptor_at", return_value=answer.replace("tc_rate(64)", "tc_rate(128)")):
            at: dict = {}
            self.assertEqual(record_card.stale(root, "own", "probes/sm100a.cu", "tensor", at), [])
            self.assertEqual(record_card.stale(root, "abc", "probes/sm100a.cu", "tensor", at),
                             ["probes/sm100a.cu (its answer for tensor)"])
            self.assertEqual(record_card.stale(root, "abc", "probes/sm100a.cu", "cc", at), [])
            self.assertEqual(changed.call_args.args[1:], ("abc", sorted(["probes/common/base.cuh", "probes/common/rate.cuh",
                                                                         *record_card.PROGRAM_FILES])))
            self.assertEqual(record_card.stale(root, "abc-dirty", "probes/sm100a.cu", "cc", at),
                             ["its probe abc-dirty had uncommitted changes, which no checkout holds"])


if __name__ == "__main__":
    unittest.main()
