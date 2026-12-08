"""THE SESSION AND THE OVERLAP (docs/guides/run-layer.md#a-session): `warpline session SPEC -o DIR` runs one build under one setting
of the instruments into DIR with its run manifest and `session.json`; `warpline overlap SESSION... -o DIR` composes sessions of one
kernel -- one `kernel`, its builds at places that differ in how they are instrumented -- into the recorder's variant set and has
the recorder merge it. The task and the profiler are `tests/run_stub.py`'s
stand-ins (as `tests/test_run.py`'s), the sampled pages a synthetic series, so no test needs a GPU."""
import json
import unittest
import os
import sys

from tests.recorder.helpers import hump, synth, write_csv
from tests.test_run import PLACE, STUB, Run, call
from warpline import manifest, session


#: a sampled launch's period, in samples
P = 2.6

#: THE KERNEL, one name for every build of it, and two of its builds' places as the profiler prints them: the plain build and the
#: coarse-stamped one, which differ in one template argument (the stamp level), as a kernel whose stamp level is a template
#: argument does
KERNEL = "sample::carry_cta_kernel"
PLAIN = "void sample::carry_cta_kernel<(int)2, (int)64, (int)1024, (int)1, (int)0>(Params)"
COARSE = "void sample::carry_cta_kernel<(int)2, (int)64, (int)1024, (int)1, (int)1>(Params)"


def samples(path, period, n=200):
    """A launch's sampled export: three stall series with a hump each."""
    return write_csv(path, {"barrier": synth(hump(0.3, 0.12, 8.0, 1.0), period, n, seed=1, noise=0.2),
                            "wait": synth(hump(0.6, 0.12, 5.0, 1.0), period, n, seed=2, noise=0.2)})


#: THE BUILD every session here runs its kernel from: the stub task's own file, so the sessions are one build
BUILD = manifest.digest_of(STUB)


def spec(name, **fields):
    return {"format": session.FORMAT, "kernel": KERNEL, "place": PLACE, "binary": str(STUB), "name": name, **fields}


class Written(Run):
    def write(self, doc, name="spec.json"):
        path = self.tmp / name
        path.write_text(json.dumps(doc))
        return str(path)

    def session(self, doc):
        out = self.tmp / "sessions" / doc["name"]
        code, _, err = call(["session", self.write(doc, doc["name"] + ".spec.json"), "-o", str(out)])
        self.assertEqual(code, 0, err)
        return out


class Spec(Written):
    def refused(self, doc, needle):
        code, _, err = call(["session", self.write(doc), "-o", str(self.out)])
        self.assertEqual(code, 2)
        self.assertIn(needle, err)
        self.assertFalse(self.out.exists())                      # refused before anything is made or run

    def test_a_spec_is_one_build_under_an_instrument(self):
        task = [sys.executable, str(STUB), "task"]
        self.refused(spec("a", command=task), "a session takes an instrument")
        self.refused(spec("a", command=task, stamps=True, colour=1), "unknown fields ['colour']")
        self.refused(spec("a", command=task, stamps=True, lines="l.txt"), "`lines` groups a profile's samples")
        self.refused(spec("a b", command=task, stamps=True), "a directory name")
        self.refused(spec("a", command=task, stamps=True, conditions=[]), "`conditions` is an object")
        self.refused({**spec("a", command=task, stamps=True), "format": "warpline-session/3"}, session.FORMAT)
        no_binary = spec("a", command=task, stamps=True)
        del no_binary["binary"]
        self.refused(no_binary, "the spec names its build's binary")
        self.refused(spec("a", command=task, stamps=True, binary=str(self.tmp / "gone.so")), "cannot be read")
        no_place = spec("a", command=task, stamps=True)
        del no_place["place"]
        self.refused(no_place, "the spec names its build's place")
        self.refused({**spec("a", command=task, stamps=True), "kernel": ""}, "the spec names its kernel")


class Session(Written):
    def test_a_session_runs_its_reps_and_records_what_it_collected_and_ran_under(self):
        task = [sys.executable, str(STUB), "task"]
        doc = spec("coarse", command=[*task, "--record", self.record("p0"), "p0", "--record", self.record("p1"), "p1"],
                   stamps=True, reps=2, conditions={"flush": "l2"})
        code, out, err = call(["session", self.write(doc), "-o", str(self.out)])
        self.assertEqual(code, 0, err)
        self.assertTrue((self.out / "run.manifest.json").is_file())
        made = json.loads((self.out / session.SESSION_FILE).read_text())
        self.assertEqual((made["name"], made["plain"], made["reps"], made["conditions"]), ("coarse", False, 2, {"flush": "l2"}))
        self.assertEqual((made["format"], made["kernel"], made["place"]), (session.DIR_FORMAT, KERNEL, PLACE))
        #: the run manifest is of this build: its place, never the kernel's name every build shares
        manifest = json.loads((self.out / "run.manifest.json").read_text())
        self.assertEqual([p["place"] for p in manifest["places"] if p["kernel"]], [PLACE])
        self.assertEqual(made["records"], ["records/p0.record.json", "records/p1.record.json"])
        self.assertEqual(made["instruments"], {"stamps": True, "profile": []})
        self.assertIn("session.json", out)
        #: its summary, printed and kept: the build and what it ran under, the stamps' launch and phases over both records
        summary = (self.out / session.SUMMARY_FILE).read_text()
        self.assertIn(summary, out)
        self.assertIn(f"session coarse: kernel {KERNEL}", summary)
        self.assertIn(f"build: {PLACE}", summary)
        self.assertIn("2 rep(s) under stamps", summary)
        self.assertIn("conditions: the card's own SM clock; flush l2", summary)
        self.assertIn("stamps (the median over the records):", summary)
        self.assertIn("the median of 2 of 2 record(s)", summary)
        self.assertNotIn("samples:", summary)                                    # nothing sampled: no section
        self.assertNotIn("the run's floor", summary)
        #: THE BUILD in every file it writes: the binary's sha256, its short form on the summary's second line
        self.assertEqual((made["build"], manifest["build"]), (BUILD, BUILD))
        self.assertEqual(summary.splitlines()[1], f"  binary: sha256 {BUILD[:12]}")

    def test_a_listing_of_another_build_is_refused_before_the_run(self):
        listing = self.tmp / "other.lines"
        listing.write_text(f"{manifest.LISTING_MARK}{'0' * 64} other.so\n")
        task = [sys.executable, str(STUB), "task"]
        code, _, err = call(["session", self.write(spec("p", command=task, profile=["SourceCounters"], lines=str(listing))),
                             "-o", str(self.out)])
        self.assertEqual(code, 2)
        self.assertIn(f"session p's binary and listing are of different builds, refused: its binary ({STUB}) is of build "
                      f"sha256 {BUILD}; its listing ({listing}) is of build sha256 {'0' * 64}", err)
        self.assertFalse(self.out.exists())

    def test_a_failed_run_fails_the_session(self):
        doc = spec("bad", command=[sys.executable, str(STUB), "task", "--exit", "3"], stamps=True)
        code, _, err = call(["session", self.write(doc), "-o", str(self.out)])
        self.assertEqual(code, 2)
        self.assertIn("session bad: the command exited 3", err)
        self.assertFalse((self.out / session.SESSION_FILE).exists())


class Overlap(Written):
    def test_sessions_compose_into_the_set_and_the_recorder_merges_it(self):
        raw = samples(str(self.tmp / "raw.csv"), P)
        os.environ["STUB_NCU_RAW0"] = os.environ["STUB_NCU_RAW1"] = raw
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in ("STUB_NCU_RAW0", "STUB_NCU_RAW1")])
        task = [sys.executable, str(STUB), "task"]
        plain = self.session(spec("plain", command=task, plain=True, profile=["PmSampling"]))
        coarse = self.session(spec("coarse", command=[*task, "--record", self.record("coarse"), "coarse"], stamps=True,
                                   profile=["PmSampling"], conditions={"cache": "profiler"}))
        code, out, err = call(["overlap", str(plain), str(coarse), "-o", str(self.out)])
        self.assertEqual(code, 0, err)
        made = json.loads((self.out / session.SET_MANIFEST).read_text())
        self.assertEqual(made["kernel"], KERNEL)
        by = {v["name"]: v for v in made["variants"]}
        self.assertEqual((by["plain"]["plain"], by["plain"]["stamps"]), (True, None))
        self.assertEqual(by["coarse"]["stamps"], ["../sessions/coarse/records/coarse.record.json"])
        self.assertEqual(by["coarse"]["samples"], ["../sessions/coarse/raw.0.csv", "../sessions/coarse/raw.1.csv"])
        held = json.loads((self.out / session.SESSIONS_FILE).read_text())
        self.assertEqual({s["name"]: s["conditions"] for s in held["sessions"]}, {"plain": {}, "coarse": {"cache": "profiler"}})
        self.assertTrue((self.out / "set.txt").is_file())                          # the recorder merged the set
        self.assertEqual({s["name"]: s["build"] for s in held["sessions"]}, {"plain": BUILD, "coarse": BUILD})
        self.assertIn("set.txt", out)
        #: each session's summary holds what it has: the plain one its sampled launch alone, the coarse one its stamps too
        plain_said = (plain / session.SUMMARY_FILE).read_text()
        self.assertIn("(plain)", plain_said)
        self.assertIn("samples:\n  launch: ", plain_said)
        self.assertIn("from 2 launch(es) of samples", plain_said)
        self.assertNotIn("stamps (", plain_said)
        coarse_said = (coarse / session.SUMMARY_FILE).read_text()
        self.assertIn("stamps (the median over the records):", coarse_said)
        self.assertIn("samples:", coarse_said)
        self.assertIn("cache profiler", coarse_said)

    def test_builds_of_one_kernel_at_places_that_differ_in_their_stamp_level_compose(self):
        os.environ["STUB_NCU_RAW0"] = os.environ["STUB_NCU_RAW1"] = samples(str(self.tmp / "raw.csv"), P)
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in ("STUB_NCU_RAW0", "STUB_NCU_RAW1")])
        task = [sys.executable, str(STUB), "task"]
        plain = self.session(spec("plain", command=task, plain=True, profile=["PmSampling"], place=PLAIN))
        coarse = self.session(spec("coarse", command=[*task, "--record", self.record("coarse"), "coarse"], stamps=True,
                                   profile=["PmSampling"], place=COARSE))
        bare = self.session(spec("coarse_bare", command=[*task, "--record", self.record("bare"), "bare"], stamps=True,
                                 place=COARSE))
        code, _, err = call(["overlap", str(plain), str(coarse), str(bare), "-o", str(self.out)])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads((self.out / session.SET_MANIFEST).read_text())["kernel"], KERNEL)
        held = json.loads((self.out / session.SESSIONS_FILE).read_text())
        self.assertEqual(held["kernel"], KERNEL)
        self.assertEqual({s["name"]: s["place"] for s in held["sessions"]},
                         {"plain": PLAIN, "coarse": COARSE, "coarse_bare": COARSE})

    def test_an_overlap_is_of_one_kernel_with_exactly_one_plain_session(self):
        task = [sys.executable, str(STUB), "task"]
        a = self.session(spec("a", command=[*task, "--record", self.record("a"), "a"], stamps=True))
        b = self.session(spec("b", command=[*task, "--record", self.record("b"), "b"], stamps=True))
        code, _, err = call(["overlap", str(a), str(b), "-o", str(self.out)])
        self.assertEqual(code, 2)
        self.assertIn("exactly one session is plain", err)
        other = self.session({**spec("c", command=[*task, "--record", self.record("c"), "c"], stamps=True, plain=True),
                              "kernel": "other"})
        code, _, err = call(["overlap", str(a), str(other), "-o", str(self.out)])
        self.assertEqual(code, 2)
        self.assertIn("of one kernel", err)
        #: two kernels are refused whatever their places: a place equal to another kernel's does not make them one
        twin = self.session({**spec("d", command=[*task, "--record", self.record("d"), "d"], stamps=True, plain=True),
                             "kernel": "sample::edge_kernel"})
        code, _, err = call(["overlap", str(a), str(twin), "-o", str(self.out)])
        self.assertEqual(code, 2)
        self.assertIn(f"of one kernel (`kernel`, which every build of it shares), not ['{KERNEL}', 'sample::edge_kernel']", err)
        self.assertFalse(self.out.exists())

    def test_an_overlap_is_of_one_build_its_arms_one_binary(self):
        """Sessions of one kernel whose binaries differ are refused, naming each session's build; a session written before
        sessions named theirs is said and composed."""
        task = [sys.executable, str(STUB), "task"]
        other = self.tmp / "other.so"
        other.write_text("another build")
        a = self.session(spec("a", command=[*task, "--record", self.record("a"), "a"], stamps=True, plain=True))
        b = self.session(spec("b", command=[*task, "--record", self.record("b"), "b"], stamps=True, binary=str(other)))
        code, _, err = call(["overlap", str(a), str(b), "-o", str(self.out)])
        self.assertEqual(code, 2)
        self.assertIn(f"an overlap's sessions (arms of one binary) are of different builds, refused: session a is of build "
                      f"sha256 {BUILD}; session b is of build sha256 {manifest.digest_of(other)}", err)
        self.assertFalse(self.out.exists())
        held = json.loads((b / session.SESSION_FILE).read_text())
        (b / session.SESSION_FILE).write_text(json.dumps({**{k: v for k, v in held.items() if k != "build"},
                                                          "format": session.DIR_FORMAT_2}))
        code, out, err = call(["overlap", str(a), str(b), "-o", str(self.out)])
        self.assertEqual(code, 0, err)
        self.assertIn(f"note: session b: {manifest.NO_BUILD}", out)


class EntryBinary(Written):
    """THE BINARY OF A TIMING ENTRY (`session.entry_binary`): the one compiled module the entry binds, under its bundle's root."""

    def entry(self, binds, files):
        for name in files:
            (self.tmp / "_main" / name).parent.mkdir(parents=True, exist_ok=True)
            (self.tmp / "_main" / name).write_text(name)
        (self.tmp / "e.entry.json").write_text(json.dumps({"binds": binds, "bundle": {"root": "_main"}}))
        return "e.entry.json"

    def test_the_bound_compiled_module_is_the_binary(self):
        found = session.entry_binary(self.tmp, self.entry(["pkg", "pkg_cu13._C"], ["pkg/__init__.py", "pkg_cu13/_C.abi3.so"]))
        self.assertEqual(found, self.tmp / "_main" / "pkg_cu13" / "_C.abi3.so")

    def test_none_or_several_are_refused(self):
        with self.assertRaisesRegex(session.SessionError, r"of the modules it binds \(pkg\), 0 are compiled"):
            session.entry_binary(self.tmp, self.entry(["pkg"], ["pkg/__init__.py"]))
        with self.assertRaisesRegex(session.SessionError, "2 are compiled"):
            session.entry_binary(self.tmp, self.entry(["a._C", "b._C"], ["a/_C.abi3.so", "b/_C.abi3.so"]))


if __name__ == "__main__":
    unittest.main()
