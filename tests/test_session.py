"""THE SESSION AND THE OVERLAP (docs/guides/run-layer.md#a-session): `warpline session SPEC -o DIR` runs one build under one setting
of the instruments into DIR with its run manifest and `session.json`; `warpline overlap SESSION... -o DIR` composes sessions of one
IDENTITY -- the caller's own name, its builds at places that differ in how they are instrumented -- into the recorder's variant set
and has the recorder merge it. A session's place is what ran: the profile's one kernel, else the kernel the run's conditions
name, else its identity, said. The task and the profiler are `tests/run_stub.py`'s
stand-ins (as `tests/test_run.py`'s), the sampled pages a synthetic series, so no test needs a GPU."""
import importlib.machinery
import importlib.util
import json
import unittest
import os
import sys
from pathlib import Path
from unittest import mock

from tests.recorder.helpers import hump, synth, write_csv
from tests.test_run import DETAILS, PLACE, PROFILES, STUB, Run, call
from warpline import manifest, session


ROOT = Path(__file__).resolve().parents[1]

#: a sampled launch's period, in samples
P = 2.6

#: THE IDENTITY, the caller's own name for what its sessions are of (a kernel's package and a cell), and two builds' places: the
#: plain build and the coarse-stamped one, which differ in one template argument (the stamp level), as a kernel whose stamp level
#: is a template argument does
IDENTITY = "csrc/sample/carry@carry-k4-256x256"
PLAIN = "void sample::carry_cta_kernel<2, 64, 1024, 1, 0>(Params)"
COARSE = "void sample::carry_cta_kernel<2, 64, 1024, 1, 1>(Params)"


def samples(path, period, n=200):
    """A launch's sampled export: three stall series with a hump each."""
    return write_csv(path, {"barrier": synth(hump(0.3, 0.12, 8.0, 1.0), period, n, seed=1, noise=0.2),
                            "wait": synth(hump(0.6, 0.12, 5.0, 1.0), period, n, seed=2, noise=0.2)})


#: a real details page of one kernel, the tile kernel's (`PLACE`)
ONE = PROFILES / "profiler_verdicts" / "informational" / "details.csv"

#: THE BUILD every session here runs its kernel from: the stub task's own file, so the sessions are one build
BUILD = manifest.digest_of(STUB)


def spec(name, **fields):
    return {"format": session.FORMAT, "identity": IDENTITY, "binary": str(STUB), "name": name, **fields}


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
        self.refused({**spec("a", command=task, stamps=True), "identity": ""}, "the spec names its identity")
        self.refused(spec("a", command=task, stamps=True, place=""), "`place` names the kernel the run is of")
        self.refused({**spec("a", command=task, stamps=True), "kernel": "k"}, "unknown fields ['kernel']")
        old = {**spec("a", command=task, stamps=True), "format": session.FORMAT_4, "kernel": IDENTITY}
        del old["identity"]
        self.refused(old, "names its build's place")                              # a `/4` spec named its place

    def test_a_spec_in_the_old_form_is_read_as_its_equal(self):
        """`warpline-session/4`: the identity under the key `kernel`, the place required; read as the `/5` spec of that identity
        and that place."""
        old = {"format": session.FORMAT_4, "kernel": "k<@stamp@>", "place": PLACE, "binary": str(STUB), "name": "a",
               "command": ["true"], "stamps": True}
        read = session.read_spec(json.dumps(old))
        self.assertEqual((read.identity, read.place, read.name), ("k<@stamp@>", PLACE, "a"))
        self.assertEqual(read, session.read_spec(json.dumps({**{k: v for k, v in old.items() if k != "kernel"},
                                                             "format": session.FORMAT, "identity": "k<@stamp@>"})))


class Session(Written):
    def test_a_session_runs_its_reps_and_records_what_it_collected_and_ran_under(self):
        task = [sys.executable, str(STUB), "task"]
        doc = spec("coarse", command=[*task, "--record", self.record("p0"), "p0", "--record", self.record("p1"), "p1"],
                   stamps=True, reps=2, conditions={"flush": "l2"}, place=PLACE)
        code, out, err = call(["session", self.write(doc), "-o", str(self.out)])
        self.assertEqual(code, 0, err)
        self.assertTrue((self.out / "run.manifest.json").is_file())
        made = json.loads((self.out / session.SESSION_FILE).read_text())
        self.assertEqual((made["name"], made["plain"], made["reps"], made["conditions"]), ("coarse", False, 2, {"flush": "l2"}))
        self.assertEqual((made["format"], made["identity"], made["place"]), (session.DIR_FORMAT, IDENTITY, PLACE))
        #: the run manifest is of this build: its place, never the identity every build shares
        manifest = json.loads((self.out / "run.manifest.json").read_text())
        self.assertEqual([p["place"] for p in manifest["places"] if p["kernel"]], [PLACE])
        self.assertEqual(made["records"], ["records/p0.record.json", "records/p1.record.json"])
        self.assertEqual(made["instruments"], {"stamps": True, "profile": []})
        self.assertIn("session.json", out)
        #: its summary, printed and kept: the build and what it ran under, the stamps' launch and phases over both records
        summary = (self.out / session.SUMMARY_FILE).read_text()
        self.assertIn(summary, out)
        self.assertIn(f"session coarse: {IDENTITY}", summary)
        self.assertIn(f"ran: {PLACE}", summary)
        self.assertIn("2 rep(s) under stamps", summary)
        self.assertIn("conditions: the card's own SM clock; flush l2", summary)
        self.assertIn("stamps (the median over the records):", summary)
        self.assertIn("the median of 2 of 2 record(s)", summary)
        self.assertNotIn("samples:", summary)                                    # nothing sampled: no section
        self.assertNotIn("the run's floor", summary)
        #: THE BUILD in every file it writes: the binary's sha256, its short form on the summary's second line
        self.assertEqual((made["build"], manifest["build"]), (BUILD, BUILD))
        self.assertEqual(summary.splitlines()[1], f"  binary: sha256 {BUILD[:12]}")

    def place(self, doc):
        """The session `doc` run: its run manifest's place, what it said of it, and the place its `session.json` records."""
        out = self.session(doc)
        made = manifest.loads((out / "run.manifest.json").read_text())
        (place,) = [p.place for p in made.places if p.kernel]
        return place, [line for line in made.said if "place" in line], json.loads((out / session.SESSION_FILE).read_text())

    def test_a_profiled_session_is_at_the_kernel_its_profile_holds(self):
        """No place: the profile's one kernel, in the static manifest's form; several, refused by name; a place that is the
        profile's one kernel, held; one that is not, refused with both names."""
        os.environ["STUB_NCU_DETAILS"] = str(ONE)                                # a profile of the tile kernel alone
        task = [sys.executable, str(STUB), "task"]
        place, said, made = self.place(spec("one", command=task, profile=["SourceCounters"]))
        self.assertEqual(place, "void sample::tile_kernel<0>(Params)")
        self.assertEqual(said, ["note: place: 'void sample::tile_kernel<0>(Params)', the profile's one kernel"])
        self.assertEqual(made["place"], place)
        self.assertEqual(self.place(spec("named", command=task, profile=["SourceCounters"], place=PLACE))[0], PLACE)
        code, _, err = call(["session", self.write(spec("wrong", command=task, profile=["SourceCounters"],
                                                        place="sample::edge_kernel<0, 1>(Params)")), "-o", str(self.out)])
        self.assertEqual(code, 2)
        self.assertIn("the place 'sample::edge_kernel<0, 1>(Params)' is not the kernel the profile holds, "
                      "'void sample::tile_kernel<0>(Params)'", err)
        os.environ["STUB_NCU_DETAILS"] = str(DETAILS)                            # the tile and the edge kernels
        code, _, err = call(["session", self.write(spec("several", command=task, profile=["SpeedOfLight"])),
                             "-o", str(self.tmp / "several")])
        self.assertEqual(code, 2)
        self.assertIn("the profile holds 2 kernels ('void sample::tile_kernel<0>(Params)'; "
                      "'void sample::edge_kernel<0, 1>(Params)'): name the one the run is of (--place)", err)

    def test_a_stamped_only_session_is_at_the_kernel_its_conditions_name_else_its_identity(self):
        """A record names no kernel: the place is the `kernel` the run's conditions carry (the harness's, `WARPLINE_CONDITIONS`),
        kept in `session.json` beside the spec's; else the session's identity, said."""
        task = [sys.executable, str(STUB), "task", "--record", self.record("r"), "r"]
        place, said, made = self.place(spec("named", command=[*task, "--probe-launch", "--kernel", PLAIN], stamps=True,
                                            conditions={"flush": "l2"}))
        self.assertEqual(place, PLAIN)
        self.assertEqual(said, [f"note: place: {PLAIN!r}, the kernel the run's conditions name"])
        self.assertEqual((made["place"], made["conditions"]),
                         (PLAIN, {"flush": "l2", "reps": 1, "warmup": 3, "flush": None, "kernel": PLAIN}))
        place, said, made = self.place(spec("unnamed", command=task, stamps=True))
        self.assertEqual((place, made["place"]), (IDENTITY, IDENTITY))
        self.assertEqual(said, [f"note: place: {IDENTITY!r} is the session's identity, the caller's own name: nothing the run "
                                f"wrote names the kernel (no profile, and no `kernel` in the run's conditions)"])

    def test_the_tool_asks_the_harness_for_the_launched_kernel_of_a_stamped_only_session_alone(self):
        """`bazel/session_tool.py` puts `--probe-launch` in the command of a session that is stamped and not profiled (its place is
        the kernel the conditions name) and in no other: a profiled session's (stamped or not) and a plain one's carry none."""
        tree = self.tmp / "tree"
        (tree / "bundle").mkdir(parents=True)
        (tree / "bundle" / f"m{importlib.machinery.EXTENSION_SUFFIXES[0]}").write_bytes(b"x")
        (tree / "entry.json").write_text(json.dumps({"bundle": {"root": "bundle"}, "binds": ["m"]}))
        tool = importlib.util.spec_from_file_location("session_tool", ROOT / "bazel" / "session_tool.py")
        module = importlib.util.module_from_spec(tool)
        tool.loader.exec_module(module)
        commands = {}
        for name, flags in {"plain": ["--plain"], "stamped": ["--stamps"], "profiled": ["--profile", "SpeedOfLight"],
                            "both": ["--stamps", "--profile", "SpeedOfLight"]}.items():
            out = self.tmp / f"tool-{name}"
            out.mkdir()
            (out / "session.json").write_text("{}")

            def run(argv, **_):
                commands[name] = json.loads(Path(argv[argv.index("session") + 1]).read_text())["command"]
                return mock.Mock(returncode=0)
            argv = ["session_tool.py", "--identity", IDENTITY, "--name", name, "--reps", "2", "--entry", "entry.json",
                    "--dir", str(out), "--json", str(self.tmp / f"{name}.json"), *flags]
            cwd = os.getcwd()
            os.chdir(tree)
            try:
                with mock.patch.object(sys, "argv", argv), mock.patch.object(module.subprocess, "run", run):
                    self.assertEqual(module.main(), 0)
            finally:
                os.chdir(cwd)
        self.assertEqual({name: "--probe-launch" in command for name, command in commands.items()},
                         {"plain": False, "stamped": True, "profiled": False, "both": False})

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
        #: the profile holds two kernels (the tile and the edge kernels): each session names the one it is of
        plain = self.session(spec("plain", command=task, plain=True, profile=["PmSampling"], place=PLACE))
        coarse = self.session(spec("coarse", command=[*task, "--record", self.record("coarse"), "coarse"], stamps=True,
                                   profile=["PmSampling"], conditions={"cache": "profiler"}, place=PLACE))
        code, out, err = call(["overlap", str(plain), str(coarse), "-o", str(self.out)])
        self.assertEqual(code, 0, err)
        made = json.loads((self.out / session.SET_MANIFEST).read_text())
        self.assertEqual(made["kernel"], IDENTITY)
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

    def test_builds_of_one_identity_at_places_read_from_what_ran_compose(self):
        """Three builds of one kernel, three compiled names: each session's place is what its run read (the plain and the
        coarse builds' profiles, each of one kernel; the bare stamped build's conditions), and the overlap names each."""
        os.environ["STUB_NCU_RAW0"] = os.environ["STUB_NCU_RAW1"] = samples(str(self.tmp / "raw.csv"), P)
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in ("STUB_NCU_RAW0", "STUB_NCU_RAW1")])
        task = [sys.executable, str(STUB), "task"]
        pages = {}
        for name, place in (("plain", PLAIN), ("coarse", COARSE)):
            pages[name] = self.tmp / f"{name}.details.csv"
            pages[name].write_text(DETAILS.read_text().replace("sample::edge_kernel<0, 1>(Params)", "sample::tile_kernel<0>(Params)")
                                   .replace("void sample::tile_kernel<0>(Params)", place))
        os.environ["STUB_NCU_DETAILS"] = str(pages["plain"])
        plain = self.session(spec("plain", command=task, plain=True, profile=["PmSampling"]))
        os.environ["STUB_NCU_DETAILS"] = str(pages["coarse"])
        coarse = self.session(spec("coarse", command=[*task, "--record", self.record("coarse"), "coarse"], stamps=True,
                                   profile=["PmSampling"]))
        bare = self.session(spec("coarse_bare", command=[*task, "--record", self.record("bare"), "bare", "--kernel", COARSE],
                                 stamps=True))
        code, _, err = call(["overlap", str(plain), str(coarse), str(bare), "-o", str(self.out)])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads((self.out / session.SET_MANIFEST).read_text())["kernel"], IDENTITY)
        held = json.loads((self.out / session.SESSIONS_FILE).read_text())
        self.assertEqual(held["identity"], IDENTITY)
        self.assertEqual({s["name"]: s["place"] for s in held["sessions"]},
                         {"plain": PLAIN, "coarse": COARSE, "coarse_bare": COARSE})

    def test_an_overlap_is_of_one_identity_with_exactly_one_plain_session(self):
        task = [sys.executable, str(STUB), "task"]
        a = self.session(spec("a", command=[*task, "--record", self.record("a"), "a"], stamps=True))
        b = self.session(spec("b", command=[*task, "--record", self.record("b"), "b"], stamps=True))
        code, _, err = call(["overlap", str(a), str(b), "-o", str(self.out)])
        self.assertEqual(code, 2)
        self.assertIn("exactly one session is plain", err)
        other = self.session({**spec("c", command=[*task, "--record", self.record("c"), "c"], stamps=True, plain=True),
                              "identity": "other"})
        code, _, err = call(["overlap", str(a), str(other), "-o", str(self.out)])
        self.assertEqual(code, 2)
        self.assertIn("of one identity", err)
        #: two identities are refused whatever their places: a place equal to another session's does not make them one
        twin = self.session({**spec("d", command=[*task, "--record", self.record("d"), "d", "--kernel", PLAIN], stamps=True,
                                    plain=True), "identity": "csrc/sample/carry@another-cell"})
        e = self.session(spec("e", command=[*task, "--record", self.record("e"), "e", "--kernel", PLAIN], stamps=True))
        code, _, err = call(["overlap", str(e), str(twin), "-o", str(self.out)])
        self.assertEqual(code, 2)
        self.assertIn(f"of one identity (the caller's own name, which every build shares), not "
                      f"['csrc/sample/carry@another-cell', '{IDENTITY}']", err)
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
        #: as written before: the identity under `kernel`, no build
        (b / session.SESSION_FILE).write_text(json.dumps({**{k: v for k, v in held.items() if k not in ("build", "identity")},
                                                          "kernel": held["identity"], "format": session.DIR_FORMAT_2}))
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
