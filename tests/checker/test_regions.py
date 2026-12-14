"""The profiler's samples grouped into the kernel's regions (`warpline/checker/regions.py`): the `@region` markers of the sources
the binary's line info names, the join of a source page to that line info, the sums, every refusal, the `regions` verb and the run
manifest's `regions` part. The fixtures are a small kernel's source page (`source.csv`), its line listing (`kernel.lines`: one
function, a helper inlined into the kernel) and its marked sources (`sample/kernel.cu`, `sample/carry_fold.cuh`)."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from warpline import command, manifest
from warpline.checker import cli as checker_cli, regions
from warpline.checker.readers import ReaderError
from warpline.checker.cli import give_regions

FIXTURES = Path(__file__).parent / "fixtures" / "regions"
SOURCE = str(FIXTURES / "source.csv")
LINES = str(FIXTURES / "kernel.lines")
ROOT = str(FIXTURES)
PLACE = "sample::tile_kernel<0>(Params)"
#: samples: `other` is the setup, the unmarked-by-region tail; `load` the global load; `fold` the helper's two instructions, inlined
#: at kernel.cu:60 and 61 (the helper's own file is the innermost line); `store` kernel.cu:55-70 (the store, and the barrier that
#: carries no mark of its own and keeps the store's line)
EXPECTED = {
    "load": {"samples": 40, "share": round(40 / 126, 6), "executed": 64, "wavefronts": 0, "stalls": {"long_sb": 40}},
    "fold": {"samples": 50, "share": round(50 / 126, 6), "executed": 128, "wavefronts": 128, "stalls": {"long_sb": 5, "math": 45}},
    "store": {"samples": 20, "share": round(20 / 126, 6), "executed": 128, "wavefronts": 64, "stalls": {"barrier": 18, "long_sb": 2}},
    "other": {"samples": 16, "share": round(16 / 126, 6), "executed": 192, "wavefronts": 128, "stalls": {"long_sb": 10, "math": 6}},
}


def texts():
    return [Path(SOURCE).read_text()]


def marked_root(directory, kernel=(), fold=()):
    """A sources' root in `directory`: `sample/kernel.cu` with the markers `kernel` (`(line, text)`), `sample/carry_fold.cuh` with
    `fold`."""
    root = Path(directory)
    (root / "sample").mkdir(parents=True, exist_ok=True)
    for name, marks in (("kernel.cu", kernel), ("carry_fold.cuh", fold)):
        lines = [""] * 110
        for line, text in marks:
            lines[line - 1] = text
        (root / "sample" / name).write_text("\n".join(lines) + "\n")
    return root


def no_demangle(names):
    raise AssertionError("a listing of one function is not demangled")


def call(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = command.main(list(argv), [checker_cli])
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


class Form(unittest.TestCase):
    def test_a_marker_opens_a_region_to_the_next_marker_or_the_files_end(self):
        text = "\n".join(["//: @region a", "x", "# @region b", "y", "/* @region end */", "z", "// @region a", "w"])
        self.assertEqual(regions.marked(text), [("a", 1, 2), ("b", 3, 4), ("a", 7, 8)])
        self.assertEqual(regions.marked("// @region whole\n" + "x\n" * 9), [("whole", 1, 10)])
        self.assertEqual(regions.marked("x\ny\n"), [])

    def test_a_marker_is_a_comment_line_that_is_nothing_else(self):
        for line in ["// see @region load for the loads", "x = 1;  // @region a", "@region a", "// @region a b"]:
            with self.subTest(line):
                self.assertEqual(regions.marked(line + "\ny\n"), [])

    def test_refusals(self):
        for line, said in [("// @region other", "reserved"), ("// @region 1x", "region name")]:
            with self.subTest(line), self.assertRaisesRegex(ReaderError, said):
                regions.marked(line)

    def test_a_listed_path_is_found_by_its_longest_trailing_part_under_the_root(self):
        with tempfile.TemporaryDirectory() as d:
            root = marked_root(d)
            for listed in ["/proc/self/cwd/sample/kernel.cu", "sample/kernel.cu", "/build/x/sample/kernel.cu"]:
                self.assertEqual(regions.find_source(listed, root), root / "sample" / "kernel.cu")
            self.assertIsNone(regions.find_source("/opt/toolkit/include/intrinsics.hpp", root))


class Grouping(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def part(self, root=None, **kw):
        return regions.regions_part(kw.get("texts", texts()), kw.get("listing", Path(LINES).read_text()), Path(root or ROOT),
                                    kw.get("place", PLACE), no_demangle)

    def test_each_instruction_is_in_one_region_or_other(self):
        got = self.part().figures["regions"]
        self.assertEqual(list(got), ["fold", "load", "store", "other"])
        self.assertEqual(got, EXPECTED)
        self.assertEqual(sum(r["samples"] for r in got.values()), 126)
        self.assertAlmostEqual(sum(r["share"] for r in got.values()), 1, places=5)

    def test_a_helper_no_region_marks_is_counted_where_it_was_inlined(self):
        """The fold helper's two instructions (carry_fold.cuh:7 and 8, inlined at kernel.cu:60 and 61): with no marker in the
        helper's file they are the caller's lines', the store's -- an atom is counted in the region that called it."""
        root = marked_root(self.dir.name, kernel=[(40, "// @region load"), (51, "// @region end"), (55, "// @region store"),
                                                  (71, "// @region end")])
        got = self.part(root).figures["regions"]
        self.assertEqual(got["load"], EXPECTED["load"])
        self.assertEqual(got["other"], EXPECTED["other"])
        self.assertEqual((got["store"]["samples"], got["store"]["executed"], got["store"]["wavefronts"]),
                         (20 + 50, 128 + 128, 64 + 128))
        self.assertEqual(got["store"]["stalls"], {"barrier": 18, "long_sb": 2 + 5, "math": 45})

    def test_the_part_gives_each_offset_its_source_line(self):
        """A profile rule's site at an offset takes its line from here (`manifest.run_manifest`): the fold helper's lines with
        the line each was inlined at."""
        lines = self.part().lines
        self.assertTrue(lines and all(k.startswith("0x") for k in lines))
        self.assertTrue(any("carry_fold.cuh:7 inlined at " in v and v.endswith("kernel.cu:60") for v in lines.values()), lines)

    def test_lone_page_is_paired_without_a_place(self):
        self.assertEqual(self.part(place=None).figures["regions"], EXPECTED)

    def test_a_region_holding_no_instruction_is_said(self):
        root = marked_root(self.dir.name, kernel=[(40, "// @region load"), (51, "// @region end"), (80, "// @region ghost"),
                                                  (90, "// @region end")])
        part = self.part(root)
        self.assertEqual(part.figures["regions"]["ghost"]["samples"], 0)
        self.assertIn("note: region ghost holds no instruction of the profile", part.said)

    def test_sources_with_no_marker_are_refused_naming_the_marker(self):
        with self.assertRaisesRegex(ReaderError, "no `@region NAME` marker in the kernel's sources.*2 of the 2 files"):
            self.part(marked_root(self.dir.name))

    def test_a_source_that_is_not_under_the_root_is_said_and_marks_nothing(self):
        root = marked_root(self.dir.name, kernel=[(40, "// @region load")])
        (root / "sample" / "carry_fold.cuh").unlink()
        part = self.part(root)
        self.assertIn("1 source file(s) the line info names are not under", " ".join(part.said))
        self.assertEqual(list(part.figures["regions"]), ["load", "other"])

    def test_the_other_kernel_of_a_listing_is_not_read(self):
        two = Path(LINES).read_text() + Path(LINES).read_text().replace("11tile_kernelILi0E", "12other_kernelILi0E")
        names = {"_ZN6sample11tile_kernelILi0EEEv6Params": "void sample::tile_kernel<0>(Params)",
                 "_ZN6sample12other_kernelILi0EEEv6Params": "void sample::other_kernel<0>(Params)"}
        got = regions.regions_part(texts(), two, Path(ROOT), PLACE, lambda ns: {n: names[n] for n in ns})
        self.assertEqual(got.figures["regions"], EXPECTED)
        with self.assertRaisesRegex(ReaderError, "2 functions and 0"):
            regions.regions_part(texts(), two, Path(ROOT), PLACE, lambda ns: {n: "void x()" for n in ns})

    def test_a_binary_without_line_info_is_refused_naming_it(self):
        bare = "\n".join(line for line in Path(LINES).read_text().splitlines() if "//##" not in line)
        with self.assertRaisesRegex(ReaderError, "no line info.*--generate-line-info"):
            self.part(listing=bare)

    def test_a_listing_of_another_build_is_refused(self):
        moved = Path(LINES).read_text().replace("/*0", "/*9").replace("/*1", "/*9")
        with self.assertRaisesRegex(ReaderError, "no instruction of the source page"):
            self.part(listing=moved)

    def test_a_profile_without_the_source_counters_section_is_refused_naming_it(self):
        details = (Path(__file__).parent / "fixtures" / "profile_rules" / "profiler_verdicts" / "fired" / "details.csv").read_text()
        with self.assertRaisesRegex(ReaderError, "SourceCounters"):
            self.part(texts=[details])
        # the page is there but its columns, the section's metrics, are not
        lines = Path(SOURCE).read_text().replace('"Warp Stall Sampling (All Samples)"', '"Other"')
        with self.assertRaisesRegex(ReaderError, "Warp Stall Sampling"):
            self.part(texts=[lines])

    def test_two_launches_need_a_launch(self):
        with self.assertRaisesRegex(ReaderError, "2 source pages"):
            self.part(texts=texts() * 2)


class Commands(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def test_the_verb_prints_the_regions(self):
        code, out, err = call(["regions", "--profile", SOURCE, "--lines", LINES, "--source-root", ROOT, "--place", PLACE])
        self.assertEqual((code, [ln for ln in err.splitlines() if not ln.endswith(manifest.NO_BUILD)]), (0, []))
        lines = out.splitlines()
        self.assertEqual(lines[0], "126 samples in 4 region(s)")
        self.assertEqual([ln.split()[0] for ln in lines[1:]], ["fold", "load", "store", "other"])
        self.assertIn("39.7% of samples", lines[1])
        self.assertIn("math 90%, long_sb 10%", lines[1])

    def test_the_verb_refuses_naming_the_missing_line_info(self):
        bare = Path(self.dir.name) / "bare.lines"
        bare.write_text("\n".join(ln for ln in Path(LINES).read_text().splitlines() if "//##" not in ln))
        code, out, err = call(["regions", "--profile", SOURCE, "--lines", str(bare), "--source-root", ROOT])
        self.assertEqual(code, 2)
        self.assertIn("--generate-line-info", err)

    def test_the_run_manifest_holds_the_section(self):
        out = Path(self.dir.name) / "run.json"
        code, _, err = call(["run-manifest", "--profile", SOURCE, "--place", PLACE, "--lines", LINES, "--source-root", ROOT,
                             "-o", str(out)])
        self.assertEqual((code, [ln for ln in err.splitlines() if not ln.endswith(manifest.NO_BUILD)]), (0, []))
        loaded = manifest.loads(out.read_text())
        self.assertEqual(loaded.places[0].figures["regions"], EXPECTED)
        self.assertEqual(manifest.fields(loaded.places[0])["regions/fold/stalls/math"], 45)
        again = Path(self.dir.name) / "again.json"
        call(["run-manifest", "--profile", SOURCE, "--place", PLACE, "--lines", LINES, "--source-root", ROOT, "-o", str(again)])
        self.assertEqual(out.read_text(), again.read_text())          # the same inputs, the same bytes
        self.assertIn("regions/store/samples = 20", call(["run-manifest", "--profile", SOURCE, "--place", PLACE, "--lines",
                                                          LINES, "--source-root", ROOT, "--text"])[1])

    def test_a_section_that_is_not_numbers_is_refused_on_reading(self):
        doc = json.loads(manifest.dumps(give_run()))
        doc["places"][0]["figures"]["regions"]["fold"]["samples"] = "many"
        with self.assertRaisesRegex(manifest.ManifestError, "regions/fold/samples must be a number"):
            manifest.loads(json.dumps(doc))


def give_run():
    return manifest.run_manifest(PLACE, [give_regions([SOURCE], LINES, ROOT, PLACE)])


if __name__ == "__main__":
    unittest.main()
