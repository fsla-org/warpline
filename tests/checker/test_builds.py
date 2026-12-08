"""ONE BUILD (`warpline.manifest.one_build`): a reader of two files together refuses a pair of different builds, naming both
digests -- `lines` and `regions` (a profile, by the build its run recorded beside it, and a line listing, by the build its
first line names), `compare` (manifests judged as one; `floor --run` with `--stamped` is `tests/test_run_floor.py`'s) -- and a file that names no build is
said ("no build digest recorded") and read as before. The fixture is a cut of two real counters sessions of one kernel, two
builds of it (`fixtures/builds/old/`, `new/`: each session's `session.json`, its run manifest with its figures cut, its
summary's head, its source page's first 6 rows and its build's listing of the kernel's first 6 instructions; the kernel
renamed). They were written before files named their build, so they name none; a test stamps a copy with a build each."""
import contextlib
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from warpline import command, manifest
from warpline.checker import cli as checker_cli

FIXTURES = Path(__file__).parent / "fixtures" / "builds"
#: two builds' digests, stand-ins for the two binaries' (the sessions' binaries are not kept)
OLD, NEW = (hashlib.sha256(f"{side} build".encode()).hexdigest() for side in ("old", "new"))


def call(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = command.main(list(argv), [checker_cli])
    return code, out.getvalue(), err.getvalue()


class Builds(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        #: the kernel's source as its listing names it, one region over its lines
        source = self.tmp / "src" / "carry" / "carry_kernel.cuh"
        source.parent.mkdir(parents=True)
        source.write_text("// @region body\n" + "\n" * 1000)

    def side(self, side, build=None, listing_build=None):
        """A copy of one session's cut, its run manifest naming `build` and its listing `listing_build` (None: as kept)."""
        where = self.tmp / side
        shutil.copytree(FIXTURES / side, where)
        if build:
            doc = json.loads((where / manifest.RUN_MANIFEST).read_text())
            (where / manifest.RUN_MANIFEST).write_text(json.dumps({"format": doc["format"], "build": build,
                                                                   **{k: v for k, v in doc.items() if k != "format"}}))
        if listing_build:
            listing = where / f"{side}.lines"
            listing.write_text(f"{manifest.LISTING_MARK}{listing_build} {side}.so\n" + listing.read_text())
        return where

    def lines(self, profile_dir, listing_dir, verb="lines"):
        return call([verb, "--profile", str(profile_dir / "source.0.csv"), "--lines",
                     str(next(listing_dir.glob("*.lines"))), "--source-root", str(self.tmp)])

    def test_lines_refuses_a_profile_and_a_listing_of_different_builds_naming_both(self):
        old, new = self.side("old", OLD, OLD), self.side("new", NEW, NEW)
        code, out, err = self.lines(old, new)
        self.assertEqual(code, 2)
        self.assertIn("the profile and the listing are of different builds, refused", err)
        self.assertIn(f"is of build sha256 {OLD}", err)
        self.assertIn(f"is of build sha256 {NEW}", err)
        self.assertEqual(out, "")

    def test_unstamped_the_pair_is_said_and_refused_where_it_was(self):
        """Files that name no build are said, and the pair goes on to the instruction-for-instruction check, which refuses it."""
        code, _, err = self.lines(self.side("old"), self.side("new"))
        self.assertEqual(code, 2)
        self.assertIn(f"the profile ({self.tmp / 'old' / 'source.0.csv'}): {manifest.NO_BUILD}", err)
        self.assertIn(f"the listing ({self.tmp / 'new' / 'new.lines'}): {manifest.NO_BUILD}", err)
        self.assertIn("the listing is not of the profiled build", err)

    def test_one_build_reads_as_before(self):
        old = self.side("old", OLD, OLD)
        code, out, err = self.lines(old, old)
        self.assertEqual(code, 0, err)
        self.assertNotIn(manifest.NO_BUILD, err)
        self.assertIn("LDC", out)

    def test_a_file_that_names_no_build_is_said_and_read(self):
        old = self.side("old", OLD)
        code, _, err = self.lines(old, old)
        self.assertEqual(code, 0, err)
        self.assertIn(f"the listing ({old / 'old.lines'}): {manifest.NO_BUILD}", err)

    def test_regions_refuses_the_pair(self):
        code, _, err = self.lines(self.side("old", OLD), self.side("new", listing_build=NEW), verb="regions")
        self.assertEqual(code, 2)
        self.assertIn(f"sha256 {OLD}", err)
        self.assertIn(f"sha256 {NEW}", err)

    def test_compare_refuses_manifests_of_different_builds(self):
        declare = self.tmp / "declare.json"
        declare.write_text('{"declarations": []}')
        old, new = self.side("old", OLD), self.side("new", NEW)
        code, _, err = call(["compare", str(old / manifest.RUN_MANIFEST), str(new / manifest.RUN_MANIFEST),
                             "--declare", str(declare)])
        self.assertEqual(code, 2)
        self.assertIn("the manifests judged as one are of different builds, refused", err)
        self.assertIn(f"{old / manifest.RUN_MANIFEST} is of build sha256 {OLD}", err)
        self.assertIn(f"{new / manifest.RUN_MANIFEST} is of build sha256 {NEW}", err)
        #: a static manifest beside a run manifest: the binary's build is the static manifest's
        static = self.tmp / "static.json"
        static.write_text(manifest.dumps(manifest.Manifest((), (), None, manifest.FORMAT, NEW)))
        code, _, err = call(["compare", str(static), str(old / manifest.RUN_MANIFEST), "--declare", str(declare)])
        self.assertEqual(code, 2)
        self.assertIn(f"{static} is of build sha256 {NEW}", err)
        #: unstamped, the pair is said and judged as before
        code, _, err = call(["compare", str(FIXTURES / "old" / manifest.RUN_MANIFEST), str(FIXTURES / "new" / manifest.RUN_MANIFEST),
                             "--declare", str(declare)])
        self.assertEqual(code, 0, err)
        self.assertIn(manifest.NO_BUILD, err)

    def test_a_build_is_a_sha256(self):
        doc = json.loads((FIXTURES / "old" / manifest.RUN_MANIFEST).read_text())
        with self.assertRaisesRegex(manifest.ManifestError, "build is a sha256"):
            manifest.loads(json.dumps({**doc, "build": "A"}))
        self.assertEqual(manifest.loads(json.dumps({**doc, "build": OLD})).build, OLD)
        self.assertIsNone(manifest.loads(json.dumps(doc)).build)


if __name__ == "__main__":
    unittest.main()
