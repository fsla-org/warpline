"""AN OVERLAP IN THE GRAPH (`warpline_overlap`, bazel/private/session.bzl): the action's directory holds the variant set naming
each session's record, every session's conditions and place, and the set the recorder merged; its sessions are of one
identity, the caller's own name (`tests/sample@tile`), its builds at places that differ in one template argument (`BUILD.bazel`'s `:plain` and `:coarse`)."""
import json
import sys
import unittest
from pathlib import Path

DIR = Path(sys.argv.pop(1))


class OverlapGraph(unittest.TestCase):
    def test_the_overlap_directory_holds_the_set_of_its_sessions_and_the_merged_set(self):
        made = json.loads((DIR / "set.manifest.json").read_text())
        self.assertEqual(made["kernel"], "tests/sample@tile")
        self.assertEqual([v["name"] for v in made["variants"]], ["plain", "coarse"])
        self.assertEqual([v["plain"] for v in made["variants"]], [True, False])
        self.assertTrue(made["variants"][1]["stamps"][0].endswith("coarse.dir/records/coarse.record.json"))
        held = json.loads((DIR / "sessions.json").read_text())
        self.assertEqual(held["identity"], "tests/sample@tile")
        self.assertEqual([s["name"] for s in held["sessions"]], ["plain", "coarse"])
        self.assertEqual([s["place"] for s in held["sessions"]],
                         ["sample::tile_kernel<0>(Params)", "sample::tile_kernel<1>(Params)"])
        self.assertTrue((DIR / "set.txt").is_file())


if __name__ == "__main__":
    unittest.main()
