"""THE KERNEL'S SASS FROM THE GRAPH (`warpline_sass`, `<name>.sass.txt`): `held_many`'s and the shifted `held_many`'s texts hold the same
instructions at the same offsets with their source lines moved; `marked`'s text is its instructions grouped by its sources' regions, and
its `load` text is that region alone.

Arguments: the texts of `held_many`, of the shifted one, of `marked` and of `marked`'s `load` (runfiles-relative paths)."""
import re
import sys
import unittest
from pathlib import Path

ORIGINAL, SHIFTED, MARKED, LOAD = [Path(p).read_text() for p in sys.argv[1:5]]
sys.argv = sys.argv[:1]

LINE = re.compile(r"^  (0x[0-9a-f]{4,})  (.*?)  (\S+:\d+)(  \[cold\])?$")


def rows(text):
    return [m.groups() for line in text.splitlines() if (m := LINE.match(line))]


class Shifted(unittest.TestCase):
    def test_the_same_instructions_at_the_same_offsets(self):
        a, b = rows(ORIGINAL), rows(SHIFTED)
        self.assertEqual(len(a), 102)
        self.assertEqual([r[:2] for r in a], [r[:2] for r in b])

    def test_only_the_source_lines_differ(self):
        a, b = rows(ORIGINAL), rows(SHIFTED)
        self.assertNotEqual([r[2] for r in a], [r[2] for r in b])
        self.assertEqual({r[2].split(":")[0] for r in a}, {"held_many.cu"})

    def test_no_encoding_mark_or_padding_in_the_text(self):
        for text in (ORIGINAL, SHIFTED):
            self.assertNotIn("//##", text)
            self.assertNotIn("/*0", text)
            self.assertNotIn("NOP", text)


class Regions(unittest.TestCase):
    def test_the_instructions_are_grouped_by_their_regions(self):
        heads = [line for line in MARKED.splitlines() if line.startswith("@")]
        self.assertEqual(heads, ["@load: 4 instructions, 0 cold", "@store: 14 instructions, 0 cold"])
        self.assertTrue(MARKED.startswith("// marked(const float *, float *, int): 18 instructions, 0 cold\n"))

    def test_one_region_is_that_region_alone(self):
        self.assertEqual(LOAD, "\n".join([
            "// marked(const float *, float *, int): 18 instructions, 0 cold",
            "",
            "@load: 4 instructions, 0 cold",
            "  0x0080  LDC.64 R2, c[0x0][0x210]    marked.cu:6",
            "  0x0090  ULDC.64 UR4, c[0x0][0x208]  marked.cu:6",
            "  0x00b0  IMAD.WIDE R2, R7, 0x4, R2   marked.cu:6",
            "  0x00c0  LDG.E R2, desc[UR4][R2.64]  marked.cu:6",
        ]) + "\n")
        self.assertIn(LOAD.split("\n\n", 1)[1], MARKED)


if __name__ == "__main__":
    unittest.main()
