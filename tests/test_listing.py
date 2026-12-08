"""A BUILT PROGRAM'S LISTINGS (`warpline_listing`, bazel/private/listing.bzl): the probe program's line listing holds its sm_90a
cubins' functions and instructions, each a line the checker's readers read, and its SASS every function's listing.
Arguments: the line listing, the SASS, then the program. No GPU."""
import sys
import unittest
from pathlib import Path

from warpline import manifest
from warpline.checker import readers

LINES, SASS, PROGRAM = (Path(a) for a in sys.argv[1:4])


class Listing(unittest.TestCase):
    def test_the_line_listing_is_every_sm_90a_cubins_functions(self):
        """The program is built without line info, so its listing holds no source line: each function's section and its
        instructions, in the form the readers read (a binary with `--generate-line-info` has each one's `//## File` lines)."""
        text = LINES.read_text()
        sections = [m.group(1) for line in text.splitlines() if (m := readers.TEXT_SECTION.match(line))]
        self.assertTrue(sections)
        self.assertEqual(set(sections), set(readers.sass_functions(SASS.read_text())))
        self.assertTrue(any(readers.INSTRUCTION.match(line) for line in text.splitlines()))
        self.assertIn(".target\tsm_90a", text)

    def test_the_listing_names_the_build_it_lists(self):
        """Its first line is the program's sha256 and name (`manifest.LISTING_MARK`): a listing says what it is of."""
        self.assertEqual(manifest.listing_build(LINES), manifest.digest_of(PROGRAM))
        self.assertEqual(LINES.read_text().splitlines()[0],
                         f"{manifest.LISTING_MARK}{manifest.digest_of(PROGRAM)} {PROGRAM.name}")

    def test_the_sass_is_every_functions(self):
        functions = readers.sass_functions(SASS.read_text())
        self.assertTrue(functions)
        self.assertEqual(set(readers.sass_code(SASS.read_text())), set(functions))


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
