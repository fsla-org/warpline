"""A BUILT PROGRAM'S LISTINGS (`warpline_listing`, bazel/private/listing.bzl): the probe program's line listing holds its sm_90a
cubins' functions and instructions, each a line the checker's readers read, and its SASS every function's listing.
Arguments: the line listing, then the SASS. No GPU."""
import sys
import unittest
from pathlib import Path

from warpline.checker import readers

LINES, SASS = (Path(a) for a in sys.argv[1:3])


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

    def test_the_sass_is_every_functions(self):
        functions = readers.sass_functions(SASS.read_text())
        self.assertTrue(functions)
        self.assertEqual(set(readers.sass_code(SASS.read_text())), set(functions))


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
