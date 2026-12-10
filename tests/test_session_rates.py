"""A SESSION'S CARD FROM ANOTHER REPOSITORY (`warpline_session(rates = ...)`, bazel/private/session.bzl): fsla-devtools' instrument
lays a file of the main repository out in its tree at the path its `$(rootpath)` names, and another repository's at a path of its
own, never the `../<repository>/...` its `$(rootpath)` is; so the session stages its card into its own package (`staged_file`,
`<name>.rates`) and names that. A file of another repository staged so is one of this package, the same bytes, and the profiled
session above reads its card through its staged copy alone."""
import sys
import unittest
from pathlib import Path

STAGED, SOURCE, INPUTS = (Path(a) for a in sys.argv[1:4])
del sys.argv[1:4]


class SessionRates(unittest.TestCase):
    def test_a_file_of_another_repository_is_staged_as_one_of_this_package(self):
        self.assertTrue(str(SOURCE).startswith("../"), SOURCE)                       # the source is another repository's
        self.assertEqual(STAGED.as_posix(), "tests/staged_example/docrefs.py")        # a path of this package, its own name
        self.assertEqual(STAGED.read_bytes(), SOURCE.read_bytes())

    def test_a_session_reads_its_card_through_its_staged_copy(self):
        inputs = INPUTS.read_text().split()
        self.assertIn("//tests:profiled_example.rates", inputs)
        self.assertNotIn("//warpline/facts/cards:h100-80gb-hbm3.json", inputs)


if __name__ == "__main__":
    unittest.main()
