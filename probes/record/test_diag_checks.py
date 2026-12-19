"""THE DIAGNOSTICS' HOST CHECKS (`diag_checks_test.cu`, docs/specs/probes/diagnostics.md#the-groups-sm_100a): the program runs each exact check whose
judgment is host code on a known-good fill and on a faulty one, with no card; this test runs it and holds its exit code and its one line."""
import subprocess
import sys
import unittest

BINARY = sys.argv.pop(1)


class HostChecks(unittest.TestCase):
    def test_every_check_accepts_a_good_fill_and_refuses_a_faulty_one(self):
        run = subprocess.run([BINARY], capture_output=True, text=True, timeout=300)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("every host check held a known-good fill and refused a faulty one", run.stdout)


if __name__ == "__main__":
    unittest.main()
