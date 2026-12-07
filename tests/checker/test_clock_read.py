"""`clock_read` under a project's declarations: a shipped kernel's clock read is refused undeclared, and a stamped variant's
kernel, declared to read each clock at its site, is refused under `"strict": true` when it reads only one."""
import json
import re
import unittest
from pathlib import Path

from warpline import checkers, declare
from warpline.checker import manifest, runner
from warpline.checker.rules import registry

RULES = {"clock_read": registry()["clock_read"]}
FIXTURES = Path(__file__).parent / "fixtures" / "rules" / "clock_read"

#: a stamped variant's declarations of one kernel: each clock at its site
BOTH = [{"kernel": "sample::tile", "rule": "clock_read", "at": f"^{clock}$", "allow": 64, "reason": "the kernel's stamps"}
        for clock in ("cycle counter", "global timer")]


def collected(fixture):
    (k,) = runner.kernels_of_files(str(FIXTURES / fixture / "kernel")).values()
    return manifest.collect([k], RULES)


def refusals(fixture, entries):
    return declare.compare(collected(fixture), declare.load_declarations(json.dumps({"declarations": entries}), RULES)).refusals


def unshown(fixture, entries):
    held = [declare.Declaration(re.compile(e["kernel"]), e["rule"], e["allow"], e["reason"], re.compile(e["at"])) for e in entries]
    return checkers.unshown(collected(fixture), held)


class ClockRead(unittest.TestCase):
    def test_a_read_nobody_declared_is_refused_by_its_clock(self):
        self.assertEqual([(r.count, r.allowed) for r in refusals("cycle_only", [])], [(1, 0)])
        self.assertEqual(refusals("quiet", []), [])

    def test_a_stamped_kernel_declares_each_clock_at_its_site(self):
        self.assertEqual(refusals("stamped", BOTH), [])
        self.assertFalse(unshown("stamped", BOTH))

    def test_one_clocks_declaration_allows_that_clock_alone(self):
        (r,) = refusals("stamped", BOTH[:1])
        self.assertEqual((r.count, r.allowed), (1, 0))

    def test_strict_refuses_a_stamped_kernel_that_reads_one_clock_or_none(self):
        self.assertEqual(len(unshown("cycle_only", BOTH)), 1)
        self.assertEqual(len(unshown("quiet", BOTH)), 2)


if __name__ == "__main__":
    unittest.main()
