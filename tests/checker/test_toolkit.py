"""FACTS OF THE PINNED TOOLKIT (13.5), read off its own output (`//tests/checker/fixtures:built`): what ptxas emits for a form the
checker's rules or a kernel's author rely on. Each test states what the toolkit emits today, so a toolkit that fixes or changes
it turns the test red and the fact is read again.

- `examples/checker/toolkit/scatter4_reduce.cu`: the tensor-map bulk reduction in the four-row scatter mode
  (`cp.reduce.async.bulk.tensor.2d...add.tile::scatter4`, `sm_100a`) is compiled to the plain scatter store
  (`UTMASTG.2D.SCATTER4`), no reduction (`UTMAREDG`): a silent wrong result.
- `examples/checker/loops/red_predicated.cu`: inline PTX's predicated reduction (`@p red.global.add.f32`, the predicate each
  thread's own) is not predicated in the SASS: the toolkit branches around the `REDG` in a convergence region (`BSSY`,
  `@!P BRA` over the `REDG` alone, `BSYNC`; on `sm_100a` a `NOP` before the `BSYNC`), on `sm_90a` and on `sm_100a`
  (`branch_around_access` finds it on both)."""
import unittest
from pathlib import Path

from warpline.checker import runner

FIXTURES = Path(__file__).parent / "fixtures"


def kernel(path):
    (k,) = runner.kernels_of_files(str(FIXTURES / path / "kernel")).values()
    return k


class Scatter4Reduce(unittest.TestCase):
    def test_a_scattered_reduction_is_compiled_to_a_scattered_store(self):
        k = kernel("toolkit/scatter4_reduce")
        bulk = [i.opcode for i in k.instructions if i.base.startswith("UTMA")]
        self.assertEqual(bulk, ["UTMASTG.2D.SCATTER4"])                  # the store, where a reduction was asked
        self.assertFalse([i for i in k.instructions if i.base == "UTMAREDG"])


class PredicatedReduction(unittest.TestCase):
    def test_the_toolkit_branches_around_it_on_both_architectures(self):
        for path in ("rules/branch_around_access/red_predicated", "rules/branch_around_access/red_predicated_sm100a"):
            with self.subTest(path=path):
                k = kernel(path)
                (red,) = [i for i in k.instructions if i.base == "REDG"]
                self.assertEqual(red.predicate, "")                       # not predicated
                before = [i for i in k.instructions if i.address < red.address]
                branch, region = before[-1], next(i for i in reversed(before) if i.base == "BSSY")
                self.assertEqual((branch.base, branch.predicate[:2], branch.target), ("BRA", "@!", red.address + 0x10))
                join = next(i for i in k.instructions if i.address >= branch.target and i.base != "NOP")   # sm_100a: a NOP first
                self.assertEqual((join.base, region.target), ("BSYNC", join.address + 0x10))


if __name__ == "__main__":
    unittest.main()
