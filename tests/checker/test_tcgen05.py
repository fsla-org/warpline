"""Blackwell's tensor steps (`tcgen05.mma`, `UTCHMMA`) and tensor memory (`STTM`, `LDTM`), on the toolkit's own output for
`examples/checker/tcgen05.cu` (`sm_100a`, laid out in `tests/fixtures/tcgen05/`): the model reads the listing by the
`sm_100` table, its steps are of kind `mbarrier` (no commit group, no wait, no shape), tensor memory's accesses are their own
space, the commit is a barrier, every rule runs, a kernel's manifest figures count the steps as tensor work, and the SASS view
groups its instructions by its `@region`s."""
import unittest
from pathlib import Path

from warpline.checker import lines, manifest, model, readers, runner
from warpline.checker.rules import registry

FIXTURES = Path(__file__).parent / "fixtures"
STEM = FIXTURES / "tcgen05" / "kernel"


def kernels():
    return {k.demangled.split("(")[0]: k for k in runner.kernels_of_files(str(STEM)).values()}


class Steps(unittest.TestCase):
    def setUp(self):
        self.k = kernels()

    def test_the_listing_names_its_architecture_and_the_model_reads_its_table(self):
        self.assertEqual(readers.sass_architectures(STEM.with_suffix(".sass").read_text()),
                         {k.name: "sm_100a" for k in self.k.values()})
        for k in self.k.values():
            self.assertEqual(k.architecture, "sm_100")
            self.assertTrue(all(i.isa.architectures == ("sm_100",) for i in k.instructions))

    def test_the_steps_are_of_kind_mbarrier_with_no_group_and_no_wait(self):
        steps = self.k["tc_steps"].steps
        self.assertEqual([s.instruction.base for s in steps], ["UTCHMMA", "UTCHMMA"])
        for k in self.k.values():
            for s in k.steps:
                self.assertEqual((s.kind, s.commit, s.null, s.shape, s.operand_bytes), ("mbarrier", False, False, None, None))
            self.assertEqual((k.async_steps, k.waits, k.arrives), ((), (), ()))
        self.assertEqual([s.instruction.opcode for s in self.k["tc_pair"].steps], ["UTCHMMA.2CTA"])

    def test_the_rules_about_a_warps_steps_read_none_of_them(self):
        for k in self.k.values():
            self.assertEqual((k.warp_steps, k.regions), ((), ()))
            for name in ("step_predicated", "step_branches", "step_density", "step_gap", "step_conversion", "step_global", "step_work"):
                self.assertEqual(registry()[name].count(k), 0, (k.demangled, name))

    def test_tensor_memory_accesses_are_a_class_of_their_own(self):
        self.assertIn("tensor_memory", manifest.CLASSES)
        self.assertEqual({model.instruction_class(op, "sm_100a") for op in ("LDTM.x8", "STTM.x8")}, {"tensor memory"})
        self.assertEqual(model.instruction_class("LDTM.x8", "sm_90a"), "other")
        loaded = [i for i in self.k["tc_steps"].instructions if i.base in ("LDTM", "STTM")]
        self.assertTrue(loaded and all(i.klass == "tensor memory" for i in loaded))

    def test_tensor_memory_is_a_space_of_its_own(self):
        found = {(a.instruction.base, a.space, a.kind, a.width, a.warp_bytes) for a in self.k["tc_steps"].accesses
                 if a.space == "tensor"}
        self.assertEqual(found, {("STTM", "tensor", "store", 256, 1024), ("LDTM", "tensor", "load", 256, 1024)})

    def test_the_commit_is_a_barrier_and_control(self):
        for name in ("tc_steps", "tc_pair"):
            commits = [i for i in self.k[name].barriers if i.base == "UTCBAR"]
            self.assertEqual(len(commits), 1, name)
            self.assertEqual(commits[0].klass, "control")

    def test_every_rule_runs_and_the_manifest_counts_the_steps_as_tensor_work(self):
        for k in self.k.values():
            for rule in registry().values():
                rule.count(k)
            figures = manifest.of_kernel(k)
            self.assertEqual(figures["kernel"]["tensor_steps"], len(k.steps))
            self.assertEqual(sum(n for f, n in figures["kernel"]["forms"].items() if model.instruction_class(f, "sm_100a") == "tensor"),
                             len(k.steps))


class SassView(unittest.TestCase):
    def test_the_instructions_by_region(self):
        text, said = lines.sass_view(STEM.with_suffix(".lines").read_text(), STEM.with_suffix(".sources"), None,
                                     "tc_steps", None, False, lambda names: {n: n for n in names})
        regions = [line.split(":")[0] for line in text.splitlines() if line.startswith("@")]
        self.assertEqual(regions[:2], ["@mma", "@drain"])
        mma = text.split("@mma:")[1].split("\n@")[0]
        self.assertIn("UTCHMMA", mma)
        self.assertIn("UTCBAR", mma)
        self.assertIn("LDTM", text.split("@drain:")[1].split("\n@")[0])
        self.assertEqual(said, [])


if __name__ == "__main__":
    unittest.main()
