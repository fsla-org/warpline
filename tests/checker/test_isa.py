"""The architectures' instruction tables (`warpline/checker/isa/`): every table states the same classes in one order, the tables
never disagree on an opcode (so `JOINED`, the table of a listing that names no architecture, reads each opcode as its own
architecture does), an architecture is chosen by its name with or without its feature suffix, and one no table covers is
refused."""
import unittest

from warpline import facts
from warpline.checker import isa, model


class Tables(unittest.TestCase):
    def test_every_table_states_the_classes_in_one_order(self):
        for arch, table in isa.TABLES.items():
            self.assertEqual(tuple(table.classes), isa.CLASSES, arch)
        self.assertEqual(tuple(model.INSTRUCTION_CLASSES), isa.CLASSES)

    def test_the_joined_table_reads_every_opcode_as_its_architecture_does(self):
        for arch, table in isa.TABLES.items():
            for klass, prefixes in table.classes.items():
                for prefix in prefixes:
                    self.assertEqual((table.klass(prefix), isa.JOINED.klass(prefix)), (klass, klass), (arch, prefix))
            for op, kind in table.steps.items():
                self.assertEqual(isa.JOINED.steps[op], kind, (arch, op))
            for op, place in table.access.items():
                self.assertEqual(isa.JOINED.access[op], place, (arch, op))

    def test_every_table_covers_architectures_the_facts_ship(self):
        shipped = set(facts.architectures())
        for arch in isa.TABLES:
            self.assertIn(arch, shipped)

    def test_an_architecture_by_its_name(self):
        self.assertIs(isa.of("sm_100a"), isa.of("sm_100"))
        self.assertIs(isa.of("sm_86"), isa.of("sm_80"))
        self.assertIs(isa.of(None), isa.JOINED)
        with self.assertRaisesRegex(isa.IsaError, "no instruction table covers sm_70"):
            isa.of("sm_70")
        with self.assertRaisesRegex(isa.IsaError, "names no architecture"):
            isa.of("gfx90a")

    def test_each_architecture_has_its_own_steps(self):
        self.assertEqual({op: k for op, k in isa.of("sm_80").steps.items()}, {"HMMA": "sync", "IMMA": "sync", "DMMA": "sync"})
        self.assertEqual(isa.of("sm_90a").steps["HGMMA"], "async")
        blackwell = isa.of("sm_100a")
        self.assertNotIn("HGMMA", blackwell.steps)          # wgmma is sm_90a's alone
        self.assertEqual(blackwell.steps["UTCHMMA"], "mbarrier")
        self.assertEqual((blackwell.wait, blackwell.arrive, blackwell.klass("HGMMA.64x8x16.F32.BF16")), (None, None, "other"))
        self.assertEqual(model.instruction_class("UTCHMMA.2CTA", "sm_100a"), "tensor")
        self.assertEqual(model.instruction_class("UTCHMMA", "sm_90a"), "other")


if __name__ == "__main__":
    unittest.main()
