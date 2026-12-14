"""THE PROBES' FACTS LIST (docs/specs/floor/floor.md#the-probes): `probes/common/facts.cuh`, the list every architecture's descriptor
must answer (the program refuses to compile where one leaves a fact unanswered), is the facts' schema's every fact, in its
order: an architecture's, a card's, the rates' streams, the costs and the measures. A fact the schema gains is then a fact every
descriptor answers, measured or not measurable with why.

Arguments: the probes' common files (`//probes/common`; the facts list is the one named `facts.cuh`, the atomic primitive
`atomic.cuh`), the descriptors (`sm90a.cu`, `sm80.cu`, `sm100a.cu`) and sm_100a's declarations (`sm_100a.declarations.json`).
Each descriptor's every answer names the files that measure it (`record_card.measuring_files`, read from the runfiles as a
checkout's tree), which the card's writer holds each fact's table to."""
import json
import re
import sys
import unittest
from pathlib import Path

import record_card
from warpline import facts

HEADER = next(Path(p) for p in sys.argv[1:] if Path(p).name == "facts.cuh")
DESCRIPTOR = next(Path(p) for p in sys.argv[1:] if Path(p).name == "sm90a.cu")
SM80 = next(Path(p) for p in sys.argv[1:] if Path(p).name == "sm80.cu")
SM100A = next(Path(p) for p in sys.argv[1:] if Path(p).name == "sm100a.cu")
ATOMIC = next(Path(p) for p in sys.argv[1:] if Path(p).name == "atomic.cuh")
SM100A_DECLARATIONS = next(Path(p) for p in sys.argv[1:] if Path(p).name == "sm_100a.declarations.json")
sys.argv = sys.argv[:1]


def listed() -> list[str]:
    """The names `kFacts` holds, in order."""
    body = re.search(r"kFacts\[\] = \{(.*?)\};", HEADER.read_text(), re.S)
    if body is None:
        raise AssertionError(f"{HEADER}: no `kFacts[] = {{...}};`")
    return re.findall(r'"([^"]+)"', re.sub(r"//[^\n]*", "", body.group(1)))


class FactsList(unittest.TestCase):
    def test_the_list_is_the_schemas(self):
        schema = facts.SCHEMA
        self.assertEqual(listed(), [*schema.architecture, *schema.card, *schema.streams, *schema.costs, *schema.measures])

    def test_no_fact_is_listed_twice(self):
        self.assertEqual(len(listed()), len(set(listed())))


class Sm90aTensorRows(unittest.TestCase):
    """The `tensor` answer of the H100's descriptor, the steps a kernel prices: the warpgroup MMA's value step at every N the
    intra fold runs (8 to 64 by 8, A from registers: 24, 48, 56 are its alone), 72 (a 64-column value step with 8 columns more
    beside it, as 40 is a 32-column one's) and its integer step, m64n64k32 u8 into s32."""

    def answer(self) -> str:
        return re.search(r'\{"tensor",(.*?)\},\n', DESCRIPTOR.read_text(), re.S).group(1)

    def test_every_value_step_width_is_measured(self):
        self.assertEqual(sorted(int(n) for n in re.findall(r"wgmma_rate\((\d+)\)", self.answer())), [8, 16, 24, 32, 40, 48, 56, 64, 72])

    def test_the_integer_step_is_measured(self):
        self.assertIn("wgmma_u8_rate()", self.answer())


class AtomicSweepStops(unittest.TestCase):
    """The returning atom's one-lane sweep (`l2.atomic`) stops at the most independent atoms an architecture's assembler holds
    without local memory: 112 on sm_80 and sm_90a, 60 on sm_100a (61 spills there), so no sm_100a atomic row is a spilled
    kernel's and its SASS declarations allow no stack memory."""

    @staticmethod
    def counts(descriptor: Path) -> list[str]:
        call = re.search(r"atomic_rate_to<([^>]*)>\(Atomic::atom, 1\)", descriptor.read_text())
        return [c.strip() for c in call.group(1).split(",")]

    def constant(self, name: str) -> int:
        return int(re.search(rf"\b{name} = (\d+)", ATOMIC.read_text()).group(1))

    def test_sm_90a_and_sm_80_sweep_to_112(self):
        for descriptor in (DESCRIPTOR, SM80):
            self.assertEqual(self.counts(descriptor), ["2", "4", "8", "16", "32", "64", "kAtomReturnsMost"], descriptor.name)
        self.assertEqual(self.constant("kAtomReturnsMost"), 112)

    def test_sm_100a_sweeps_to_60(self):
        self.assertEqual(self.counts(SM100A), ["2", "4", "8", "16", "32", "kAtomReturnsMost100a"])
        self.assertEqual(self.constant("kAtomReturnsMost100a"), 60)

    def test_sm_100a_declares_no_spill(self):
        declared = json.loads(SM100A_DECLARATIONS.read_text())["declarations"]
        self.assertEqual([d for d in declared if d.get("rule") == "stack_memory"], [])


if __name__ == "__main__":
    unittest.main()


class MeasuringFiles(unittest.TestCase):
    """THE FILES THAT MEASURE A FACT (`record_card.measuring_files`, docs/specs/floor/floor.md#the-probes): every fact of every
    descriptor resolves to the headers defining the primitives its answer calls, their includes and the program's shared
    files; a fact's own primitives' header is its and no other primitive's fact's (`tensor` and `tmem.access` share sm_100a's
    `tcgen05.cuh`, which holds both)."""
    ROOT = Path(".")

    def files(self, descriptor: Path, fact: str) -> set[str]:
        return set(record_card.measuring_files(self.ROOT, descriptor.as_posix(), fact)[0])

    def test_every_answer_of_every_descriptor_resolves(self):
        for descriptor in (DESCRIPTOR, SM80, SM100A):
            answers = record_card.answers(descriptor.read_text())
            self.assertEqual(list(answers), listed(), descriptor)
            for fact in answers:
                self.assertTrue(set(record_card.PROGRAM_FILES) <= self.files(descriptor, fact), (descriptor, fact))

    def test_a_facts_files_are_its_primitives_and_their_includes(self):
        common = "probes/common/"
        tensor = self.files(SM100A, "tensor")
        self.assertTrue({common + h for h in ("tcgen05.cuh", "instruction.cuh", "core.cuh", "descriptor.cuh", "kinds.cuh")} <= tensor)
        self.assertNotIn(common + "stream.cuh", tensor)
        self.assertIn(common + "tcgen05.cuh", self.files(SM100A, "tmem.access"))
        l2 = self.files(SM100A, "l2.own")
        self.assertIn(common + "stream.cuh", l2)
        self.assertFalse({common + "tcgen05.cuh", common + "diag_tensor.cuh"} & l2)
        self.assertIn(common + "wgmma.cuh", self.files(DESCRIPTOR, "tensor"))

