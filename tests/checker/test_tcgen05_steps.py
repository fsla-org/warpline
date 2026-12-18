"""A BLACKWELL TENSOR STEP'S SHAPE (`warpline/checker/tcgen05.py`): read off its instruction descriptor where the listing holds it as a
constant, and the run's usage keyed by it (`usage.blackwell_steps`). The example kernels (`examples/checker/descriptors.cu`, laid
out in `fixtures/descriptors/`): two constant descriptors (an SS kind::f16 step, a TS kind::i8 step), a kernel parameter, and
two constants selected at run time. A real sm_100a kernel's listing (`fixtures/descriptor_listing/selected.txt`, `<address>
<instruction>` a line): eight TS kind::f16 steps, each under `@UP1` behind its descriptor's move under `@UP0` (two `VOTEU.ANY` of
one predicate), whose descriptor is one of two constants a `USEL` chooses at run time (M64 or M128 at N72), so each step is
keyed by the SET of the two shapes, named with its two constants."""
import unittest
from pathlib import Path

from warpline.checker import ncu, runner, tcgen05, usage

FIXTURES = Path(__file__).parent / "fixtures"


def examples():
    return {k.demangled.split("(")[0]: k for k in runner.kernels_of_files(str(FIXTURES / "descriptors" / "kernel")).values()}


def listing() -> list[tuple[int, str]]:
    out = []
    for line in (FIXTURES / "descriptor_listing" / "selected.txt").read_text().splitlines():
        address, _, text = line.partition(" ")
        out.append((int(address, 16), text))
    return out


class Decoded(unittest.TestCase):
    def test_the_descriptors_fields_are_the_ptx_isas(self):
        bf16 = (1 << 4) | (1 << 7) | (1 << 10)
        self.assertEqual(tcgen05.decode("UTCHMMA", bf16 | (8 << 17) | (8 << 24)), ("m128n64k16", "bf16.f32"))
        self.assertEqual(tcgen05.decode("UTCHMMA.2CTA", bf16 | (16 << 17) | (16 << 24)), ("m256n128k16", "bf16.f32"))
        #: f16 into f16, M64; tf32 (A and B format 2) at K8; i8 unsigned and signed at K32
        self.assertEqual(tcgen05.decode("UTCHMMA", (9 << 17) | (4 << 24)), ("m64n72k16", "f16.f16"))
        self.assertEqual(tcgen05.decode("UTCHMMA", (1 << 4) | (2 << 7) | (2 << 10) | (8 << 17) | (8 << 24)), ("m128n64k8", "tf32.f32"))
        self.assertEqual(tcgen05.decode("UTCIMMA", (2 << 4) | (4 << 17) | (8 << 24)), ("m128n32k32", "u8.s32"))
        self.assertEqual(tcgen05.decode("UTCIMMA", (2 << 4) | (1 << 7) | (1 << 10) | (16 << 17) | (8 << 24)), ("m128n128k32", "s8.s32"))
        self.assertEqual(tcgen05.decode("UTCIMMA", (2 << 4) | (1 << 10) | (8 << 17) | (8 << 24)), ("m128n64k32", "u8xs8.s32"))

    def test_what_it_does_not_decode_says_why(self):
        self.assertIn("sparse", tcgen05.decode("UTCHMMA", 0b100 | (1 << 4) | (8 << 17) | (8 << 24)))
        self.assertIn("not decoded", tcgen05.decode("UTCQMMA", (1 << 4) | (8 << 17) | (8 << 24)))
        self.assertIn("not decoded", tcgen05.decode("UTCOMMA", (1 << 4) | (8 << 17) | (8 << 24)))
        self.assertIn("names no type or shape", tcgen05.decode("UTCHMMA", (1 << 4) | (8 << 24)))
        self.assertIn("names no type or shape", tcgen05.decode("UTCIMMA", (2 << 4) | (2 << 7) | (8 << 17) | (8 << 24)))


class Resolved(unittest.TestCase):
    def setUp(self):
        self.k = examples()

    def test_a_constant_descriptor_keys_the_step_and_its_a_operand_its_situation(self):
        found = sorted((s.opcode, s.key) for s in tcgen05.steps(self.k["constant_steps"]).values())
        self.assertEqual(found, [("UTCHMMA", "m128n64k16.bf16.f32@a_tmem=false"), ("UTCIMMA", "m128n32k32.u8.s32@a_tmem=true")])

    def test_a_parameter_is_no_constant(self):
        (step,) = tcgen05.steps(self.k["parameter_steps"]).values()
        self.assertIsNone(step.key)
        self.assertIsNone(step.values)
        self.assertIn("is not a constant the listing holds", step.why)

    def test_two_constants_selected_at_run_time_key_the_step_by_their_set(self):
        (step,) = tcgen05.steps(self.k["selected_steps"]).values()
        self.assertEqual((step.shape, step.dtype), (None, None))
        self.assertEqual(step.members, (("m128n128k16", "bf16.f32"), ("m64n128k16", "bf16.f32")))
        self.assertEqual(step.key, "m128n128k16.bf16.f32|m64n128k16.bf16.f32@a_tmem=false")
        self.assertEqual(len(step.values), 2)
        self.assertIn("one of 2 constants", step.why)

    def test_a_set_a_member_of_which_does_not_decode_is_unkeyed(self):
        """A selection of a decoded constant and a sparse one: no set, the step unkeyed and both named."""
        bf16 = (1 << 4) | (1 << 7) | (1 << 10) | (9 << 17)
        g = tcgen05.graph_of([(0x10, f"UMOV UR39, {bf16 | (4 << 24):#x}"),
                              (0x20, f"USEL UR5, UR39, {bf16 | 0b100 | (8 << 24):#x}, !UP0"),
                              (0x30, "UTCHMMA tmem[UR49], gdesc[UR28], tmem[UR8], tmem[UR4], idesc[UR5], UR24, UPT"),
                              (0x40, "EXIT")])
        (step,) = tcgen05.steps(g).values()
        self.assertIsNone(step.key)
        self.assertEqual(step.members, ())
        self.assertIn("a sparse step", step.why)
        self.assertIn("m64n72k16.bf16.f32", step.why)


#: the real listing's steps' key: the set of the two shapes its descriptor's constants decode to, A in tensor memory
CARRY = "m128n72k16.bf16.f32|m64n72k16.bf16.f32@a_tmem=true"


class RealListing(unittest.TestCase):
    def test_its_steps_are_keyed_by_the_set_of_the_two_constants_they_may_hold(self):
        g = tcgen05.graph_of(listing())
        steps = tcgen05.steps(g)
        self.assertEqual(len(steps), 8)
        for s in steps.values():
            self.assertEqual((s.opcode, s.key, s.a_tmem), ("UTCHMMA", CARRY, True))
            self.assertEqual(s.values, frozenset({0x04130490, 0x08130490}))
            self.assertIn("one of 2 constants (0x04130490, 0x08130490: m128n72k16.bf16.f32, m64n72k16.bf16.f32)", s.why)


def page(lines: list[tuple[int, str]], executed: int) -> list[ncu.SourceRow]:
    """A source page of a listing's instructions, each executed `executed` times (a profiler's address and source)."""
    return [ncu.SourceRow(a, text, executed, "", 0, 0, 0, {}) for a, text in lines]


class Usage(unittest.TestCase):
    def test_the_pages_steps_are_keyed_off_its_own_graph(self):
        k = examples()["constant_steps"]
        rows = page([(i.address, f"{i.predicate} {i.opcode} {i.operands}".strip()) for i in k.instructions], 3)
        found = usage.usage_of(rows, False, frozenset(), usage.blackwell_steps(rows))
        self.assertEqual(found["tensor"], {"m128n64k16.bf16.f32@a_tmem=false": 3, "m128n32k32.u8.s32@a_tmem=true": 3})
        self.assertNotIn("tensor", found["issue"])

    def test_a_set_keyed_step_is_its_set_never_an_issue_class(self):
        rows = page(listing(), 2)
        found = usage.usage_of(rows, False, frozenset(), usage.blackwell_steps(rows))
        #: its warp MMAs keyed off their opcode, its eight Blackwell steps by their set
        self.assertEqual(found["tensor"][CARRY], 16)
        self.assertEqual(set(found["tensor"]), {CARRY, "m16n8k16.bf16.f32"})
        self.assertNotIn("tensor", found["issue"])

    def test_an_unkeyed_step_is_its_opcode_never_an_issue_class(self):
        k = examples()["parameter_steps"]
        rows = page([(i.address, f"{i.predicate} {i.opcode} {i.operands}".strip()) for i in k.instructions], 2)
        found = usage.usage_of(rows, False, frozenset(), usage.blackwell_steps(rows))
        self.assertEqual(found["tensor"], {"UTCHMMA": 2})
        self.assertNotIn("tensor", found["issue"])


if __name__ == "__main__":
    unittest.main()
