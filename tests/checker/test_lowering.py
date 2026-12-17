"""THE LOWERING FIGURES (docs/guides/writing-a-rule.md#the-lowering-figures) on the toolkit's own output of `examples/checker/lowering/`
(PTX, `sm_100a`) and on the listings cut from it (`uniform_waterfall`'s): what each finding names, each a figure reported and never
refused undeclared, and the notes `loop_convergence` and `branch_around_access` add. The counts on every fixture are
`test_rules.py`'s."""
import unittest
from pathlib import Path

from warpline import declare
from warpline.checker import manifest as collection, runner
from warpline.checker.rules import registry

RULES = Path(__file__).parent / "fixtures" / "rules"
R = registry()


def kernel(rule, fixture):
    (k,) = runner.kernels_of_files(str(RULES / rule / fixture / "kernel")).values()
    return k


def sites(rule, fixture):
    (p,) = collection.collect([kernel(rule, fixture)], R).places
    return p.rules[rule].sites


class Figures(unittest.TestCase):
    def test_each_is_a_figure_never_refused_undeclared(self):
        for rule, fixture, count in (("address_unfused", "address_parts", 3), ("uniform_waterfall", "reduced_ticket", 2),
                                     ("uniform_moves", "issue_predicated", 23), ("copy_zero_fill", "copy_size_guarded", 1),
                                     ("scoreboard_shared", "three_banks", 1)):
            with self.subTest(rule=rule):
                found = declare.compare(collection.collect([kernel(rule, fixture)], R), [])
                self.assertFalse([r for r in found.refusals if r.rule == rule])
                self.assertTrue(any(f"{rule}: {count} (no bound declared)" in f for f in found.figures))


class Address(unittest.TestCase):
    def test_a_finding_a_region_the_carry_adds_and_the_shift_pair_named(self):
        outside, loop = sites("address_unfused", "address_parts")
        self.assertEqual((outside.where, outside.count, loop.where, loop.count), ("0x0060", 1, "0x00f0", 2))
        self.assertIn("outside every loop: LEA at 0x0060 and LEA.HI.X R3, R0, UR9, RZ, 0x2, P0 at 0x0070 over the 32-bit index R0",
                      outside.what)
        self.assertIn("in the loop headed at 0x00d0: IMAD.WIDE.U32 R4, R4, R9, RZ at 0x00f0, its product added to a base by IADD3 at "
                      "0x0110 and IADD3.X at 0x0130", loop.what)

    def test_the_fused_form_is_one_wide_multiply_add(self):
        k = kernel("address_unfused", "address_fused")
        self.assertEqual([i.operands for i in k.instructions if i.opcode == "IMAD.WIDE.U32"],
                         ["R2, R5, 0x4, R6", "R2, R2, R11, R6", "R4, R4, R11, R6"])


class Waterfall(unittest.TestCase):
    def test_the_waterfall_and_the_region_name_what_controls_them(self):
        loop, region = sites("uniform_waterfall", "reduced_ticket")
        self.assertEqual(loop.what, "a waterfall loop headed at 0x00a0, closed by BRA.U.ANY: R2UR at 0x00b0 converts R52, made from "
                                    "R23 at 0x0040, which 2 definitions reach (0x0010, 0x0100)")
        self.assertEqual(region.what, "the convergence region of BSSY.RECONVERGENT at 0x0030, controlled by @P1 BRA at 0x0110 on "
                                      "B2R.RESULT at 0x0080 (a barrier reduction's result)")

    def test_a_voted_reduction_makes_neither(self):
        self.assertEqual(sites("uniform_waterfall", "voted_ticket"), ())

    def test_a_region_on_per_thread_data_is_not_counted_but_loop_convergence_names_it(self):
        k = kernel("loop_convergence", "in_loop")
        self.assertEqual(R["uniform_waterfall"].check(k), [])
        self.assertEqual(R["loop_convergence"].check(k)[0].what,
                         "BSSY at 0x0020 in the loop headed at 0x0020, controlled by @P0 BRA at 0x0040 on S2R at 0x0010")


class Moves(unittest.TestCase):
    def test_the_moves_a_trip_and_the_uniform_registers_held(self):
        (site,) = sites("uniform_moves", "issue_predicated")
        self.assertEqual((site.where, site.count), ("0x0460", 23))
        self.assertIn("23 UMOV a trip in the loop headed at 0x03c0; at most 34 uniform registers held", site.what)
        (site,) = sites("uniform_moves", "issue_one_guard")
        self.assertEqual(site.count, 9)


class ZeroFill(unittest.TestCase):
    def test_the_size_math_under_the_copys_guard_is_named(self):
        (site,) = sites("copy_zero_fill", "copy_size_guarded")
        self.assertIn("@!P0 LDGSTS.E.BYPASS.128.ZFILL at 0x01b0, its size computed under its guard by @!P0 IADD3 at 0x0130, "
                      "@!P0 ISETP.NE.U32.AND at 0x0140, @!P0 LOP3.LUT at 0x0150, @!P0 IADD3 at 0x0160, @!P0 IMAD.X at 0x0170",
                      site.what)

    def test_the_unguarded_select_is_one_plain_copy(self):
        k = kernel("copy_zero_fill", "copy_size_select")
        self.assertEqual([(i.predicate, i.opcode, i.operands.split(",")[-1].strip()) for i in k.instructions if i.base == "LDGSTS"],
                         [("@!P0", "LDGSTS.E.BYPASS.128", "!P1")])


class Scoreboard(unittest.TestCase):
    def test_the_control_bits_are_read_from_the_listing(self):
        k = kernel("scoreboard_shared", "three_banks")
        self.assertEqual({k.controls[a]["wr"] for a in (0x0070, 0x0080, 0x0090, 0x00a0, 0x01f0, 0x0220, 0x0240, 0x0250)}, {5})
        self.assertEqual(k.controls[0x01c0]["wait"] >> 5 & 1, 1)

    def test_the_first_banks_reader_waits_for_the_second_banks_reloads(self):
        (site,) = sites("scoreboard_shared", "three_banks")
        self.assertIn("IMAD.IADD at 0x01c0 waits SB5 for LDG.E at 0x0070, LDG.E at 0x0080, LDG.E at 0x01f0, LDG.E at 0x0220 and for "
                      "LDG.E at 0x0090, LDG.E at 0x00a0, LDG.E at 0x0240, LDG.E at 0x0250, issued after them", site.what)

    def test_a_listing_without_encoding_words_has_no_site(self):
        k = kernel("uniform_waterfall", "reduced_ticket")
        self.assertEqual((dict(k.controls), R["scoreboard_shared"].check(k)), ({}, []))


class Notes(unittest.TestCase):
    def test_a_guarded_reduction_states_the_unguarded_fix(self):
        (site,) = sites("branch_around_access", "red_predicated_sm100a")
        self.assertIn("make the reduction unguarded: point a dead lane's address at a live row's", site.what)
        self.assertIn("a dead lane's address aliased to a live row's and its value an exact zero", R["branch_around_access"].fix)


if __name__ == "__main__":
    unittest.main()
