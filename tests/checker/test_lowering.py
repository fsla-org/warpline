"""THE LOWERING FIGURES (docs/guides/writing-a-rule.md#the-lowering-figures) on the toolkit's own output of `examples/checker/lowering/`
(PTX, `sm_100a`) and on the listings cut from it (`uniform_waterfall`'s): what each finding names, each a figure reported and never
refused undeclared, and the notes `loop_convergence` and `branch_around_access` add. The counts on every fixture are
`test_rules.py`'s."""
import unittest
from pathlib import Path

from warpline import declare
from warpline.checker import manifest as collection, runner
from warpline.checker.rules import _scoreboards, registry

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
                                     ("scoreboard_shared", "three_banks", 1), ("load_write_after_write", "reload_predicated", 1),
                                     ("test_branch_stall", "test_at_branch", 48), ("tmem_load_waits", "tmem_two_waits", 1),
                                     ("tensor_election_in_loop", "elect_in_loop", 39), ("back_edge_transfers", "carried_copy", 8),
                                     ("zero_in_loop", "zero_before_fetch", 2), ("paired_scale", "scale_pairs", 4),
                                     ("reduction_ftz", "scale_pairs", 4), ("copy_predicate_rebuilt", "copy_size_nested", 4),
                                     ("address_unfused", "address_wide_index", 2)):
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

    def test_a_wide_products_shift_onto_a_base_is_a_site(self):
        (site,) = sites("address_unfused", "address_wide_index")
        self.assertEqual((site.where, site.count), ("0x00e0", 2))
        self.assertIn("LEA at 0x00e0 and LEA.HI.X R9, R4, R11.reuse, R5, 0x1, P1 at 0x0100 over the product of IMAD.WIDE.U32 R4, R4, "
                      "R13, RZ at 0x00c0", site.what)
        k = kernel("address_unfused", "address_wide_scaled")
        self.assertEqual([i.operands for i in k.instructions if i.opcode == "IMAD.WIDE.U32"], ["R2, R3, UR5, R6", "R4, R5, UR5, R6"])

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
        for rule in ("load_write_after_write", "test_branch_stall", "tmem_load_waits"):
            self.assertEqual(R[rule].check(k), [], rule)

    def test_the_operand_read_barrier_is_decoded_beside_the_result_one_and_a_write_after_read_needs_it(self):
        k = kernel("scoreboard_shared", "banks_one_block")
        at = {i.address: i for i in k.instructions}
        self.assertEqual([(k.controls[a]["wr"], k.controls[a]["rd"]) for a in (0x0070, 0x0100, 0x0180)], [(5, 0), (2, 0), (5, 0)])
        # MOV R4, R10 at 0x0150 waits SB0: the load at 0x0100 still reads its address R4.64, which the move overwrites
        self.assertEqual((_scoreboards.needs(k, at, at[0x0150], 0x0100, "rd"), _scoreboards.needs(k, at, at[0x0150], 0x0100, "wr")),
                         (frozenset({"R4"}), frozenset()))

    def test_a_loop_of_one_block_keeps_the_two_banks_on_two_barriers(self):
        k = kernel("scoreboard_shared", "banks_one_block")
        self.assertEqual((k.controls[0x0100]["wr"], k.controls[0x0180]["wr"]), (2, 5))
        self.assertEqual(sites("scoreboard_shared", "banks_one_block"), ())

    def test_a_skippable_reader_puts_both_banks_on_one_barrier_and_drains_it_at_the_head(self):
        (site,) = sites("scoreboard_shared", "banks_skippable")
        self.assertEqual((site.where, site.count), ("0x0110", 2))
        self.assertIn("LDG.E at 0x0110 waits SB5 for LDG.E at 0x01c0, issued in the previous trip, whose results it does not read (the "
                      "loop's head drain); LOP3.LUT at 0x0200 waits SB5 for LDG.E at 0x0110 and for LDG.E at 0x01c0, issued after them",
                      site.what)

    def test_a_spin_loop_before_each_reader_shares_the_barrier_and_drains_it_each_trip(self):
        (site,) = sites("scoreboard_shared", "banks_spin")
        self.assertIn("LOP3.LUT at 0x0260 waits SB5 for LDG.E at 0x00f0 and for LDG.E at 0x01a0, issued after them", site.what)


class WriteAfterWrite(unittest.TestCase):
    def test_the_fetch_waits_for_the_continuations_predicated_last_load(self):
        (site,) = sites("load_write_after_write", "reload_predicated")
        self.assertEqual((site.where, site.count), ("0x0120", 1))
        self.assertIn("LDG.E at 0x0120 waits SB5 to write R7, which LDG.E at 0x01b0 writes, still outstanding", site.what)
        (load,) = [i for i in kernel("load_write_after_write", "reload_predicated").instructions if i.address == 0x01b0]
        self.assertEqual((load.predicate, load.opcode), ("@!P1", "LDG.E"))

    def test_a_load_issued_only_on_a_trip_that_reads_it_leaves_nothing(self):
        self.assertEqual(sites("load_write_after_write", "reload_after_exit"), ())

    def test_a_loads_own_issue_of_the_trip_before_is_the_head_drain(self):
        self.assertEqual(R["load_write_after_write"].check(kernel("scoreboard_shared", "banks_skippable")), [])


class TestBranch(unittest.TestCase):
    def test_each_test_formed_at_its_branch_weighs_its_stall(self):
        found = {s.where: (s.count, s.what) for s in sites("test_branch_stall", "test_at_branch")}
        self.assertEqual({w: c for w, (c, _) in found.items()}, {"0x0160": 13, "0x0190": 22, "0x01e0": 13})
        self.assertIn("in the loop headed at 0x0060: ISETP.EQ.U32.AND at 0x0180 S13 before @P0 BRA at 0x0190; UISETP.NE.U32.AND at "
                      "0x0200 S09 before BRA.U at 0x0210", found["0x0190"][1])
        self.assertIn("VOTE.ALL at 0x0150 S13 before @!P0 BRA at 0x0160", found["0x0160"][1])

    def test_tests_formed_early_leave_the_probes_votes_alone(self):
        found = sites("test_branch_stall", "test_early")
        self.assertEqual(sum(s.count for s in found), 26)
        self.assertTrue(all("VOTE.ALL" in s.what and "SETP" not in s.what for s in found))


class TensorMemory(unittest.TestCase):
    def test_the_wait_between_two_groups_is_on_the_second_groups_load(self):
        (site,) = sites("tmem_load_waits", "tmem_two_waits")
        self.assertEqual((site.where, site.count), ("0x00c0", 1))
        self.assertIn("LDTM.x8 at 0x00c0 waits SB0 for the tensor-memory load group ending at LDTM.x8 at 0x00a0, into registers of its "
                      "own", site.what)

    def test_a_tensor_memory_loads_registers_are_its_run(self):
        k = kernel("tmem_load_waits", "tmem_two_waits")
        at = {i.address: i for i in k.instructions}
        self.assertEqual(sorted(_scoreboards.registers(k, at[0x00a0])[1], key=_scoreboards.register_order),
                         [f"R{n}" for n in range(12, 20)])

    def test_one_wait_after_both_groups_leaves_none(self):
        self.assertEqual(sites("tmem_load_waits", "tmem_one_wait"), ())


class Election(unittest.TestCase):
    def test_each_election_loop_weighs_its_trip_and_set_up_and_names_its_stalls(self):
        (site,) = sites("tensor_election_in_loop", "elect_in_loop")
        self.assertEqual((site.where, site.count), ("0x01a0", 39))
        self.assertIn("in the loop headed at 0x00a0: @P3 ELECT at 0x01a0 for UTCHMMA at 0x01b0: an election loop of 5 instructions a trip "
                      "(1+12+2+11+5 = 31 stall cycles), closed by BRA.U.ANY at 0x01e0, set up by 3 (2+1+1 = 4 stall cycles): PLOP3.LUT at "
                      "0x00c0, VOTEU.ANY at 0x0130, VOTEU.ANY at 0x0140", site.what)
        self.assertIn("@P1 ELECT at 0x0460 for UTCBAR at 0x0470", site.what)

    def test_one_election_at_entry_leaves_none(self):
        k = kernel("tensor_election_in_loop", "elect_at_entry")
        self.assertEqual([(i.address, k.loop_of(i)) for i in k.instructions if i.base == "ELECT"], [(0x0030, None)])
        self.assertEqual(sites("tensor_election_in_loop", "elect_at_entry"), ())


class Transfers(unittest.TestCase):
    def test_the_copies_at_the_back_edge_are_a_run(self):
        (site,) = sites("back_edge_transfers", "carried_copy")
        self.assertEqual((site.where, site.count), ("0x01d0", 8))
        self.assertIn("8 transfers from 0x01d0 to the back edge BRA at 0x0250: IMAD.MOV.U32, MOV,", site.what)

    def test_two_banks_copy_nothing(self):
        self.assertEqual(sites("back_edge_transfers", "carried_banks"), ())

    def test_a_transfer_is_a_move_and_never_arithmetic(self):
        from warpline.checker.model import transfer
        self.assertEqual([transfer(o, a) for o, a in (("IMAD.MOV.U32", "R1, RZ, RZ, R2"), ("IMAD.U32", "R2, RZ, RZ, UR4"),
                                                       ("UMOV", "UR4, 0x1"), ("R2UR", "UR4, R2"), ("P2R", "R3, PR, RZ, 0x1"),
                                                       ("CS2R", "R4, SRZ"))], [True] * 6)
        self.assertEqual([transfer(o, a) for o, a in (("IMAD.U32", "R5, R4, 0x10000, RZ"), ("CS2R", "R4, SR_CLOCKLO"),
                                                       ("IMAD.WIDE.U32", "R2, RZ, RZ, R4"), ("IADD3", "R1, R2, R3, RZ"))], [False] * 4)


class Zeros(unittest.TestCase):
    def test_a_zero_overwritten_on_every_feasible_path_is_a_site(self):
        (site,) = sites("zero_in_loop", "zero_before_fetch")
        self.assertEqual((site.where, site.count), ("0x00f0", 2))
        self.assertIn("CS2R R8, SRZ at 0x00f0 (R8, R9 read on no feasible path before they are written)", site.what)
        # the copy that reads R8 runs only past @P0 EXIT, and @!P0 LDG R8 wrote it on every such path
        at = {i.address: i for i in kernel("zero_in_loop", "zero_before_fetch").instructions}
        self.assertEqual([(at[a].predicate, at[a].opcode) for a in (0x0150, 0x01b0)], [("@!P0", "LDG.E.128"), ("@P0", "EXIT")])

    def test_a_partial_fetch_reads_its_zeroes(self):
        self.assertEqual(sites("zero_in_loop", "zero_needed"), ())


class Scale(unittest.TestCase):
    def test_a_pair_of_one_factors_products_and_its_flushing_reduction(self):
        (pairs,) = sites("paired_scale", "scale_pairs")
        self.assertIn("REDG.E.ADD.F32x2.FTZ.RN.STRONG.GPU at 0x0170 adds R8 and R9, made by FMUL at 0x00e0 and FMUL at 0x00f0, both by R12",
                      pairs.what)
        (flushed,) = sites("reduction_ftz", "scale_pairs")
        self.assertEqual((flushed.where, flushed.count), ("0x0170", 4))

    def test_two_factors_and_the_packed_form_are_quiet(self):
        for fixture in ("scale_rows", "scale_packed"):
            with self.subTest(fixture=fixture):
                self.assertEqual((sites("paired_scale", fixture), sites("reduction_ftz", fixture)), ((), ()))
        k = kernel("paired_scale", "scale_packed")
        self.assertEqual(sum(i.base == "FMUL2" for i in k.instructions), 4)


class CopyPredicate(unittest.TestCase):
    def test_the_predicate_rebuilt_from_two_selects_is_named(self):
        (site,) = sites("copy_predicate_rebuilt", "copy_size_nested")
        self.assertIn("LDGSTS.E.BYPASS.128 at 0x01f0 takes P6, rebuilt by ISETP.NE.U32.AND at 0x0160 from the size SEL at 0x0140 of SEL "
                      "at 0x0130", site.what)

    def test_the_ignore_source_operand_is_the_compares_predicate(self):
        k = kernel("copy_predicate_rebuilt", "copy_ignore_source")
        self.assertEqual([i.operands.split(",")[-1].strip() for i in k.instructions if i.base == "LDGSTS"], ["!P3", "!P2", "!P1", "!P0"])
        self.assertEqual(sites("copy_predicate_rebuilt", "copy_ignore_source"), ())


class Notes(unittest.TestCase):
    def test_a_guarded_reduction_states_the_unguarded_fix(self):
        (site,) = sites("branch_around_access", "red_predicated_sm100a")
        self.assertIn("make the reduction unguarded: point a dead lane's address at a live row's", site.what)
        self.assertIn("a dead lane's address aliased to a live row's and its value an exact zero", R["branch_around_access"].fix)


if __name__ == "__main__":
    unittest.main()
