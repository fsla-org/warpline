"""THE LOOP RULES (docs/guides/writing-a-rule.md#the-loop-rules) on the toolkit's own output of `examples/checker/loops/`
(`sm_90a`, the predicated reduction also `sm_100a`, with line information): what each finding names, each at its address and its
source line (`manifest.collect`), and the loops' `branches` figure. The counts on every fixture are `test_rules.py`'s."""
import unittest
from pathlib import Path

from warpline.checker import manifest as collection, runner
from warpline.checker.rules import registry

RULES = Path(__file__).parent / "fixtures" / "rules"
R = registry()


def place(rule, fixture):
    (k,) = runner.kernels_of_files(str(RULES / rule / fixture / "kernel")).values()
    (p,) = collection.collect([k], R).places
    return p


class Window(unittest.TestCase):
    def test_both_window_reads_in_the_loop_at_their_line(self):
        sites = place("shared_window_in_loop", "window_in_loop").rules["shared_window_in_loop"].sites
        self.assertEqual([(s.where, s.line) for s in sites], [("0x0d00", "examples/checker/loops/window_in_loop.cu:14"),
                                                             ("0x0d20", "examples/checker/loops/window_in_loop.cu:14")])
        self.assertIn("S2R R117, SR_SWINHI at 0x0d20 in the loop headed at 0x0cb0", sites[1].what)

    def test_a_count_on_sm_90a_refused_undeclared(self):
        from warpline import declare
        found = declare.compare(self.manifest("window_in_loop"), [])
        self.assertEqual([r.rule for r in found.refusals if r.rule == "shared_window_in_loop"], ["shared_window_in_loop"])
        self.assertFalse(any("shared_window_in_loop" in f for f in found.figures))

    def test_a_figure_on_sm_100a_reported_and_never_refused_undeclared(self):
        from warpline import declare
        sites = place("shared_window_in_loop", "window_in_loop_sm100a").rules["shared_window_in_loop"].sites
        self.assertEqual(sum(s.count for s in sites), 2)
        # the read names the trip's instructions that re-form the base from it (the port's `UMOV UR36, 0x400; UIADD3; ULEA`)
        self.assertIn("S2R R2, SR_CgaCtaId at 0x0de0 in the loop headed at 0x0de0: the CTA's shared window read each trip, the base "
                      "re-formed from it by MOV at 0x0df0, LEA at 0x0e10", sites[0].what)
        found = declare.compare(self.manifest("window_in_loop_sm100a"), [])
        self.assertFalse([r for r in found.refusals if r.rule == "shared_window_in_loop"])
        self.assertTrue(any("shared_window_in_loop: 2 (no bound declared)" in f for f in found.figures))

    @staticmethod
    def manifest(fixture):
        (k,) = runner.kernels_of_files(str(RULES / "shared_window_in_loop" / fixture / "kernel")).values()
        return collection.collect([k], R)


class BranchAround(unittest.TestCase):
    def test_the_branch_names_its_region_and_its_access(self):
        for fixture, line in (("red_predicated", 10), ("red_predicated_sm100a", 12)):
            with self.subTest(fixture=fixture):
                (site,) = place("branch_around_access", fixture).rules["branch_around_access"].sites
                self.assertEqual(site.line, f"examples/checker/loops/red_predicated.cu:{line}")
                self.assertRegex(site.what, r"^@!P0 BRA 0x1[89]0 at 0x01[67]0 in the convergence region of the BSSY at 0x01[34]0 "
                                            r"guards REDG\.E\.ADD\.F32\.FTZ\.RN\.STRONG\.GPU at 0x01[78]0 alone")

    def test_a_loops_branches_figure(self):
        # the predicated reduction's loop: its BSSY and the forward branch over the REDG (the back edge not counted)
        self.assertEqual(place("branch_around_access", "red_predicated").figures["loops"]["red_predicated.cu/1"]["branches"], 2)
        self.assertEqual(place("branch_around_access", "red_predicated_sm100a").figures["loops"]["red_predicated.cu/1"]["branches"], 2)
        self.assertEqual(place("branch_around_access", "store_predicated").figures["loops"]["store_predicated.cu/1"]["branches"], 0)


class ConstantReload(unittest.TestCase):
    def test_the_parameter_reloaded_each_trip_by_line(self):
        (site,) = place("constant_reload_in_loop", "param_reload").rules["constant_reload_in_loop"].sites
        self.assertEqual((site.where, site.line), ("0x0840", "examples/checker/loops/param_reload.cu:11"))
        self.assertIn("LDC.64 R22, c[0x0][0x218] at 0x0840: the parameter bank's 0x218 loaded each trip", site.what)

    def test_a_figure_never_refused_undeclared(self):
        from warpline import declare
        found = declare.compare(collection.collect([runner.kernels_of_files(str(RULES / "constant_reload_in_loop/param_reload/kernel"))
                                                    .popitem()[1]], R), [])
        self.assertFalse([r for r in found.refusals if r.rule == "constant_reload_in_loop"])
        self.assertTrue(any("constant_reload_in_loop: 1 (no bound declared)" in f for f in found.figures))


if __name__ == "__main__":
    unittest.main()
