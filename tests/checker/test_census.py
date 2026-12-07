"""THE CENSUS (`warpline census`, `census.py`): static manifests' kernels by function, their registers, the CTAs an SM holds of
each by its registers on a card (`pricing.resident` on the card's facts), the bytes spilled and the local accesses in loops; a
discarded launch bound fails it, a kernel with no spill bytes is refused. Synthetic manifests, no toolkit."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from warpline import facts, manifest as formats, pricing
from warpline.checker import census
from warpline.checker.cli import main

CARD = "h100-80gb-hbm3"


def kernel(place, registers, stores=0, loads=0, in_loops=0, discarded=0, spills=True):
    figures = {"instructions": 10, "registers": registers, "stack_bytes": 0, "shared_bytes": 0, "barriers": 0, "tensor_steps": 0,
               "local_loads": 0, "local_stores": 0, "local_in_loops": in_loops, "forms": {"EXIT": 1}}
    if spills:
        figures |= {"spill_stores": stores, "spill_loads": loads}
    rule = {"count": discarded, "bound": False, "default": 0, "declarable": True, "message": "m", "fix": "f",
            "sites": [{"where": place, "count": discarded, "what": "w"}] if discarded else []}
    return {"place": place, "kernel": True, "name": "_Z" + place.split("(")[0][-1], "rules": {census.DISCARDED: rule},
            "figures": {"kernel": figures, "loops_keyed_by": "nesting path", "loops": {}}}


def static(*places):
    return {"format": formats.FORMAT, "notices": 0, "said": [], "places": list(places)}


class Census(unittest.TestCase):
    def test_a_kernels_function_is_its_name_bare(self):
        self.assertEqual(census.function("void ns::k<1, ns::A<2> >(Args, const int *)"), "ns::k")
        self.assertEqual(census.function("census_mul_bf16x2"), "census_mul_bf16x2")

    def test_a_row_a_function_its_ctas_by_the_cards_facts(self):
        found = formats.loads(json.dumps(static(kernel("void ns::k<1>(int)", 40, 8, 8, 1), kernel("void ns::k<2>(int)", 64),
                                                kernel("ns::other(int)", 32))))
        card = facts.card(CARD)
        rows, discarded = census.rows(found, card, 256)
        self.assertEqual(discarded, [])
        k = next(r for r in rows if r.function == "ns::k")
        self.assertEqual((k.count, k.registers, k.spill_stores, k.spill_loads, k.spilling, k.worst_stores, k.in_loops),
                         (2, (40, 64), 8, 8, 1, 8, 1))
        self.assertEqual(k.ctas, (pricing.resident(card, 256, 64, 0), pricing.resident(card, 256, 40, 0)))
        self.assertEqual(k.ctas, (4, 6))                     # 65536 registers an SM over 256 x 64, 256 x 40

    def test_a_kernel_with_no_spill_bytes_is_refused(self):
        found = formats.loads(json.dumps(static(kernel("ns::k(int)", 40, spills=False))))
        with self.assertRaisesRegex(census.CensusError, "no spill bytes"):
            census.rows(found, facts.card(CARD), 256)

    def test_the_verb_fails_on_a_discarded_launch_bound(self):
        with tempfile.TemporaryDirectory() as d:
            ok, bad = Path(d) / "ok.json", Path(d) / "bad.json"
            ok.write_text(json.dumps(static(kernel("ns::k(int)", 40))))
            bad.write_text(json.dumps(static(kernel("ns::k(int)", 40), kernel("ns::wide(int)", 255, discarded=1))))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["census", str(ok), "--card", CARD, "--threads", "256"]), 0)
            self.assertIn("ns::k", out.getvalue())
            self.assertIn("0 launch bound(s) discarded", out.getvalue())
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["census", str(ok), str(bad), "--card", CARD, "--threads", "256"]), 1)
            self.assertIn("launch_bound_discarded: ns::wide(int)", out.getvalue())
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["census", str(ok), "--card", "no-such-card", "--threads", "256"]), 2)


if __name__ == "__main__":
    unittest.main()
