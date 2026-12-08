"""THE RUN'S USAGE (`warpline/checker/usage.py`): what one launch executed, read off its source page, each instruction classed by the
checker's opcode table and summed for the kernel and by the regions its line listing places it in. The fixture is a small kernel's
source page with the L2 sector columns (`fixtures/usage/source.csv`), its line listing (`kernel.lines`, one function) and its marked
source (`sample/kernel.cu`: `load` lines 18-27, `fold` 28-37, `store` 38-44)."""
import unittest
from pathlib import Path

from warpline.checker import ncu, usage

FIXTURES = Path(__file__).parent / "fixtures"
USAGE = FIXTURES / "usage"
PLACE = "sample::usage_kernel(Params)"


def no_demangle(names):
    raise AssertionError("a listing of one function is not demangled")


def run_usage(listing=True):
    return usage.run_usage([(USAGE / "source.csv").read_text()], PLACE,
                           (USAGE / "kernel.lines").read_text() if listing else None, USAGE, no_demangle)


class Classed(unittest.TestCase):
    def test_a_tensor_instruction_is_keyed_as_the_cards_rows_are(self):
        self.assertEqual(usage.tensor_key("HGMMA.64x64x16.F32.BF16"), ("m64n64k16", "bf16.f32"))
        self.assertEqual(usage.tensor_key("HGMMA.64x8x16.F32.BF16.SP"), ("m64n8k16", "bf16.f32"))
        self.assertEqual(usage.tensor_key("HMMA.16816.F32.BF16"), ("m16n8k16", "bf16.f32"))
        self.assertEqual(usage.tensor_key("HMMA.16816.F32"), ("m16n8k16", "f16.f32"))
        self.assertEqual(usage.tensor_key("IGMMA.64x64x32.S32.U8.U8"), ("m64n64k32", "u8.s32"))
        self.assertIsNone(usage.tensor_key("HGMMA"))

    def test_the_kernels_usage_is_every_instruction_executed_in_its_kind(self):
        kernel, regions, said = run_usage(listing=False)
        self.assertIsNone(regions)
        self.assertEqual(said, [])
        self.assertEqual(kernel["issue"], {"control": 64, "float": 64, "global": 192, "integer_address": 128, "other": 64,
                                           "shared_load": 64, "shared_store": 64, "shuffle": 64})
        #: the MMA is its tensor kind's, never an issue class: 4 warps each executed it 64 times
        self.assertEqual(kernel["tensor"], {"m64n64k16.bf16.f32": 256})
        #: a wavefront 128 bytes, the counters' own: the LDS's read; the STS's and the async copy's landing written
        self.assertEqual(kernel["shared"], {"read": 128 * 128, "write": (256 + 64) * 128})
        #: a sector 32 bytes: the copy's, the load's, the local store's and the global store's
        self.assertEqual(kernel["l2"], {"bytes": (1024 + 512 + 128 + 256) * 32})
        self.assertEqual(kernel["kinds"]["integer_address"], {"IMAD": 64, "POPC": 64})

    def test_each_region_holds_its_own_instructions(self):
        kernel, regions, _ = run_usage()
        self.assertEqual(list(regions), ["load", "fold", "store", "other"])
        self.assertEqual(regions["load"]["issue"], {"global": 128})
        self.assertEqual(regions["load"]["l2"], {"bytes": (1024 + 512) * 32})
        self.assertEqual(regions["fold"]["tensor"], {"m64n64k16.bf16.f32": 256})
        self.assertEqual(regions["fold"]["issue"], {"float": 64, "integer_address": 64, "shared_load": 64, "shuffle": 64})
        self.assertEqual(regions["store"]["shared"], {"read": 0.0, "write": 64 * 128})
        self.assertEqual(regions["other"]["issue"], {"control": 64, "integer_address": 64})
        #: the regions together are the kernel
        for kind in ("issue", "tensor"):
            total: dict = {}
            for r in regions.values():
                for k, v in r[kind].items():
                    total[k] = total.get(k, 0) + v
            self.assertEqual(total, kernel[kind])

    def test_a_page_without_the_l2_sectors_says_so_and_counts_no_l2(self):
        page = ncu.source_rows((FIXTURES / "regions" / "source.csv").read_text())
        self.assertFalse(page.sectors)
        self.assertIsNone(page.rows[1].sectors)
        kernel, _, said = usage.run_usage([(FIXTURES / "regions" / "source.csv").read_text()], None)
        self.assertNotIn("l2", kernel)
        self.assertIn("exports no L2 sectors", said[0])
        self.assertTrue(ncu.source_rows((USAGE / "source.csv").read_text()).sectors)


if __name__ == "__main__":
    unittest.main()
