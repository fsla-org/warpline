"""THE RUN'S USAGE (`warpline/checker/usage.py`): what one launch executed, read off its source page, each instruction classed by the
checker's opcode table and summed for the kernel and by the regions its line listing places it in. The fixture is a small kernel's
source page with the L2 sector columns (`fixtures/usage/source.csv`), its line listing (`kernel.lines`, one function) and its marked
source (`sample/kernel.cu`: `load` lines 18-27, `fold` 28-37, `store` 38-44). A REAL CUT (`fixtures/usage_real/`): two address
windows of an H100 session's source page (a copy stage with its waits, and the out-of-line retries of every wait), the columns the
readers read, the kernel renamed, launch 0's details page, and a line listing of the cut's rows placing them in four neutral
regions of a marked source (`stage`, `copies`, `publish`, `waits`)."""
import csv
import io
import unittest
from pathlib import Path

from warpline.checker import ncu, usage
from warpline.checker.readers import ReaderError

FIXTURES = Path(__file__).parent / "fixtures"
USAGE = FIXTURES / "usage"
REAL = FIXTURES / "usage_real"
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
        #: a wavefront 128 bytes, the counters' own: the LDS's read, the STS's written; the async copy's landing neither, but its
        #: bytes at the shared-memory port, its threads times its access (2048 lanes of 16 bytes), its wavefronts a figure
        self.assertEqual(kernel["shared"], {"read": 128 * 128, "write": 64 * 128})
        self.assertEqual(kernel["shared_port"], {"cp.async.cg": 2048 * 16})
        self.assertEqual(kernel["page"], {"instructions": 960, "retries": 0, "copies": {"wavefronts": 256, "ideal": 256}})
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
        self.assertEqual(regions["load"]["shared_port"], {"cp.async.cg": 2048 * 16})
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

    def test_a_page_with_async_copies_and_no_lanes_or_sizes_is_refused(self):
        first, *rest = (USAGE / "source.csv").read_text().splitlines()
        out = io.StringIO()
        csv.writer(out, quoting=csv.QUOTE_ALL).writerows(
            [c for c in row if c not in ncu.COPY_COLUMNS] if i == 0 else [c for j, c in enumerate(row) if j not in (4, 6)]
            for i, row in enumerate(csv.reader(rest)))
        with self.assertRaisesRegex(ReaderError, "asynchronous copies .* lacks the column"):
            ncu.source_rows(first + "\n" + out.getvalue())
        self.assertEqual(usage.copy_op("LDGSTS.E.BYPASS.128"), "cp.async.cg")
        self.assertEqual(usage.copy_op("LDGSTS.E"), "cp.async.ca")
        self.assertIsNone(usage.copy_op("STS.128"))


class Real(unittest.TestCase):
    """The real cut: an asynchronous copy's landing is port bytes, a wait's retries are found and counted none, and the regions
    are a decomposition of the page: every stream they price sums to the kernel's."""

    def setUp(self):
        self.page = ncu.source_rows((REAL / "source.csv").read_text())
        self.kernel, self.regions, _ = usage.run_usage([(REAL / "source.csv").read_text()], "sample::carry_kernel(Args)",
                                                       (REAL / "kernel.lines").read_text(), REAL, no_demangle)

    def test_a_waits_retries_are_its_retry_loops_whole(self):
        retries = usage.retry_rows(list(self.page.rows))
        #: the ten out-of-line retries, each a try-wait and its branch back (the first with the toolkit's yield): a branch that
        #: returns into the body, or whose span the cut does not hold whole, is none
        self.assertEqual(len(retries), 21)
        held = [r for r in self.page.rows if r.address in retries]
        self.assertEqual({r.opcode for r in held}, {"YIELD", "SYNCS.PHASECHK.TRANS64.TRYWAIT", "BRA"})
        self.assertEqual(sum(r.executed for r in held), 3 * 5053008 + 2 * 1776231)
        self.assertEqual(self.kernel["page"]["retries"], 18711486)
        #: what the region keeps is each retry's return into the body, once a wait that missed at its first try
        self.assertEqual(self.regions["waits"]["issue"], {"control": 91456 + 45920})
        self.assertEqual(self.regions["waits"]["page"]["retries"], 18711486)

    def test_a_copys_landing_is_its_threads_times_its_access_never_a_shared_write(self):
        copies = [r for r in self.page.rows if usage.copy_op(r.opcode)]
        self.assertEqual(self.kernel["shared_port"], {
            op: sum(r.lanes * r.size / 8 for r in copies if usage.copy_op(r.opcode) == op) for op in ("cp.async.ca", "cp.async.cg")})
        self.assertEqual(self.regions["copies"]["shared"]["write"], 0.0)
        #: its data-stage wavefronts, about four times the ideal, are a figure
        self.assertEqual(self.kernel["page"]["copies"], {"wavefronts": sum(r.wavefronts for r in copies),
                                                         "ideal": sum(r.ideal for r in copies)})
        self.assertGreater(self.kernel["page"]["copies"]["wavefronts"], 3.9 * self.kernel["page"]["copies"]["ideal"])

    def test_the_regions_sum_to_the_kernel_on_every_stream(self):
        for part in ("issue", "tensor", "shared", "shared_port", "l2"):
            total: dict = {}
            for r in self.regions.values():
                for k, v in r[part].items():
                    total[k] = total.get(k, 0) + v
            self.assertEqual({k: v for k, v in total.items() if v}, {k: v for k, v in self.kernel[part].items() if v}, part)
        for figure in ("instructions", "retries"):
            self.assertEqual(sum(r["page"][figure] for r in self.regions.values()), self.kernel["page"][figure])


if __name__ == "__main__":
    unittest.main()
