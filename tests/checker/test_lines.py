"""A region's lines and instructions with their samples (`warpline/checker/lines.py`, the `lines` verb): the source page's rows
checked to be the listing's instructions (their count, their opcodes, their offsets) and refused where they are not, each
instruction in its region, the lines by samples, the instructions in order, the summary by opcode. The fixture is a cut of a real
counters session (`fixtures/lines/`: 74 rows of a kernel's source page, two stretches of its code renumbered as one function, the
kernel and its files renamed; its `-gi` listing, and its source's markers and the lines its instructions name)."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from warpline import command, manifest
from warpline.checker import cli as checker_cli, lines, ncu, readers
from warpline.checker.readers import ReaderError

FIXTURES = Path(__file__).parent / "fixtures" / "lines"
SOURCE, LISTING, ROOT = FIXTURES / "source.csv", FIXTURES / "kernel.lines", FIXTURES


def no_demangle(names):
    raise AssertionError("a listing of one function is not demangled")


def placed(listing=None, source=None):
    return lines.placed([source or SOURCE.read_text()], listing or LISTING.read_text(), ROOT, None, no_demangle)


def call(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = command.main(list(argv), [checker_cli])
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


class Listed(unittest.TestCase):
    def test_the_listing_s_instructions_in_order_with_their_opcodes(self):
        (found,) = readers.listed_instructions(LISTING.read_text()).values()
        self.assertEqual(len(found), 74)
        self.assertEqual(found[0], (0x0, "BSSY"))
        self.assertEqual([op for _, op in found].count("LDGSTS.E.BYPASS.128"), 4)
        self.assertEqual([a for a, _ in found], [16 * i for i in range(74)])

    def test_a_function_listed_twice_is_read_once_or_refused(self):
        text = LISTING.read_text()
        self.assertEqual(readers.listed_instructions(text + text), readers.listed_instructions(text))
        with self.assertRaisesRegex(ReaderError, "listed twice with different instructions"):
            readers.listed_instructions(text + text.replace("BSSY B3", "BSSY B4", 1).replace("/*0000*/ BSSY", "/*0000*/ NOP", 1))


class Correspondence(unittest.TestCase):
    def test_the_page_is_the_listing_instruction_for_instruction(self):
        found, marked, said = placed()
        self.assertEqual(len(found), 74)
        self.assertEqual([p.offset for p in found], [16 * i for i in range(74)])
        self.assertTrue(all(p.row.opcode == op for p, (_, op) in zip(found, readers.listed_instructions(LISTING.read_text())
                                                                       ["_ZN6sample13copies_kernelILi0EEEv6Params"])))

    def test_a_listing_of_another_count_is_refused(self):
        text = LISTING.read_text()
        cut = "\n".join(line for line in text.splitlines() if "/*0490*/" not in line) + "\n"
        with self.assertRaisesRegex(ReaderError, "holds 74 instructions and the listing's function 73"):
            placed(listing=cut)

    def test_an_opcode_that_differs_is_refused_at_its_place(self):
        text = LISTING.read_text().replace("/*0010*/ LOP3.LUT", "/*0010*/ IADD3", 1)
        with self.assertRaisesRegex(ReaderError, "instruction 1 differs: the source page's is LOP3.LUT at 0x0010, the listing's "
                                                 "IADD3 at 0x0010"):
            placed(listing=text)

    def test_an_offset_that_differs_is_refused(self):
        text = LISTING.read_text().replace("/*0010*/", "/*0018*/", 1)
        with self.assertRaisesRegex(ReaderError, "instruction 1 differs.*at 0x0018"):
            placed(listing=text)

    def test_the_join_is_checked_never_guessed(self):
        """The same page against the listing of its first 73 instructions and one more of another opcode: refused, not read."""
        rows = SOURCE.read_text().splitlines()
        with self.assertRaisesRegex(ReaderError, "holds 73 instructions"):
            placed(source="\n".join(rows[:-1]) + "\n")


class Regions(unittest.TestCase):
    def test_each_instruction_in_its_region_by_its_innermost_named_line(self):
        found, marked, said = placed()
        by = {}
        for p in found:
            by[p.region] = by.get(p.region, 0) + 1
        self.assertEqual(by, {"list": 3, "list.loop": 31, "close.values": 40})
        self.assertIn("entry", marked)
        self.assertTrue(any("not under" in line for line in said))           # the atoms' headers: their caller's lines
        waits = [p for p in found if p.row.opcode.startswith("SYNCS.PHASECHK")]     # an atom's, placed at its callers' lines
        self.assertEqual({(p.region, p.line) for p in waits},
                         {("list.loop", ("sample/copies.cuh", 26)), ("list.loop", ("sample/copies.cuh", 30))})


class Report(unittest.TestCase):
    def report(self, **kwargs):
        found, marked, _ = placed()
        return lines.report(found, marked, ROOT, **kwargs)

    def test_the_regions_the_most_sampled_first_and_their_lines_by_samples(self):
        text = self.report()
        self.assertTrue(text.startswith("1440 samples, 74 instructions in 3 region(s)\n"))
        heads = [line for line in text.splitlines() if line and not line.startswith(" ") and ":" in line]
        self.assertEqual([h.split(":")[0] for h in heads], ["close.values", "list.loop", "list"])
        self.assertIn("close.values: 875 samples, 60.8% of the kernel's; 6326400 warp instructions executed; 40 instructions", text)
        self.assertIn("   40.0%       350     13      2056080  copies.cuh:18  source[j] = gather(base, token[j], stride);", text)
        self.assertIn("   41.3%       230      8       518144  copies.cuh:30  wait_suspended(list_edge(at % kDepth, 1),", text)

    def test_the_summary_by_opcode(self):
        text = self.report(region="close.values")
        self.assertIn("  IMAD               433     12      1897920        0.23", text)
        self.assertIn("  LDGSTS             136      4       632640        0.21", text)
        self.assertNotIn("list.loop:", text)

    def test_the_instructions_in_order_with_their_stalls(self):
        text = self.report(region="list.loop", instructions=True)
        rows = [line for line in text.splitlines() if line.startswith("  0x")]
        self.assertEqual(len(rows), 31)
        self.assertEqual(rows, sorted(rows))
        trywait = next(r for r in rows if "@!P0 BRA" in r)
        self.assertIn("long_sb 97%", trywait)
        self.assertTrue(trywait.endswith("copies.cuh:30"))

    def test_the_top_lines_and_a_region_that_is_not_one(self):
        text = self.report(region="close.values", top=2)
        self.assertIn("  ... 4 more line(s)", text)
        with self.assertRaisesRegex(ReaderError, "no region 'nowhere'.*close.values"):
            self.report(region="nowhere")


class Verb(unittest.TestCase):
    def test_lines(self):
        code, out, err = call(["lines", "--profile", str(SOURCE), "--lines", str(LISTING), "--source-root", str(ROOT),
                               "--region", "list.loop", "--instructions", "--top", "3"])
        self.assertEqual((code, [ln for ln in err.splitlines() if not ln.endswith(manifest.NO_BUILD)]), (0, []))
        self.assertIn("list.loop: 557 samples", out)
        self.assertIn("... 4 more line(s)", out)
        self.assertIn("SYNCS.PHASECHK.TRANS64.TRYWAIT", out)

    def test_refused_where_the_listing_is_not_the_profiled_build(self):
        with tempfile.TemporaryDirectory() as d:
            wrong = Path(d) / "kernel.lines"
            wrong.write_text(LISTING.read_text().replace("/*0010*/ LOP3.LUT", "/*0010*/ IADD3", 1))
            code, out, err = call(["lines", "--profile", str(SOURCE), "--lines", str(wrong), "--source-root", str(ROOT)])
        self.assertEqual((code, out), (2, ""))
        self.assertIn("instruction 1 differs", err)

    def test_the_page_is_read_by_the_one_reader(self):
        self.assertEqual(len(ncu.source_rows(SOURCE.read_text()).rows), 74)


if __name__ == "__main__":
    unittest.main()
