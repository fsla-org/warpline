"""The normalized difference of two listings (`warpline/checker/sass_diff.py`, the `sass-diff` verb): a register renumbering alone diffs
empty, an inserted instruction shows only itself and its opcode delta, a moved branch target shows nothing, the regions split a
change, a function on one side only is added or removed, and `--encoding` reads the scheduling bits of an instruction whose text is
unchanged. The hand-made listings are `nvdisasm`'s form; one test reads the `regions` fixture's real listing."""
import contextlib
import io
import json
import unittest
from pathlib import Path

from warpline import command
from warpline.checker import cli as checker_cli, readers, sass_diff
from warpline.checker.readers import ReaderError

FIXTURES = Path(__file__).parent / "fixtures" / "regions"
CALM = 0x000fe20000000000                    # stall 1, yield, no barriers
SLOW = 0x000fe40000000000                    # stall 2, yield, no barriers


def listing(functions: dict[str, list[tuple[str, int]]]) -> str:
    """An `nvdisasm` listing: a function a section, each instruction `(text, high word)` at 16 bytes, a label line where the text
    begins `.L_x_N:` (it stands before the instruction)."""
    out = ["\t.target\tsm_90a"]
    for name, body in functions.items():
        out += [f"//--------------------- .text.{name} --------------------------", f'\t.section\t.text.{name},"ax",@progbits']
        n = 0
        for text, high in body:
            if text.startswith(".L_"):
                out.append(text)
                continue
            out += [f"        /*{16 * n:04x}*/ {text:<40} ; /* 0x0000000000000000 */", f"{'':>71}/* {high:#018x} */"]
            n += 1
    return "\n".join(out) + "\n"


def names(found):
    return {n: n for n in found}


def diff(old, new, **kw):
    return sass_diff.diff(old, new, FIXTURES, names, **kw)


def i(text, high=CALM):
    return (text, high)


BASE = [i("LDG.E R4, [R2.64]"), i("LDS R5, [R0]"), i("FFMA R6, R4, R5, R6"), i("@P0 BRA `(.L_x_1)"), i("STS [R0], R6"), i(".L_x_1:"),
        i("EXIT"), i(".L_x_0:"), i("BRA `(.L_x_0)")]


class Normalization(unittest.TestCase):
    def test_a_register_renumbering_alone_diffs_empty(self):
        renumbered = [i("LDG.E R10, [R8.64]"), i("LDS R11, [R3]"), i("FFMA R12, R10, R11, R12"), i("@P2 BRA `(.L_x_1)"),
                      i("STS [R3], R12"), i(".L_x_1:"), i("EXIT"), i(".L_x_0:"), i("BRA `(.L_x_0)")]
        found = diff(listing({"k": BASE}), listing({"k": renumbered}))["functions"]["k"]
        self.assertEqual((found["status"], found["opcodes"], found["regions"]), ("identical", {}, {}))

    def test_an_inserted_instruction_shows_only_itself_and_its_opcode(self):
        inserted = BASE[:2] + [i("LDS R9, [R0+0x10]")] + BASE[2:]
        found = diff(listing({"k": BASE}), listing({"k": inserted}), context=0)["functions"]["k"]
        self.assertEqual(found["opcodes"], {"LDS": 1})
        self.assertEqual(found["regions"]["other"]["diff"], ["@@ old 3 new 3 @@", "+ LDS R4, [R3+0x10]"])
        self.assertEqual(found["totals"]["new"]["instructions"] - found["totals"]["old"]["instructions"], 1)

    def test_a_moved_branch_target_shows_nothing(self):
        moved = [i("LDG.E R4, [R2.64]"), i("LDS R5, [R0]"), i("FFMA R6, R4, R5, R6"), i("@P0 BRA `(.L_x_9)"), i("STS [R0], R6"),
                 i(".L_x_9:"), i("EXIT"), i(".L_x_4:"), i("BRA `(.L_x_4)")]
        self.assertEqual(diff(listing({"k": BASE}), listing({"k": moved}))["functions"]["k"]["status"], "identical")

    def test_constants_and_immediates_are_kept(self):
        old = listing({"k": [i("IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]"), i("IADD3 R0, R1, 0x4, RZ"), i("EXIT")]})
        new = listing({"k": [i("IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x30]"), i("IADD3 R0, R1, 0x8, RZ"), i("EXIT")]})
        found = diff(old, new, context=0)["functions"]["k"]
        self.assertEqual(found["opcodes"], {})
        self.assertEqual([l for l in found["regions"]["other"]["diff"] if l[0] in "+-"],
                         ["- IMAD.MOV.U32 R0, RZ, RZ, c[0x0][0x28]", "- IADD3 R1, R0, 0x4, RZ",
                          "+ IMAD.MOV.U32 R0, RZ, RZ, c[0x0][0x30]", "+ IADD3 R1, R0, 0x8, RZ"])

    def test_totals_count_spills_shared_barriers_and_registers(self):
        body = [i("LDL R9, [R1]"), i("STL [R1], R9"), i("STS [R0], R9"), i("LDS R4, [R0]"), i("BAR.SYNC.DEFER_BLOCKING 0x0"),
                i("LDG.E.128 R20, [R2.64]"), i("EXIT")]
        old = diff(listing({"k": BASE}), listing({"k": body}))["functions"]["k"]["totals"]
        self.assertEqual(old["new"], {"instructions": 7, "transfers": 0, "registers": 21, "uniform_registers": 0, "spills": 2, "shared": 2,
                                      "barriers": 1, "dummies": 0})
        self.assertEqual(old["old"]["spills"], 0)

    def test_a_transfer_is_counted_apart_from_integer_work(self):
        # the moves a two-bank copy leaves at a back edge: counted as transfers, never as IMAD; a multiply written IMAD.U32 stays one
        moved = BASE[:3] + [i("IMAD.MOV.U32 R7, RZ, RZ, R6"), i("IMAD.U32 R8, RZ, RZ, UR4"), i("UMOV UR5, UR4"), i("CS2R R10, SRZ"),
                            i("IMAD.U32 R9, R4, 0x10000, RZ")] + BASE[3:]
        found = diff(listing({"k": BASE}), listing({"k": moved}))["functions"]["k"]
        self.assertEqual(found["opcodes"], {"transfer": 4, "IMAD": 1})
        self.assertEqual((found["totals"]["old"]["transfers"], found["totals"]["new"]["transfers"]), (0, 4))


class Dummies(unittest.TestCase):
    """The toolkit's dummies are netted out and reported on a line of their own: a hand target without them compares honestly."""

    def test_dead_padding_and_nops_net_out(self):
        padded = [i("@!PT LDS RZ, [RZ]")] * 3 + BASE[:4] + [i("NOP"), i("STS [R0], R6"), i("@!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ")] + BASE[5:]
        found = diff(listing({"k": BASE}), listing({"k": padded}))["functions"]["k"]
        self.assertEqual((found["status"], found["opcodes"]), ("identical", {}))
        self.assertEqual(found["dummies"], {"old": {"dead": 0, "nop": 0}, "new": {"dead": 4, "nop": 1}})
        self.assertEqual(found["totals"]["new"]["instructions"], found["totals"]["old"]["instructions"])
        text = sass_diff.report(diff(listing({"k": BASE}), listing({"k": padded})))
        self.assertIn("dummies  netted out, not counted above: 0 -> 5 (+5)  under @!PT or @!UPT 0 -> 4 (+4)  "
                      "NOP outside a convergence landing 0 -> 1 (+1)", text)

    def test_a_convergence_landing_nop_stays_work(self):
        joined = [i("BSSY.RECONVERGENT B0, `(.L_x_2)")] + BASE[:5] + [i(".L_x_1:"), i("NOP"), i("BSYNC.RECONVERGENT B0"), i(".L_x_2:")] + BASE[6:]
        plain = [i("BSSY.RECONVERGENT B0, `(.L_x_2)")] + BASE[:5] + [i(".L_x_1:"), i("BSYNC.RECONVERGENT B0"), i(".L_x_2:")] + BASE[6:]
        found = diff(listing({"k": plain}), listing({"k": joined}))["functions"]["k"]
        self.assertEqual(found["opcodes"], {"NOP": 1})
        self.assertEqual(found["dummies"]["new"], {"dead": 0, "nop": 0})


class Functions(unittest.TestCase):
    def test_a_function_on_one_side_only_is_added_or_removed(self):
        found = diff(listing({"a": BASE, "gone": BASE}), listing({"a": BASE, "fresh": BASE[:3]}))["functions"]
        self.assertEqual({n: f["status"] for n, f in found.items()}, {"a": "identical", "fresh": "added", "gone": "removed"})
        self.assertNotIn("diff", found["fresh"])

    def test_function_narrows_by_name(self):
        found = diff(listing({"a": BASE, "b": BASE}), listing({"a": BASE, "b": BASE}), function="^b$")["functions"]
        self.assertEqual(list(found), ["b"])

    def test_the_text_reads_opcode_deltas_totals_then_the_diff(self):
        new = listing({"k": BASE[:2] + [i("LDS R5, [R0+0x10]"), i("LDS R5, [R0+0x20]")] + BASE[2:]})
        text = sass_diff.report(diff(listing({"k": BASE}), new))
        self.assertIn("== k\n   opcodes  +2 LDS\n   totals   instructions 6 -> 8 (+2)", text)
        self.assertLess(text.index("opcodes"), text.index("totals"))
        self.assertLess(text.index("totals"), text.index("+ LDS"))

    def test_max_lines_bounds_the_diff(self):
        new = listing({"k": BASE[:1] + [i(f"LDS R5, [R0+{k:#x}]") for k in range(8, 20)] + BASE[1:]})
        text = sass_diff.report(diff(listing({"k": BASE}), new), max_lines=5)
        self.assertIn("more diff line(s) (--max-lines)", text)
        self.assertLessEqual(sum(1 for l in text.splitlines() if l.startswith("     ")), 6)


class Regions(unittest.TestCase):
    """The `regions` fixture's real listing: the kernel's regions are the sources' `@region` markers; the new side holds one more
    `LDS` in the fold."""
    def test_a_change_lands_in_its_region(self):
        old = (FIXTURES / "kernel.lines").read_text()
        new = old.replace("        /*0030*/ FFMA", "        /*0028*/ LDS R5, [R0+0x4]                        ; /* 0x0000000000000000 */\n"
                                                    "                                                                       /* 0x000fe20000000000 */\n"
                                                    "        /*0030*/ FFMA", 1)
        found = diff(old, new)["functions"]
        (only,) = found.values()
        self.assertEqual(only["opcodes"], {"LDS": 1})
        self.assertEqual(list(only["regions"]), ["fold"])
        self.assertIn("+ LDS R3, [R4+0x4]  carry_fold.cuh:8", only["regions"]["fold"]["diff"])
        self.assertEqual(diff(old, new, region="load")["functions"][next(iter(found))]["status"], "identical")
        with self.assertRaises(ReaderError):
            diff(old, new, region="nope")


class Encoding(unittest.TestCase):
    def test_a_scheduling_change_with_unchanged_text_is_reported_with_encoding(self):
        slowed = [i("LDG.E R4, [R2.64]"), i("LDS R5, [R0]", SLOW)] + BASE[2:]
        old, new = listing({"k": BASE}), listing({"k": slowed})
        self.assertEqual(diff(old, new)["functions"]["k"]["status"], "identical")
        found = diff(old, new, encoding=True)["functions"]["k"]["regions"]["other"]["encoding"]
        self.assertEqual([(h["kind"], h["changed"], h["text"]) for h in found], [("control", {"stall": [1, 2]}, "LDS R2, [R3]")])
        self.assertIn("control   LDS R2, [R3]  stall 1->2", sass_diff.report(diff(old, new, encoding=True)))

    def test_control_fields_decode(self):
        self.assertEqual(sass_diff.control(CALM), {"stall": 1, "yield": 1, "wr": 7, "rd": 7, "wait": 0, "reuse": 0})

    def test_a_listing_without_encodings_is_refused(self):
        bare = "\t.target\tsm_90a\n\t.section\t.text.k,\"ax\",@progbits\n        /*0000*/ EXIT ;\n"
        with self.assertRaises(ReaderError):
            diff(bare, bare, encoding=True)

    def test_the_readers_pair_the_two_words(self):
        (ins, *_), = [readers.listed_sass(listing({"k": [i("EXIT", SLOW)]}))["k"].instructions]
        self.assertEqual(ins.encoding, (0, SLOW))


class Command(unittest.TestCase):
    def run_verb(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = command.main(["sass-diff", *argv], [checker_cli])
        return code, out.getvalue()

    def test_the_verb_prints_text_and_json(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d, "old.sass"), Path(d, "new.sass")
            a.write_text(listing({"k": BASE}))
            b.write_text(listing({"k": BASE[:2] + [i("BAR.SYNC.DEFER_BLOCKING 0x0")] + BASE[2:]}))
            code, text = self.run_verb(str(a), str(b), "--toolkit", "/nonexistent")
            self.assertEqual(code, 0)
            self.assertIn("+1 BAR", text)
            code, text = self.run_verb(str(a), str(b), "--json", "--toolkit", "/nonexistent")
            self.assertEqual(json.loads(text)["functions"]["k"]["opcodes"], {"BAR": 1})


if __name__ == "__main__":
    unittest.main()
