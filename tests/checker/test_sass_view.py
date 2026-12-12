"""One kernel's instructions from its listing alone (`warpline/checker/lines.py`'s `sass_view`, the `lines` verb with no `--profile`): the
kernel the demangled name or the regex names (one, else refused), its instructions in address order grouped by the sources' `@region`
markers with their innermost source lines (the whole chain with `--frames`), the cold ones marked (`model.cold_addresses`), the padding
and the listing's marks left out. The fixtures are the `regions` fixture's listing and sources (`fixtures/regions/`: a helper inlined into
the kernel) and a listing written here with a `BRA.DIV` fallback."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from warpline import command
from warpline.checker import cli as checker_cli, lines, model, readers
from warpline.checker.readers import ReaderError

FIXTURES = Path(__file__).parent / "fixtures" / "regions"
LISTING = FIXTURES / "kernel.lines"
KERNEL = "sample::tile_kernel<(int)0>(Params)"
NAME = "_ZN6sample11tile_kernelILi0EEEv6Params"

#: a kernel whose collective has a converged path and a fallback (`BRA.DIV` enters it, a branch leaves it), then the padding
DIV = '''\
	.target	sm_90a
//--------------------- .text._Z1kv --------------------------
	.section	.text._Z1kv,"ax",@progbits
	//## File "/b/execroot/_main/k.cu", line 5
        /*0000*/ S2R R0, SR_TID.X ;
        /*0010*/ @P0 BRA.DIV UR4, `(.L_x_1) ;
	//## File "/b/execroot/_main/k.cu", line 6
        /*0020*/ SHFL.IDX PT, R2, R0, 0x1, 0x1f ;
.L_x_2:
	//## File "/b/execroot/_main/k.cu", line 7
        /*0030*/ EXIT ;
.L_x_1:
	//## File "/b/execroot/_main/k.cu", line 9
        /*0040*/ WARPSYNC.ALL ;
        /*0050*/ SHFL.IDX PT, R2, R0, 0x1, 0x1f ;
        /*0060*/ BRA `(.L_x_2) ;
.L_x_0:
        /*0070*/ BRA `(.L_x_0);
        /*0080*/ NOP;
'''


def demangle(names):
    return {n: {NAME: KERNEL, "_Z1kv": "k()", "_Z1jv": "j()"}.get(n, n) for n in names}


def view(listing=None, place=None, kernel=None, region=None, frames=False, root=FIXTURES):
    return lines.sass_view(listing or LISTING.read_text(), Path(root), place, kernel, region, frames, demangle)


def call(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = command.main(list(argv), [checker_cli])
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


class Text(unittest.TestCase):
    def test_the_instructions_grouped_by_region_in_address_order(self):
        text, said = view()
        self.assertEqual(text, "\n".join([
            f"// {KERNEL}: 8 instructions, 0 cold",
            "",
            "@fold: 2 instructions, 0 cold",
            "  0x0020  LDS R5, [R0]         carry_fold.cuh:7",
            "  0x0030  FFMA R6, R4, R5, R6  carry_fold.cuh:8",
            "",
            "@load: 1 instructions, 0 cold",
            "  0x0010  LDG.E R4, [R2.64]  kernel.cu:42",
            "",
            "@store: 2 instructions, 0 cold",
            "  0x0040  STS [R0], R6                 kernel.cu:60",
            "  0x0050  BAR.SYNC.DEFER_BLOCKING 0x0  kernel.cu:60",
            "",
            "@other: 3 instructions, 0 cold",
            "  0x0000  IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]  kernel.cu:10",
            "  0x0060  LDS.U16 R20, [R0]                      kernel.cu:100",
            "  0x0070  EXIT                                   kernel.cu:101",
        ]) + "\n")
        self.assertEqual(said, [])

    def test_the_frames_add_the_inline_chain_innermost_first(self):
        text, _ = view(frames=True)
        self.assertIn("  0x0020  LDS R5, [R0]         carry_fold.cuh:7 <- kernel.cu:60\n", text)
        self.assertIn("  0x0010  LDG.E R4, [R2.64]  kernel.cu:42\n", text)

    def test_one_region_alone(self):
        text, _ = view(region="load")
        self.assertEqual(text.splitlines()[1:], ["", "@load: 1 instructions, 0 cold", "  0x0010  LDG.E R4, [R2.64]  kernel.cu:42"])
        self.assertEqual(view(region="other")[0].count("\n@"), 1)

    def test_a_region_the_sources_do_not_mark_is_refused(self):
        with self.assertRaisesRegex(ReaderError, r"no region 'nope' in the kernel's sources \(its regions: fold, load, store, other\)"):
            view(region="nope")

    def test_the_listing_s_encodings_marks_and_padding_are_left_out(self):
        text, _ = view(listing=DIV)
        self.assertNotIn("//##", text)
        self.assertNotIn("/*", text)
        self.assertNotIn("NOP", text)
        self.assertEqual(text.count("\n  0x"), 7)

    def test_no_marker_in_the_sources_is_said_and_every_instruction_is_other(self):
        text, said = view(root=tempfile.gettempdir())
        self.assertEqual(text.count("@"), 1)
        self.assertIn("@other: 8 instructions", text)
        self.assertEqual(len(said), 1)
        self.assertIn("no `@region NAME` marker", said[0])


class Naming(unittest.TestCase):
    def test_the_place_is_the_demangled_name_as_a_profile_names_a_kernel(self):
        self.assertEqual(view(place="void sample::tile_kernel<0>(Params)")[0], view()[0])

    def test_a_regex_names_the_kernel_by_its_demangled_or_mangled_name(self):
        self.assertEqual(view(kernel="tile_kernel")[0], view()[0])
        self.assertEqual(view(kernel="^_ZN6sample11tile_kernel")[0], view()[0])

    def test_a_kernel_regex_naming_none_is_refused_and_the_functions_are_named(self):
        with self.assertRaisesRegex(ReaderError, r"--kernel 'nothing' names 0 of the listing's 1 functions, not one: it holds sample::tile"):
            view(kernel="nothing")
        with self.assertRaisesRegex(ReaderError, "--place 'other' names 0"):
            view(place="other")

    def test_a_regex_naming_two_is_refused(self):
        two = DIV + DIV.replace("_Z1kv", "_Z1jv")
        with self.assertRaisesRegex(ReaderError, r"--kernel '\.' names 2 of the listing's 2 functions, not one: k\(\), j\(\)"):
            view(listing=two, kernel=".")
        self.assertIn("// j(): 7 instructions", view(listing=two, kernel="j")[0])

    def test_no_name_over_several_functions_is_refused(self):
        with self.assertRaisesRegex(ReaderError, "holds 2 functions: name one"):
            view(listing=DIV + DIV.replace("_Z1kv", "_Z1jv"))


class Cold(unittest.TestCase):
    def test_a_div_fallback_is_marked_cold(self):
        text, _ = view(listing=DIV, root=tempfile.gettempdir())
        self.assertIn("// k(): 7 instructions, 3 cold", text)
        marked = [line.split()[0] for line in text.splitlines() if line.endswith("[cold]")]
        self.assertEqual(marked, ["0x0040", "0x0050", "0x0060"])
        self.assertIn("  0x0030  EXIT                            k.cu:7\n", text)

    def test_the_blocks_the_converged_path_reaches_are_hot(self):
        (f,) = readers.listed_sass(DIV).values()
        self.assertEqual(model.cold_addresses(model.without_padding(f.instructions, f.labels), f.labels), {0x40, 0x50, 0x60})

    def test_a_label_the_listing_does_not_define_calls_nothing_cold(self):
        (f,) = readers.listed_sass(LISTING.read_text()).values()
        self.assertEqual(model.cold_addresses(f.instructions, f.labels), set())


class Verb(unittest.TestCase):
    def run_verb(self, *argv):
        return call(["lines", "--lines", str(LISTING), "--source-root", str(FIXTURES), *argv])

    def test_the_verb_with_no_profile_prints_the_text(self):
        code, out, err = self.run_verb("--kernel", "tile_kernel", "--region", "store")
        self.assertEqual((code, err), (0, ""), err)
        self.assertEqual(out.splitlines()[2:], ["@store: 2 instructions, 0 cold",
                                                "  0x0040  STS [R0], R6                 kernel.cu:60",
                                                "  0x0050  BAR.SYNC.DEFER_BLOCKING 0x0  kernel.cu:60"])

    def test_a_kernel_naming_none_exits_2(self):
        code, out, err = self.run_verb("--kernel", "nothing")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("names 0 of the listing's 1 functions", err)

    def test_the_samples_flags_need_a_profile(self):
        for flag in (["--instructions"], ["--top", "3"], ["--launch", "0"]):
            code, _, err = self.run_verb(*flag)
            self.assertEqual(code, 2)
            self.assertIn("needs --profile", err)

    def test_the_listing_only_flags_are_refused_with_a_profile(self):
        code, _, err = call(["lines", "--lines", str(LISTING), "--profile", str(FIXTURES / "source.csv"), "--frames"])
        self.assertEqual(code, 2)
        self.assertIn("--frames is for the listing alone", err)


if __name__ == "__main__":
    unittest.main()
