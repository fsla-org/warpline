"""Declarations, the refusals, and the command on saved tool outputs."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from warpline import declare
from warpline.checker.cli import main
from warpline.checker import manifest as collection, runner
from warpline.checker.rules import registry

FIXTURES = Path(__file__).parent / "fixtures" / "rules"


def kernels(rule, name):
    return list(runner.kernels_of_files(str(FIXTURES / rule / name / "kernel")).values())


def decls(*entries):
    return declare.load_declarations(json.dumps({"declarations": list(entries)}), registry())


def entry(kernel="tile", rule="stack_memory", allow=128, reason="measured and accepted"):
    return {"kernel": kernel, "rule": rule, "allow": allow, "reason": reason}


class Declarations(unittest.TestCase):
    def test_undeclared_means_zero(self):
        (refusal,) = collection.check(kernels("stack_memory", "spill"), registry(), [])
        self.assertEqual((refusal.rule, refusal.count, refusal.allowed, refusal.reason), ("stack_memory", 128, 0, None))
        self.assertEqual(collection.check(kernels("stack_memory", "no_stack"), registry(), []), [])

    def test_a_declared_count_allows_up_to_it(self):
        self.assertEqual(collection.check(kernels("stack_memory", "spill"), registry(), decls(entry(allow=128))), [])
        (refusal,) = collection.check(kernels("stack_memory", "spill"), registry(), decls(entry(allow=64)))
        self.assertEqual((refusal.count, refusal.allowed, refusal.reason), (128, 64, "measured and accepted"))

    def test_the_regex_is_over_the_demangled_name(self):
        k = kernels("stack_memory", "spill")
        self.assertEqual(k[0].demangled, "sample::tile()")
        self.assertEqual(collection.check(k, registry(), decls(entry(kernel=r"^sample::tile\(\)$"))), [])
        self.assertEqual(len(collection.check(k, registry(), decls(entry(kernel="_ZN6sample")))), 1)   # not the mangled name
        self.assertEqual(len(collection.check(k, registry(), decls(entry(kernel="^other")))), 1)

    def test_a_declaration_is_for_its_rule(self):
        k = kernels("wait_after_issue", "bare_wait")
        (refusal,) = collection.check(k, registry(), decls(entry(rule="stack_memory")))
        self.assertEqual(refusal.rule, "wait_after_issue")
        self.assertEqual(collection.check(k, registry(), decls(entry(rule="wait_after_issue", allow=1))), [])

    def test_a_reason_is_required(self):
        for reason in ("", "  ", None):
            with self.assertRaises(declare.DeclarationError):
                decls(entry(reason=reason))
        with self.assertRaises(declare.DeclarationError):
            decls({"kernel": "k", "rule": "stack_memory", "allow": 1})

    def test_bad_declarations(self):
        for bad in (entry(rule="no_such_rule"), entry(allow=-1), entry(allow="1"), entry(kernel="(")):
            with self.assertRaises(declare.DeclarationError, msg=str(bad)):
                decls(bad)
        with self.assertRaises(declare.DeclarationError):
            declare.load_declarations("[]", registry())

    def test_a_stale_declaration_is_listed(self):
        ds = decls(entry(), entry(kernel="^gone$"))
        self.assertEqual([d.kernel.pattern for d in collection.unmatched(ds, kernels("stack_memory", "spill"))], ["^gone$"])

    def test_the_refusal_says_where_and_how_to_fix(self):
        (refusal,) = collection.check(kernels("step_rolled", "rolled"), registry(), [])
        text = "\n".join(refusal.lines())
        self.assertIn("sample::tile(): step_rolled: 4 found, 0 declared", text)
        self.assertIn("at 0x0020 (no source line) x4", text)
        self.assertIn("fix:", text)


class Sites(unittest.TestCase):
    """EVERY FINDING AT ITS SOURCE LINE, two fields: `where` (the address) and `line`; `at` matches the line (a finding's `where`
    where it has none), `where` the address."""
    FOUND = [declare.Finding("0x0100", 1, "one", "k.cu:12"), declare.Finding("0x0180", 1, "two", "k.cu:12"),
             declare.Finding("0x0200", 1, "three", "tile.cuh:40 inlined at k.cu:20"), declare.Finding("cycle counter", 1, "four")]

    def refused(self, *entries):
        return declare.judge("tile()", "stack_memory", self.FOUND, "m", "f", decls(*entries))

    def test_at_is_a_line_and_where_an_address(self):
        (r,) = self.refused({**entry(allow=2), "at": r"k\.cu:12$"})
        self.assertEqual([f.what for f in r.findings], ["three", "four"])           # the line's two sites allowed, the rest not
        (rest,) = self.refused({**entry(allow=1), "at": r"k\.cu:12$", "where": "^0x0180$"})   # one of the line's two sites
        self.assertEqual([f.what for f in rest.findings], ["one", "three", "four"])
        (r, _) = self.refused({**entry(allow=0), "at": r"k\.cu:12$", "where": "^0x0180$"})
        self.assertEqual(([f.what for f in r.findings], r.reason), (["two"], "measured and accepted; at " + repr(r"k\.cu:12$") + " and where '^0x0180$'"))
        self.assertEqual([f.what for f in self.refused({**entry(allow=1), "at": "tile.cuh:40 inlined at k.cu:20"})[0].findings],
                         ["one", "two", "four"])                                      # a header's line, by its caller

    def test_a_finding_with_no_line_is_matched_at_its_where(self):
        (r,) = self.refused({**entry(allow=1), "at": "^cycle counter$"})
        self.assertNotIn("four", [f.what for f in r.findings])
        (r,) = self.refused({**entry(allow=1), "at": "^0x0100$"})                    # a site with a line is matched at its line
        self.assertIn("one", [f.what for f in r.findings])

    def test_the_refusal_prints_both(self):
        (r,) = self.refused()
        self.assertEqual(r.lines()[2:6], ["  at k.cu:12 [0x0100] x1: one", "  at k.cu:12 [0x0180] x1: two",
                                          "  at tile.cuh:40 inlined at k.cu:20 [0x0200] x1: three",
                                          "  at cycle counter (no source line) x1: four"])

    def test_where_is_a_regex(self):
        with self.assertRaises(declare.DeclarationError):
            decls({**entry(), "where": "("})

    def test_a_manifest_keeps_the_line(self):
        from warpline import manifest as manifest_mod
        rules = {"stack_memory": manifest_mod.RuleFindings(4, tuple(self.FOUND), "m", "f")}
        m = manifest_mod.Manifest((manifest_mod.Place("tile()", False, rules),))
        text = manifest_mod.dumps(m)
        self.assertEqual(manifest_mod.loads(text).places[0].rules["stack_memory"].sites, tuple(self.FOUND))
        self.assertNotIn('"line": null', text)                                       # a site with no line has no `line`

    def test_a_run_part_gives_its_sites_their_lines(self):
        from warpline import manifest as manifest_mod
        found = manifest_mod.RuleFindings(2, (declare.Finding("0x0010", 1, "a"), declare.Finding("0x0020", 1, "b")), "m", "f")
        m = manifest_mod.run_manifest("tile()", [manifest_mod.RunPart(rules={"shared_wavefronts_excess": found}),
                                                 manifest_mod.RunPart(lines={"0x0010": "k.cu:3"})])
        self.assertEqual([s.line for s in m.places[0].rules["shared_wavefronts_excess"].sites], ["k.cu:3", None])


class Command(unittest.TestCase):
    def run_check(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["check", *argv])
        return code, out.getvalue(), err.getvalue()

    def stem(self, rule, name):
        return str(FIXTURES / rule / name / "kernel")

    def write(self, text):
        d = tempfile.mkdtemp()
        path = Path(d) / "declare.json"
        path.write_text(text)
        return str(path)

    def test_a_refusal_exits_1(self):
        empty = self.write('{"declarations": []}')
        code, out, _ = self.run_check(self.stem("stack_memory", "spill"), "--fixture", "--declare", empty)
        self.assertEqual(code, 1)
        self.assertIn("stack_memory: 128 found, 0 declared", out)
        self.assertIn("1 refusal(s)", out)

    def test_a_declared_allowance_exits_0(self):
        ok = self.write(json.dumps({"declarations": [entry()]}))
        code, out, _ = self.run_check(self.stem("stack_memory", "spill"), "--fixture", "--declare", ok)
        self.assertEqual((code, out.splitlines()[-1]), (0, f"1 kernel(s), {len(registry())} rule(s): 0 refusal(s)"))

    def test_a_clean_kernel_exits_0(self):
        code, out, _ = self.run_check(self.stem("stack_memory", "no_stack"), "--fixture", "--declare",
                                      self.write('{"declarations": []}'))
        self.assertEqual(code, 0)

    def test_an_unusable_declaration_exits_2(self):
        code, _, err = self.run_check(self.stem("stack_memory", "spill"), "--fixture", "--declare",
                                      self.write(json.dumps({"declarations": [entry(reason="")]})))
        self.assertEqual(code, 2)
        self.assertIn("a reason is required", err)

    def test_a_missing_toolkit_exits_2(self):
        code, _, err = self.run_check("no_such_binary", "--declare", self.write('{"declarations": []}'),
                                      "--toolkit", "/no/such/dir")
        self.assertEqual(code, 2)
        self.assertTrue(err.startswith("warpline: "))


if __name__ == "__main__":
    unittest.main()


class Summary(unittest.TestCase):
    """`compare --summary`: a line a kernel, refused or not."""

    def manifest(self):
        from warpline.manifest import Finding as Site, Manifest, Place, RuleFindings
        def found(count, default=0, bound=False):
            sites = (Site("0x0010", count, "a site"),) if count else ()
            return RuleFindings(count, sites, "the message", "the fix", bound=bound, default=default)
        rules = {"stack_memory": found(128), "clock_read": found(0), "unused_variable": found(2, default=None),
                 "function_size": found(900, bound=True)}
        figures = {"kernel": {"registers": 40, "stack_bytes": 128}}
        return Manifest((Place("sample::tile()", True, rules, "_ZN6sample4tileEv", figures),))

    def test_each_kernel_a_line_of_its_counts_against_what_is_allowed(self):
        d = decls(entry(allow=128), entry(rule="clock_read", allow=0, reason="no clock"))
        bound = {"kernel": "tile", "check": "bound", "figure": "kernel/registers", "at_most": 64, "reason": "the budget"}
        from warpline import checkers
        (line,) = declare.summary(self.manifest(), d, checkers.load(json.dumps({"declarations": [bound]})))
        self.assertEqual(line, "  sample::tile(): registers 40, stack 128 B; stack_memory 128 of 128; clock_read 0 of 0; "
                               "unused_variable 2 accepted; function_size 900; kernel/registers 40 <= 64")

    def test_the_command_prints_it_before_its_refusals(self):
        from warpline import manifest as manifest_mod
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            path.write_text(manifest_mod.dumps(self.manifest()))
            declared = Path(tmp) / "d.json"
            declared.write_text(json.dumps({"declarations": [entry(allow=64)]}))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["compare", str(path), "--declare", str(declared), "--summary"])
        self.assertEqual(code, 1)
        text = out.getvalue()
        self.assertIn("  sample::tile(): registers 40, stack 128 B; stack_memory 128 of 64;", text)
        self.assertLess(text.index("summary"), text.index("128 found"))
