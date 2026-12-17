"""The control-flow graph from a listing (`warpline/checker/graph.py`, the `cfg` verb), the dependency chain over it (`chain.py`, the
`chain` verb) and the loops the SASS diff matches (`sass_diff.py`). The hand-made listings are `nvdisasm`'s form, a loop each of the shapes
the graph must tell apart (one loop, nested loops, a loop with two exits, a predicated branch); the real listing is the `cfg` fixture's:
a K loop of a kernel with a retry loop in it, built on the pinned toolkit, once as `nvdisasm -gi -c` and once with `-hex`
(the encoding words, from which the scoreboards are read). Its counters page is written here, by the test, in the profiler's columns."""
import contextlib
import io
import json
import unittest
from pathlib import Path

from warpline import command
from warpline.checker import cfg, chain, counters, cli as checker_cli, graph, readers, sass_diff
from warpline.checker.readers import ReaderError

FIXTURES = Path(__file__).parent / "fixtures" / "cfg"
CALM = 0x000fe20000000000
SOURCE = "/b/x.cu"


def listing(body: list[tuple], name: str = "k") -> str:
    """An `nvdisasm` listing of one function: items `(text, source line or None, high word)` at 16 bytes an instruction, a label line
    for text that begins `.L_x_N:`; the line mark before an instruction that has one."""
    out = ["\t.target\tsm_90a", f"//--------------------- .text.{name} --------------------------", f'\t.section\t.text.{name},"ax",@progbits']
    n = 0
    for text, line, *high in body:
        if text.startswith(".L_"):
            out.append(text)
            continue
        if line is not None:
            out.append(f'\t//## File "{SOURCE}", line {line}')
        out += [f"        /*{16 * n:04x}*/ {text:<40} ; /* 0x0000000000000000 */", f"{'':>71}/* {(high[0] if high else CALM):#018x} */"]
        n += 1
    return "\n".join(out) + "\n"


def names(found):
    return {n: n for n in found}


def kernel_names(found):
    return {n: "kloop(const float *, const float *, float *, int, int, int *)" for n in found}


def functions(text, known=names):
    return graph.functions(text, FIXTURES, None, known)


def one(body):
    (fn,) = functions(listing(body)).values()
    return fn


ONE_LOOP = [("MOV R1, RZ", 9), (".L_x_0:", None), ("LDG.E R2, [R4.64]", 10), ("FADD R1, R1, R2", 11),
            ("IADD3 R3, R3, 0x1, RZ", 12), ("ISETP.LT.AND P0, PT, R3, R5, PT", 12), ("@P0 BRA `(.L_x_0)", 12),
            ("STG.E [R6.64], R1", 14), ("EXIT", 14)]
NESTED = [("MOV R1, RZ", 9), (".L_x_0:", None), ("MOV R2, RZ", 10), (".L_x_1:", None), ("FADD R1, R1, R2", 11),
          ("IADD3 R2, R2, 0x1, RZ", 11), ("ISETP.LT.AND P0, PT, R2, R5, PT", 11), ("@P0 BRA `(.L_x_1)", 11),
          ("IADD3 R3, R3, 0x1, RZ", 13), ("ISETP.LT.AND P1, PT, R3, R6, PT", 13), ("@P1 BRA `(.L_x_0)", 13), ("EXIT", 15)]
TWO_EXITS = [(".L_x_0:", None), ("LDG.E R2, [R4.64]", 20), ("ISETP.EQ.AND P1, PT, R2, RZ, PT", 21), ("@P1 BRA `(.L_x_2)", 21),
             ("IADD3 R3, R3, 0x1, RZ", 22), ("ISETP.LT.AND P0, PT, R3, R5, PT", 22), ("@P0 BRA `(.L_x_0)", 22),
             ("STG.E [R6.64], R3", 24), (".L_x_2:", None), ("EXIT", 25)]
OPTIONAL = [(".L_x_0:", None), ("LDG.E R2, [R4.64]", 30), ("ISETP.GT.AND P1, PT, R2, RZ, PT", 31), ("@P1 BRA `(.L_x_1)", 31),
            ("FMUL R2, R2, R2", 32), ("@P1 FADD R2, R2, 1", 32), (".L_x_1:", None), ("FADD R1, R1, R2", 33),
            ("IADD3 R3, R3, 0x1, RZ", 34), ("ISETP.LT.AND P0, PT, R3, R5, PT", 34), ("@P0 BRA `(.L_x_0)", 34), ("EXIT", 35)]


class Graph(unittest.TestCase):
    def test_a_single_loop(self):
        g = one(ONE_LOOP).graph
        (lp,) = g.loops
        self.assertEqual((lp.name, lp.depth, lp.header, len(g.trip(lp))), ("x.cu:10", 1, "B1", 5))
        self.assertEqual([(a, b, k) for a, b, k in lp.exits], [("B1", "B2", "fall")])
        self.assertEqual(g.kinds[("B1", "B1")], "taken")
        self.assertEqual([b.id for b in g.blocks], ["B0", "B1", "B2"])

    def test_nested_loops_have_their_parent_and_depth(self):
        g = one(NESTED).graph
        outer, inner = g.loops
        self.assertEqual((outer.depth, inner.depth, inner.parent), (1, 2, 0))
        self.assertEqual(outer.key[0].rsplit("#", 1)[1], "0")
        self.assertEqual(inner.key[:1], outer.key)
        self.assertEqual((len(g.trip(outer)), len(g.trip(outer, own=True)), len(g.trip(inner))), (8, 4, 4))
        self.assertEqual(g.loop_at(0x40).header, inner.header)

    def test_a_loop_with_two_exits(self):
        g = one(TWO_EXITS).graph
        (lp,) = g.loops
        self.assertEqual(sorted((a, b, k) for a, b, k in lp.exits), [("B0", "B3", "taken"), ("B1", "B2", "fall")])

    def test_a_predicated_branch_goes_both_ways_and_marks_an_optional_path(self):
        g = one(OPTIONAL).graph
        branch = g.block("B0")
        self.assertEqual([(s, g.kinds[("B0", s)]) for s in branch.successors], [("B2", "taken"), ("B1", "fall")])
        data = cfg.describe(one(OPTIONAL))["loops"][0]
        self.assertEqual(data["optional_blocks"], ["B1"])
        cont = data["price"]["continue"]
        self.assertEqual((cont["min"]["instructions"], cont["max"]["instructions"]), (7, 9))
        self.assertEqual(cont["max"]["guarded"], 1)

    def test_a_call_to_a_subroutine_is_noted_and_adds_no_edge(self):
        body = [("CALL.REL.NOINC `(.L_x_5)", 1), ("EXIT", 2), (".L_x_5:", None), ("MOV R1, RZ", 3), ("RET.REL.NODEC R2 0x0", 3)]
        g = one(body).graph
        self.assertEqual(g.calls["B0"], ((0, 0x20),))
        self.assertEqual(g.block("B0").successors, ())

    def test_a_listing_that_names_a_missing_label_has_no_graph(self):
        self.assertIsNone(one([("@P0 BRA `(.L_x_9)", 1), ("EXIT", 1)]).graph)

    def test_the_text_names_the_loop_and_prices_a_trip(self):
        text = cfg.report({"functions": [cfg.describe(one(TWO_EXITS))]})
        self.assertIn("loop L0 x.cu:20  depth 1  header B0 0x0: 6 instructions a trip", text)
        self.assertIn("exit B0 -> B3 (taken)", text)
        self.assertIn("one more trip, one extra K step: 6 (0 guarded, 2 branch(es))", text)


class Real(unittest.TestCase):
    """The fixture's real listing: a K loop (line 11) with a retry loop (line 17) in it."""
    @classmethod
    def setUpClass(cls):
        cls.plain = functions((FIXTURES / "kernel.lines").read_text(), kernel_names)
        cls.encoded = functions((FIXTURES / "encoded.lines").read_text(), kernel_names)

    def test_the_loops_are_the_sources(self):
        (fn,) = self.plain.values()
        outer, inner = fn.graph.loops
        self.assertEqual((outer.name, inner.name, inner.depth), ("kern.cu:11", "kern.cu:17", 2))
        data = cfg.describe(fn, region="kloop")
        self.assertEqual([lp["id"] for lp in data["loops"]], ["L0", "L1"])
        self.assertEqual(data["loops"][0]["regions"], {"kloop": 21})

    def test_region_keeps_the_loops_that_hold_it(self):
        (fn,) = self.plain.values()
        self.assertEqual(cfg.describe(fn, region="store")["loops"], [])

    def test_the_encoded_listing_has_the_same_graph(self):
        (a,), (b,) = self.plain.values(), self.encoded.values()
        self.assertEqual([lp.key for lp in a.graph.loops], [lp.key for lp in b.graph.loops])
        self.assertTrue(all(p.encoding for p in b.graph.placed.values()))


class Chain(unittest.TestCase):
    def test_a_loop_carried_value_is_found_through_the_back_edge(self):
        fn = one(ONE_LOOP)
        (result,) = [chain.analyze(fn, 0x20, None, 3, False, None, 20)]       # FADD R1, R1, R2
        producers = {s["pc"]: s for s in result["producers"]}
        self.assertEqual(sorted(producers), ["0x0", "0x10", "0x20"])
        self.assertTrue(producers["0x20"]["edge"]["carried"])
        self.assertFalse(producers["0x10"]["edge"]["carried"])
        self.assertTrue(producers["0x0"]["edge"]["crosses_loop"])

    def test_a_consumer_before_its_producer_in_the_source_is_reached_forward(self):
        fn = one(ONE_LOOP)
        result = chain.analyze(fn, 0x20, "R1", 3, False, None, 20)           # who reads the sum: itself next trip, and the store
        consumers = {s["pc"]: s["edge"]["carried"] for s in result["consumers"]}
        self.assertEqual(consumers, {"0x20": True, "0x60": False})

    def test_predicates_are_followed(self):
        fn = one(ONE_LOOP)
        result = chain.analyze(fn, 0x50, None, 1, False, None, 20)           # @P0 BRA
        self.assertEqual({s["pc"]: s["edge"]["token"] for s in result["producers"]}, {"0x40": "P0"})

    def test_the_depth_and_the_loop_boundary_stop_the_walk(self):
        fn = one(ONE_LOOP)
        shallow = chain.analyze(fn, 0x20, None, 1, True, None, 20)
        self.assertTrue(all("depth: not followed (--depth)" in s["notes"] for s in shallow["producers"]))
        walled = chain.analyze(fn, 0x20, None, 3, False, None, 20)
        self.assertIn("loop boundary: not followed (--cross-loops)", next(s for s in walled["producers"] if s["pc"] == "0x0")["notes"])

    def test_a_pair_is_followed_and_an_unreached_read_is_uncertain(self):
        body = [("LDC.64 R4, c[0x0][0x210]", 1), ("LDG.E R2, [R4.64]", 2), ("STG.E [R8.64], R2", 3), ("EXIT", 3)]
        fn = one(body)
        result = chain.analyze(fn, 0x20, None, 3, False, None, 20)
        self.assertEqual([s["pc"] for s in result["producers"]], ["0x10", "0x0"])
        self.assertTrue(any("R8: no definition" in u for u in result["uncertain"]))
        later = chain.analyze(fn, 0x10, "R5", 3, False, None, 20)
        self.assertEqual([s["pc"] for s in later["producers"]], ["0x0"])
        self.assertTrue(any("part of the 2-register result R4..R5" in n for n in later["producers"][0]["edge"]["notes"]))

    def test_each_predecessor_is_named(self):
        body = [("@P0 BRA `(.L_x_1)", 1), ("MOV R1, 0x1", 2), ("BRA `(.L_x_2)", 2), (".L_x_1:", None), ("MOV R1, 0x2", 3),
                (".L_x_2:", None), ("STG.E [R8.64], R1", 4), ("EXIT", 4)]
        fn = one(body)
        result = chain.analyze(fn, 0x40, "R1", 2, False, None, 20)
        self.assertEqual(sorted(s["pc"] for s in result["producers"]), ["0x10", "0x30"])
        self.assertEqual(len({v for s in result["producers"] for v in s["edge"]["via"]}), 2)

    def test_scoreboards_are_inferred_from_the_encoding_words_and_counters_are_observed(self):
        (fn,) = functions((FIXTURES / "encoded.lines").read_text(), kernel_names).values()
        (root,) = [a for a, p in fn.graph.placed.items() if p.ins.opcode.startswith("FSETP")]
        got = chain.analyze(fn, root, "R2", 2, False, None, 20)
        self.assertEqual(got["at"]["inferred"]["waits"]["sb2"], ["0x130"])
        ldg = next(s for s in got["producers"] if s["text"].startswith("LDG"))
        self.assertEqual(ldg["inferred"]["sets"], "sb2")
        self.assertNotIn("observed", ldg)
        rows = page_rows(fn)
        seen = chain.analyze(fn, root, "R2", 2, False, rows, 20)
        ldg = next(s for s in seen["producers"] if s["text"].startswith("LDG"))
        self.assertEqual(ldg["observed"]["executed"], 64)
        self.assertEqual(ldg["observed"]["stalls"], {"long_sb": 9})
        text = chain.report([seen])
        self.assertLess(text.index("inferred:"), text.index("observed:"))

    def test_at_names_a_pc_or_a_line(self):
        fns = functions(listing(ONE_LOOP))
        self.assertEqual([a for _, a in chain.find(fns, "0x20")], [0x20])
        self.assertEqual([a for _, a in chain.find(fns, "x.cu:11")], [0x20])
        with self.assertRaises(ReaderError):
            chain.find(fns, "0x999")
        with self.assertRaises(ReaderError):
            chain.find(fns, "x.cu:99")


def page_text(fn, samples: dict[int, int] | None = None, kernel: str = "kloop(const float *, const float *, float *, int, int, int *)") -> str:
    """A source page of the function in the profiler's columns, one row an instruction: 64 executions each, the instruction's
    samples (a test's own numbers) all stalled on `long_sb`."""
    head = f'"Kernel Name","void {kernel}",""\n'
    cols = ('"Address","Source","Warp Stall Sampling (All Samples)","Instructions Executed","Address Space","L1 Wavefronts Shared",'
            '"L1 Wavefronts Shared Ideal","L1 Wavefronts Shared Excessive","stall_long_sb"\n')
    rows = []
    for ins in fn.listed.instructions:
        n = (samples or {}).get(ins.address, 1)
        rows.append(f'"{0x900000000 + ins.address:#x}","      {ins.opcode} {ins.operands}","{n}","64","-","0","0","0","{n}"')
    return head + cols + "\n".join(rows) + "\n"


def page_rows(fn):
    return counters.rows_for([page_text(fn, {0x130: 9})], fn.demangled, fn.listed)


class Counters(unittest.TestCase):
    def test_a_page_of_another_build_is_refused(self):
        (fn,) = functions((FIXTURES / "encoded.lines").read_text(), kernel_names).values()
        text = page_text(fn).replace(" LDC ", " LDG ", 1)
        with self.assertRaises(ReaderError):
            counters.rows_for([text], fn.demangled, fn.listed)

    def test_cfg_shows_what_was_observed_beside_the_listing(self):
        (fn,) = functions((FIXTURES / "encoded.lines").read_text(), kernel_names).values()
        data = cfg.describe(fn, rows=page_rows(fn))
        outer = data["loops"][0]
        self.assertEqual(outer["observed"]["executed"], 64 * outer["instructions"])
        self.assertEqual(outer["observed"]["stalls"], {"long_sb": 9 + (outer["instructions"] - 1)})
        self.assertIn("observed (this binary's counters)", cfg.report({"functions": [data]}))


class LoopDiff(unittest.TestCase):
    """Loops are matched by their header's line; each difference is split by what it is."""
    def diff(self, old, new, **kw):
        return sass_diff.diff(listing(old), listing(new), FIXTURES, names, **kw)["functions"]["k"]

    def test_an_added_instruction_is_extra_work_in_its_loop(self):
        new = ONE_LOOP[:3] + [("FMUL R7, R2, R2", 11)] + ONE_LOOP[3:]
        found = self.diff(ONE_LOOP, new)
        (lp,) = found["loops"]["matched"]
        self.assertEqual((lp["name"], lp["instructions"], lp["opcodes"]), ("x.cu:10", {"old": 5, "new": 6}, {"FMUL": 1}))
        self.assertEqual(lp["extra_work"], {"added": ["FMUL R7, R2, R2"], "removed": []})
        self.assertEqual(found["regions"], {})

    def test_registers_renamed_and_a_fresh_register_are_no_change(self):
        renamed = [(t.replace("R1", "R11").replace("R2", "R12"), line) for t, line in ONE_LOOP]
        self.assertEqual(self.diff(ONE_LOOP, renamed)["status"], "identical")
        new = ONE_LOOP[:3] + [("FMUL R7, R5, R5", 11)] + ONE_LOOP[3:]
        lp = self.diff(ONE_LOOP, new)["loops"]["matched"][0]
        self.assertEqual((lp["changed_dependencies"], lp["renamed_registers"]), ([], []))

    def test_a_changed_dependency_and_a_changed_constant_are_told_apart(self):
        dep = [(t.replace("FADD R1, R1, R2", "FADD R1, R1, R3"), line) for t, line in ONE_LOOP]
        lp = self.diff(ONE_LOOP, dep)["loops"]["matched"][0]
        self.assertEqual([p["new"] for p in lp["changed_dependencies"]], ["FADD R1, R1, R3"])
        const = [(t.replace("0x1, RZ", "0x2, RZ"), line) for t, line in ONE_LOOP]
        lp = self.diff(ONE_LOOP, const)["loops"]["matched"][0]
        self.assertEqual(([p["new"] for p in lp["changed_operands"]], lp["changed_dependencies"]), (["IADD3 R3, R3, 0x2, RZ"], []))

    def test_a_relocated_branch_is_its_own_kind(self):
        new = ONE_LOOP[:3] + [("IMAD.MOV.U32 R9, RZ, RZ, RZ", 10)] + ONE_LOOP[3:]
        lp = self.diff(ONE_LOOP, new)["loops"]["matched"][0]
        self.assertEqual([p["distance"] for p in lp["relocated_branches"]], [[-4, -5]])
        self.assertEqual(lp["extra_work"]["added"], ["IMAD.MOV.U32 R9, RZ, RZ, RZ"])

    def test_a_toolkit_dummy_moves_no_branch(self):
        new = ONE_LOOP[:3] + [("NOP", 10)] + ONE_LOOP[3:]
        found = self.diff(ONE_LOOP, new)
        self.assertEqual((found["status"], found["dummies"]["new"]["nop"]), ("identical", 1))

    def test_a_loop_on_one_side_only_is_added_or_removed(self):
        found = self.diff(ONE_LOOP, NESTED)["loops"]
        self.assertEqual(([lp["name"] for lp in found["added"]], found["removed"]), (["x.cu:11"], []))
        found = self.diff(NESTED, ONE_LOOP)["loops"]
        self.assertEqual(([lp["name"] for lp in found["removed"]], found["added"]), (["x.cu:11"], []))

    def test_each_binary_keeps_its_own_counters(self):
        new = ONE_LOOP[:3] + [("FMUL R7, R2, R2", 11)] + ONE_LOOP[3:]
        old_fn, new_fn = (one(b) for b in (ONE_LOOP, new))
        found = sass_diff.diff(listing(ONE_LOOP), listing(new), FIXTURES, names,
                               old_counters=[page_text(old_fn, kernel="k")], new_counters=[page_text(new_fn, {0x10: 7}, kernel="k")])["functions"]["k"]
        seen = found["loops"]["matched"][0]["observed"]
        self.assertEqual(seen["old"]["executed"], 64 * 5)
        self.assertEqual(seen["new"]["executed"], 64 * 6)
        self.assertEqual(seen["new"]["stalls"]["long_sb"], 7 + 5)
        text = sass_diff.report({"functions": {"k": found}})
        self.assertIn("each binary's own counters (not compared)", text)

    def test_loop_deltas_come_before_the_regions(self):
        new = ONE_LOOP[:3] + [("FMUL R7, R2, R2", 11)] + ONE_LOOP[3:-2] + [("STG.E [R6.64], R7", 14), ("EXIT", 14)]
        text = sass_diff.report({"functions": {"k": self.diff(ONE_LOOP, new)}})
        self.assertLess(text.index("loop x.cu:10"), text.index("(outside the loops)"))


class Commands(unittest.TestCase):
    def run_verb(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = command.main(list(argv), [checker_cli])
        return code, out.getvalue()

    def test_cfg_and_chain_print_text_and_json(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "k.lines")
            path.write_text(listing(ONE_LOOP))
            code, text = self.run_verb("cfg", str(path), "--toolkit", "/nonexistent")
            self.assertEqual(code, 0)
            self.assertIn("loop L0 x.cu:10", text)
            code, text = self.run_verb("cfg", str(path), "--json", "--toolkit", "/nonexistent")
            self.assertEqual(json.loads(text)["functions"][0]["loops"][0]["instructions"], 5)
            code, text = self.run_verb("chain", str(path), "--at", "x.cu:11", "--toolkit", "/nonexistent")
            self.assertEqual(code, 0)
            self.assertIn("carried round the back edge", text)
            code, text = self.run_verb("chain", str(path), "--at", "0x20", "--json", "--toolkit", "/nonexistent")
            self.assertEqual(json.loads(text)["chains"][0]["at"]["pc"], "0x20")
            self.assertEqual(self.run_verb("chain", str(path), "--at", "0x999", "--toolkit", "/nonexistent")[0], 2)


if __name__ == "__main__":
    unittest.main()
