"""copy_predicate_rebuilt: an asynchronous copy whose zero-fill predicate the assembler rebuilds from a source size it selected into a
register (a lowering figure, a finding a region: `_lowering.by_region`).

A copy's source size of the whole copy or none is its predicate operand (`LDGSTS [R7], desc[...][R2.64], P6`: false zero-fills it).
Where the size is no select of two constants the assembler cannot fold it into the predicate: it keeps the size in a register, made by
a `SEL` (`SEL R12, RZ, 0x10, P5`, the row in range; `SEL R4, R12, RZ, !P3`, the chunk's own test), and rebuilds the predicate from it,
`ISETP.NE.U32.AND P3, PT, R4, RZ, PT`, which only the copy reads. A SITE is each such copy: its predicate operand made by a compare of
a register with zero, `ISETP.NE`, that one definition reaches, its register made by a `SEL`, and the predicate read by nothing else;
its text names the compare and the selects behind it.

CAUSE: the size selected twice (a helper that takes a size and is handed a size already selected, `selp.u32 full, 0, 16, oob;
selp.u32 s, full, 0, c; cp.async... 16, s`): `examples/checker/lowering/copy_size_nested.ptx`, two `SEL`s and an `ISETP` a copy. FIX:
the predicate passed to the copy as its ignore-source operand (`cp.async.cg.shared.global [d], [s], 16, p`), the tests combined in
the compare that makes it (`setp.ge.or.u32 p, c, n, oob`): `copy_ignore_source.ptx`, one compare a copy."""
from __future__ import annotations

from ..model import Instruction, Kernel, predicate_uses
from ...manifest import Finding
from ..rule import Fixture, Rule
from ._lowering import by_region, reaching


def _ops(ins: Instruction) -> list[str]:
    return [o.strip() for o in ins.operands.split(",")]


def sites(kernel: Kernel) -> list[tuple[Instruction, str]]:
    copies = [i for i in kernel.instructions if i.base == "LDGSTS" and not i.dead]
    if not copies:
        return []
    at = {i.address: i for i in kernel.instructions}
    before = reaching(kernel)
    readers: dict[int, list[Instruction]] = {}
    for i in kernel.instructions:
        for p in predicate_uses(i):
            for d in before(i).get(p, frozenset()):
                readers.setdefault(d, []).append(i)
    found = []
    for copy in copies:
        last = _ops(copy)[-1].lstrip("!")
        defs = before(copy).get(last, frozenset()) if last.startswith("P") and last != "PT" else frozenset()
        if len(defs) != 1:
            continue
        test = at[next(iter(defs))]
        ops = _ops(test)
        if test.base != "ISETP" or ".NE" not in test.opcode or len(ops) < 4 or ops[3] != "RZ" or ops[0] != last \
                or [r.address for r in readers.get(test.address, [])] != [copy.address]:
            continue
        chain, register = [], ops[2].split(".")[0]
        while len(chain) < 4:
            made = before(chain[-1] if chain else test).get(register, frozenset())
            if len(made) != 1 or (sel := at[next(iter(made))]).base != "SEL":
                break
            chain.append(sel)
            register = next((o.split(".")[0] for o in _ops(sel)[1:3] if o.startswith("R") and o != "RZ"), "")
        if not chain:
            continue
        found.append((copy, f"{copy.opcode} at {copy.address:#06x} takes {_ops(copy)[-1]}, rebuilt by {test.opcode} at "
                            f"{test.address:#06x} from the size " + " of ".join(f"{s.opcode} at {s.address:#06x}" for s in chain)))
    return found


def check(kernel: Kernel) -> list[Finding]:
    return by_region(kernel, sites(kernel), "copy predicate(s) rebuilt from a selected size")


RULE = Rule(
    name="copy_predicate_rebuilt",
    statement="an asynchronous copy (LDGSTS) whose predicate operand is rebuilt (ISETP.NE ..., RZ) from a source size selected into a "
              "register (SEL) and read by nothing else, a figure a region",
    check=check,
    refusal="the region rebuilds its copies' predicates from selected sizes, more of them than the declared bound",
    fix="pass the copy's predicate as its ignore-source operand (`cp.async.cg.shared.global [d], [s], 16, p`), the tests combined "
        "where the predicate is made (`setp.ge.or.u32 p, chunk, chunks, out_of_range`), never a size selected from another size",
    fixtures=(Fixture("copy_size_nested", 4), Fixture("copy_ignore_source", 0)),
    bound=True,
)
