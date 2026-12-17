"""THE LOWERING FIGURES' COMMON PART (docs/guides/writing-a-rule.md#the-lowering-figures): how a site is grouped into a figure, and
what made the value a branch or a conversion reads.

A LOWERING FIGURE is a bound rule over a pattern the assembler emits for a PTX form it cannot lower better: a figure, reported and
refused only above a declared bound. Its sites are grouped BY REGION: one finding for each innermost natural loop that holds sites
(a barrier's retry loop is no region of its own: its sites are its parent's), sited at the first site's address, and one for the
sites outside every loop; a finding's count is its region's sites, its text lists them. Code a converged warp never runs (`Block.cold`)
and `@!PT` code hold no site.

WHAT MADE A VALUE (`origin`): the definitions that reach a vector register or predicate an instruction reads, followed back through
the instructions that made them (registers and predicates; a uniform register is provably uniform and is not followed) until a ROOT:

- `reduction`: a barrier reduction's result (`B2R.RESULT`, `bar.red`): the same for every thread by design, never taken as uniform;
- `merged`: a register several definitions reach (a loop-carried value, or one PTX register reused for two values);
- `data`: a load, a lane's own special register or a shuffle: a per-thread value by its nature;
- `made`: an instruction that reads no vector register or predicate (a vote, a move of a uniform register or a constant).

A `reduction` or `merged` root is a value that may be uniform by design that the assembler could not prove uniform."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from .. import flow
from ..model import Instruction, Kernel, Loop, predicate_defs, predicate_uses
from ...manifest import Finding

#: a vector register or predicate the trace follows (`R5`, `P0`); a uniform one is provably uniform
_VECTOR = re.compile(r"^(R|P)\d+$")
#: the instructions whose result is per-thread data by its nature: a lane's own special registers, a shuffle
_DATA = ("S2R", "SHFL", "LDTM", "CS2R")
#: the most instructions a trace visits
_TRACE = 48


@dataclass(frozen=True)
class Root:
    """Where a traced value came from: `kind` (`reduction`, `merged`, `data`, `made`), the instruction (the reduction, the load, the reader of
    the merged register) and the text that names it."""
    kind: str
    instruction: Instruction
    text: str


def reaching(kernel: Kernel) -> Callable[[Instruction], dict[str, frozenset[int]]]:
    """The definitions that reach each instruction, its registers' and its predicates' (`flow.reaching_before`)."""
    return flow.reaching_before(kernel, lambda i: i.writes | predicate_defs(i))


def origin(kernel: Kernel, before: Callable[[Instruction], dict[str, frozenset[int]]], ins: Instruction,
           tokens: frozenset[str] | set[str]) -> list[Root]:
    """The roots of the values `ins` reads in `tokens` (`before` is `reaching(kernel)`), the reductions first."""
    at = {i.address: i for i in kernel.instructions}
    accesses = {a.instruction.address for a in kernel.accesses}
    roots: dict[tuple[str, int, str], Root] = {}
    work = [(ins, t) for t in sorted(tokens) if _VECTOR.match(t)]
    seen: set[tuple[int, str]] = set()
    while work and len(seen) < _TRACE:
        reader, token = work.pop(0)
        if (reader.address, token) in seen:
            continue
        seen.add((reader.address, token))
        defs = before(reader).get(token, frozenset())
        if len(defs) > 1:
            text = (f"{token} at {reader.address:#06x}, which {len(defs)} definitions reach "
                    f"({', '.join(f'{d:#06x}' for d in sorted(defs))})")
            roots.setdefault(("merged", reader.address, token), Root("merged", reader, text))
            continue
        if not defs:
            continue
        made = at[next(iter(defs))]
        if made.base == "B2R":
            roots.setdefault(("reduction", made.address, ""), Root("reduction", made, f"{made.opcode} at {made.address:#06x} "
                                                                                     "(a barrier reduction's result)"))
            continue
        if made.address in accesses or made.base in _DATA:
            roots.setdefault(("data", made.address, ""), Root("data", made, f"{made.opcode} at {made.address:#06x}"))
            continue
        follow = [(made, t) for t in sorted(kernel.registers_of(made)[0] | predicate_uses(made)) if _VECTOR.match(t)]
        if not follow:
            roots.setdefault(("made", made.address, ""), Root("made", made, f"{made.opcode} at {made.address:#06x}"))
        work += follow
    order = {"reduction": 0, "merged": 1, "data": 2, "made": 3}
    return sorted(roots.values(), key=lambda r: (order[r.kind], r.instruction.address))


def unproven(roots: list[Root]) -> bool:
    """Whether a value's roots hold one that may be uniform by design (`reduction` or `merged`)."""
    return any(r.kind in ("reduction", "merged") for r in roots)


def said(roots: list[Root], most: int = 3) -> str:
    """The roots as a person reads them, the first `most`; a `made` root only where no other is."""
    roots = [r for r in roots if r.kind != "made"] or roots
    shown = [r.text for r in roots[:most]]
    return "; ".join(shown) + (f"; {len(roots) - most} more" if len(roots) > most else "")


def guard(ins: Instruction) -> str | None:
    """The vector predicate a branch is taken on (`@!P0 BRA` -> `P0`), None for a uniform one (`BRA.U`, `@UP0`) or none."""
    token = ins.predicate.lstrip("@!")
    return token if _VECTOR.match(token) and not ins.opcode.startswith("BRA.U") else None


def region_branches(kernel: Kernel, bssy: Instruction) -> list[Instruction]:
    """The divergent branches a convergence region (`BSSY` to its target) holds: each branch on a vector predicate between the
    `BSSY` and its target, in a block a converged warp runs, not inside a region nested in it."""
    if bssy.target is None:
        return []
    inner = [(i.address, i.target) for i in kernel.convergence
             if i.base == "BSSY" and i.target is not None and bssy.address < i.address and i.target <= bssy.target and i is not bssy]
    return [i for i in kernel.instructions
            if bssy.address < i.address < bssy.target and i.base == "BRA" and guard(i) and not i.dead
            and not kernel.block(i.block).cold and not any(a < i.address < t for a, t in inner)]


def controls(kernel: Kernel, before: Callable[[Instruction], dict[str, frozenset[int]]], bssy: Instruction,
             counted: Callable[[list[Root]], bool] = lambda roots: True, most: int = 3) -> str:
    """The divergent branches of a convergence region (`region_branches`) whose predicate's roots `counted` accepts, each with what
    made its predicate (`origin`), a branch on a barrier reduction's result first, the first `most`; empty where none is accepted."""
    found = []
    for branch in region_branches(kernel, bssy):
        roots = origin(kernel, before, branch, {guard(branch)})
        if counted(roots):
            found.append((not any(r.kind == "reduction" for r in roots), branch.address,
                          f"{branch.predicate} {branch.opcode} at {branch.address:#06x} on {said(roots) or 'an input'}"))
    shown = [text for _, _, text in sorted(found)[:most]]
    return "; ".join(shown) + (f"; {len(found) - most} more branch(es)" if len(found) > most else "")


def region_of(kernel: Kernel, ins: Instruction) -> Loop | None:
    """The innermost natural loop that holds an instruction and is no barrier's retry (a retry's sites are its parent's)."""
    holding = [lp for lp in kernel.loops if ins.block in lp.blocks and not lp.spin]
    return min(holding, key=lambda lp: len(lp.blocks), default=None)


def by_region(kernel: Kernel, sites: list[tuple[Instruction, str]], what: str,
              weight: Callable[[Instruction], int] | None = None,
              region: Callable[[Instruction], Loop | None] | None = None) -> list[Finding]:
    """One finding a region (`region_of`, or `region` where a site's region is another: an election loop's is the loop around it;
    the sites outside every loop one more), sited at its first site's address, its count the region's sites (with `weight`, the sum
    of its sites' weights: the stall cycles or the instructions they carry) and its text `what` and each site's text."""
    groups: dict[int | None, list[tuple[Instruction, str]]] = {}
    for ins, text in sorted(sites, key=lambda s: s[0].address):
        if ins.dead or kernel.block(ins.block).cold:
            continue
        lp = (region or (lambda i: region_of(kernel, i)))(ins)
        groups.setdefault(lp.address if lp else None, []).append((ins, text))
    found = []
    for header, group in sorted(groups.items(), key=lambda g: g[1][0][0].address):
        where = f"in the loop headed at {header:#06x}" if header is not None else "outside every loop"
        count = sum(weight(ins) for ins, _ in group) if weight is not None else len(group)
        found.append(Finding(f"{group[0][0].address:#06x}", count,
                             f"{count} {what} {where}: " + "; ".join(text for _, text in group)))
    return found
