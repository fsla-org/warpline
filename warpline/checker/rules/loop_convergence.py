"""loop_convergence: a convergence instruction (`BSSY`, `BSYNC`, `BRA.DIV`) inside a natural loop.

Each one ends the toolkit's scheduling block inside the loop, so the loop's work is not interleaved across the join, and
a `BRA.DIV` is the guard of a warp collective the toolkit could not prove converged. A `BSSY`'s finding NAMES WHAT CONTROLS
ITS REGION (`_lowering.controls`): each divergent branch the region holds and the instruction whose result its predicate is made
from (a barrier reduction's result, a register several definitions reach, a load), so the value to make provably uniform is named
where it is uniform by design (`uniform_waterfall` counts those). A loop is a NATURAL loop of the
graph (a back edge to a block that dominates its source), the blocks it holds wherever they are laid out; an
instruction in no loop, however far a backward branch in the listing reaches over it, is not flagged."""
from __future__ import annotations

from ..model import Kernel
from ...manifest import Finding
from ..rule import Fixture, Rule
from ._lowering import controls, reaching


def check(kernel: Kernel) -> list[Finding]:
    found = []
    before = None
    for ins in kernel.convergence:
        if (ins.base in ("BSSY", "BSYNC") or ins.base == "BRA") and (header := kernel.block(ins.block).loop):
            named = ""
            if ins.base == "BSSY":
                before = before or reaching(kernel)
                named = controls(kernel, before, ins)
            found.append(Finding(f"{ins.address:#06x}", 1, f"{ins.opcode} at {ins.address:#06x} in the loop headed at "
                                 f"{kernel.block(header).start:#06x}" + (f", controlled by {named}" if named else "")))
    return found


RULE = Rule(
    name="loop_convergence",
    statement="a convergence instruction (BSSY, BSYNC, BRA.DIV) inside a natural loop",
    check=check,
    refusal="a convergence barrier or divergence guard sits inside a loop: each trip pays the join and the toolkit "
            "cannot schedule across it",
    fix="hoist the divergent region out of the loop or make the condition warp-uniform in the source (a uniform "
        "predicate, a role decided once outside the loop), so the toolkit emits no join in the loop body; for a collective, "
        "give it all lanes by computing it before the branch and selecting after; where the value that controls the region (the "
        "finding names it) is uniform by design, make it provably uniform: vote a barrier reduction's result across the warp "
        "(`vote.sync.any.pred`) and give each value its own PTX register, never one register reused for a per-lane value and a "
        "uniform one",
    fixtures=(Fixture("in_loop", 2), Fixture("outside_loop", 0), Fixture("stub_return", 0)),
)
