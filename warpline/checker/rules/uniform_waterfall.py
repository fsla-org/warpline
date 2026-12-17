"""uniform_waterfall: a value the assembler could not prove warp-uniform, where it may be uniform by design: each WATERFALL (a loop
closed by `BRA.U.ANY`, the assembler's loop that takes one distinct value of a per-thread register at a time, `R2UR`, for an
instruction that needs a uniform operand) and each CONVERGENCE REGION (`BSSY` to its target) whose divergent branch is
taken on a predicate made from such a value (a lowering figure, a finding a site, `_lowering`).

A finding NAMES THE INSTRUCTION WHOSE RESULT CONTROLS IT (`_lowering.origin`): for a waterfall, the roots of the register its `R2UR`
converts; for a region, the roots of each divergent branch's predicate. A region counts where a root is a barrier reduction's result
(`B2R.RESULT`) or a register several definitions reach (a loop-carried value, or one PTX register reused for two values); one whose
roots are all per-thread data (a load, a lane's special register, a shuffle) is a divergent branch by design and is not counted. A
waterfall is counted whatever its roots.

CAUSE: the assembler takes a value as uniform only where it can prove it. A barrier reduction's result (`bar.red.or.pred`) is the
same for every thread but is not taken as uniform, so a loop whose back edge it decides makes every loop-carried value per-thread
(a ring slot, hence a barrier address that a uniform-operand instruction needs: the waterfall). One PTX register reused for a
per-lane value on one path and a uniform one on another (a hand program's register named for its physical register) is one
variable with mixed definitions, so every branch on it diverges."""
from __future__ import annotations

from ..model import Kernel
from ...manifest import Finding
from ..rule import Fixture, Rule
from ._lowering import controls, origin, reaching, said, unproven


def check(kernel: Kernel) -> list[Finding]:
    before = reaching(kernel)
    found = []
    for lp in kernel.loops:
        if not any(kernel.block(t).instructions and kernel.block(t).instructions[-1].opcode.startswith("BRA.U.ANY") for t in lp.tails):
            continue
        body = sorted((i for b in lp.blocks for i in kernel.block(b).instructions if not i.dead), key=lambda i: i.address)
        converts = [i for i in body if i.base == "R2UR"]
        named = []
        for ins in converts:
            source = [o.strip() for o in ins.operands.split(",")][-1]
            named.append(f"{ins.opcode} at {ins.address:#06x} converts {source}, made from "
                         f"{said(origin(kernel, before, ins, {source})) or 'an input'}")
        site = converts[0] if converts else body[0]
        found.append(Finding(f"{site.address:#06x}", 1, f"a waterfall loop headed at {lp.address:#06x}, closed by BRA.U.ANY: "
                                                        + ("; ".join(named) or "no R2UR in it")))
    for ins in kernel.convergence:
        if ins.base != "BSSY" or ins.dead or kernel.block(ins.block).cold:
            continue
        named = controls(kernel, before, ins, unproven)
        if named:
            found.append(Finding(f"{ins.address:#06x}", 1, f"the convergence region of {ins.opcode} at {ins.address:#06x}, "
                                                           f"controlled by {named}"))
    return found


RULE = Rule(
    name="uniform_waterfall",
    statement="a waterfall loop (R2UR in a loop closed by BRA.U.ANY) or a convergence region whose branch is taken on a "
              "barrier reduction's result or a register several definitions reach, naming the instruction that controls it",
    check=check,
    refusal="the assembler could not prove a value warp-uniform and built a waterfall or a convergence region around it, more of "
            "them than the declared bound",
    fix="where the value is uniform by design, make it provably so: vote a barrier reduction's result across the warp "
        "(`bar.red.or.pred p, ...; vote.sync.any.pred p, p, 0xffffffff;`) before a branch or a loop-carried value reads it, and "
        "give each value its own PTX register (one register a live range, never a register reused for a per-lane value and a "
        "uniform one); a value that is per-thread by design is declared at its line",
    fixtures=(Fixture("reduced_ticket", 2), Fixture("voted_ticket", 0)),
    bound=True,
)
