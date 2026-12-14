"""branch_around_access: a branch (and the convergence region around it) inside a loop that guards a single memory instruction.

A forward conditional branch whose skipped instructions are exactly one store, reduction or atomic that returns nothing
(`STS`, `STG`, `ST`, `RED`, `REDG`, an `ATOMG`/`ATOMS`/`ATOM` into `RZ`), in a loop: every trip pays the branch and, where the
toolkit wraps it in a convergence region (`BSSY` before, `BSYNC` at the branch's target), the join, to skip one access the
predicate alone could skip (`@p` on the access). The toolkit (13.5) branches around a predicated reduction this way, inline
PTX's `@p red.global.add` included, on `sm_90a` and `sm_100a` alike (`examples/checker/loops/red_predicated.cu`); a store in
C++ under the same condition it predicates. A branch every thread takes alike is counted too: it still costs the branch.

A loop is a natural loop that is no barrier's retry (`Loop.spin`); the branch is in a block a converged warp runs, not under
`@!PT`. A finding an access, sited at the branch; its text names the convergence region where there is one."""
from __future__ import annotations

from ..model import Instruction, Kernel, conditional_branch
from ...manifest import Finding
from ..rule import Fixture, Rule


def _guarded(kernel: Kernel, ins: Instruction) -> Instruction | None:
    """The one instruction a forward conditional branch skips, where it skips exactly one that is a memory access that writes
    no register (a store, a reduction, an atomic into `RZ`); `NOP`s are not counted."""
    if not conditional_branch(ins) or ins.target is None or ins.target <= ins.address:
        return None
    skipped = [i for i in kernel.instructions if ins.address < i.address < ins.target and i.base != "NOP"]
    if len(skipped) != 1:
        return None
    access = next((a for a in kernel.accesses if a.instruction == skipped[0]), None)
    if access is None or access.kind not in ("store", "atomic") or kernel.registers_of(skipped[0])[1]:
        return None
    return skipped[0]


def check(kernel: Kernel) -> list[Finding]:
    found = []
    for block in kernel.blocks:
        lp = kernel.loop_of(block.instructions[0]) if block.instructions else None
        if lp is None or lp.spin or block.cold:
            continue
        for ins in block.instructions:
            access = _guarded(kernel, ins)
            if access is None:
                continue
            region = next((i for i in block.instructions if i.base == "BSSY" and i.address < ins.address
                           and i.target is not None and i.target > access.address), None)
            joined = f" in the convergence region of the BSSY at {region.address:#06x}" if region is not None else ""
            found.append(Finding(f"{ins.address:#06x}", 1, f"{ins.predicate + ' ' if ins.predicate else ''}{ins.opcode} "
                                 f"{ins.operands} at {ins.address:#06x}{joined} guards {access.opcode} at "
                                 f"{access.address:#06x} alone, in the loop headed at {lp.address:#06x}"))
    return found


RULE = Rule(
    name="branch_around_access",
    statement="a conditional branch (and its convergence region) inside a loop that guards a single store, reduction or atomic",
    check=check,
    refusal="a branch and a join a trip to guard one memory access: the loop pays the branch (and the convergence region's "
            "join) every trip where a predicate on the access would do",
    fix="predicate the access itself (`@p` on a store; for a reduction the toolkit branches around even inline PTX's `@p red`, "
        "so let every lane reduce, the unwanted ones a zero or into a dead place), or declare the guard at its line with why it "
        "must branch",
    fixtures=(Fixture("red_predicated", 1), Fixture("red_predicated_sm100a", 1), Fixture("store_predicated", 0)),
)
