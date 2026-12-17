"""copy_zero_fill: an asynchronous copy with a per-thread source size (`LDGSTS....ZFILL`) and the instructions that compute it, where a
select of the whole size or none would do (a lowering figure, a finding a region: `_lowering.by_region`).

A copy whose source size is a select of the full size or zero (`selp.u32 n, 16, 0, p; cp.async.cg.shared.global [d], [s], 16, n;`)
is one `LDGSTS ..., P`: the predicate operand zero-fills the whole copy. Where the size is no such select the assembler computes a
general source size: the bytes to fill (`16 - n`), their mask and an adjustment of the source address, each under the copy's guard
(`IADD3`, `ISETP`, `LOP3`, `IADD3`, `IMAD.X`), then `LDGSTS....ZFILL`. A SITE is each `.ZFILL` copy; its text names the instructions
before it in its block under the copy's own guard.

CAUSE: the select itself under a guard (`@p selp.u32 n, 16, 0, q`): where the guard is false the register keeps its old value, so
the size is not a select of two constants (`examples/checker/lowering/copy_size_guarded.ptx`; the same copy with the select
unguarded, `copy_size_select.ptx`, is one `LDGSTS`)."""
from __future__ import annotations

from ..model import Kernel
from ...manifest import Finding
from ..rule import Fixture, Rule
from ._lowering import by_region


def check(kernel: Kernel) -> list[Finding]:
    sites = []
    for block in kernel.blocks:
        body = [i for i in block.instructions if not i.dead]
        for k, ins in enumerate(body):
            if ins.base != "LDGSTS" or ".ZFILL" not in ins.opcode:
                continue
            math = [i for i in body[:k] if ins.predicate and i.predicate == ins.predicate]
            said = ", ".join(f"{i.predicate} {i.opcode} at {i.address:#06x}" for i in math)
            sites.append((ins, f"{ins.predicate + ' ' if ins.predicate else ''}{ins.opcode} at {ins.address:#06x}"
                               + (f", its size computed under its guard by {said}" if said else "")))
    return by_region(kernel, sites, "zero-filling copy(ies) with a computed source size")


RULE = Rule(
    name="copy_zero_fill",
    statement="an asynchronous copy with a per-thread source size (LDGSTS .ZFILL) and the instructions that compute it, a figure a region",
    check=check,
    refusal="the region's copies compute their source size per thread, more of them than the declared bound",
    fix="select the copy's source size unguarded, the whole size or none (`selp.u32 n, 16, 0, p;` with no predicate on the select, "
        "the guard on the copy alone): the assembler then issues one LDGSTS with a zero-fill predicate and no size arithmetic",
    fixtures=(Fixture("copy_size_guarded", 1), Fixture("copy_size_select", 0)),
    bound=True,
)
