"""tmem_load_waits: a tensor-memory load that waits for an earlier tensor-memory load group, the `tcgen05.wait::ld` between two
groups that one wait could serve (a lowering figure, a finding a region: `_lowering.by_region`).

Read from the listing's encoding words (`Kernel.controls`; a listing without them has no site) by the scoreboard flow
(`_scoreboards`). `tcgen05.wait::ld` is no instruction: the assembler marks a group's last `LDTM` with a scoreboard barrier and puts
the wait on the first instruction after the PTX wait that it schedules, the next group's `LDTM` where it hoists that one above the
first group's readers. A SITE is an `LDTM` that waits on a barrier an outstanding `LDTM` set; the text says whether it overwrites
registers of that group (a wait the registers need: the fix is registers of its own) or not (a wait the PTX asked for alone).

CAUSE: a group of loads waited on before the next group is issued, to reuse its registers (`examples/checker/lowering/
tmem_two_waits.ptx`: two 8-column groups into one set of PTX registers, a wait after each; the assembler renames the second
group's registers and still waits; `tmem_one_wait.ptx`, both groups into registers of their own before one wait: no site)."""
from __future__ import annotations

from ..model import Kernel
from ...manifest import Finding
from ..rule import Fixture, Rule
from . import _scoreboards as sb
from ._lowering import by_region


def check(kernel: Kernel) -> list[Finding]:
    at = {i.address: i for i in kernel.instructions}
    sites = []
    for state, ins in sb.walk(kernel):
        if ins.base != "LDTM" or kernel.block(ins.block).cold:
            continue
        _, writes = sb.registers(kernel, ins)
        texts = []
        for k in sb.waited(kernel, ins):
            groups = [a for a, kind in sb.outstanding(state, k) if kind == "wr" and at[a].base == "LDTM"]
            if groups:
                again = sorted(set().union(*(sb.registers(kernel, at[a])[1] for a in groups)) & writes, key=sb.register_order)
                texts.append(f"waits SB{k} for the tensor-memory load group ending at {sb.named(at, groups)}, "
                             + (f"overwriting {', '.join(again)} of it" if again else "into registers of its own"))
        if texts:
            sites.append((ins, f"{ins.opcode} at {ins.address:#06x} " + "; ".join(texts)))
    return by_region(kernel, sites, "tensor-memory load(s) waiting for an earlier load group")


RULE = Rule(
    name="tmem_load_waits",
    statement="a tensor-memory load (LDTM) that waits for an earlier tensor-memory load group: a tcgen05.wait::ld between two groups "
              "one wait could serve, a figure a region",
    check=check,
    refusal="the region's tensor-memory loads wait for earlier load groups more often than the declared bound",
    fix="issue the groups a wait serves together, each into registers of its own (registers are cheap where the region holds few "
        "live), then one tcgen05.wait::ld before their first reader",
    fixtures=(Fixture("tmem_two_waits", 1), Fixture("tmem_one_wait", 0)),
    bound=True,
)
