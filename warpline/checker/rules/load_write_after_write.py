"""load_write_after_write: a variable-latency load whose destination is the destination of an earlier load still outstanding, so it
waits on that load's scoreboard barrier before it can issue (a lowering figure, a finding a region: `_lowering.by_region`).

Read from the listing's encoding words (`Kernel.controls`; a listing without them has no site) by the scoreboard flow
(`_scoreboards`). A SITE is a load (a memory access of kind load whose result sets a barrier) that waits on a barrier where an
outstanding result setter, another instruction (a load's own issue of the trip before is `scoreboard_shared`'s head drain), writes a
register the load writes and does not read (a write after write); the text names that setter
and every other outstanding setter of the barrier, which the wait drains too (a counter drains them all).

CAUSE: one register written by two loads with nothing between that waits for the first: most often a load predicated off on the
path that leaves a loop (`@!P0 LDG R7` on a continuation's last trip, no reader after it) into the register a load after the loop
writes again; the assembler cannot know the predicated load issued nothing, and the later load waits for it
(`examples/checker/lowering/reload_predicated.ptx`: the next trip's fetch waits SB5 for the continuation's last load;
`reload_after_exit.ptx`, the continuation's load issued only on a trip that reads it, into its own register: no site)."""
from __future__ import annotations

from ..model import Kernel
from ...manifest import Finding
from ..rule import Fixture, Rule
from . import _scoreboards as sb
from ._lowering import by_region


def check(kernel: Kernel) -> list[Finding]:
    at = {i.address: i for i in kernel.instructions}
    loads = sb.loads(kernel)
    sites = []
    for state, ins in sb.walk(kernel):
        if ins.address not in loads or kernel.block(ins.block).cold:
            continue
        reads, writes = sb.registers(kernel, ins)
        texts = []
        for k in sb.waited(kernel, ins):
            out = sb.outstanding(state, k)
            earlier = [a for a, kind in out if kind == "wr" and a != ins.address and (both := sb.registers(kernel, at[a])[1] & writes)
                       and not both & reads]
            if earlier:
                again = sorted(set().union(*(sb.registers(kernel, at[a])[1] & writes for a in earlier)))
                rest = sorted({a for a, _ in out} - set(earlier))
                texts.append(f"waits SB{k} to write {', '.join(again)}, which {sb.named(at, earlier)} writes, still outstanding"
                             + (f", and so for {sb.named(at, rest)} too" if rest else ""))
        if texts:
            sites.append((ins, f"{ins.opcode} at {ins.address:#06x} " + "; ".join(texts)))
    return by_region(kernel, sites, "load(s) waiting to overwrite an outstanding load's destination")


RULE = Rule(
    name="load_write_after_write",
    statement="a variable-latency load whose destination is the destination of an earlier load still outstanding, so it waits on that "
              "load's scoreboard barrier (and every other load of the barrier), a figure a region",
    check=check,
    refusal="the region's loads wait to overwrite outstanding loads' destinations, more of them than the declared bound",
    fix="give the load its own register, one no load still in flight writes; and issue no load predicated off on the path that leaves "
        "a loop into a register loaded again after it (branch out before the load: a load issued only on a trip that reads it)",
    fixtures=(Fixture("reload_predicated", 1), Fixture("reload_after_exit", 0)),
    bound=True,
)
