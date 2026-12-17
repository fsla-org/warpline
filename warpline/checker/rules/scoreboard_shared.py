"""scoreboard_shared: a wait in a loop on a scoreboard barrier that also drains loads it does not read (a lowering figure, a finding a
loop: `_lowering.by_region`).

Read from the listing's encoding words (`Kernel.controls`; a listing without them, one cut by hand, has no site) by the scoreboard
flow (`_scoreboards`: the outstanding setters of each barrier, result `wr` and operand-read `rd` alike, and what a waiter needs of
each). A SITE is an instruction in a natural loop (no barrier's retry, a block a converged warp runs) with a wait of one of two kinds:

- SHARED: it waits on a barrier where it needs an outstanding setter (a result it reads or overwrites, or a source operand a setter is
  still reading that it overwrites) and another setter's result, issued after one of those, it does not need: the reader of one
  load group waits for an independent group tagged alike. A load's wait to overwrite an earlier load's destination is
  `load_write_after_write`'s site, not this one.
- DRAIN: it waits on a barrier where it needs no outstanding setter (or only its own issue of the trip before, a load rewriting its
  destination) and another load inside the loop, issued in the previous trip (carried round the back edge), is outstanding: the
  loop's head drain, the first wait of a trip that drains the loads of the trip before. It costs where a path round the loop leaves
  a load unread (a reader skipped); where the trip's last reader drained the barrier it is free.

A wait that needs no setter and drains nothing carried (a fence, a register's reuse after the loop) is no site. An operand read
issued late is released in cycles and is never what a site waits for in vain; a load's result is.

CAUSE: the assembler assigns the barriers by the loop's BLOCK STRUCTURE. In a loop of one basic block it gives two load groups two
barriers and lets one stay in flight across the back edge (`examples/checker/lowering/banks_one_block.ptx`: no site); as soon as
the loop has internal control flow (a branch around a reader, a barrier's try-wait spin loop) it puts every load whose result is
read in another block on one barrier (SB5) and drains it at the loop's head (`banks_skippable.ptx`: the older bank's reader waits
for the newer bank's loads, and the trip's first load drains the reload of the trip before, which a skipped reader leaves
outstanding; `banks_spin.ptx`: the older bank's reader waits for both banks, a drain at the end of every trip). With more groups
in flight than it keeps apart, it gives two groups one barrier in a single block too (`three_banks.ptx`; `two_banks.ptx`, a barrier
each, no site)."""
from __future__ import annotations

from ..model import Kernel
from ...manifest import Finding
from ..rule import Fixture, Rule
from . import _scoreboards as sb
from ._lowering import by_region, region_of


def check(kernel: Kernel) -> list[Finding]:
    at = {i.address: i for i in kernel.instructions}
    loads = sb.loads(kernel)
    sites = []
    for state, ins in sb.walk(kernel):
        lp = region_of(kernel, ins)
        if lp is None or kernel.block(ins.block).cold:
            continue
        reads, _ = sb.registers(kernel, ins)
        texts = []
        for k in sb.waited(kernel, ins):
            out = sb.outstanding(state, k)
            needed = [(a, kind) for a, kind in out if sb.needs(kernel, at, ins, a, kind)]
            results = {a for a, kind in out if kind == "wr"}
            if needed and needed != [(ins.address, "wr")]:
                if ins.address in loads and all(kind == "wr" and not sb.registers(kernel, at[a])[1] & reads for a, kind in needed):
                    continue
                need = {a for a, _ in needed}
                late = sorted({f[3] for f in state if f[0] == "after" and f[1] == k and f[2] in need} & results - need)
                if late:
                    read = [a for a, kind in needed if kind == "rd"]
                    texts.append(f"waits SB{k} for {sb.named(at, sorted(need))}"
                                 + (f" (the source operands of {sb.named(at, read)})" if read else "")
                                 + f" and for {sb.named(at, late)}, issued after them, whose results it does not read")
            else:
                trip = sorted({f[2] for f in state if f[0] == "carried" and f[1] == k and f[3] == lp.address} & results - {ins.address})
                if trip:
                    texts.append(f"waits SB{k} for {sb.named(at, trip)}, issued in the previous trip, whose results it does not "
                                 "read (the loop's head drain)")
        if texts:
            sites.append((ins, f"{ins.opcode} at {ins.address:#06x} " + "; ".join(texts)))
    return by_region(kernel, sites, "wait(s) on a scoreboard shared with loads they do not read")


RULE = Rule(
    name="scoreboard_shared",
    statement="a wait in a loop on a scoreboard barrier that also drains loads it does not read: the reader of one load group "
              "waiting for an independent group tagged alike, or the loop's head draining the loads of the trip before, a figure a "
              "loop",
    check=check,
    refusal="the loop's waits drain loads they do not read on a shared scoreboard barrier, more of them than the declared bound",
    fix="carry the prefetch on an asynchronous copy tracked by an mbarrier or a copy group (cp.async with its group's wait, a "
        "tensor-map copy), which takes no warp scoreboard; or make the loop body one basic block (no branch around a reader, no "
        "spin loop inside it), where the assembler keeps the groups apart; or order the loads and their readers so the drain "
        "falls where it is free (a bank's first reader before the next bank's loads are issued)",
    fixtures=(Fixture("three_banks", 1), Fixture("two_banks", 0), Fixture("banks_skippable", 2), Fixture("banks_spin", 1),
              Fixture("banks_one_block", 0)),
    bound=True,
)
