"""scoreboard_shared: a wait in a loop that waits for loads it does not read, issued after the loads it does, on the same scoreboard
barrier (a lowering figure, a finding a loop: `_lowering.by_region`).

A variable-latency instruction (a load, a shuffle, a special register's read) SETS one of the warp's six scoreboard barriers
(`SB0`..`SB5`, its control bits' `wr`), and the first instruction that needs its result WAITS on that barrier (the control bits'
wait mask), until every instruction that set it has completed. Two groups of loads meant to be independent (a two-bank prefetch: the
next bank's loads issued before the current bank's reader) tagged with the same barrier make the older bank's reader wait for the
newer bank's loads too.

Read from the listing's encoding words (`Kernel.controls`; a listing without them, one cut by hand, has no site): a forward flow over
the graph of the barriers' outstanding setters (a wait on a barrier clears its setters; the back edges carried) and, for each, the
setters issued after it while it was outstanding. A SITE is an instruction in a natural loop (no barrier's retry, a block a
converged warp runs) that waits on a barrier where some outstanding setter writes a register it reads or writes (what it needs) and
another, issued after one of those, writes none (what it waits for in vain). A wait that needs no setter of its barrier (a
register's reuse, a fence) is no site. The `rd` barriers (a source register's release) are not read.

CAUSE: the assembler assigns the barriers; with more groups in flight than it keeps apart it gives two groups one barrier
(`examples/checker/lowering/three_banks.ptx`: three banks, two of them on one barrier, the first bank's reader waiting for the
second's reloads; `two_banks.ptx`: two banks, a barrier each, no site)."""
from __future__ import annotations

from .. import flow
from ..model import Instruction, Kernel
from ...manifest import Finding
from ..rule import Fixture, Rule
from ._lowering import by_region, region_of

#: the warp's scoreboard barriers (a control field of 7 is none)
BARRIERS = 6


def _step(kernel: Kernel):
    def step(state: frozenset, ins: Instruction) -> frozenset:
        c = kernel.controls.get(ins.address)
        if ins.dead or c is None:
            return state
        waited = {k for k in range(BARRIERS) if c["wait"] >> k & 1}
        if waited:
            state = frozenset(f for f in state if f[1] not in waited)
        k = c["wr"]
        if k < BARRIERS:
            state = state | {("after", k, f[2], ins.address) for f in state if f[0] == "out" and f[1] == k} | {("out", k, ins.address)}
        return state
    return step


def check(kernel: Kernel) -> list[Finding]:
    if not kernel.controls:
        return []
    at = {i.address: i for i in kernel.instructions}
    sites = []
    for state, ins in flow.walk(kernel, _step(kernel)):
        c = kernel.controls.get(ins.address)
        if c is None or ins.dead or not c["wait"] or kernel.block(ins.block).cold or region_of(kernel, ins) is None:
            continue
        reads, writes = kernel.registers_of(ins)
        for k in range(BARRIERS):
            if not c["wait"] >> k & 1:
                continue
            out = sorted(f[2] for f in state if f[0] == "out" and f[1] == k)
            needed = [a for a in out if kernel.registers_of(at[a])[1] & (reads | writes)]
            late = sorted({f[3] for f in state if f[0] == "after" and f[1] == k and f[2] in needed} - set(needed))
            late = [a for a in late if a in out and not kernel.registers_of(at[a])[1] & (reads | writes)]
            if needed and late:
                name = lambda a: f"{at[a].opcode} at {a:#06x}"
                sites.append((ins, f"{ins.opcode} at {ins.address:#06x} waits SB{k} for {', '.join(map(name, needed))} and for "
                                   f"{', '.join(map(name, late))}, issued after them, whose results it does not read"))
    return by_region(kernel, sites, "wait(s) on a scoreboard shared with loads it does not read")


RULE = Rule(
    name="scoreboard_shared",
    statement="a wait in a loop that waits for loads it does not read, issued after the loads it does, on the same scoreboard "
              "barrier (two load groups meant to be independent tagged alike), a figure a loop",
    check=check,
    refusal="the loop's readers wait for loads they do not read on a shared scoreboard barrier, more of them than the declared bound",
    fix="order the loads and their readers so the waits split (a bank's reader before the next bank's loads are issued, or fewer "
        "groups in flight than the barriers the assembler keeps apart), or carry the prefetch on an asynchronous copy tracked by an "
        "mbarrier (cp.async with an mbarrier arrival, or a tensor-map copy), which takes no warp scoreboard",
    fixtures=(Fixture("three_banks", 1), Fixture("two_banks", 0)),
    bound=True,
)
