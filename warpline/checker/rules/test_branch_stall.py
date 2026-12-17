"""test_branch_stall: the stall cycles a loop spends on a test formed immediately before the branch that reads it (a lowering
figure, a finding a loop: `_lowering.by_region`, its count the cycles).

Read from the listing's encoding words (`Kernel.controls`; a listing without them has no site). A SITE is a conditional branch in a
natural loop (no barrier's retry: a retry's sites are its parent's; a block a converged warp runs) whose instruction just before it
in its block writes the predicate it is taken on (`model.predicate_defs`: a compare, `ISETP`, `UISETP`, or a vote, `VOTE.ALL`) with
a stall of at least `STALL` cycles: the test's full latency spent with nothing else to issue. The site weighs its test's stall; the
branch's own (S05) is paid wherever the test is formed and is not counted.

CAUSE: a test written right before its branch, or one predicate register reused for several tests, which also keeps the assembler
from making a later test uniform (`examples/checker/lowering/test_at_branch.ptx`: `ISETP` S13 then `@P0 BRA`, `UISETP` S09 then
`BRA.U`, beside the barrier probes' `VOTE.ALL` S13, 48 cycles; `test_early.ptx`, the same tests formed together before the first
branch, each in a predicate of its own: `UISETP` S02, S02, S01 among the work, the votes alone, 26). A barrier probe's vote has no
earlier value to test: its stall is the probe's, counted so a loop's figure holds every test it waits on."""
from __future__ import annotations

from ..model import Kernel, conditional_branch, predicate_defs, predicate_uses
from ...manifest import Finding
from ..rule import Fixture, Rule
from ._lowering import by_region, region_of

#: the least stall a test immediately before its branch carries when nothing else could issue between them (a uniform test S09, a
#: per-lane test or a vote S13); a test formed among other work is spaced S01-S02
STALL = 9


def check(kernel: Kernel) -> list[Finding]:
    if not kernel.controls:
        return []
    sites, stalls = [], {}
    for block in kernel.blocks:
        live = [i for i in block.instructions if not i.dead]
        for test, branch in zip(live, live[1:]):
            c = kernel.controls.get(test.address)
            if (c is None or c["stall"] < STALL or not conditional_branch(branch) or block.cold
                    or region_of(kernel, branch) is None or not predicate_defs(test) & predicate_uses(branch)):
                continue
            stalls[branch.address] = c["stall"]
            sites.append((branch, f"{test.opcode} at {test.address:#06x} S{c['stall']:02d} before {branch.predicate + ' ' if branch.predicate else ''}"
                                  f"{branch.opcode} at {branch.address:#06x}"))
    return by_region(kernel, sites, "stall cycles on tests formed immediately before their branch", lambda b: stalls[b.address])


RULE = Rule(
    name="test_branch_stall",
    statement="the stall cycles a loop spends on a test (a compare or a vote) formed immediately before the branch that reads it, its "
              "latency spent with nothing else to issue, summed a loop",
    check=check,
    refusal="the loop spends more stall cycles on tests formed immediately before their branches than the declared bound",
    fix="form each test a block early, among earlier work, in a predicate register of its own (one PTX predicate a test, never one "
        "reused for several), so the branch issues on a value already made; a barrier probe's vote: issue the probe earlier, or "
        "paired with another probe, so its result is ready at its branch",
    fixtures=(Fixture("test_at_branch", 48), Fixture("test_early", 26), Fixture("banks_one_block", 0)),
    bound=True,
)
