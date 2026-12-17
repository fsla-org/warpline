"""back_edge_transfers: a run of transfers ending at a loop's back edge, a value copied round the loop (a lowering figure, a finding a
region: `_lowering.by_region`, its count the transfers).

A TRANSFER is a move that does no arithmetic (`model.transfer`: `IMAD.MOV.U32 Rd, RZ, RZ, Rs`, `IMAD.U32 Rd, RZ, RZ, URs`, `MOV`,
`UMOV`, `R2UR`, `P2R`, `R2P`, `CS2R Rd, SRZ`). A SITE is the run of transfers before a branch back to a loop's header (no barrier's
retry; a block a converged warp runs): walked back from the branch through its block while the instructions are transfers, one other
instruction between two of them allowed (the assembler schedules a counter's add or a mask among the copies), to the start of the
block, a second instruction in a row that is no transfer, or a branch; it counts where it holds at least `RUN` transfers. Its text
names the run's extent.

CAUSE: a value carried from one trip to the next in the registers the next trip reads (`current = next` after `next` is fetched for
the trip after, a one-stage prefetch): one set of registers cannot be both, so the assembler copies the set at the back edge
(`examples/checker/lowering/carried_copy.ptx`: eight words, eight moves). FIX: two banks, the loop unrolled by two so each half
fetches into the bank the other half reads (`carried_banks.ptx`: no copy)."""
from __future__ import annotations

from ..model import Instruction, Kernel, transfer
from ...manifest import Finding
from ..rule import Fixture, Rule
from ._lowering import by_region

#: the fewest transfers a run at a back edge holds to be a site
RUN = 4


def sites(kernel: Kernel) -> tuple[list[tuple[Instruction, str]], dict[int, int]]:
    found, weights = [], {}
    headers = {lp.address: lp for lp in kernel.loops if not lp.spin}
    for block in kernel.blocks:
        live = [i for i in block.instructions if not i.dead]
        if block.cold or not live or live[-1].base != "BRA" or live[-1].target not in headers:
            continue
        lp = headers[live[-1].target]
        if block.id not in lp.blocks:
            continue
        run, gap = [], 0
        for ins in reversed(live[:-1]):
            if ins.base in ("BRA", "EXIT", "RET"):
                break
            if transfer(ins.opcode, ins.operands):
                run.append(ins)
                gap = 0
            elif ins.opcode == "NOP":
                continue
            else:
                gap += 1
                if gap > 1:
                    break
        if len(run) < RUN:
            continue
        first = min(run, key=lambda i: i.address)
        weights[first.address] = len(run)
        found.append((first, f"{len(run)} transfers from {first.address:#06x} to the back edge {live[-1].opcode} at "
                             f"{live[-1].address:#06x}: " + ", ".join(i.opcode for i in sorted(run, key=lambda i: i.address))))
    return found, weights


def check(kernel: Kernel) -> list[Finding]:
    found, weights = sites(kernel)
    return by_region(kernel, found, "transfers at a back edge", lambda i: weights[i.address])


RULE = Rule(
    name="back_edge_transfers",
    statement="a run of four or more transfers (IMAD.MOV, IMAD.U32 from a uniform register, MOV, UMOV, R2UR, P2R, R2P, a zeroed pair) "
              "ending at a loop's back edge: a value copied round the loop, its transfers a figure a region",
    check=check,
    refusal="the loop copies values round its back edge, more transfers than the declared bound",
    fix="hold the carried value in two banks of registers: unroll the loop by two so each half fetches into the bank the other half "
        "reads, never `current = next` at the end of a trip",
    fixtures=(Fixture("carried_copy", 8), Fixture("carried_banks", 0)),
    bound=True,
)
