"""tensor_election_in_loop: the election loops the assembler wraps around a single-thread tensor command it cannot prove one lane
issues (a lowering figure, a finding a region: `_lowering.by_region`, its count the instructions the elections cost).

A SITE is an `ELECT` in a loop whose blocks issue a tensor command (a `tcgen05.mma`, kind `mbarrier` in the instruction table:
`UTCHMMA` and its kinds; or its commit, `UTCBAR`), or one a `BRA.U.ANY` branches back to: the ELECTION LOOP of a command issued under
a per-thread predicate, `@P5 ELECT P4` (one lane of those the guard holds), the command, `@P4 PLOP3 P5` and `PLOP3 P4` (the elected
lane retired), `@P5 BRA.U.ANY` back while a lane is left. A site weighs the election loop's instructions a trip (the `ELECT` alone where
it heads no loop of its own) and the SET-UP before it, in the block that falls into it: each `VOTEU.ANY` of the guard and each `PLOP3`
that writes the guard or the elected predicate. Its text adds their stall cycles where the listing has encoding words
(`Kernel.controls`): the election is on a single issuer's serial path, so its stalls, not its count, are its time. A site's region is
the loop around its election loop (one finding a region; the sites outside every loop one more). Expected in a single-issuer role:
no site, the one `ELECT` at the role's entry.

CAUSE: the issuer's predicate made from a per-thread value the assembler cannot prove one lane holds (`threadIdx.x % 32 == 0`, an
integer passed into the command's inline PTX and tested there): it elects one lane of those the predicate holds, issues, and goes
round again for the next (`examples/checker/lowering/elect_in_loop.ptx`: five election loops, a loop's four steps and its commit).
With the issuer elected once at entry (`elect.sync`) it issues each command under a `VOTEU.ANY` of it and elects nothing in the loop
(`elect_at_entry.ptx`)."""
from __future__ import annotations

from ..model import Instruction, Kernel, Loop, predicate_defs, predicate_uses
from ...manifest import Finding
from ..rule import Fixture, Rule
from ._lowering import by_region

#: the commit of a tensor command, `tcgen05.commit` (its steps are the table's `mbarrier` kind)
_COMMIT = "UTCBAR"


def _command(ins: Instruction) -> bool:
    return not ins.dead and (ins.isa.steps.get(ins.base) == "mbarrier" or ins.base == _COMMIT)


def _loops(kernel: Kernel, ins: Instruction) -> list[Loop]:
    """The loops that hold an instruction, no barrier's retry, the innermost first."""
    return sorted((lp for lp in kernel.loops if ins.block in lp.blocks and not lp.spin), key=lambda lp: len(lp.blocks))


def _body(kernel: Kernel, lp: Loop) -> list[Instruction]:
    return [i for b in sorted(lp.blocks) if not (blk := kernel.block(b)).cold for i in blk.instructions if not i.dead]


def _setup(kernel: Kernel, elect: Instruction, own: Loop, predecessors: dict[str, list[str]]) -> list[Instruction]:
    """The SET-UP of an election loop: in the straight-line code that falls into it (each block the only predecessor of the next, its
    only successor that one, back to a block that branches or issues a command), each `PLOP3` that writes the guard, the elected
    predicate or a predicate one of those is made from (followed back), and each `VOTEU.ANY` of one of them."""
    wanted = {elect.predicate.lstrip("@!")} | set(predicate_defs(elect))
    outside = [p for p in predecessors.get(own.header, []) if p not in own.blocks]
    chain = []
    while len(outside) == 1 and len(kernel.block(outside[0]).successors) == 1:
        block = kernel.block(outside[0])
        if any(_command(i) or i.base == "ELECT" for i in block.instructions):
            break
        chain.append(block)
        outside = predecessors.get(block.id, [])
    code = [i for block in chain for i in reversed(block.instructions) if not i.dead]
    for i in code:
        if i.base == "PLOP3" and predicate_defs(i) & wanted:
            wanted |= {p.lstrip("!") for p in predicate_uses(i)} - {"PT", "UPT"}
    return sorted((i for i in code if (i.base == "PLOP3" and predicate_defs(i) & wanted)
                   or (i.opcode.startswith("VOTEU.ANY") and i.operands.split(",")[-1].strip().lstrip("!") in wanted)),
                  key=lambda i: i.address)


def sites(kernel: Kernel) -> list[tuple[Instruction, list[Instruction], list[Instruction], Loop | None]]:
    """Each election: its `ELECT`, the election loop's instructions a trip (the `ELECT` alone where it heads none), its set-up, and
    the loop around it (None outside every loop)."""
    back = {i.target for i in kernel.instructions if i.opcode.startswith("BRA.U.ANY") and not i.dead and i.target is not None}
    predecessors: dict[str, list[str]] = {}
    for b in kernel.blocks:
        for nxt in b.successors:
            predecessors.setdefault(nxt, []).append(b.id)
    found = []
    for ins in kernel.instructions:
        if ins.base != "ELECT" or ins.dead or kernel.block(ins.block).cold:
            continue
        loops = _loops(kernel, ins)
        if not (ins.address in back or (loops and any(_command(i) for i in _body(kernel, loops[0])))):
            continue
        own = loops[0] if loops and kernel.block(loops[0].header).start == ins.address else None
        trip = _body(kernel, own) if own is not None else [ins]
        around = next((lp for lp in loops if lp is not own), None)
        setup = _setup(kernel, ins, own, predecessors) if own is not None else []
        found.append((ins, trip, setup, around))
    return found


def _stalls(kernel: Kernel, body: list[Instruction]) -> str:
    stalls = [kernel.controls[i.address]["stall"] for i in body if i.address in kernel.controls]
    return f" ({'+'.join(map(str, stalls))} = {sum(stalls)} stall cycles)" if stalls and len(stalls) == len(body) else ""


def check(kernel: Kernel) -> list[Finding]:
    found, weights, regions = [], {}, {}
    for ins, trip, setup, around in sites(kernel):
        weights[ins.address] = len(trip) + len(setup)
        regions[ins.address] = around
        made = f", set up by {len(setup)}{_stalls(kernel, setup)}: " + ", ".join(f"{i.opcode} at {i.address:#06x}" for i in setup) \
            if setup else ""
        loop = (f"an election loop of {len(trip)} instructions a trip{_stalls(kernel, trip)}, closed by "
                f"{trip[-1].opcode} at {trip[-1].address:#06x}") if len(trip) > 1 else "an election in the loop"
        command = next((i for i in trip if _command(i)), None)
        found.append((ins, f"{ins.predicate + ' ' if ins.predicate else ''}ELECT at {ins.address:#06x}"
                           f"{f' for {command.opcode} at {command.address:#06x}' if command else ''}: {loop}{made}"))
    return by_region(kernel, found, "instructions of elections for tensor commands", lambda i: weights[i.address],
                     lambda i: regions[i.address])


RULE = Rule(
    name="tensor_election_in_loop",
    statement="the election loops (ELECT ... BRA.U.ANY) the assembler wraps around a tensor command (UTCHMMA, UTCBAR) issued under a "
              "per-thread predicate, their instructions and stall cycles, a figure a region",
    check=check,
    refusal="the region elects an issuer for its tensor commands, more instructions of elections than the declared bound",
    fix="elect the issuer once, at the role's entry (`elect.sync` into a predicate kept for the role), and issue each command under "
        "that predicate and the command's own test; never a lane test from the thread's index (`threadIdx.x % 32 == 0`) nor an "
        "integer the command's inline PTX tests",
    fixtures=(Fixture("elect_in_loop", 39), Fixture("elect_at_entry", 0)),
    bound=True,
)
