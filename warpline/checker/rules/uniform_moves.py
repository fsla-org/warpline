"""uniform_moves: the uniform-register moves (`UMOV`) each innermost loop that holds one executes a trip, and the most uniform
registers held across one of its instructions (a lowering figure, a finding a loop: `_lowering`).

A `UMOV` in a loop rebuilds a uniform value each trip: a tuple an instruction reads from consecutive uniform registers (a tensor
step's descriptor pair, its instruction descriptor beside the tensor-memory address, a disable mask's quad), a constant word of a
descriptor packed afresh at each use, a value the assembler could not keep where the next use wants it. The count is the loop's
`UMOV`s (its blocks a converged warp runs, an inner loop that holds none part of its body, `@!PT` code not counted); the text adds
the most uniform registers HELD across one of the loop's instructions (`flow.pressure`: live into it or written by it), the
pressure that makes the assembler rebuild a tuple rather than keep it.

CAUSE: many uniform tuples live at once (a tensor step's eight descriptor pairs and four disable-mask quads held across a burst), or
a predicated `tcgen05.mma` whose operand pair the assembler rebuilds under each command's own predicate
(`examples/checker/lowering/issue_predicated.ptx`: 23 a trip; `issue_one_guard.ptx`, the commands under one guard: 9)."""
from __future__ import annotations

from .. import flow
from ..model import Kernel
from ...manifest import Finding
from ..rule import Fixture, Rule


def check(kernel: Kernel) -> list[Finding]:
    moves = lambda i: i.base == "UMOV" and not i.dead
    held = None
    found = []
    for lp in kernel.innermost(moves):
        if lp.spin:
            continue
        body = [i for b in lp.blocks if not (blk := kernel.block(b)).cold for i in blk.instructions if not i.dead]
        count = sum(moves(i) for i in body)
        if not count:
            continue
        held = held if held is not None else flow.pressure(kernel)
        peak, at = max(((sum(r.startswith("UR") for r in held.get(i.address, ())), i.address) for i in body), default=(0, lp.address))
        first = min((i for i in body if moves(i)), key=lambda i: i.address)
        found.append(Finding(f"{first.address:#06x}", count, f"{count} UMOV a trip in the loop headed at {lp.address:#06x}; at most "
                                                             f"{peak} uniform registers held, across the instruction at {at:#06x}"))
    return found


RULE = Rule(
    name="uniform_moves",
    statement="the UMOVs each innermost loop executes a trip, with the most uniform registers held across one of its instructions",
    check=check,
    refusal="the loop rebuilds uniform values every trip, more UMOVs than the declared bound",
    fix="hold fewer uniform values across the loop and form a tuple at its use from them (a descriptor from one held base and the "
        "step's offset, `mov.b64 d, {lo, hi}` right before the step that reads it), keep a tuple the loop reads unchanged in one "
        "opaque vector (a mask quad loaded with `ld.shared.v4.b32`), and issue the commands of a burst under one guard where their "
        "predicates allow",
    fixtures=(Fixture("issue_predicated", 23), Fixture("issue_one_guard", 9)),
    bound=True,
)
