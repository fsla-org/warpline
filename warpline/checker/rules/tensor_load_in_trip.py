"""tensor_load_in_trip: a tensor-memory load (`LDTM`, `tcgen05.ld`) whose value an instruction of the same trip of an innermost
loop reads.

The assembler treats `LDTM` as a scoreboarded load and is free to schedule a reader of an early load's registers between the
later loads of a burst, so a burst written "every load, one `tcgen05.wait::ld`, then the uses" may run as a rolling two to four
loads in flight; a burst whose registers are read only in the next trip (folded a trip late, through the back edge) keeps all
of its loads in flight at once. "The same trip" is `load_in_trip`'s: reachable from the load inside the loop without crossing
the back edge, over blocks a converged warp executes, a path ended by a write of one of the load's registers; a reader that
precedes the load (the next trip's) and one only in a cold block are not counted. A load writes a run of registers: four a
`16dp256bit` (`.16x256b`) column, two a `16dp128bit`, one otherwise, times its `.xN`. A count rule (undeclared, none
allowed): a loop that means its loads to be read in their trip (a dependent load's round trip, a dump after the span)
declares them; a burst holds none, every load of a trip issued before any use."""
from __future__ import annotations

import re

from ..model import Instruction, Kernel
from ...manifest import Finding
from ..rule import Fixture, Rule
from .load_in_trip import later_in_trip, trips

_COLUMNS = re.compile(r"^x(\d+)$")
_REGISTER = re.compile(r"^R(\d+)$")


def written(ins: Instruction) -> frozenset[str]:
    """The vector registers a tensor-memory load writes: its destination's run, as wide as its shape and its `.xN`."""
    first = ins.operands.split(",")[0].strip()
    m = _REGISTER.match(first)
    if not m:
        return frozenset()
    mods = ins.opcode.split(".")[1:]
    per = 4 if "16dp256bit" in mods else 2 if "16dp128bit" in mods else 1
    count = next((int(c.group(1)) for x in mods if (c := _COLUMNS.match(x))), 1)
    return frozenset(f"R{int(m.group(1)) + j}" for j in range(per * count))


def check(kernel: Kernel) -> list[Finding]:
    found = []
    for lp, trip in trips(kernel):
        for ins in trip:
            if ins.base != "LDTM" or kernel.block(ins.block).cold:
                continue
            regs = written(ins)
            if not regs:
                continue
            readers = later_in_trip(kernel, lp, ins, lambda later: bool(later.reads & regs), lambda later: bool(later.writes & regs))
            if readers:
                first = min(readers, key=lambda r: r.address)
                found.append(Finding(f"{ins.address:#06x}", 1, f"the tensor-memory load at {ins.address:#06x} is read by the "
                                     f"instruction at {first.address:#06x} in the same trip (loop headed at {lp.address:#06x})"))
    return found


RULE = Rule(
    name="tensor_load_in_trip",
    statement="a tensor-memory load (LDTM) whose value an instruction reads that the same trip of an innermost loop reaches from it, without the back edge, over blocks a converged warp executes",
    check=check,
    refusal="a loop trip reads a tensor-memory load of its own: the assembler may schedule the read between the trip's later loads, so the burst is not in flight at once",
    fix="read a trip's loads in the next trip (fold the registers a trip late, through the back edge), or declare the loads a trip means to wait for (a dependent round trip)",
    fixtures=(Fixture("read_in_trip", 1), Fixture("wide_reader", 1), Fixture("a_trip_late", 0)),
)
