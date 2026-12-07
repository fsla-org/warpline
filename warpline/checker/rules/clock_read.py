"""clock_read: a kernel's reads of the SM's cycle counter and of the global timer.

A shipped kernel reads no clock: a read of `SR_CLOCKLO`/`SR_CLOCKHI` (the SM's cycle counter) or of
`SR_GLOBALTIMERLO`/`SR_GLOBALTIMERHI` (the global timer) is a stamp left in a production build, or an instrument nobody
declared. So the count is refused where undeclared, and a build that is meant to read them (a stamped variant, a clock
instrument) declares it. A finding a clock, its `where` the clock's name: a declaration sited `at` one allows that clock alone,
and under `"strict": true` a stamped kernel declared to read both is refused when it reads only one, or neither."""
from __future__ import annotations

from ..model import Kernel
from ...manifest import Finding
from ..rule import Fixture, Rule

#: the clocks, by the special registers a read names: `where`, then the registers
CLOCKS = (
    ("cycle counter", ("SR_CLOCKLO", "SR_CLOCKHI")),
    ("global timer", ("SR_GLOBALTIMERLO", "SR_GLOBALTIMERHI")),
)


def check(kernel: Kernel) -> list[Finding]:
    found = []
    for where, registers in CLOCKS:
        reads = [ins for ins in kernel.instructions if not ins.dead and any(r in ins.operands for r in registers)]
        if reads:
            first = reads[0]
            found.append(Finding(where, len(reads), f"{len(reads)} read(s) of the {where}, the first {first.opcode} at "
                                 f"{first.address:#06x}"))
    return found


RULE = Rule(
    name="clock_read",
    statement="a read of the SM's cycle counter or of the global timer",
    check=check,
    refusal="the kernel reads a clock: a stamp left in a build that ships, or an instrument nobody declared",
    fix="compile the stamps out of this build (the stamp switch off), or declare the reads with their reason (a stamped "
        "variant's kernel, a clock instrument), sited `at` the clock",
    fixtures=(Fixture("stamped", 3), Fixture("cycle_only", 1), Fixture("quiet", 0)),
)
