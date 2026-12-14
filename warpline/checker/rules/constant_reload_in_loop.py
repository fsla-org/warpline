"""constant_reload_in_loop: the loads of the kernel-parameter constant bank inside natural loops (a bound: the project declares
how many it holds).

The parameter bank (`c[0x0]`: the kernel's parameters and the launch's own constants) is the same for every trip, so a load of
it at a fixed offset (`LDC`, `LDCU`, `ULDC` of `c[0x0][imm]`) inside a loop is a value the toolkit loads again each trip
rather than hold in a register: a constant-cache round trip a trip. The toolkit does it on purpose to free a register at its
line (`examples/checker/loops/param_reload.cu`: forty floats held under a 48-register limit), so the count is a FIGURE, refused
only above a declared bound (`allow: 0` asks for none). A finding a load, sited at its address (its line where the listing gives one).

Not counted: an operand that names the bank directly (`IMAD R2, R3, c[0x0][0x0], R4`: no load), a load of another bank or at a
register offset, a load in a barrier's retry loop (`Loop.spin`), in a block a converged warp never runs (`Block.cold`) and under
`@!PT`. The shared-memory half (a ring's constants read from shared memory each trip) is not decided: whether another warp
writes the words is not in the code."""
from __future__ import annotations

import re

from ..model import Kernel
from ...manifest import Finding
from ..rule import Fixture, Rule

#: a load of the parameter bank at a fixed offset, its source the last operand (`c[0x0][0x218]`)
_PARAMETER = re.compile(r"^c\[0x0\]\[(0x[0-9a-f]+)\]$")
_LOADS = ("LDC", "LDCU", "ULDC")


def check(kernel: Kernel) -> list[Finding]:
    found = []
    for ins in kernel.instructions:
        if ins.base not in _LOADS or ins.dead or not (m := _PARAMETER.match(ins.operands.split(",")[-1].strip())):
            continue
        lp = kernel.loop_of(ins)
        if lp is None or lp.spin or kernel.block(ins.block).cold:
            continue
        found.append(Finding(f"{ins.address:#06x}", 1, f"{ins.opcode} {ins.operands} at {ins.address:#06x}: the parameter "
                                                       f"bank's {m.group(1)} loaded each trip of the loop headed at {lp.address:#06x}"))
    return found


RULE = Rule(
    name="constant_reload_in_loop",
    statement="the loads of the kernel-parameter constant bank (c[0x0][imm]) inside natural loops (a bound: the project declares how many)",
    check=check,
    refusal="a loop loads kernel parameters from the constant bank every trip, more of them than the declared bound",
    fix="free the registers that make the toolkit reload them (hold fewer values across the loop, raise the register limit), or "
        "declare the bound with its reason (a site at its line where holding it would spill)",
    fixtures=(Fixture("param_reload", 1), Fixture("param_held", 0)),
    bound=True,
)
