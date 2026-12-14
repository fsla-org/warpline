"""shared_window_in_loop: a read of the CTA's shared-memory window (`S2R`/`S2UR` of `SR_CgaCtaId`, `SR_SWINHI` or `SR_SWINLO`)
inside a natural loop.

The window is where the CTA's shared memory sits in the generic address space: a generic pointer to shared memory is formed
from it (`cvta.shared`, `&buf[i]` handed to code that takes a generic pointer) and a generic pointer's difference with a shared
array subtracts it. It is constant for the CTA, so a read of it in a loop is the toolkit re-forming it each trip, a special
register read and the address arithmetic behind it, where holding the value (or the 32-bit shared address made from it) in a
register once before the loop would serve. The toolkit does so when it has no register to hold it in (under pressure it remakes
a value whose source it can read again rather than keep it). Each read is a finding at its address.

Not counted: a read in a barrier's retry loop (a loop that holds the barrier's try-wait and nothing but its retry and the
barrier address's forming: `Loop.spin`, or that with the window's reads and the moves and `LEA`s that form the address), in a
block a converged warp never runs (`Block.cold`), and under `@!PT` (dead code).

A COUNT on `sm_90a`, a FIGURE on `sm_100a` (`figure_on`: the binary's architecture chooses). On Hopper the toolkit holds the window
and the rule's evidence is a measured trip (289 -> 276 us), so a re-form is refused. On Blackwell the re-form is the toolkit's
normal output (a barrier's or a tile's 32-bit shared address, `SR_CgaCtaId` and a `LEA`, in 131 of 443 probe kernels) and its cost
is unmeasured, so it is reported and refused only above a declared bound. A measurement of the re-form's cost on a B200 reopens
this."""
from __future__ import annotations

from ..model import Instruction, Kernel, Loop
from ...manifest import Finding
from ..rule import Fixture, Rule

#: the special registers that place the CTA's shared memory in the generic address space
WINDOW = ("SR_CgaCtaId", "SR_SWINHI", "SR_SWINLO")
#: what a barrier's retry may hold beside its own opcodes (`isa.Isa.spin`) when it forms the barrier's address in the loop
_FORMING = ("S2R", "S2UR", "LEA", "ULEA", "MOV", "UMOV", "R2UR")


def window_read(ins: Instruction) -> str | None:
    """The window's special register an instruction reads (`S2R R3, SR_SWINHI` -> `SR_SWINHI`), else None."""
    if ins.base not in ("S2R", "S2UR"):
        return None
    source = ins.operands.split(",")[-1].strip()
    return source if source in WINDOW else None


def _retry(kernel: Kernel, lp: Loop) -> bool:
    """A barrier's retry: `Loop.spin`, or a loop that holds the try-wait and, beside the retry's own opcodes, only the reads and
    moves that form the barrier's address."""
    if lp.spin:
        return True
    body = [i for b in lp.blocks for i in kernel.block(b).instructions if not i.dead]
    return (any(i.isa.trywait is not None and i.opcode == i.isa.trywait for i in body)
            and all(i.opcode in i.isa.spin or i.base in _FORMING for i in body))


def check(kernel: Kernel) -> list[Finding]:
    found = []
    for ins in kernel.instructions:
        reg = window_read(ins)
        if reg is None or ins.dead:
            continue
        block = kernel.block(ins.block)
        lp = kernel.loop_of(ins)
        if lp is None or block.cold or _retry(kernel, lp):
            continue
        found.append(Finding(f"{ins.address:#06x}", 1, f"{ins.opcode} {ins.operands} at {ins.address:#06x} in the loop headed at "
                                                       f"{lp.address:#06x}: the CTA's shared window read each trip"))
    return found


RULE = Rule(
    name="shared_window_in_loop",
    statement="a read of the CTA's shared-memory window (S2R/S2UR of SR_CgaCtaId, SR_SWINHI, SR_SWINLO) inside a natural loop",
    check=check,
    refusal="the loop re-forms the CTA's shared-memory window each trip (a generic-to-shared conversion or a generic pointer's "
            "subtraction): a special register read and its address arithmetic a trip, for a value constant for the CTA",
    fix="hold the 32-bit shared address (`__cvta_generic_to_shared` once, before the loop) or the window's base in a register, "
        "and form each trip's address from it; where holding it would spill, declare the site at its line with that reason",
    fixtures=(Fixture("window_in_loop", 2), Fixture("window_in_loop_sm100a", 2), Fixture("window_hoisted", 0), Fixture("retry", 0),
              Fixture("cold", 0)),
    figure_on=("sm_100",),
)
