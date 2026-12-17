"""paired_scale: two-word float reductions whose two words are each scaled by one scalar multiply by the same factor, where one packed
multiply would scale the pair (a lowering figure, a finding a region: `_lowering.by_region`).

A SITE is a reduction of a float pair (`REDG.E.ADD.F32x2`, `RED` likewise) whose two data registers (`R8` and `R9` for `..., R8`) are
each made by one scalar multiply (`FMUL`, the only definition that reaches the reduction) and the two multiplies share a factor (the
same register with the same definition reaching both, or the same constant): `FMUL R8, R12, R8; FMUL R9, R12, R9` then
`REDG.E.ADD.F32x2 [...], R8`, two multiplies where one `FMUL2 R8, R8.F32x2.HI_LO, R12.F32` serves. Not a site: two words scaled by two
factors (an x and a y row's), a word no multiply made, a scalar reduction, a packed multiply.

CAUSE: each word scaled by its own scalar `mul.rn.f32` (`a * s` in C++), which the assembler does not pair even when both feed one
two-word reduction (`examples/checker/lowering/scale_pairs.ptx`: four pairs, eight `FMUL`s; `scale_rows.ptx`: two factors, quiet).
FIX: the pair scaled by one `mul.rn.f32x2` of the pair and the factor twice (`scale_packed.ptx`: four `FMUL2`s)."""
from __future__ import annotations

import re

from ..model import Instruction, Kernel
from ...manifest import Finding
from ..rule import Fixture, Rule
from ._lowering import by_region, reaching

_REGISTER = re.compile(r"^R(\d+)$")


def _sources(ins: Instruction) -> list[str]:
    return [o.strip().split(".")[0] if o.strip().startswith(("R", "UR")) else o.strip() for o in ins.operands.split(",")[1:]]


def sites(kernel: Kernel) -> list[tuple[Instruction, str]]:
    at = {i.address: i for i in kernel.instructions}
    before = None
    found = []
    for ins in kernel.instructions:
        if ins.base not in ("RED", "REDG") or ins.dead or ".F32x2" not in ins.opcode:
            continue
        m = _REGISTER.match(ins.operands.split(",")[-1].strip())
        if m is None:
            continue
        before = before or reaching(kernel)
        pair = (f"R{m.group(1)}", f"R{int(m.group(1)) + 1}")
        defs = [before(ins).get(r, frozenset()) for r in pair]
        if any(len(d) != 1 for d in defs):
            continue
        made = [at[next(iter(d))] for d in defs]
        if any(i.base != "FMUL" or i.predicate not in ("", "@PT") for i in made) or made[0] is made[1]:
            continue
        shared = []
        for f in set(_sources(made[0])) & set(_sources(made[1])):
            same = not f.startswith(("R", "UR")) or f in ("RZ", "URZ") or \
                before(made[0]).get(f, frozenset()) == before(made[1]).get(f, frozenset())
            if same:
                shared.append(f)
        if not shared:
            continue
        found.append((ins, f"{ins.opcode} at {ins.address:#06x} adds {pair[0]} and {pair[1]}, made by {made[0].opcode} at "
                           f"{made[0].address:#06x} and {made[1].opcode} at {made[1].address:#06x}, both by {sorted(shared)[0]}"))
    return found


def check(kernel: Kernel) -> list[Finding]:
    return by_region(kernel, sites(kernel), "float pair(s) scaled by two scalar multiplies of one factor")


RULE = Rule(
    name="paired_scale",
    statement="a two-word float reduction (REDG ...F32x2) whose two words are each made by a scalar FMUL by the same factor, where one "
              "packed multiply (FMUL2) would scale the pair, a figure a region",
    check=check,
    refusal="the region scales float pairs with two scalar multiplies each, more of them than the declared bound",
    fix="scale the pair with one packed multiply, `mov.b64 v, {x, y}; mov.b64 f, {s, s}; mul.rn.f32x2 v, v, f`, and add it with "
        "the two-word reduction (`red.global.add.noftz.v2.f32`); a C++ `a * s` a word is two scalar multiplies",
    fixtures=(Fixture("scale_pairs", 4), Fixture("scale_rows", 0), Fixture("scale_packed", 0)),
    bound=True,
)
