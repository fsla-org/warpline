"""reduction_ftz: float reductions that flush subnormal values to zero (a lowering figure, a finding a region: `_lowering.by_region`).

A SITE is a reduction or an atomic of 32-bit floats into memory with `.FTZ` (`REDG.E.ADD.F32.FTZ.RN.STRONG.GPU`,
`REDG.E.ADD.F32x2.FTZ...`, `ATOMG.E.ADD.F32.FTZ...`; `RED`, `ATOM`, `ATOMS` likewise): a subnormal addend, or a subnormal sum, becomes
zero, where the arithmetic before it kept it (an `FMUL` without `.FTZ`).

CAUSE: PTX's `red.add.f32` (and `.v2.f32`; `atom.add.f32`, `ATOMG...F32.FTZ`) flushes subnormals unless it says `.noftz`, unlike `add.f32` and
`mul.f32`, which keep them unless they say `.ftz` (`examples/checker/lowering/scale_pairs.ptx`: four `red.global.add.v2.f32`, each
`REDG.E.ADD.F32x2.FTZ`). `.noftz` needs PTX ISA 9.4 (`scale_packed.ptx`, `scale_rows.ptx`: no `.FTZ`)."""
from __future__ import annotations

from ..model import Kernel
from ...manifest import Finding
from ..rule import Fixture, Rule
from ._lowering import by_region

#: the reductions and atomics into memory
_INTO_MEMORY = ("RED", "REDG", "ATOM", "ATOMG", "ATOMS")


def check(kernel: Kernel) -> list[Finding]:
    found = [(i, f"{i.opcode} at {i.address:#06x}") for i in kernel.instructions
             if i.base in _INTO_MEMORY and not i.dead and {"F32", "F32x2"} & set(i.opcode.split(".")) and "FTZ" in i.opcode.split(".")]
    return by_region(kernel, found, "float reduction(s) that flush subnormals to zero (.FTZ)")


RULE = Rule(
    name="reduction_ftz",
    statement="a 32-bit float reduction or atomic into memory (REDG/RED/ATOMG ...F32, F32x2) with .FTZ: subnormals flushed to zero, "
              "a figure a region",
    check=check,
    refusal="the region adds floats with reductions that flush subnormals to zero, more of them than the declared bound",
    fix="write the reduction `.noftz` (`red.global.add.noftz.f32`, `red.global.add.noftz.v2.f32`, `atom.global.add.noftz.f32`, PTX ISA 9.4), which keeps "
        "subnormals as the arithmetic before it does",
    fixtures=(Fixture("scale_pairs", 4), Fixture("scale_rows", 0), Fixture("scale_packed", 0)),
    bound=True,
)
