"""address_unfused: a 64-bit address formed in parts where one wide multiply-add would form it (a lowering figure, a finding a
region: `_lowering.by_region`).

Two signatures, each a SITE:

- a wide multiply into a pair with no addend (`IMAD.WIDE[.U32] Rd, Ra, Rb, RZ`, or `UIMAD.WIDE`) whose low word an add with a
  carry-out adds to a base (`IADD3 Rd, P0, PT, Rd, Rbase, RZ`) and whose high word the carry's add (`IMAD.X`, `IADD3.X`) completes:
  three instructions where `IMAD.WIDE.U32 Rd, Ra, Rb, Rbase` is one;
- a shift-and-add pair over a 32-bit index (`LEA Rd, P0, Ra, Rbase, s` and `LEA.HI.X Rd+1, Ra, Rbase+1, RZ, s, P0`, the index's high
  word `RZ`, or `LEA.HI.X.SX32`, a sign-extended one; `ULEA` likewise): two where `IMAD.WIDE[.U32] Rd, Ra, 1 << s, Rbase` is one.
  A pair whose 64-bit index a wide multiply with no addend made (`IMAD.WIDE.U32 R2, R2, UR6, RZ`, then `LEA R4, P5, R2, R33, 0x1`
  and `LEA.HI.X R5, R2, R35, R3, 0x1, P5`) is a site too: three instructions where `IMAD.WIDE.U32 Rd, R2, UR6 << s, Rbase` is one. A
  pair over any other 64-bit index is no site: no wide multiply takes it.

CAUSE: PTX's `mad.wide.u32 d, a, b, c`, which the assembler (13.5) does not fuse with its addend even when `c` is a 64-bit register,
64-bit values built from two 32-bit halves at each use (`mov.b64 d, {lo, hi}`), whose base is no register pair, and a wide product
shifted before its add (`mul.wide.u32 t, i, s; shl.b64 t, t, 1; add.s64 d, base, t`, an element's offset scaled after the multiply:
`examples/checker/lowering/address_wide_index.ptx`; `address_wide_scaled.ptx`, the stride in bytes made before the loop). It does fuse
`mul.wide.u32 t, a, b; add.s64 d, t, c` with `c` a 64-bit register, its multiplier a register, a uniform register or an immediate
(`examples/checker/lowering/address_parts.ptx` and `address_fused.ptx`)."""
from __future__ import annotations

import re

from ..model import Instruction, Kernel
from ...manifest import Finding
from ..rule import Fixture, Rule
from ._lowering import by_region

_REGISTER = re.compile(r"^(U?R)(\d+)$")


def _operands(ins: Instruction) -> list[str]:
    return [o.strip() for o in ins.operands.split(",")]


def _next(reg: str) -> str | None:
    m = _REGISTER.match(reg)
    return f"{m.group(1)}{int(m.group(2)) + 1}" if m else None


def _carried(body: list[Instruction], k: int, low: str, high: str) -> tuple[Instruction, Instruction] | None:
    """After the wide multiply at `body[k]` writing `low` and `high`: the add with a carry-out that reads `low` and the carry's add
    that reads `high` and the carry, before either register is written again."""
    add = None
    for ins in body[k + 1:]:
        ops = _operands(ins)
        if add is None and ins.base in ("IADD3", "UIADD3") and ".X" not in ins.opcode and low in ins.reads \
                and len(ops) > 1 and re.fullmatch(r"U?P\d", ops[1]):
            add = (ins, ops[1])
        elif add is not None and ".X" in ins.opcode and ins.base in ("IMAD", "IADD3", "UIADD3") and high in ins.reads \
                and add[1] in ops:
            return add[0], ins
        if (low in ins.writes and (add is None or ins is not add[0])) or (high in ins.writes and add is not None):
            return None
    return None


def _product(body: list[Instruction], k: int, low: str, high: str, hi: Instruction) -> Instruction | None:
    """The wide multiply with no addend whose pair is a shift-and-add's 64-bit index (`low`, `high`): the last write of `low` before
    the `LEA` at `body[k]` is `IMAD.WIDE[.U32] low, ..., RZ` and nothing between it and the `LEA.HI.X` writes `high`."""
    for j in range(k - 1, -1, -1):
        ins = body[j]
        if low in ins.writes or high in ins.writes:
            ops = _operands(ins)
            if ins.base in ("IMAD", "UIMAD") and ".WIDE" in ins.opcode and ops[0] == low and ops[-1] in ("RZ", "URZ") \
                    and _next(low) == high and not any(high in i.writes for i in body[j + 1:body.index(hi)]):
                return ins
            return None
    return None


def sites(kernel: Kernel) -> list[tuple[Instruction, str]]:
    found = []
    for block in kernel.blocks:
        body = [i for i in block.instructions if not i.dead]
        for k, ins in enumerate(body):
            ops = _operands(ins)
            if ins.base in ("IMAD", "UIMAD") and ".WIDE" in ins.opcode and ops[-1] in ("RZ", "URZ") and (high := _next(ops[0])):
                if pair := _carried(body, k, ops[0], high):
                    found.append((ins, f"{ins.opcode} {ins.operands} at {ins.address:#06x}, its product added to a base by "
                                       f"{pair[0].opcode} at {pair[0].address:#06x} and {pair[1].opcode} at {pair[1].address:#06x}"))
            elif ins.base in ("LEA", "ULEA") and ".HI" not in ins.opcode and len(ops) > 1 and re.fullmatch(r"U?P\d", ops[1]):
                hi = next((i for i in body[k + 1:] if i.base == ins.base and ".HI.X" in i.opcode and ops[1] in _operands(i)), None)
                if hi is None:
                    continue
                his = _operands(hi)
                if ".SX32" in hi.opcode or (len(his) > 3 and his[3] in ("RZ", "URZ")):
                    found.append((ins, f"{ins.opcode} at {ins.address:#06x} and {hi.opcode} {hi.operands} at {hi.address:#06x} "
                                       f"over the 32-bit index {ops[2]}"))
                elif len(his) > 3 and (wide := _product(body, k, ops[2], his[3], hi)) is not None:
                    found.append((ins, f"{ins.opcode} at {ins.address:#06x} and {hi.opcode} {hi.operands} at {hi.address:#06x} "
                                       f"over the product of {wide.opcode} {wide.operands} at {wide.address:#06x}"))
    return found


def check(kernel: Kernel) -> list[Finding]:
    return by_region(kernel, sites(kernel), "64-bit address(es) formed in parts")


RULE = Rule(
    name="address_unfused",
    statement="a 64-bit address formed in parts (IMAD.WIDE with no addend then a carry add, or LEA and LEA.HI.X over a 32-bit "
              "index or over such a wide product) where one IMAD.WIDE with the base as its addend would form it, a figure a region",
    check=check,
    refusal="the region forms 64-bit addresses in two or three instructions each, more of them than the declared bound",
    fix="keep each 64-bit quantity (a base, a cursor, a formed address) in one 64-bit PTX register (`.reg .b64`) and form an address "
        "as `mul.wide.u32 t, i, stride; add.s64 a, t, base`, which the assembler fuses into one IMAD.WIDE.U32 with the base as its "
        "addend, the stride in bytes (`shl.b32 s2, s, 1` once, not `shl.b64` of each product); never `mad.wide.u32` (not fused), "
        "and never a 64-bit value packed from two 32-bit halves at its use",
    fixtures=(Fixture("address_parts", 3), Fixture("address_wide_index", 2), Fixture("address_fused", 0),
              Fixture("address_wide_scaled", 0)),
    bound=True,
)
