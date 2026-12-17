"""A KERNEL'S MBARRIERS, read from its compiled code: each shared-memory barrier the kernel initializes, the count it is initialized
with and the instructions that arrive on it (the manifest's `kernel/mbarriers` figures, docs/specs/checker/manifest.md#a-kernels-figures).

A barrier is named by its SHARED ADDRESS, the address in the CTA's shared window an instruction names it by (`[UR8+0x8]`, `UR8` made
by `ULEA UR8, UR_cta, UR4, 0x18` from the window's read, `S2UR SR_CgaCtaId`, and `UMOV UR4, 0x400`: the address 0x408, the window's
first 1 KB the toolkit's own, so a kernel's first shared byte is at 0x400 on `sm_90` and `sm_100`). An address the code forms from
anything but constants and the window (a per-thread address, a pointer loaded from memory) names no barrier here.

AN INITIALIZATION (`mbarrier.init.shared.b64 [a], c`) is a 64-bit store of the barrier's first state: `SYNCS.EXCH.64 URZ, [a], URk`
(or `STS.64 [a], Rk`), the low word `(0x100000 - c) << 1` and the high word `(0x100000 - c) << 11` (the toolkit's 13.5 form: `UMOV
UR4, 0x1; UIADD3 UR4, UPT, UPT, -UR4, 0x100000, URZ; USHF.L.U32 UR5, UR4, 0xb, URZ; USHF.L.U32 UR4, UR4, 0x1, URZ`), so the count is
`0x100000 - (low >> 1)` where the low word is a constant the code computes. AN ARRIVAL is an instruction that arrives on the barrier's
address: `SYNCS.ARRIVE...` (`mbarrier.arrive`), `UTCBAR` (`tcgen05.commit`'s arrive), `ARRIVES.LDGSTSBAR` (`cp.async.mbarrier.arrive`).

What the code cannot say is how many threads or warps reach each arrival in a phase (a role's warps, a loop's trips): a kernel
declares that (`exactly` its arrivals at `kernel/mbarriers/<address>/count`), and the figure holds the initialized count to it."""
from __future__ import annotations

import re

from .flow import reaching_before
from .model import Instruction, Kernel

#: the special register that places the CTA's shared memory in the generic address space
_WINDOW = "SR_CgaCtaId"
#: what arrives on a barrier: its opcode's prefix
ARRIVALS = ("SYNCS.ARRIVE", "UTCBAR", "ARRIVES.LDGSTSBAR")
_ADDRESS = re.compile(r"\[\s*(U?R\d+|URZ|RZ)?\s*(?:\+\s*URZ\s*)?(?:\+?\s*(-?0x[0-9a-f]+))?\s*\]")
_IMMEDIATE = re.compile(r"^-?0x[0-9a-f]+$")
#: the low word of a barrier's first state holds the pending count as `0x100000 - count`, shifted by one
_STATE = 0x100000

#: the most blocks of straight-line code a register's definition is looked for in, back from its use
_STRAIGHT = 4
#: a value the evaluator knows: (the window's base taken, a constant), None where it is not known
Value = tuple[bool, int] | None


class _Values:
    """Constants and window offsets the code computes (`UMOV`, `MOV`, `IMAD.MOV`, `UIADD3`, `IADD3`, `USHF.L`, `SHF.L`, `ULEA`, `LEA`,
    the window's read), each register's value at an instruction from the definition that reaches it: the last write before it in the
    straight-line code that falls into it (its block, then each block that is the only predecessor of the one after it), guarded or not (an initialization's chain is guarded as it is: `@!UP1 UIADD3 ...` before `@!UP2 SYNCS.EXCH.64`, the two
    guards the votes of one predicate), else the one definition the flow says reaches it."""

    def __init__(self, kernel: Kernel):
        self.kernel = kernel
        self.at = {i.address: i for i in kernel.instructions}
        self.before = reaching_before(kernel)
        self.predecessors: dict[str, list[str]] = {}
        for b in kernel.blocks:
            for nxt in b.successors:
                self.predecessors.setdefault(nxt, []).append(b.id)

    def _definition(self, register: str, user: Instruction) -> Instruction | None:
        block = self.kernel.block(user.block)
        code = block.instructions[:block.instructions.index(user)]
        for _ in range(_STRAIGHT):
            for ins in reversed(code):
                if not ins.dead and register in ins.writes:
                    return ins
            before = self.predecessors.get(block.id, [])
            if len(before) != 1:
                break
            block = self.kernel.block(before[0])
            code = block.instructions
        defs = self.before(user).get(register, frozenset())
        return self.at[next(iter(defs))] if len(defs) == 1 else None

    def operand(self, text: str, user: Instruction, depth: int = 0) -> Value:
        text = text.strip().split(".reuse")[0]
        negate = text.startswith("-")
        text = text.lstrip("-")
        if text in ("RZ", "URZ"):
            return (False, 0)
        if _IMMEDIATE.match(text):
            value = int(text, 16)
            return (False, -value if negate else value)
        if not re.match(r"^U?R\d+$", text) or depth > 12:
            return None
        made = self._definition(text, user)
        found = self.of(made, depth + 1) if made is not None else None
        if found is None or (negate and found[0]):
            return None
        return (found[0], -found[1]) if negate else found

    def of(self, ins: Instruction, depth: int = 0) -> Value:
        """The value an instruction writes into its (first) destination, where it is a constant or a window offset."""
        ops = [o.strip() for o in ins.operands.split(",")]
        base = ins.base
        if base in ("S2UR", "S2R") and ops[-1] == _WINDOW:
            return (True, 0)
        if base in ("UMOV", "MOV") and len(ops) == 2:
            return self.operand(ops[1], ins, depth)
        if base == "IMAD" and "MOV" in ins.opcode.split("."):
            return self.operand(ops[-1], ins, depth)
        if base in ("UIADD3", "IADD3") and ".X" not in ins.opcode:
            terms = [o for o in ops[1:] if not re.match(r"^!?U?P(T|\d+)$", o)]
            values = [self.operand(o, ins, depth) for o in terms]
            if any(v is None for v in values) or sum(v[0] for v in values) > 1:
                return None
            return (any(v[0] for v in values), sum(v[1] for v in values) & 0xFFFFFFFF)
        if base in ("USHF", "SHF") and ".L" in ins.opcode and len(ops) >= 3:
            value, shift = self.operand(ops[1], ins, depth), self.operand(ops[2], ins, depth)
            if value is None or shift is None or value[0] or shift[0]:
                return None
            return (False, (value[1] << shift[1]) & 0xFFFFFFFF)
        if base in ("ULEA", "LEA") and ".HI" not in ins.opcode and len(ops) == 4:
            index, added, shift = (self.operand(o, ins, depth) for o in ops[1:])
            if index is None or added is None or shift is None or shift[0] or added[0]:
                return None
            if index[0]:
                return (True, added[1]) if index[1] == 0 else None
            return (False, ((index[1] << shift[1]) + added[1]) & 0xFFFFFFFF)
        return None

    def address(self, ins: Instruction) -> int | None:
        """The shared address an instruction names (`[UR8+0x8]`), where its base is the window plus a constant."""
        operand = ins.address_operand
        if operand is None:
            m = re.search(r"\[[^\]]*\]", ins.operands)
            operand = m.group(0) if m else None
        if operand is None or "][" in ins.operands:
            return None
        m = _ADDRESS.fullmatch(operand.replace(" ", "")) or _ADDRESS.fullmatch(operand)
        if m is None or m.group(1) in (None, "RZ", "URZ"):
            return None
        base = self.operand(m.group(1), ins)
        if base is None or not base[0]:
            return None
        return base[1] + (int(m.group(2), 16) if m.group(2) else 0)


def _count(values: _Values, ins: Instruction) -> int | None:
    """The count an initialization stores, from its data's low and high words; None where they are no barrier's first state."""
    ops = [o.strip() for o in ins.operands.split(",")]
    data = ops[-1]
    m = re.match(r"^(U?R)(\d+)$", data)
    if m is None:
        return None
    low = values.operand(data, ins)
    high = values.operand(f"{m.group(1)}{int(m.group(2)) + 1}", ins)
    if low is None or high is None or low[0] or high[0] or low[1] & 1:
        return None
    pending = low[1] >> 1
    if (pending << 11) & 0xFFFFFFFF != high[1] or not 0 < _STATE - pending <= _STATE:
        return None
    return _STATE - pending


def barriers(kernel: Kernel) -> dict[str, dict[str, int]]:
    """Each barrier the kernel initializes, by its shared address (`0x408`): `count`, the count its first initialization stores,
    `inits`, its initializations, and `arrive_sites`, the instructions that arrive on it. A kernel that initializes none has none."""
    values = _Values(kernel)
    found: dict[int, dict[str, int]] = {}
    for ins in kernel.instructions:
        if ins.dead:
            continue
        if (ins.opcode.startswith("SYNCS.EXCH.64") or ins.opcode == "STS.64") and (where := values.address(ins)) is not None:
            count = _count(values, ins)
            if count is None:
                continue
            entry = found.setdefault(where, {"count": count, "inits": 0, "arrive_sites": 0})
            entry["inits"] += 1
    for ins in kernel.instructions:
        if not ins.dead and ins.opcode.startswith(ARRIVALS) and (where := values.address(ins)) in found:
            found[where]["arrive_sites"] += 1
    return {f"{where:#x}": dict(sorted(entry.items())) for where, entry in sorted(found.items())}
