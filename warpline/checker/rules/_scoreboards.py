"""THE SCOREBOARD FIGURES' COMMON PART (docs/guides/writing-a-rule.md#the-scoreboard-flow): which of the warp's scoreboard barriers
are outstanding before each instruction, read from the listing's encoding words (`Kernel.controls`), what each outstanding setter is
to a waiter, and which instructions are variable-latency loads (`loads`).

A variable-latency instruction (a load, a shuffle, a special register's read) SETS one of the warp's six scoreboard barriers (`SB0`..
`SB5`) for its result, the control bits' `wr`, and one for the read of its source operands, `rd` (a store's data, a load's address:
released once the operands are read, a few cycles); the first instruction that needs either WAITS on that barrier (the wait mask),
until every instruction that set it has completed. A barrier is a counter, so a wait drains every outstanding setter, wanted or not.

THE FLOW (`walk`): a forward flow over the graph (the back edges carried) of the outstanding setters, each `("out", barrier, address,
kind)`, kind `wr` or `rd`; a wait on a barrier clears its setters. Two relations ride with them: `("after", barrier, earlier, later)`,
a result setter issued while an earlier setter of the same barrier was outstanding, and `("carried", barrier, address, header)`, a
setter inside a loop still outstanding at the loop's header: it was issued in the previous trip and came round the back edge.

WHAT A WAITER NEEDS of a setter (`needs`): of a result setter (`wr`), a register the setter writes that the waiter reads or writes (a
read after write, or a write after write); of an operand setter (`rd`), a register the setter reads that the waiter writes (a write
after read). A tensor-memory access's registers are a run (`LDTM.x8 R4` writes R4..R11, `LDTM.16dp256bit.x8` 32 registers, `STTM`'s
data alike; `tensor_run`), which the operands do not say."""
from __future__ import annotations

import re
from collections.abc import Iterator

from .. import flow
from ..model import Instruction, Kernel

#: the warp's scoreboard barriers (a control field of 7 is none)
BARRIERS = 6
#: a tensor-memory access's shape of 16 data paths, its bits a column (`LDTM.16dp256bit.x8`)
_DATA_PATHS = re.compile(r"^16dp(\d+)bit$")
_COLUMNS = re.compile(r"^x(\d+)$")
_RUN = re.compile(r"^(U?R)(\d+)$")


def tensor_run(ins: Instruction, registers: frozenset[str]) -> frozenset[str]:
    """A tensor-memory access's registers as the run its shape reaches: `.xN` columns of a 32-bit lane (`32x32b`, no shape named) one
    register each, of `16dpNbit` N/64 each; the first register of the run is the operand's. Any other instruction's are unchanged."""
    if ins.base not in ("LDTM", "STTM") or len(registers) != 1:
        return registers
    mods = ins.opcode.split(".")[1:]
    columns = next((int(m.group(1)) for x in mods if (m := _COLUMNS.match(x))), 1)
    each = next((int(m.group(1)) // 64 for x in mods if (m := _DATA_PATHS.match(x))), 1)
    (first,) = registers
    if (m := _RUN.match(first)) is None:
        return registers
    return frozenset(f"{m.group(1)}{int(m.group(2)) + j}" for j in range(columns * each))


def registers(kernel: Kernel, ins: Instruction) -> tuple[frozenset[str], frozenset[str]]:
    """What an instruction reads and writes (`Kernel.registers_of`), a tensor-memory access's data a run (`tensor_run`) where the kernel
    has no life-range marks for it."""
    reads, writes = kernel.registers_of(ins)
    if ins.address in kernel.marks:
        return reads, writes
    if ins.base == "LDTM":
        writes = tensor_run(ins, writes)
    elif ins.base == "STTM":
        data = frozenset(r for r in reads if r.startswith("R"))
        reads = (reads - data) | tensor_run(ins, data)
    return reads, writes


def waited(kernel: Kernel, ins: Instruction) -> list[int]:
    """The barriers an instruction waits on, from its control bits; none where the listing has no encoding words."""
    c = kernel.controls.get(ins.address)
    return [k for k in range(BARRIERS) if c is not None and c["wait"] >> k & 1]


def _step(kernel: Kernel, headers: dict, at: dict[int, Instruction]):
    def step(state: frozenset, ins: Instruction) -> frozenset:
        c = kernel.controls.get(ins.address)
        if ins.dead or c is None:
            return state
        state = carried(headers, at, state, ins)
        gone = set(waited(kernel, ins))
        if gone:
            state = frozenset(f for f in state if f[1] not in gone)
        for kind in ("wr", "rd"):
            k = c[kind]
            if k < BARRIERS:
                later = {("after", k, f[2], ins.address) for f in state if f[0] == "out" and f[1] == k} if kind == "wr" else set()
                state = state | later | {("out", k, ins.address, kind)}
        return state
    return step


def carried(headers: dict, at: dict[int, Instruction], state: frozenset, ins: Instruction) -> frozenset:
    """The state with each setter inside the loop headed at `ins` (if one is) marked as carried round its back edge."""
    lp = headers.get(ins.address)
    if lp is None:
        return state
    return state | {("carried", f[1], f[2], lp.address) for f in state if f[0] == "out" and at[f[2]].block in lp.blocks}


def walk(kernel: Kernel) -> Iterator[tuple[frozenset, Instruction]]:
    """Each live instruction of a listing with encoding words and the barriers' state just before it (the module's docstring), the
    marks of a loop's header applied at its first instruction; nothing where the listing has none."""
    if not kernel.controls:
        return
    headers = {lp.address: lp for lp in kernel.loops}
    at = {i.address: i for i in kernel.instructions}
    for state, ins in flow.walk(kernel, _step(kernel, headers, at)):
        if not ins.dead and ins.address in kernel.controls:
            yield carried(headers, at, state, ins), ins


def outstanding(state: frozenset, k: int) -> list[tuple[int, str]]:
    """The setters of barrier `k` outstanding in `state`, `(address, kind)` in address order."""
    return sorted((f[2], f[3]) for f in state if f[0] == "out" and f[1] == k)


def needs(kernel: Kernel, at: dict[int, Instruction], waiter: Instruction, setter: int, kind: str) -> frozenset[str]:
    """The registers by which `waiter` needs the setter at `setter` of kind `kind` (the module's docstring); empty where it needs none."""
    reads, writes = registers(kernel, waiter)
    s_reads, s_writes = registers(kernel, at[setter])
    return s_writes & (reads | writes) if kind == "wr" else s_reads & writes


def register_order(name: str) -> tuple[str, int]:
    """A register's place in a list a person reads: by kind, then number (`R4` before `R12`)."""
    kind = name.rstrip("0123456789")
    return kind, int(name[len(kind):])


def named(at: dict[int, Instruction], addresses) -> str:
    """Instructions as a finding names them: `LDG.E at 0x0070, LDG.E at 0x0080`."""
    return ", ".join(f"{at[a].opcode} at {a:#06x}" for a in addresses)


def loads(kernel: Kernel) -> frozenset[int]:
    """The addresses of the variable-latency loads: the memory accesses of kind load whose result sets a barrier."""
    return frozenset(a.instruction.address for a in kernel.accesses if a.kind == "load"
                     and kernel.controls.get(a.instruction.address, {}).get("wr", BARRIERS) < BARRIERS)
