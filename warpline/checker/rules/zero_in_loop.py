"""zero_in_loop: a register zeroed in a loop and overwritten on every feasible path before it is read (a lowering figure, a finding a
region: `_lowering.by_region`).

A ZERO is an unpredicated `CS2R Rd, SRZ` (a pair zeroed: `Rd` and `Rd+1`; `CS2R.32` one), or a move of zero (`IMAD.MOV.U32 Rd, RZ,
RZ, RZ`, `MOV Rd, RZ`, `UMOV URd, URZ`, `IMAD.U32 Rd, RZ, RZ, URZ`) in a loop (no barrier's retry; a block a converged warp runs). It
is a SITE where no FEASIBLE path from it reads one of its registers before an unpredicated write of that register: the zero is work no
path needs. A path is feasible when every predicate it tests takes one value along it: a predicate a compare made (`ISETP`,
`UISETP`, ..., unpredicated) is named by the compare and its operands, and two tests of predicates the same compare of the same
values made (no write of an operand between) agree. So a zero reached past `BRA.U !UP0` (taken: `UP0` false) and read only past a
later `BRA.U UP0` that the same `UISETP.GT.U32.AND UP0, UPT, UR18, UR19, UPT` made, `UR18` and `UR19` unchanged, is read on no
feasible path; a predicated write (`@!P0 LDG R8`) kills on the paths where its guard holds, and a predicated exit (`@P0 EXIT`) ends the
paths where it holds. A test of any other predicate (a vote, a predicate a register several definitions reach) may go either way.
The search is bounded (`_STATES`); a zero it cannot settle is no site.

CAUSE: a value cleared before a branch that fills it (`T next{}; if (!last) next = fetch();`) and read only after a later test of the
same condition (`if (!last) current = next;`): the assembler (13.5) does not see that the two branches test one value, so the zeroes
stay on the path that fetches (`examples/checker/lowering/zero_before_fetch.ptx`). FIX: no zero where every path that reads the value
writes it first (`T next;`, filled in the branch that reads it), or the fetch and its use under one test. A partial fetch, each
lane's own test, reads the zeroes the lanes that do not load keep: no site (`zero_needed.ptx`)."""
from __future__ import annotations

import re

from ..model import Instruction, Kernel, predicate_defs, predicate_uses
from ...manifest import Finding
from ..rule import Fixture, Rule
from ._lowering import by_region

#: the most states one zero's search visits before it gives up (the zero is then no site)
_STATES = 4000
_GUARD = re.compile(r"^@(!?)(U?P\d+)$")
_OPERAND_GUARD = re.compile(r"^(!?)(U?P\d+)$")


def zeroed(ins: Instruction) -> frozenset[str]:
    """The registers a zero writes (none for any other instruction)."""
    if ins.dead or ins.predicate not in ("", "@PT", "@UPT"):
        return frozenset()
    ops = [o.strip() for o in ins.operands.split(",")]
    if ins.base == "CS2R" and ops[-1:] == ["SRZ"]:
        m = re.match(r"^R(\d+)$", ops[0])
        if not m:
            return frozenset()
        return frozenset({ops[0]} if ".32" in ins.opcode else {ops[0], f"R{int(m.group(1)) + 1}"})
    zero = ("RZ", "URZ", "0x0")
    if ins.base in ("MOV", "UMOV") and len(ops) == 2 and ops[1] in zero:
        return frozenset({ops[0]}) if ops[0] not in zero else frozenset()
    if ins.base == "IMAD" and not {"WIDE", "HI", "X"} & set(ins.opcode.split(".")[1:]) and len(ops) == 4 \
            and ops[1] == ops[2] == "RZ" and ops[3] in zero and ops[0] not in zero:
        return frozenset({ops[0]})
    return frozenset()


def _signature(kernel: Kernel, ins: Instruction) -> tuple[str, frozenset[str]] | None:
    """A compare's name (its opcode and operands, its destinations blanked) and what it reads, where it is an unpredicated compare
    that writes one predicate; None otherwise."""
    defs = predicate_defs(ins)
    if not ins.base.endswith("SETP") or ins.predicate not in ("", "@PT", "@UPT") or len(defs) != 1:
        return None
    ops = [o.strip().replace(".reuse", "") for o in ins.operands.split(",")]
    text = f"{ins.opcode} " + ", ".join("_" if o in defs else o for o in ops)
    return text, frozenset(kernel.registers_of(ins)[0]) | predicate_uses(ins)


class _Path:
    """One path's knowledge: `named`, predicate -> the compare that made it (its signature: text and what it reads); `known`, a
    compare's text -> (its value, what it reads). A write of what a compare read forgets it."""
    __slots__ = ("named", "known")

    def __init__(self, named: dict, known: dict):
        self.named, self.known = named, known

    def key(self) -> tuple[frozenset, frozenset]:
        return (frozenset(self.named.items()), frozenset(self.known.items()))

    def value(self, token: str) -> bool | None:
        sig = self.named.get(token)
        return self.known[sig[0]][0] if sig and sig[0] in self.known else None

    def given(self, token: str, value: bool) -> "_Path":
        sig = self.named[token]
        return _Path(self.named, {**self.known, sig[0]: (value, sig[1])})

    def after(self, code: "_Code", ins: Instruction) -> "_Path":
        """The knowledge after an instruction runs: a write of an operand forgets every compare that read it, a compare names its
        predicate, any other write of a predicate forgets its name."""
        written, made = code.written[ins.address], code.signature[ins.address]
        if not written:
            return self
        named = {p: s for p, s in self.named.items() if p not in written and not (s[1] & written)}
        known = {t: v for t, v in self.known.items() if not (v[1] & written)}
        if made is not None:
            named[made[0]] = made[1]
        return _Path(named, known)


class _Code:
    """What the search reads of each instruction and block, made once a kernel: its registers read and written, what it writes with
    its predicates, its guard and the compare it is (the predicate it names and its signature); each block's instructions, its
    successors, the block laid out after it and the block a branch's target starts."""

    def __init__(self, kernel: Kernel):
        self.reads, self.writes, self.written, self.guard, self.signature = {}, {}, {}, {}, {}
        for ins in kernel.instructions:
            reads, writes = kernel.registers_of(ins)
            self.reads[ins.address], self.writes[ins.address] = reads, writes
            self.written[ins.address] = frozenset(writes) | predicate_defs(ins)
            self.guard[ins.address] = _guard(ins)
            sig = _signature(kernel, ins)
            self.signature[ins.address] = (next(iter(predicate_defs(ins))), sig) if sig is not None else None
        self.blocks = {b.id: b for b in kernel.blocks}
        self.following = {a.id: b.id for a, b in zip(kernel.blocks, kernel.blocks[1:])}
        self.by_start = {b.start: b.id for b in kernel.blocks}


def _guard(ins: Instruction) -> tuple[str, bool] | None:
    """The predicate an instruction is guarded on and whether the guard holds when the predicate is true; a branch's operand
    predicate (`BRA.U !UP0, ...`) is its guard too. None where it is unguarded."""
    if m := _GUARD.match(ins.predicate):
        return (m.group(2), m.group(1) == "")
    if ins.base == "BRA":
        first = ins.operands.split(",")[0].strip()
        if (m := _OPERAND_GUARD.match(first)) and "," in ins.operands:
            return (m.group(2), m.group(1) == "")
    return None


def _read(code: _Code, register: str, start: Instruction) -> bool:
    """Whether a feasible path from after `start` reads `register` before an unpredicated write of it (True where the search cannot
    settle it). An instruction whose guard the path knows runs or not; one whose guard is a named predicate the path does not know
    yet splits the path where it matters (a write of the register, a branch, an exit); one on any other predicate may run: its read
    counts, its write kills nothing, its branch goes both ways, its exit ends nothing."""
    block = code.blocks[start.block]
    path = _Path({}, {})
    for ins in block.instructions:
        if ins is start:
            break
        if not ins.dead:
            path = path.after(code, ins)
    work, seen, visits = [(block.id, block.instructions.index(start) + 1, path)], {}, 0
    while work:
        bid, at, path = work.pop()
        named, known = path.key()  # a path that knows less reaches every place one that knows more does: it subsumes it
        before = seen.setdefault((bid, at, named), [])
        if any(k <= known for k in before):
            continue
        before.append(known)
        visits += 1
        if visits > _STATES:
            return True
        instructions = code.blocks[bid].instructions
        ended = False
        for k in range(at, len(instructions)):
            ins = instructions[k]
            if ins.dead:
                continue
            reads, writes, guard = code.reads[ins.address], code.writes[ins.address], code.guard[ins.address]
            runs: bool | None = True
            if guard is not None:
                value = path.value(guard[0])
                if value is None and guard[0] in path.named and (register in writes or ins.base in ("EXIT", "RET", "BRA")):
                    work += [(bid, k, path.given(guard[0], True)), (bid, k, path.given(guard[0], False))]
                    if k == at:
                        before.remove(known)  # split where it started: the two that know more are no repeat of it
                    ended = True
                    break
                runs = None if value is None else value == guard[1]
            if runs is False:
                continue
            if register in reads:
                return True
            if ins.base in ("EXIT", "RET") and runs:
                ended = True
                break
            if ins.base == "BRA":
                target = code.by_start.get(ins.target) if ins.target is not None else None
                if target is not None:
                    work.append((target, 0, path))
                if runs:
                    ended = True
                    break
                continue
            if register in writes and runs:
                ended = True
                break
            path = path.after(code, ins)
        if ended:
            continue
        following = code.following.get(bid)
        if following is not None and following in code.blocks[bid].successors:
            work.append((following, 0, path))
    return False


def sites(kernel: Kernel) -> list[tuple[Instruction, str]]:
    found, code = [], None
    for ins in kernel.instructions:
        registers = zeroed(ins)
        lp = kernel.loop_of(ins) if registers else None
        if lp is None or lp.spin or kernel.block(ins.block).cold:
            continue
        code = code or _Code(kernel)
        if not any(_read(code, r, ins) for r in sorted(registers)):
            found.append((ins, f"{ins.opcode} {ins.operands} at {ins.address:#06x} ({', '.join(sorted(registers))} read on no "
                               "feasible path before they are written)"))
    return found


def check(kernel: Kernel) -> list[Finding]:
    return by_region(kernel, sites(kernel), "zero(s) no feasible path reads")


RULE = Rule(
    name="zero_in_loop",
    statement="a register zeroed in a loop (CS2R Rd, SRZ; a move of zero) that every feasible path overwrites before reading, the "
              "paths read with each predicate a compare made taking one value, a figure a region",
    check=check,
    refusal="the loop zeroes registers no feasible path reads, more of them than the declared bound",
    fix="leave the value unset where every path that reads it writes it first (`T next;` filled in the branch that fetches it, never "
        "`T next{}` before it), or put the fetch and the use that reads it under one test",
    fixtures=(Fixture("zero_before_fetch", 2), Fixture("zero_needed", 0)),
    bound=True,
)
