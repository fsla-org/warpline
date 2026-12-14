"""THE COMPILER'S EXPANSIONS, shared by the `expansion_*` rules: each place a one-line operation of the source became a hidden
sequence, found by the signature the toolkit's output gives it (13.5: its `sm_90a` output of the fixtures, the 64-bit
multiply also its `sm_80` output; docs/guides/writing-a-rule.md#compiler-expansions), anywhere in a kernel (dead `@!PT` code aside),
one EXPANSION an operation:

- A SLOW-PATH CALL, a `CALL` that is no convergence subroutine (`model.Call.subroutine`): the expansion is the call, the
  instructions of the convergence region around it (its `BSSY` to the `BSYNC` it names) and the body it calls (to the body's
  `RET`). Its kind is the first that its instructions show: `FCHK` (the division check) a float division, `I2F.U64.RP` or
  `I2F.S64.RP` (a 64-bit reciprocal estimate) a 64-bit integer division, `MUFU.RSQ` (or `RSQ64H`) a square root, `MUFU.RCP64H`
  a double's division, `MUFU.RCP` a reciprocal, else a call no other kind names.
- Outside those, inline: `I2F.RP` (32-bit, unsigned or signed: the reciprocal estimate of a division by a runtime value) an
  integer division or modulo; a 64-bit multiply, 64 by 64 or 32 by 64, by dataflow (`_wide_multiplies`: an `IMAD.WIDE` or
  `UIMAD.WIDE` of two words, registers or a constant's, and a cross product, a plain `IMAD` of the value one factor holds
  and the high word of the other's value, summed into the wide multiply's high result word); the precise transcendentals by
  their range reductions: a multiply by 2/pi (sine, cosine, tangent), a round-to-integer `FFMA.RM` by 12582913 (the
  exponentials and powers), an add of -0x3f2aaaab to the bits (the logarithms).

The clean forms have none of these: a shift or a mask (a power-of-two divisor), `IMAD.HI` and a shift (a precomputed
inverse), a 32-bit by 32-bit `IMAD.WIDE` (a 32-bit index's address: its pair read as a pointer or a 64-bit value, no
cross product summed into its high word), and the fast intrinsics (`MUFU.RCP`, `MUFU.RSQ`,
`MUFU.SQRT`, `MUFU.EX2`, `MUFU.LG2`, `MUFU.SIN` with no slow path behind them)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from ...manifest import Finding
from .. import flow
from ..model import Instruction, Kernel

#: the kinds, each the rule that counts it, with the fix its finding names
KINDS = {
    "integer_division": ("an integer division or modulo by a runtime value",
                         "a power-of-two divisor (a shift and a mask), or a precomputed inverse: multiply-high and a shift "
                         "(`__umulhi(x, m) >> s`, the inverse made once outside the loop)"),
    "wide_integer": ("a 64-bit integer division or multiply",
                     "32-bit indices and sizes (the address a 32-by-32 wide multiply-add), or a precomputed inverse"),
    "float_division": ("an IEEE-exact float division",
                       "a precomputed reciprocal and a multiply, or `__fdividef` where its accuracy (2 ulp) allows"),
    "float_sqrt": ("an IEEE-exact square root", "`sqrt.approx.f32` (`__fsqrt` under fast math) or `rsqrtf` where the "
                                                "accuracy allows"),
    "float_reciprocal": ("an IEEE-exact reciprocal", "`rcp.approx.f32` where the accuracy allows, or the reciprocal made "
                                                     "once outside the loop"),
    "transcendental": ("a precise transcendental", "the fast intrinsic where its accuracy allows (`__sinf`, `__cosf`, "
                                                   "`__expf`, `exp2f` on `MUFU.EX2`, `__logf`)"),
    "slow_call": ("a call into an outlined body", "inline it (`__forceinline__`), or remove the operation that needs it"),
}
#: the precise transcendentals' range reductions, by the constant the toolkit writes
_TRANSCENDENTAL = (
    (re.compile(r"^FMUL$"), re.compile(r"\b0\.6366197466850280761"), "sine, cosine or tangent (a reduction by 2/pi)"),
    (re.compile(r"^FFMA\.RM$"), re.compile(r"\b12582913\b"), "an exponential or a power (a round to integer)"),
    (re.compile(r"^IADD3$"), re.compile(r"-0x3f2aaaab\b"), "a logarithm (the mantissa's split at 2/3)"),
)
_INT_RP = re.compile(r"^I2F(\.U32|\.S32)?\.RP$")
_WIDE_RP = re.compile(r"^I2F\.[US]64\.RP$")


@dataclass(frozen=True)
class Expansion:
    kind: str
    address: int
    detail: str


def _site(kernel: Kernel, address: int) -> str:
    """A finding's site: its source line where the kernel has its lines (`file:line`), else its address."""
    found = kernel.lines.get(address)
    return f"{found[0]}:{found[1]}" if found else f"{address:#06x}"


def _body(kernel: Kernel, target: int | None) -> list[Instruction]:
    """The instructions of a called body: from its target to its first `RET`."""
    out = []
    for ins in kernel.instructions:
        if target is not None and ins.address >= target:
            out.append(ins)
            if ins.base == "RET":
                break
    return out


def _region(kernel: Kernel, at: int) -> list[Instruction]:
    """The convergence region around an address: from the nearest `BSSY` before it whose `BSYNC` is after it to that `BSYNC`
    (none: the instruction alone)."""
    around = [ins for ins in kernel.instructions if ins.base == "BSSY" and ins.address < at and (ins.target or 0) > at]
    if not around:
        return [ins for ins in kernel.instructions if ins.address == at]
    start = max(around, key=lambda i: i.address)
    return [ins for ins in kernel.instructions if start.address <= ins.address < (start.target or 0)]


def _call_kind(region: list[Instruction], body: list[Instruction]) -> tuple[str, str]:
    seen = [*region, *body]
    ops = {ins.opcode for ins in seen if not ins.dead}
    if any(o.startswith("FCHK") for o in ops):
        return "float_division", "FCHK and its slow path"
    if any(_WIDE_RP.match(o) for o in ops):
        return "wide_integer", "a 64-bit division's reciprocal estimate (I2F.64.RP) and its slow path"
    if any(o.startswith("MUFU.RSQ") for o in ops):
        return "float_sqrt", "MUFU.RSQ, its refinement and its slow path"
    if any(o.startswith("MUFU.RCP64H") for o in ops):
        return "float_division", "a double's division: MUFU.RCP64H, its refinement and its slow path"
    if any(o.startswith("MUFU.RCP") for o in ops):
        return "float_reciprocal", "MUFU.RCP, its refinement and its slow path"
    return "slow_call", "a call no other expansion names"


def _register(op: str) -> tuple[str, int, int] | None:
    """A multiply's operand that holds a word of a value: a register (`R5`, `UR6`: its next is the next register) or a
    constant's word (`c[0x0][0x168]`: its next is the next word, 4 bytes on), as (space, index, the step to the next)."""
    op = op.strip().lstrip("-~")
    if m := re.fullmatch(r"(U?R)(\d+)(?:\.\w+)?", op):
        return m.group(1), int(m.group(2)), 1
    if m := re.fullmatch(r"(c\[0x[0-9a-f]+\])\[(0x[0-9a-f]+)\]", op):
        return m.group(1), int(m.group(2), 16), 4
    return None


def _name(word: tuple[str, int, int]) -> str:
    return f"{word[0]}{word[1]}"


def _next(word: tuple[str, int, int]) -> tuple[str, int, int]:
    return word[0], word[1] + word[2], word[2]


#: a predicate operand (a carry in or out, `PT`), which `_operands` leaves out
_PREDICATE_OPERAND = re.compile(r"!?U?P(?:\d|T)")


def _operands(ins: Instruction) -> list[str]:
    """An instruction's operands, its destination first, without its predicates (`IADD3 R4, P0, PT, R2, R6, RZ`: `R4`, `R2`,
    `R6`, `RZ`)."""
    return [o for o in (x.strip() for x in ins.operands.split(",")) if o and not _PREDICATE_OPERAND.fullmatch(o)]


def _carried(ins: Instruction) -> list[str]:
    """The registers whose words an integer instruction passes on in place into what it writes: every source of an add
    (`IADD3`, `IADD`, `VIADD`, a uniform one), the addend of a multiply-add (`IMAD`'s third source, a pair for `IMAD.WIDE`;
    a factor whose other factor is 1, `IMAD.IADD`'s), the addend of a shifted add (`LEA`'s second source) and the source of a
    move. A product's factors are not carried: their words are multiplied, not kept."""
    base, ops = ins.base.lstrip("U"), _operands(ins)
    src = ops[1:]
    if base in ("IADD3", "IADD", "IADD32I", "VIADD"):
        chosen = src
    elif base == "IMAD":
        chosen = src[2:3] + ([f for f in src[:2] if f != "0x1"] if "0x1" in src[:2] else [])
    elif base == "LEA":
        chosen = src[1:2]
    elif base in ("MOV", "MOV32I", "R2UR"):
        chosen = src[:1]
    else:
        return []
    out = []
    for op in chosen:
        if (w := _register(op)) and w[2] == 1:
            pair = ".64" in ins.opcode or (base == "IMAD" and ".WIDE" in ins.opcode and op == src[2])
            out += [_name(w), _name(_next(w))] if pair else [_name(w)]
    return out


class _Flow:
    """The kernel's definitions and uses for the wide-multiply test: the definitions reaching each instruction
    (`flow.reaching_before`) and, for each register, the instructions that carry its word on (`_carried`)."""

    def __init__(self, kernel: Kernel):
        self.kernel = kernel
        self.before = flow.reaching_before(kernel)
        self.at = {i.address: i for i in kernel.instructions}
        self.carriers: dict[str, list[Instruction]] = {}
        for ins in kernel.instructions:
            if not ins.dead:
                for r in _carried(ins):
                    self.carriers.setdefault(r, []).append(ins)

    def value(self, word: tuple[str, int, int], at: Instruction) -> frozenset[int] | None:
        """The definitions of a word reaching an instruction; None for a constant's word, which nothing defines."""
        return self.before(at).get(_name(word), frozenset()) if word[2] == 1 else None

    def reach(self, address: int, register: str) -> set[tuple[int, str]]:
        """Every (definition, register) a definition's word reaches through the adds and moves that carry it (`_carried`):
        the sums and copies it is a term of, the definition itself first."""
        seen, work = {(address, register)}, [(address, register)]
        while work:
            at, r = work.pop()
            for ins in self.carriers.get(r, ()):
                if at in self.before(ins).get(r, ()):
                    for w in ins.writes:
                        if (ins.address, w) not in seen:
                            seen.add((ins.address, w))
                            work.append((ins.address, w))
        return seen

    def high_word(self, low: tuple[str, int, int], low_at: Instruction, high_at: Instruction) -> bool:
        """Whether the next word read at `high_at` is the HIGH WORD of the value `low` holds at `low_at`, by its definitions:
        a constant's word after one at an 8-byte offset (a 64-bit parameter's), or a register a reaching definition of which
        made it with that value: one instruction writing both words (a 64-bit load, a wide multiply), one that reads the low
        word's value (its sign, `SHF.R.S32.HI`), or the carry half of an add (`IADD3.X`, `IMAD.X`) that reads a carry the low
        word's definition wrote. Two registers side by side made apart are two values, not one."""
        if low[2] != 1:
            return low[1] % 8 == 0
        made, made_high = self.value(low, low_at), self.value(_next(low), high_at)
        if not made or not made_high:
            return False
        name = _name(low)
        carries = {o for a in made for o in (x.strip() for x in self.at[a].operands.split(","))
                   if _PREDICATE_OPERAND.fullmatch(o) and o != "PT"}
        for a in made_high:
            ins = self.at[a]
            if ((a in made and name in ins.writes) or (name in ins.reads and self.before(ins).get(name) == made)
                    or (".X" in ins.opcode and carries & {x.strip().lstrip("!") for x in ins.operands.split(",")})):
                return True
        return False


def _wide_multiplies(kernel: Kernel, instructions: list[Instruction]) -> list[tuple[Instruction, Instruction]]:
    """Each wide multiply of two words (`IMAD.WIDE`, `UIMAD.WIDE`: vector and uniform registers, a constant's word) that is
    the LOW PRODUCT OF A 64-BIT MULTIPLY, with its cross product, by dataflow: a CROSS PRODUCT is a plain multiply (`IMAD`,
    `UIMAD`; not `.HI`, not `.WIDE`) of the value one factor holds at the wide multiply (the same definitions reach both) and
    the high word of the other factor's value (`_Flow.high_word`), whose sum and the wide multiply's high result word reach
    one value through adds and moves (`_Flow.reach`). A 32-by-32 wide multiply whose pair is used as an address or a 64-bit
    value has no such term, whatever register sits beside its factors and whatever multiply is near it."""
    wides = [i for i in instructions if i.base in ("IMAD", "UIMAD") and ".WIDE" in i.opcode]
    plain: dict[frozenset[str], list[Instruction]] = {}
    for ins in instructions:
        if ins.base in ("IMAD", "UIMAD") and ".WIDE" not in ins.opcode and ".HI" not in ins.opcode:
            ops = _operands(ins)
            if len(ops) >= 3 and (x := _register(ops[1])) and (y := _register(ops[2])):
                plain.setdefault(frozenset((_name(x), _name(y))), []).append(ins)
    data = None
    out = []
    for ins in wides:
        ops = _operands(ins)
        if len(ops) < 3 or not (a := _register(ops[1])) or not (b := _register(ops[2])) or not (d := _register(ops[0])):
            continue
        crosses = [(low, other, cross) for low, other in ((a, b), (b, a))
                   for cross in plain.get(frozenset((_name(other), _name(_next(low)))), ())]
        if not crosses:
            continue
        data = data or _Flow(kernel)
        high = data.reach(ins.address, _name(_next(d)))
        for low, other, cross in crosses:
            if (data.value(other, cross) == data.value(other, ins) and data.high_word(low, ins, cross)
                    and any(high & data.reach(cross.address, r) for r in cross.writes)):
                out.append((ins, cross))
                break
    return out


def expansions(kernel: Kernel) -> list[Expansion]:
    """Every expansion in the kernel, in address order (the module's text)."""
    found: list[Expansion] = []
    claimed: set[int] = set()
    for call in kernel.calls:
        if call.subroutine or call.instruction.dead:
            continue
        region, body = _region(kernel, call.instruction.address), _body(kernel, call.target)
        claimed |= {i.address for i in (*region, *body)}
        kind, what = _call_kind(region, body)
        found.append(Expansion(kind, call.instruction.address, f"{what} (the call at {call.instruction.address:#06x})"))
    free = [i for i in kernel.instructions if i.address not in claimed and not i.dead]
    for ins in free:
        if _INT_RP.match(ins.opcode):
            found.append(Expansion("integer_division", ins.address, f"{ins.opcode} (a division's reciprocal estimate)"))
        elif _WIDE_RP.match(ins.opcode):
            found.append(Expansion("wide_integer", ins.address, f"{ins.opcode} (a 64-bit division's reciprocal estimate)"))
        elif ins.base == "FCHK":
            found.append(Expansion("float_division", ins.address, "FCHK (a division's check)"))
        for opcode, constant, what in _TRANSCENDENTAL:
            if opcode.match(ins.opcode) and constant.search(ins.operands):
                found.append(Expansion("transcendental", ins.address, what))
    found += [Expansion("wide_integer", i.address, f"{i.opcode} {i.operands.strip()} and the cross product at "
                                                   f"{c.address:#06x} summed into its high word (a 64-bit multiply)")
              for i, c in _wide_multiplies(kernel, free)]
    return sorted(found, key=lambda e: e.address)


def check(kind: str):
    """A rule's check: the kernel's expansions of `kind`, a finding each, at its site (`file:line`, else its address)."""
    name = KINDS[kind][0]

    def run(kernel: Kernel) -> list[Finding]:
        return [Finding(_site(kernel, e.address), 1, f"{name} at {e.address:#06x}: {e.detail}")
                for e in expansions(kernel) if e.kind == kind]
    return run
