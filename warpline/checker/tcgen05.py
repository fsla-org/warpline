"""THE SHAPE OF A BLACKWELL TENSOR STEP: a `tcgen05.mma` (`UTCHMMA` kind::f16 and kind::tf32, `UTCIMMA` kind::i8, `UTCQMMA`,
`UTCOMMA`) names no shape in its opcode; its INSTRUCTION DESCRIPTOR does, a 32-bit value in a uniform register
(`idesc[UR5]`). Where that register holds a constant at the step -- every definition that reaches it a move, a selection, an add,
a logic op or a shift of immediates and of registers that do (`flow.reaching_before`: a predicated definition adds its value to
the ones before it) -- the value is decoded by the PTX ISA's table of the instruction descriptor (kind::f16, kind::tf32,
kind::f8f6f4 and kind::i8: bit 2 sparsity, bits 4-5 D's type, 7-9 A's, 10-12 B's, 17-22 N >> 3, 24-28 M >> 4) into the card's
`tensor` key: the shape (`m128n64k16`, K the kind's: 16 for f16, 8 for tf32, 32 for i8) and the types (`bf16.f32`, `u8.s32`), and
the situation the step states, WHERE A COMES FROM (`a_tmem`: its A operand `tmem[...]` true, a shared tile's descriptor
`gdesc[...]` false). A descriptor that is A SET OF CONSTANTS (a selection of constants at run time, `USEL`/`SEL`, each path a
constant) whose members decode to several keys is keyed by THE SET, its members' keys sorted and joined by `|` before the
situation (`m128n72k16.bf16.f32|m64n72k16.bf16.f32@a_tmem=true`, `SET`): the floor prices it at the cheapest of its members'
rows and names the ambiguity (docs/specs/floor/floor.md#the-runs-floor). A step whose descriptor is no constant the listing
holds (a kernel's parameter, a value loaded), a set any member of which does not decode, or of a kind this does not decode
(`UTCQMMA`, `UTCOMMA`: their block-scaled forms' descriptors differ) is UNKEYED, with why. Reads text, runs nothing.

    steps(graph)            # address -> Step, every tcgen05 MMA of a graph (`graph.Graph`, `model.Kernel`)
    graph_of(lines)         # a graph from (address, instruction text) pairs: a profiler's source page, a listing's lines
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from . import flow, graph as graph_mod, loops, model, readers

#: the tcgen05 MMA opcodes (their base) and their kind's input types by the descriptor's A and B formats; None where the
#: descriptor of that kind is not decoded here
_KINDS = {"UTCHMMA": {0: ("f16", 16), 1: ("bf16", 16), 2: ("tf32", 8)},
          "UTCIMMA": {0: ("u8", 32), 1: ("s8", 32)},
          "UTCQMMA": None, "UTCOMMA": None}
STEPS = tuple(_KINDS)
#: what joins a set's members in its key (`m128n72k16.bf16.f32|m64n72k16.bf16.f32`)
SET = "|"
#: D's type by the descriptor's bits 4-5
_D = {0: "f16", 1: "f32", 2: "s32"}
#: the most constants a register's value set holds before it is unknown
_MOST = 16
_IMMEDIATE = re.compile(r"^(-?)(0x[0-9a-fA-F]+|\d+)$")
_REG = re.compile(r"^(-?)(~?)(U?R(?:\d+|Z))(?:\.(?:reuse|U32|S32|B32))*$")
_IDESC = re.compile(r"idesc\[(UR\d+)\]")
_LABEL = re.compile(r"`?\(\.L_\w+\)\s*")
_MASK = 0xFFFFFFFF


@dataclass(frozen=True)
class Step:
    """One tcgen05 MMA: its `address` and `opcode`, its key (`shape`, `dtype`) where its descriptor is one constant of a decoded
    kind, or its members' keys (`members`, sorted `(shape, dtype)` pairs, `shape` and `dtype` None) where it is a set of
    constants that decode to several, else None and `why` (a set's `why` names its constants and their keys); `values` the
    constants its descriptor register may hold (None: not every one a constant), and `a_tmem` whether its A operand is in
    tensor memory."""
    address: int
    opcode: str
    shape: str | None
    dtype: str | None
    a_tmem: bool
    values: frozenset[int] | None
    why: str | None = None
    members: tuple[tuple[str, str], ...] = ()

    @property
    def key(self) -> str | None:
        """The card's `tensor` key with the situation the step states: `m128n64k16.bf16.f32@a_tmem=true`, a set's its members'
        joined (`m128n72k16.bf16.f32|m64n72k16.bf16.f32@a_tmem=true`); None where unkeyed."""
        where = f"@a_tmem={'true' if self.a_tmem else 'false'}"
        if self.members:
            return SET.join(f"{shape}.{dtype}" for shape, dtype in self.members) + where
        if self.shape is None:
            return None
        return f"{self.shape}.{self.dtype}{where}"


def decode(opcode: str, value: int) -> tuple[str, str] | str:
    """A descriptor's key for a tcgen05 MMA opcode, `(shape, dtype)`, or why it has none (a reserved field, a sparse step, a
    kind not decoded)."""
    base = opcode.split(".")[0]
    kinds = _KINDS.get(base)
    if kinds is None:
        return f"{base}'s instruction descriptor (a block-scaled kind's differs) is not decoded"
    if value & 0b100:
        return "a sparse step (descriptor bit 2)"
    a, b, d = (value >> 7) & 0b111, (value >> 10) & 0b111, (value >> 4) & 0b11
    n, m = ((value >> 17) & 0x3F) << 3, ((value >> 24) & 0x1F) << 4
    if a not in kinds or b not in kinds or d not in _D or not n or not m:
        return f"descriptor {value:#010x} names no type or shape of {base}'s kinds (A {a}, B {b}, D {d}, M {m}, N {n})"
    (ta, k), (tb, _) = kinds[a], kinds[b]
    inputs = ta if ta == tb else f"{ta}x{tb}"
    return f"m{m}n{n}k{k}", f"{inputs}.{_D[d]}"


def _immediate(text: str) -> int | None:
    m = _IMMEDIATE.match(text)
    if not m:
        return None
    v = int(m.group(2), 0)
    return (-v if m.group(1) else v) & _MASK


def _unguarded(ins: model.Instruction) -> bool:
    return ins.predicate in ("", "@PT", "@UPT")


class _Values:
    """The constants a register holds at an instruction, by its reaching definitions (`flow.reaching_before`, predicates
    defined too), each evaluated where it is an operation this knows on operands it knows; None where any is not. A GUARDED
    DEFINITION SHADOWS the ones before it at an instruction under the same guard: where a definition under a predicate
    dominates the instruction, every other definition that reaches the instruction reached it too, and the instruction's guard
    is the same predicate (the same register at the same definitions, or one defined alike from the same definitions: two
    `VOTEU.ANY` of one `P5`), the instruction runs only where that definition ran (the toolkit's step under `@UP1` behind its
    descriptor's `@UP0 UMOV`)."""

    def __init__(self, g):
        writes = lambda i: i.writes | model.predicate_defs(i)  # noqa: E731
        self.before = flow.reaching_before(g, writes)
        self.at = {i.address: i for b in g.blocks for i in b.instructions}
        edges = [(b.id, n) for b in g.blocks for n in b.successors]
        self.idom = loops.immediate_dominators(g.blocks[0].id, edges) if g.blocks else {}
        self.memo: dict[tuple[int, str], frozenset[int] | None] = {}

    def _same_guard(self, d: model.Instruction, ins: model.Instruction) -> bool:
        """Whether `d` and `ins` run under one predicate's value: the same polarity of one register at the same definitions, or
        of two registers each of one definition, alike (one opcode, the same operands past the destination) and reading what
        the same definitions wrote."""
        pd, pi = d.predicate.removeprefix("@"), ins.predicate.removeprefix("@")
        if pd.startswith("!") != pi.startswith("!"):
            return False
        rd, ri = pd.lstrip("!"), pi.lstrip("!")
        at_d, at_i = self.before(d).get(rd), self.before(ins).get(ri)
        if not at_d or not at_i:
            return False
        if rd == ri and at_d == at_i:
            return True
        if len(at_d) != 1 or len(at_i) != 1:
            return False
        x, y = self.at[next(iter(at_d))], self.at[next(iter(at_i))]
        tail = lambda i: [o.strip() for o in i.operands.split(",")][1:]  # noqa: E731
        if x.opcode != y.opcode or x.predicate != y.predicate or tail(x) != tail(y):
            return False
        used = x.reads | model.predicate_uses(x)
        return all(self.before(x).get(r) == self.before(y).get(r) for r in used)

    def _shadowing(self, ins: model.Instruction, reg: str, found: frozenset[int]) -> frozenset[int]:
        if _unguarded(ins):
            return found
        for a in sorted(found, reverse=True):
            d = self.at[a]
            if _unguarded(d) or not loops.dominates(self.idom, d.block, ins.block):
                continue
            if d.block == ins.block and d.address > ins.address:
                continue
            if (found - {a}) <= self.before(d).get(reg, frozenset()) and self._same_guard(d, ins):
                return frozenset({a})
        return found

    def register(self, ins: model.Instruction, reg: str) -> frozenset[int] | None:
        """The values `reg` may hold just before `ins`."""
        if reg in ("RZ", "URZ"):
            return frozenset({0})
        found = self.before(ins).get(reg)
        if not found:
            return None
        found = self._shadowing(ins, reg, found)
        out: set[int] = set()
        for address in found:
            got = self.defined(address, reg)
            if got is None:
                return None
            out |= got
            if len(out) > _MOST:
                return None
        return frozenset(out)

    def defined(self, address: int, reg: str) -> frozenset[int] | None:
        key = (address, reg)
        if key in self.memo:
            return self.memo[key]
        self.memo[key] = None   # a definition that reaches itself (a loop's) is not a constant
        self.memo[key] = self._evaluate(self.at[address], reg)
        return self.memo[key]

    def operand(self, ins: model.Instruction, text: str) -> frozenset[int] | None:
        text = text.strip()
        if (v := _immediate(text)) is not None:
            return frozenset({v})
        m = _REG.match(text)
        if not m:
            return None
        got = self.register(ins, m.group(3))
        if got is None:
            return None
        if m.group(2):
            got = frozenset(~v & _MASK for v in got)
        return frozenset((-v) & _MASK for v in got) if m.group(1) else got

    def _evaluate(self, ins: model.Instruction, reg: str) -> frozenset[int] | None:
        if ins.writes != frozenset({reg}):
            return None   # a wide write, a register run: not a 32-bit value this follows
        ops = [o.strip() for o in ins.operands.split(",")]
        mods = ins.opcode.split(".")[1:]
        base = ins.base.removeprefix("U") if ins.base != "UMOV" else "MOV"
        while ops and re.fullmatch(r"!?U?P(?:\d+|T)", ops[0]):
            ops = ops[1:]   # the predicates some write before their destination
        src = ops[1:]
        if base == "MOV" or ins.base == "R2UR":
            return self.operand(ins, src[0]) if src else None
        if base == "IMAD" and "MOV" in mods and len(src) == 3:
            return self.operand(ins, src[2])
        if base == "SEL" and len(src) >= 2:
            a, b = self.operand(ins, src[0]), self.operand(ins, src[1])
            return None if a is None or b is None else a | b
        if base == "IADD3" and "X" not in mods:
            terms = [self.operand(ins, s) for s in src if not re.fullmatch(r"!?U?P(?:\d+|T)", s)]
            return _combine(terms, lambda *xs: sum(xs) & _MASK)
        if base == "LOP3" and "LUT" in mods and len(src) >= 4:
            lut = _immediate(src[3])
            terms = [self.operand(ins, s) for s in src[:3]]
            return None if lut is None else _combine(terms, lambda a, b, c: _lop3(a, b, c, lut))
        if base == "SHF" and len(src) == 3 and "U32" in mods:
            terms = [self.operand(ins, s) for s in src]
            if "L" in mods:
                return _combine(terms, lambda lo, s, _hi: (lo << (s & 31)) & _MASK if s < 32 else 0)
            if "R" in mods and "HI" in mods:
                return _combine(terms, lambda _lo, s, hi: (hi >> (s & 31)) if s < 32 else 0)
        return None


def _combine(terms, f) -> frozenset[int] | None:
    if any(t is None for t in terms):
        return None
    sets: list[tuple] = [()]
    for t in terms:
        sets = [s + (v,) for s in sets for v in t]
        if len(sets) > _MOST:
            return None
    return frozenset(f(*s) for s in sets)


def _lop3(a: int, b: int, c: int, lut: int) -> int:
    """The bitwise function `lut` of three words (LOP3's: bit i of the table at the index a 4 + b 2 + c)."""
    out = 0
    for i in range(32):
        k = ((a >> i) & 1) << 2 | ((b >> i) & 1) << 1 | ((c >> i) & 1)
        out |= ((lut >> k) & 1) << i
    return out


def a_tmem(operands: str) -> bool:
    """Whether a tcgen05 MMA's A operand is in tensor memory: its operands are A, B, D, ... and A is `tmem[...]` (a shared
    tile's is `gdesc[...]`)."""
    ops = [o.strip() for o in operands.split(",")]
    return bool(ops) and ops[0].startswith("tmem[")


def steps(g) -> dict[int, Step]:
    """Every tcgen05 MMA of a graph (anything with `blocks` and `block(id)`: `graph.Graph`, `model.Kernel`): address -> its Step."""
    values = None
    out = {}
    for block in g.blocks:
        for ins in block.instructions:
            if ins.base not in _KINDS or ins.dead:
                continue
            tm = a_tmem(ins.operands)
            m = _IDESC.search(ins.operands)
            if m is None:
                out[ins.address] = Step(ins.address, ins.opcode, None, None, tm, None, "no idesc[...] operand")
                continue
            values = values or _Values(g)
            found = values.register(ins, m.group(1))
            if found is None:
                out[ins.address] = Step(ins.address, ins.opcode, None, None, tm, None,
                                        f"its instruction descriptor ({m.group(0)}) is not a constant the listing holds")
                continue
            keys = {decode(ins.opcode, v) for v in found}
            if len(keys) == 1 and isinstance(key := next(iter(keys)), tuple):
                out[ins.address] = Step(ins.address, ins.opcode, key[0], key[1], tm, found)
                continue
            named = ", ".join(sorted(".".join(k) if isinstance(k, tuple) else k for k in keys))
            why = (f"its instruction descriptor ({m.group(0)}) is one of {len(found)} constants "
                   f"({', '.join(f'{v:#010x}' for v in sorted(found))}: {named})" if len(found) > 1
                   else f"its instruction descriptor ({m.group(0)} = {next(iter(found)):#010x}): {named}")
            members = tuple(sorted(keys)) if all(isinstance(k, tuple) for k in keys) else ()
            out[ins.address] = Step(ins.address, ins.opcode, None, None, tm, found, why, members)
    return out


def graph_of(lines: Iterable[tuple[int, str]], name: str = "kernel"):
    """The graph of a function from its instructions' (address, text) pairs, in any order: a profiler's source page's rows or a
    listing's lines (`0x94d0`, `@UP1 UTCHMMA tmem[UR49], gdesc[UR28], ...`); a branch's target is the last address it names
    (the profiler's `` BRA `(.L_x_0) 0x7808279e3b0 `` its address). None where it holds no graph (`graph.build`)."""
    placed = []
    for address, text in sorted(lines):
        words = text.strip().rstrip(";").split(None, 1)
        if not words:
            continue
        predicate = words[0] if words[0].startswith("@") else ""
        rest = (words[1] if len(words) > 1 else "") if predicate else text.strip().rstrip(";")
        opcode, _, operands = rest.strip().partition(" ")
        placed.append((readers.SassLine(address, predicate, opcode, _LABEL.sub("", operands.strip())), (), ""))
    return graph_mod.build(name, {}, placed)
