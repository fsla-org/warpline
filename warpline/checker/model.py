"""LAYER 2, THE KERNEL MODEL: one plain data structure a kernel, built from the readers' data. Rules read this and
never text. See docs/guides/checking.md for each field.

A kernel has its instructions (each with its class, the registers it writes and reads, its address operand and its
branch target), its basic blocks (from the control-flow graph, each with whether a converged warp reaches it), its
NATURAL LOOPS (`loops.py`, from the graph's back edges and dominators), its tensor steps, of two kinds
(`async`: `HGMMA`/`IGMMA`/`QGMMA`/`BGMMA`; `sync`: `mma.sync`, `HMMA`/`IMMA`/`DMMA`) with their shape, operand bytes and
commit (the `gsb0` flag on an async group's last step) and the waits on the async ones (`WARPGROUP.DEPBAR`),
the regions a step's cost is read over, the `WARPGROUP.ARRIVE`s, its shared-, global- and local-memory accesses by kind
and bytes, its barriers, fences, convergence instructions and calls, its registers, stack and shared bytes, and the digest of
its assembled instructions (`code`).
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from . import isa as isa_mod
from . import loops as loops_mod
from . import readers


#: the id of the block that holds code after the graph's last instruction which the graph does not hold (a convergence
#: subroutine's body): no edge reaches it
OUTLINED = "outlined"


class ModelError(ValueError):
    """Readers' data that do not describe one kernel (a graph whose instructions are not the listing's)."""


@dataclass(frozen=True)
class Instruction:
    address: int
    predicate: str
    opcode: str
    operands: str
    block: str
    #: the instruction table of the listing's architecture (`isa.of`): what its opcode is; not part of what makes two
    #: instructions equal
    isa: isa_mod.Isa = field(default=isa_mod.JOINED, compare=False, repr=False)

    @property
    def base(self) -> str:
        """The opcode without its modifiers (`HGMMA.64x16x16.F32.BF16` -> `HGMMA`)."""
        return self.opcode.split(".")[0]

    @property
    def dead(self) -> bool:
        """Under the always-false predicate `@!PT`: code the toolkit keeps and a thread never executes."""
        return self.predicate == "@!PT"

    @property
    def klass(self) -> str:
        """The unit class the instruction is counted in (its table's, `isa.Isa.klass`)."""
        return self.isa.klass(self.opcode)

    def _split(self) -> tuple[frozenset[str], int]:
        """The destination registers and how many leading operands the destination takes: an opcode with a destination
        names it first, behind the predicates some of them write (`SHFL.IDX PT, R3, R2, ...`, `LOP3.LUT P0, R6, ...`); a
        discarded destination (`RZ`) takes its place and writes none. A store, a branch, a tensor step and a comparison
        that writes predicates alone have none."""
        base = self.base
        if base in self.isa.no_destination or _PREDICATE_ONLY.fullmatch(base):
            return frozenset(), 0
        ops = [o.strip() for o in self.operands.split(",")]
        at = 0
        while at < len(ops) and _PREDICATE.fullmatch(ops[at]):
            at += 1
        if at == len(ops):
            return frozenset(), 0
        if ops[at] in ("RZ", "URZ"):
            return frozenset(), at + 1
        if (m := _REGISTER_ONLY.fullmatch(ops[at])) is None:
            return frozenset(), 0
        width = 4 if ".128" in self.opcode else 2 if (".64" in self.opcode or "WIDE" in self.opcode or base in _DOUBLE) else 1
        return frozenset(f"{m.group(1)}{int(m.group(2)) + j}" for j in range(width)), at + 1

    @property
    def writes(self) -> frozenset[str]:
        """The registers the instruction writes: its destination operand where the opcode has one, widened to the run its
        width reaches (`.64` and `.WIDE` two registers, `.128` four, a double-precision operation two). A uniform register
        is `UR5`, a vector register `R5`; `RZ` is none."""
        return self._split()[0]

    @property
    def reads(self) -> frozenset[str]:
        """The registers the instruction reads: every register its operands name, after the destination where it has
        one. A register written `R2.64` is the pair it starts; the data of a `.64` or `.128` store or atomic, the
        addend of an `IMAD.WIDE` and every operand of a double-precision operation are runs too."""
        ops = [o.strip() for o in self.operands.split(",")]
        first = self._split()[1]
        wide = 4 if ".128" in self.opcode else 2 if ".64" in self.opcode else 1
        found: set[str] = set()
        for k, op in enumerate(ops):
            if k < first:
                continue
            span = 1
            if self.base in _DOUBLE or (self.base == "IMAD" and "WIDE" in self.opcode and k == 3):
                span = 2
            elif self.base in _WIDE_DATA and "[" not in op:
                span = wide
            for kind, n, pair in _REGISTER.findall(op):
                found.update(f"{kind}{int(n) + j}" for j in range(max(span, 2 if pair else 1)))
        return frozenset(found)

    @property
    def address_operand(self) -> str | None:
        """The bracketed address operand (`[R8+0x10]`), if the instruction has one."""
        m = _ADDRESS.search(self.operands)
        return m.group(0) if m else None

    @property
    def address_registers(self) -> frozenset[str]:
        """The registers inside the address operand (`[R8+0x10]` -> `R8`; `[R2.64]` -> `R2`, `R3`)."""
        text = self.address_operand or ""
        return frozenset(f"{kind}{int(n) + j}" for kind, n, pair in _REGISTER.findall(text) for j in range(2 if pair else 1))

    @property
    def target(self) -> int | None:
        """The address a branch or call names (`BRA P0, 0x210` -> 0x210), None for any other instruction."""
        if self.base not in ("BRA", "CALL", "BSSY", "JMP"):
            return None
        found = re.findall(r"0x[0-9a-f]+", self.operands)
        return int(found[-1], 16) if found else None


@dataclass(frozen=True)
class Block:
    """A basic block: its id, address extent (first and last instruction), instructions, successors' ids, and the
    header of the innermost natural loop that holds it (None outside every loop). `cold`: no path from the entry reaches it
    but through a fallback a converged warp does not take (the branch `BRA.DIV` enters, the code past a `BRA.CONV`, a
    branch under the always-false predicate): code a converged warp never runs."""
    id: str
    start: int
    end: int
    instructions: tuple[Instruction, ...]
    successors: tuple[str, ...]
    loop: str | None
    cold: bool = False


@dataclass(frozen=True)
class Loop:
    """A natural loop. `spin`: a loop that holds a barrier try-wait and nothing but its retry (the integer move that forms the
    barrier's address, the try-wait, the toolkit's sleep, the retry's probe and the branch back), in one block or two: the wait's
    retry, not work."""
    header: str
    address: int
    blocks: frozenset[str]
    tails: tuple[str, ...]
    spin: bool


@dataclass(frozen=True)
class TensorStep:
    """A tensor-core step, its KIND its architecture's table's (`isa.Isa.steps`): `async` (Hopper's warpgroup steps `HGMMA`,
    `IGMMA`, `QGMMA`, `BGMMA`: committed in groups, waited on with `WARPGROUP.DEPBAR`), `sync` (`mma.sync`: `HMMA`, `IMMA`,
    `DMMA`, issued by a warp from registers, complete when the next instruction that reads its result issues: no commit group,
    no wait) or `mbarrier` (Blackwell's `tcgen05.mma`: `UTCHMMA`, `UTCIMMA`, `UTCQMMA`, `UTCOMMA`, issued by one thread, its
    accumulator in tensor memory, complete when a commit, `UTCBAR`, arrives on a barrier: no group the model reads, no wait;
    its shape is its instruction descriptor's, a register, so `shape` and `operand_bytes` are None). `commit`: the last step of its async
    group (it carries `gsb0`); always false for a sync step. `shape`: (m, n, k) from the
    opcode (`HGMMA.64x16x16.F32.BF16`), None if it names none. `operand_bytes`: the shared-memory bytes the step reads
    through its descriptors (A is m x k and B is k x n elements, each only where the listing gives a descriptor, at the
    input type's size), None for a step this does not read; 0 for a sync step, which reads registers, not descriptors. `null`: the empty group the toolkit issues to hold a wait
    (`RZ, gdesc[URZ]`): it moves no operand and computes nothing."""
    instruction: Instruction
    commit: bool
    shape: tuple[int, int, int] | None = None
    operand_bytes: int | None = None
    null: bool = False
    kind: str = "async"


@dataclass(frozen=True)
class TensorWait:
    """`WARPGROUP.DEPBAR.LE gsb0, N`: waits until at most `left` groups are in flight."""
    instruction: Instruction
    left: int


@dataclass(frozen=True)
class MemoryAccess:
    """`space` is shared, global, local or generic; `kind` is load, store, atomic or async (a copy issued without a
    register result: `LDGSTS`, the bulk and tensor-map copies); `width` is bits."""
    instruction: Instruction
    space: str
    kind: str
    width: int

    @property
    def warp_bytes(self) -> int:
        """The bytes a warp moves, all 32 lanes (an `LDS.U16` is 64); a matrix access (`LDSM.16.M88.4`) is 4 matrices of
        8 x 8 sixteen-bit elements, 128 bytes each. 0 for an asynchronous copy, whose size is its descriptor's."""
        if self.kind == "async":
            return 0
        m = _MATRIX.match(self.instruction.opcode)
        return 128 * int(m.group(1)) if m else 32 * self.width // 8


@dataclass(frozen=True)
class Call:
    """A `CALL`: its target address (None if it names none), whether the target is a CONVERGENCE SUBROUTINE (a short
    body, `_SUBROUTINE` instructions at most before its return, that syncs the warp and runs one collective) and
    whether a converged warp executes the call (`hot`: its block is not cold)."""
    instruction: Instruction
    target: int | None
    subroutine: bool
    hot: bool


@dataclass(frozen=True)
class StepRegion:
    """What one step's cost is read over: the instructions of an innermost loop that holds steps (`kind` loop; the
    blocks a converged warp reaches, the dead ones left out), or the instructions of one unrolled step outside any such
    loop, from the one after the previous step in its basic block, or the block's start, through the step (`unrolled`).
    `steps` counts the region's steps of either kind (the null group excluded); `address` is its first instruction's."""
    kind: str
    address: int
    steps: int
    instructions: tuple[Instruction, ...]
    accesses: tuple["MemoryAccess", ...]
    tensor: tuple[TensorStep, ...]


@dataclass(frozen=True)
class Kernel:
    name: str
    demangled: str
    instructions: tuple[Instruction, ...]
    blocks: tuple[Block, ...]
    loops: tuple[Loop, ...]
    steps: tuple[TensorStep, ...]
    waits: tuple[TensorWait, ...]
    arrives: tuple[Instruction, ...]
    accesses: tuple[MemoryAccess, ...]
    barriers: tuple[Instruction, ...]
    convergence: tuple[Instruction, ...]
    fences: tuple[Instruction, ...]
    calls: tuple[Call, ...]
    regions: tuple[StepRegion, ...]
    registers: int
    stack_bytes: int
    shared_bytes: int
    #: instruction address -> (source file, line), from the disassembly with source-line marks (`--lines`); empty where
    #: none was given. Not part of what makes two kernels equal.
    lines: Mapping[int, tuple[str, int]] = field(default_factory=dict, compare=False)
    #: instruction address -> the registers it reads and writes by the life-range listing's marks (`readers.life_ranges`),
    #: a call's its target's where it calls a subroutine and none where it calls a label of the function (`build_kernel`); empty
    #: where none was given, and then an instruction's registers are its operands'. Not part of what makes two kernels equal.
    marks: Mapping[int, readers.Marks] = field(default_factory=dict, compare=False)
    #: the digest of its assembled instructions (`readers.sass_code`: its instruction and encoding lines); None where the
    #: kernel was not read from a listing. Not part of what makes two kernels equal.
    code: str | None = field(default=None, compare=False)
    #: instruction address -> its inline chain, `(source file, line)` the innermost first and each line it was inlined at after
    #: it (`readers.inline_frames` of the same disassembly as `lines`); empty where none was given. Not part of what makes two
    #: kernels equal.
    frames: Mapping[int, tuple[tuple[str, int], ...]] = field(default_factory=dict, compare=False)
    #: THE KERNEL'S MARKED REGIONS: each `@region` name to its spans (`regions.Span`: a file the line info names and the lines its
    #: marker holds), the markers of the sources its `frames` name, read under the sources' root (`runner.with_sources`); empty
    #: where they mark none, None where no sources were given. Not part of what makes two kernels equal.
    marked: Mapping[str, tuple] | None = field(default=None, compare=False)
    #: the architecture its listing names, as the hardware facts name it (`sm_90`; `isa.architecture`), whose instruction
    #: table read it; None where the listing names none (every table together). Not part of what makes two kernels equal.
    architecture: str | None = field(default=None, compare=False)
    #: instruction address -> its SCHEDULING CONTROL, the fields of its high encoding word (`readers.control`: `stall`, `yield`, `wr`
    #: and `rd` the scoreboard barriers it sets, 0 to 5, 7 for none, `wait` the mask of those it waits on, `reuse`), where the
    #: listing prints the encoding words (`cuobjdump -sass` does); empty where it does not (a listing cut by hand). Not part of
    #: what makes two kernels equal.
    controls: Mapping[int, Mapping[str, int]] = field(default_factory=dict, compare=False)

    def source_line(self, address: int) -> str | None:
        """An instruction's SOURCE LINE as a finding names it (`manifest.Finding.line`): its innermost `file:line`, then, for
        code inlined into a caller, ` inlined at file:line` (the next frame of its inline chain, `frames`); None where the
        listing gives it none (or none was given)."""
        return line_of(self.frames.get(address) or ((self.lines[address],) if address in self.lines else ()))

    def registers_of(self, instruction: Instruction) -> tuple[frozenset[str], frozenset[str]]:
        """What an instruction reads and writes: its marks where the kernel has them (`marks`), else its operands'
        (`Instruction.reads`, `Instruction.writes`)."""
        found = self.marks.get(instruction.address)
        return (found.reads, found.writes) if found is not None else (instruction.reads, instruction.writes)

    def live_in(self) -> dict[str, frozenset[str]]:
        """Block id -> the registers live at the block's entry (`flow.live_in`)."""
        from . import flow
        return flow.live_in(self)

    @property
    def warp_steps(self) -> tuple[TensorStep, ...]:
        """The steps a warp issues (kinds `async` and `sync`: a warpgroup's `HGMMA`, a warp's `HMMA`); the rules about what
        surrounds a step (its predicate, its branches, its gap, its density) read these. A `tcgen05.mma` (kind `mbarrier`) is
        issued by one elected thread under a branch by design, so no rule about a warp's steps reads it."""
        return tuple(s for s in self.steps if s.kind in WARP_ISSUED)

    @property
    def async_steps(self) -> tuple[TensorStep, ...]:
        """The steps committed in groups and waited on (kind `async`); a rule about commit groups reads these."""
        return tuple(s for s in self.steps if s.kind == "async")

    def block(self, id: str) -> Block:
        return next(b for b in self.blocks if b.id == id)

    def loop_of(self, instruction: Instruction) -> Loop | None:
        """The innermost natural loop around an instruction."""
        header = self.block(instruction.block).loop
        return next((lp for lp in self.loops if lp.header == header), None) if header else None

    def innermost(self, holding=None) -> tuple[Loop, ...]:
        """The loops with no other loop inside them; with `holding`, a predicate over an instruction, the loops that hold
        an instruction it accepts and no inner loop that does (a non-step loop inside a loop of steps is part of its body)."""
        if holding is None:
            return tuple(lp for lp in self.loops if not any(o is not lp and o.blocks < lp.blocks for o in self.loops))
        holds = {lp.header for lp in self.loops
                 if any(holding(i) for b in lp.blocks for i in self.block(b).instructions)}
        return tuple(lp for lp in self.loops if lp.header in holds
                     and not any(o is not lp and o.blocks < lp.blocks and o.header in holds for o in self.loops))


def line_of(chain: Sequence[tuple[str, int]]) -> str | None:
    """An inline chain (innermost first, `readers.inline_frames`) as a finding's SOURCE LINE: `file:line`, then ` inlined at
    file:line` where the chain has a caller; None for no chain."""
    if not chain:
        return None
    return f"{chain[0][0]}:{chain[0][1]}" + (f" inlined at {chain[1][0]}:{chain[1][1]}" if len(chain) > 1 else "")


#: THE OPCODE TABLE's classes, every architecture's together (`isa.JOINED`; public: a consumer that budgets instructions by
#: class reads them, through `instruction_class`): class -> the opcode prefixes counted in it, each class one unit or one kind
#: of overhead, matched by prefix, the first match winning. Each architecture's own is its table's (`warpline/checker/isa/`).
INSTRUCTION_CLASSES = isa_mod.JOINED.classes

#: the step kinds a warp issues: the rules about a warp's steps read these alone
WARP_ISSUED = ("async", "sync")


def instruction_class(opcode: str, arch: str | None = None) -> str:
    """The class an opcode is counted in on an architecture (`HGMMA.64x16x16.F32.BF16` -> `tensor`; `arch` `sm_90a`, None
    for every architecture's table together), `other` for none. A uniform-datapath opcode (`UIADD3`, `ULDC`) has its vector
    opcode's class."""
    return isa_mod.of(arch).klass(opcode)


#: a comparison or a logic op that writes predicates alone, the register-count setters
_PREDICATE_ONLY = re.compile(r"U?(?:[IFDH]SETP2?|PSETP|PLOP3|FCHK|SETMAXREG)")
_PREDICATE = re.compile(r"U?P(?:\d+|T)")
#: the double-precision operations: every register operand is a pair
_DOUBLE = ("DADD", "DMUL", "DFMA", "DMNMX")
#: the stores and atomics whose data operand is as wide as the access (`STG.E.64 [R2.64], R4` reads R4 and R5)
_WIDE_DATA = ("ST", "STG", "STS", "STL", "RED", "ATOM", "ATOMG", "ATOMS")
_REGISTER_ONLY = re.compile(r"(U?R)(\d+)(?:\.\w+)?")
_REGISTER = re.compile(r"\b(U?R)(\d+)(\.64)?")
_ADDRESS = re.compile(r"\[[^\]]*\]")
_MATRIX = re.compile(r"^(?:LDSM|STSM)\.\d+\.MT?88\.(\d)")
#: a convergence subroutine's length at most: its operand moves, `WARPSYNC`, the collective (the return not counted)
_SUBROUTINE = 8
_COLLECTIVE = ("SHFL", "VOTE", "MATCH", "REDUX", "BAR")
_STEP_SHAPE = re.compile(r"^(\d+)x(\d+)x(\d+)$")
_ELEMENT_BYTES = {"F16": 2, "BF16": 2, "TF32": 4, "E4M3": 1, "E5M2": 1, "S8": 1, "U8": 1}
_WIDTH = {"U8": 8, "S8": 8, "U16": 16, "S16": 16, "64": 64, "128": 128}
#: a sync step's opcode names its shape as digits (`HMMA.16816.F32.BF16`: m16 n8 k16; `DMMA.884`; `IMMA.8816.S8.S8`)
_SYNC_SHAPE = re.compile(r"^(16|8)(8)(\d+)$")
_CONVERGENCE = ("BSSY", "BSYNC", "BREAK", "WARPSYNC")
#: a tensor-memory access's columns a lane (`LDTM.x8`: 8 of 32 bits)
_COLUMNS = re.compile(r"^x(\d+)$")


def _access(ins: Instruction) -> MemoryAccess | None:
    if (found := ins.isa.access.get(ins.base)) is None:
        return None
    mods = ins.opcode.split(".")[1:]
    if found[0] == "tensor":
        width = 32 * next((int(m.group(1)) for x in mods if (m := _COLUMNS.match(x))), 1)
    else:
        width = next((_WIDTH[m] for m in mods if m in _WIDTH), 32)
    return MemoryAccess(ins, found[0], found[1], width)


def _target(line: readers.SassLine) -> int | None:
    found = re.findall(r"0x[0-9a-f]+", line.operands)
    return int(found[-1], 16) if found else None


def _label_calls(cfg: readers.Cfg, sass: list[readers.SassLine]) -> readers.Cfg:
    """The graph with each CALL TO A LABEL of the function taken as the jump it is: a `CALL.REL.NOINC` whose target starts a
    block of the graph is how the toolkit leaves a loop through a convergence barrier, and it never returns. The block that holds
    the call ends at it, its successors the label's block and, where the call is predicated, the instruction after it; the
    instructions after the call in its block are a block of their own (`<id>.after`, `<id>.after2`, ...) with what follows. The
    toolkit's graph takes such a call for one that returns."""
    at = {line.address: line for line in sass}
    starts = {b.offsets[0]: b.id for b in cfg.blocks if b.offsets}

    def jump(offset: int) -> readers.SassLine | None:
        line = at.get(offset)
        return line if line is not None and line.opcode.split(".")[0] == "CALL" and _target(line) in starts else None

    if not any(jump(o) for b in cfg.blocks for o in b.offsets):
        return cfg
    blocks, edges = [], []
    for block in cfg.blocks:
        out = [e for e in cfg.edges if e[0] == block.id]
        cuts = [j for j, o in enumerate(block.offsets) if jump(o)]
        if not cuts:
            blocks.append(block)
            edges += out
            continue
        bounds = [0] + [j + 1 for j in cuts] + ([len(block.offsets)] if cuts[-1] != len(block.offsets) - 1 else [])
        ids = [block.id] + [f"{block.id}.after" + (str(n + 1) if n else "") for n in range(len(bounds) - 2)]
        for n, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
            blocks.append(readers.CfgBlock(ids[n], block.offsets[lo:hi]))
            call = jump(block.offsets[hi - 1])
            if call is None:
                edges += [(ids[n], b) for _, b in out]
                continue
            edges.append((ids[n], starts[_target(call)]))
            nxt = ids[n + 1] if n + 1 < len(ids) else starts.get(call.address + 0x10)
            if call.predicate not in ("", "@PT") and nxt is not None:
                edges.append((ids[n], nxt))
    return readers.Cfg(cfg.entry, tuple(blocks), tuple(dict.fromkeys(edges)))


def _call_marks(marks: Mapping[int, readers.Marks], sass: list[readers.SassLine], outlined: set[int],
                labels: set[int]) -> dict[int, readers.Marks]:
    """The life-range marks with each call's made what the call does: the listing marks every call as writing the calling
    convention's clobbered registers, which a call never touches. A call to a subroutine (its target in the code after the graph's
    last instruction) reads and writes what its body does, from the target to its `RET`; a call to a label of the function is a
    jump (`_label_calls`) and reads and writes nothing."""
    found = dict(marks)
    order = [line.address for line in sass]
    for line in sass:
        if line.opcode.split(".")[0] != "CALL" or (target := _target(line)) is None:
            continue
        if target in labels:
            found[line.address] = readers.Marks(frozenset(), frozenset())
        elif target in outlined:
            reads, writes = set(), set()
            for body in sass[order.index(target):]:
                own = marks.get(body.address, readers.Marks(frozenset(), frozenset()))
                reads |= own.reads
                writes |= own.writes
                if body.opcode.split(".")[0] == "RET":
                    break
            found[line.address] = readers.Marks(frozenset(reads), frozenset(writes))
    return found


def build_kernel(name: str, sass: list[readers.SassLine], cfg: readers.Cfg, usage: readers.Usage,
                 demangled: str | None = None, lines: Mapping[int, tuple[str, int]] | None = None,
                 marks: Mapping[int, readers.Marks] | None = None, arch: str | None = None) -> Kernel:
    """One kernel from its listing's instructions, its graph and its resource report, and optionally the source lines and the
    life-range marks of its instructions, its opcodes read by the instruction table of `arch` (`isa.of`: the architecture its
    listing names; None, every architecture's table together). The graph's instruction offsets must be the listing's addresses, no more and no
    fewer, except the padding after the last of them (a self-branch and `NOP`s the graph does not hold) which is dropped. A
    call to a label of the function is a jump (`_label_calls`)."""
    cfg = _label_calls(cfg, sass)
    owner = {}
    for block in cfg.blocks:
        for offset in block.offsets:
            if offset in owner:
                raise ModelError(f"{name}: offset {offset:#x} is in two blocks")
            owner[offset] = block.id
    last = max(owner, default=-1)
    tail = [line for line in sass if line.address > last]
    sass = [line for line in sass if line.address <= last]
    # What follows the graph's last instruction: the bodies the toolkit's graph does not hold (a convergence subroutine a
    # `CALL` reaches) and then the padding (a self-branch and `NOP`s). The bodies are kept, in a block of their own; the
    # padding is dropped.
    stop = next((k for k, line in enumerate(tail) if line.opcode == "BRA" and line.operands.strip() == hex(line.address)), len(tail))
    outlined = tail[:stop]
    while outlined and outlined[-1].opcode == "NOP":
        outlined.pop()
    for line in outlined:
        owner[line.address] = OUTLINED
    sass += outlined
    addresses = {line.address for line in sass}
    if set(owner) != addresses:
        odd = sorted(set(owner) ^ addresses)[:4]
        raise ModelError(f"{name}: the graph and the listing disagree at {[hex(a) for a in odd]}")
    table = isa_mod.of(arch)
    instructions = tuple(Instruction(s.address, s.predicate, s.opcode, s.operands, owner[s.address], table) for s in sass)
    by_block: dict[str, list[Instruction]] = {b.id: [] for b in cfg.blocks}
    if outlined:
        by_block[OUTLINED] = []
    for ins in instructions:
        by_block[ins.block].append(ins)
    successors: dict[str, list[str]] = {b.id: [] for b in cfg.blocks}
    if outlined:
        successors[OUTLINED] = []
    for a, b in cfg.edges:
        if a not in successors or b not in successors:
            raise ModelError(f"{name}: edge {a} -> {b} names a block the graph does not hold")
        successors[a].append(b)

    found = loops_mod.natural_loops(cfg.entry, list(cfg.edges))
    first = {bid: (body[0].address if body else -1) for bid, body in by_block.items()}
    spin = {lp.header: table.trywait is not None and any(i.opcode == table.trywait for b in lp.blocks for i in by_block[b])
            and all(i.opcode in table.spin for b in lp.blocks for i in by_block[b]) for lp in found}
    model_loops = tuple(sorted((Loop(lp.header, first[lp.header], lp.blocks, lp.tails, spin[lp.header]) for lp in found),
                               key=lambda lp: lp.address))
    innermost: dict[str, str] = {}
    for lp in sorted(model_loops, key=lambda lp: -len(lp.blocks)):   # larger first, so a smaller loop overwrites
        for bid in lp.blocks:
            innermost[bid] = lp.header
    cold = cold_blocks(cfg.entry, by_block, successors)
    blocks = tuple(Block(b.id, by_block[b.id][0].address if by_block[b.id] else -1,
                         by_block[b.id][-1].address if by_block[b.id] else -1, tuple(by_block[b.id]),
                         tuple(successors[b.id]), innermost.get(b.id), b.id in cold) for b in cfg.blocks)
    if outlined:
        blocks += (Block(OUTLINED, outlined[0].address, outlined[-1].address, tuple(by_block[OUTLINED]), (), None, True),)

    steps = tuple(_step(i) for i in instructions if i.base in table.steps)
    waits = tuple(TensorWait(i, left) for i in instructions if table.wait is not None and i.opcode.startswith(table.wait)
                  and (left := table.wait_left(i.operands)) is not None)
    accesses = tuple(a for i in instructions if (a := _access(i)))
    return Kernel(
        name=name, demangled=demangled or name, instructions=instructions, blocks=blocks, loops=model_loops,
        steps=steps, waits=waits,
        arrives=tuple(i for i in instructions if table.arrive is not None and i.opcode.startswith(table.arrive)),
        accesses=accesses,
        barriers=tuple(i for i in instructions if i.base in table.barriers),
        convergence=tuple(i for i in instructions
                          if i.base in _CONVERGENCE or (i.base == "BRA" and "DIV" in i.opcode.split(".")[1:])),
        fences=tuple(i for i in instructions if i.base == "FENCE"),
        calls=_calls(instructions, {b.id: b for b in blocks}),
        regions=_regions(blocks, model_loops, tuple(s for s in steps if s.kind in WARP_ISSUED), accesses),
        registers=usage.registers, stack_bytes=usage.stack, shared_bytes=usage.shared,
        lines=dict(lines or {}), architecture=isa_mod.architecture(arch) if arch is not None else None,
        marks=_call_marks(marks, sass, {line.address for line in outlined}, {b.offsets[0] for b in cfg.blocks if b.offsets})
        if marks is not None else {})


def _step(ins: Instruction) -> TensorStep:
    """A tensor step with its kind, shape, the bytes it reads through descriptors, and whether it is the empty group."""
    mods = ins.opcode.split(".")[1:]
    kind = ins.isa.steps[ins.base]
    if kind == "mbarrier":
        return TensorStep(ins, False, None, None, False, kind)
    if kind == "sync":
        shape = next(((int(m.group(1)), int(m.group(2)), int(m.group(3))) for x in mods if (m := _SYNC_SHAPE.match(x))), None)
        return TensorStep(ins, False, shape, 0, False, "sync")
    shape = next(((int(m.group(1)), int(m.group(2)), int(m.group(3))) for x in mods if (m := _STEP_SHAPE.match(x))), None)
    operands = [o.strip() for o in ins.operands.split(",")]
    null = len(operands) > 1 and operands[0] == "RZ" and operands[1] == "gdesc[URZ]"
    size = next((_ELEMENT_BYTES[x] for x in reversed(mods) if x in _ELEMENT_BYTES), None)
    own = None
    if shape and size and len(operands) >= 3:
        (m_, n, k) = shape
        if operands[1].startswith("gdesc["):
            own = (m_ * k + k * n) * size                         # A and B both in shared memory
        elif operands[2].startswith("gdesc[") and re.fullmatch(r"R(?:\d+|Z)", operands[1]):
            own = k * n * size                                    # A in registers, B alone shared
    return TensorStep(ins, "gsb0" in ins.operands, shape, own, null, "async")


def cold_blocks(entry: str, by_block: dict[str, list[Instruction]], successors: dict[str, list[str]]) -> set[str]:
    """The blocks no path from the entry reaches without a fallback a converged warp does not take: the target of a
    `BRA.DIV`, the fall-through of a `BRA.CONV`, the target of a branch under the always-false predicate `@!PT`. A block
    no edge reaches is cold too."""
    starts = {body[0].address: bid for bid, body in by_block.items() if body}
    live: dict[str, list[str]] = {b: [] for b in successors}
    for bid, succ in successors.items():
        last = by_block[bid][-1] if by_block[bid] else None
        for target in succ:
            taken = last is not None and last.target is not None and starts.get(last.target) == target
            fall = last is not None and starts.get(last.address + 0x10) == target and not (taken and last.target == last.address + 0x10)
            if last is not None and last.base == "BRA":
                mods = last.opcode.split(".")[1:]
                if (last.dead and taken) or ("DIV" in mods and taken) or ("CONV" in mods and fall and not taken):
                    continue
            live[bid].append(target)
    seen, work = {entry}, [entry]
    while work:
        for nxt in live.get(work.pop(), ()):
            if nxt not in seen:
                seen.add(nxt)
                work.append(nxt)
    return set(successors) - seen


#: a branch's predicate written as its first operand (`BRA.U !UP0, 0x1d0`: Blackwell's uniform branch) rather than before it
_OPERAND_PREDICATE = re.compile(r"^!?U?P(?:T|[0-9]+)$")
#: an unpredicated register copy, what may stand between a loop's exit and its back edge in its latch
_COPY = re.compile(r"^(MOV|IMAD\.MOV(\.U32)?)$")


#: the opcodes that move a value and do no arithmetic: a copy, a uniform copy, a vector register into a uniform one, predicates into
#: a register and back
_MOVES = ("MOV", "UMOV", "R2UR", "P2R", "R2P")


def transfer(opcode: str, operands: str) -> bool:
    """A TRANSFER: an instruction that moves a value between registers, or sets one to a constant, and does no arithmetic, whatever
    unit issues it: `MOV`, `UMOV`, `R2UR`, `P2R`, `R2P`; the integer multiply-add written as a move (`IMAD.MOV.U32 Rd, RZ, RZ, Rs`, a
    register, a constant or zero; `IMAD.U32 Rd, RZ, RZ, URs` and any `IMAD` whose two factors are `RZ`: a uniform register into a
    vector one); and a pair zeroed (`CS2R Rd, SRZ`). A comparison of loops or listings counts these apart from integer work: an
    `IMAD.U32 R5, R4, 0x10000, RZ` is a multiply, `CS2R R4, SR_CLOCKLO` a clock read."""
    base = opcode.split(".")[0]
    ops = [o.strip() for o in operands.split(",")]
    if base in _MOVES:
        return True
    if base == "IMAD":
        mods = opcode.split(".")[1:]
        return "MOV" in mods or (not {"WIDE", "HI", "X", "IADD", "SHL"} & set(mods) and ops[1:3] == ["RZ", "RZ"])
    return base == "CS2R" and ops[-1:] == ["SRZ"]


_PREDICATE_TOKEN = re.compile(r"\bU?P\d+\b")
_COMPARE = re.compile(r"U?(?:[IFDH]SETP2?|PSETP|PLOP3)")
#: the opcodes that write a predicate after their destination: an add's carry-out (`IADD3 R4, P0, R2, R3, RZ`), a barrier
#: reduction's result (`B2R.RESULT RZ, P1`)
_AFTER_DESTINATION = ("IADD3", "UIADD3", "LEA", "ULEA", "IMAD", "UIMAD", "B2R")


def predicate_defs(ins: Instruction) -> frozenset[str]:
    """The predicates an instruction writes: the first two operands of a compare (`ISETP.GE.AND P0, PT, R1, R2, PT`), the leading
    predicate operands of the rest (`LOP3.LUT P0, R6, ...`, `SHFL.IDX PT, R3, ...`), and those after the destination of an add (its
    carry-outs, `IADD3 R4, P0, R2, R3, RZ`) and of a barrier reduction's result (`B2R.RESULT RZ, P1`). `PT` is none."""
    if ins.dead or ins.base in ins.isa.no_destination:
        return frozenset()
    ops = [o.strip() for o in ins.operands.split(",")]
    if _COMPARE.fullmatch(ins.base):
        return frozenset(o for o in ops[:2] if _PREDICATE_TOKEN.fullmatch(o))
    named = lambda o: bool(_PREDICATE_TOKEN.fullmatch(o.lstrip("!"))) or o in ("PT", "UPT")
    found, at = [], 0
    while at < len(ops) and named(ops[at]):
        found.append(ops[at])
        at += 1
    if ins.base in _AFTER_DESTINATION and at == 0:
        at = 1
        while at < len(ops) and named(ops[at]):
            found.append(ops[at])
            at += 1
    return frozenset(o for o in found if o not in ("PT", "UPT"))


def predicate_uses(ins: Instruction) -> frozenset[str]:
    """The predicates an instruction reads: its guard and every predicate operand it does not write."""
    named = set(_PREDICATE_TOKEN.findall(f"{ins.predicate} {ins.operands}"))
    return frozenset(named) - predicate_defs(ins) if not ins.dead else frozenset()


def conditional_branch(ins: Instruction) -> bool:
    """A `BRA` (or uniform `BRA.U`) under a predicate, before it (`@!P0 BRA`) or as its first operand (`BRA.U !UP0, ...`); not
    the convergence guards `BRA.DIV` and `BRA.CONV`, and not one under `@!PT` (dead code)."""
    mods = ins.opcode.split(".")[1:]
    if ins.base != "BRA" or ins.dead or any(m in ("DIV", "CONV") for m in mods):
        return False
    ops = [o.strip() for o in ins.operands.split(",")]
    return bool(ins.predicate and ins.predicate != "@PT") or (len(ops) > 1 and bool(_OPERAND_PREDICATE.match(ops[0])))


def loop_branches(body: Sequence[Instruction]) -> list[Instruction]:
    """THE BRANCHES OF A LOOP'S BODY (`body`: the instructions of its blocks a converged warp runs, dead ones left out, in address
    order): each convergence barrier (`BSSY`) and each forward conditional branch (`conditional_branch`, to a higher address).
    Not counted: the conditional back edge (a backward branch), the `BRA.DIV`/`BRA.CONV` guards of a collective's cold fallback,
    and the loop's exit laid out as its LATCH: a forward conditional branch out past the body's last instruction, followed by
    nothing but unpredicated register copies and the unconditional back edge, the body's last instruction."""
    if not body:
        return []
    last = body[-1]
    latch = last.predicate == "" and not conditional_branch(last)
    found = []
    for j, ins in enumerate(body[:-1]):
        forward = conditional_branch(ins) and ins.target is not None and ins.target > ins.address
        copies = all(_COPY.match(i.opcode) and i.predicate == "" for i in body[j + 1:-1])
        if forward and latch and ins.target > last.address and copies:
            continue
        if ins.base == "BSSY" or forward:
            found.append(ins)
    return found


def loop_body(kernel: "Kernel", lp: Loop) -> list[Instruction]:
    """A loop's instructions a converged warp runs, in address order: those of its blocks that are not cold, dead ones left
    out (an inner loop's included)."""
    return sorted((i for b in lp.blocks if not (blk := kernel.block(b)).cold for i in blk.instructions if not i.dead),
                  key=lambda i: i.address)


def listed_blocks(body: Sequence[Instruction], jumps: frozenset[int] = frozenset()) -> tuple[dict[str, list[Instruction]], dict[int, str]]:
    """THE BASIC BLOCKS OF A LISTED FUNCTION'S BODY (instructions whose branch targets are addresses, `resolved`): a block starts at
    the first instruction, at an address a branch, call or convergence barrier names and after a `BRA`, `EXIT`, `RET`, `BSYNC`, `JMP` or
    `BRX`, and after each address of `jumps` (a call that never returns). Block id (`B0`, `B1`, ... in address order) -> its instructions, and instruction address -> its block's id."""
    leaders = {body[0].address}
    for k, ins in enumerate(body):
        if (ins.base in ("BRA", "EXIT", "RET", "BSYNC", "JMP", "BRX") or ins.address in jumps) and k + 1 < len(body):
            leaders.add(body[k + 1].address)
        if ins.base in ("BRA", "BSSY", "CALL", "JMP") and ins.target is not None:
            leaders.add(ins.target)
    by_block: dict[str, list[Instruction]] = {}
    owner: dict[int, str] = {}
    bid = ""
    for ins in body:
        if ins.address in leaders:
            bid = f"B{len(by_block)}"
        by_block.setdefault(bid, []).append(ins)
        owner[ins.address] = bid
    return by_block, owner


def cold_addresses(sass: Sequence[readers.SassLine], labels: Mapping[str, int]) -> set[int]:
    """THE COLD INSTRUCTIONS OF A LISTING, with no graph file: the addresses of the instructions of a function listed by `nvdisasm`
    (`readers.listed_sass`, its `labels` the targets its branches name) that `cold_blocks` calls cold. The blocks are the listing's
    own: one starts at the first instruction, at a branch's target and after a branch; its successors are the branch's target, its
    fall-through where the branch is predicated or is none, and what a `BSSY` or a `CALL` in it names; a listing that names a label it
    does not define has no cold instruction. The function's tail (the
    self-branch and the `NOP`s after it) is no block."""
    body = [Instruction(s.address, s.predicate, s.opcode, resolved(s, labels), "") for s in without_padding(sass, labels)]
    if not body or any(i.base in ("BRA", "BSSY", "CALL", "JMP") and ".L_" in i.operands for i in body):
        return set()          # a label the listing does not define (a listing cut short): no block is called cold
    by_block, owner = listed_blocks(body)
    successors: dict[str, list[str]] = {bid: [] for bid in by_block}
    for bid, ins_list in by_block.items():
        last = ins_list[-1]
        extra = {owner[i.target] for i in ins_list if i.base in ("BSSY", "CALL") and i.target in owner}
        if last.base in ("BRA", "JMP") and last.target in owner:
            successors[bid].append(owner[last.target])
        ends = last.base in ("EXIT", "RET", "BSYNC") or (last.base in ("BRA", "JMP") and not last.predicate)
        nxt = last.address + 0x10
        if (not ends or last.predicate) and nxt in owner:
            successors[bid].append(owner[nxt])
        successors[bid] += sorted(extra - set(successors[bid]))
    cold = cold_blocks(next(iter(by_block)), by_block, successors)
    return {i.address for bid in cold for i in by_block[bid]}


def without_padding(sass: Sequence[readers.SassLine], labels: Mapping[str, int]) -> Sequence[readers.SassLine]:
    """A listed function's instructions up to its tail: the branch to itself the function ends in and the `NOP`s after it."""
    stop = next((k for k, s in enumerate(sass) if s.opcode == "BRA" and not s.predicate and _label_of(s, labels) == s.address),
                len(sass))
    return sass[:stop]


def _label_of(line: readers.SassLine, labels: Mapping[str, int]) -> int | None:
    found = re.search(r"\.L_\w+", line.operands)
    return labels.get(found.group(0)) if found else None


def resolved(line: readers.SassLine, labels: Mapping[str, int]) -> str:
    """The operands with a label named by a branch written as the address it stands at (`(.L_x_3)` as `0x2a0`), as `cuobjdump -sass`
    writes it."""
    return re.sub(r"`?\((\.L_\w+)\)", lambda m: hex(labels[m.group(1)]) if m.group(1) in labels else m.group(0), line.operands)


def _calls(instructions: tuple[Instruction, ...], blocks: dict[str, Block]) -> tuple[Call, ...]:
    """Each `CALL`, and whether its target is a convergence subroutine."""
    at = {ins.address: k for k, ins in enumerate(instructions)}

    def subroutine(target: int | None) -> bool:
        if target not in at:
            return False
        body = []
        for ins in instructions[at[target]:at[target] + _SUBROUTINE + 1]:
            if ins.base == "RET":
                return any(i.base == "WARPSYNC" for i in body) and any(i.base in _COLLECTIVE for i in body)
            body.append(ins)
        return False

    return tuple(Call(i, i.target, subroutine(i.target), not blocks[i.block].cold and not i.dead)
                 for i in instructions if i.base == "CALL")


def _regions(blocks: tuple[Block, ...], loops: tuple[Loop, ...], steps: tuple[TensorStep, ...],
             accesses: tuple[MemoryAccess, ...]) -> tuple[StepRegion, ...]:
    """The step regions (`StepRegion`): each innermost natural loop holding a step, then each step outside them."""
    by_ins = {s.instruction.address: s for s in steps}
    access = {a.instruction.address: a for a in accesses}
    by_id = {b.id: b for b in blocks}

    def holds(lp: Loop) -> bool:
        return any(i.address in by_ins and not by_ins[i.address].null and not i.dead
                   for b in lp.blocks for i in by_id[b].instructions)

    holding = [lp for lp in loops if holds(lp)]
    inner = [lp for lp in holding if not any(o is not lp and o.blocks < lp.blocks for o in holding)]

    def region(kind: str, body: list[Instruction]) -> StepRegion:
        tensor = tuple(by_ins[i.address] for i in body if i.address in by_ins)
        return StepRegion(kind, body[0].address, sum(not t.null for t in tensor), tuple(body),
                          tuple(access[i.address] for i in body if i.address in access), tensor)

    found, inside = [], set()
    for lp in inner:
        body = sorted((i for b in lp.blocks if not by_id[b].cold for i in by_id[b].instructions if not i.dead),
                      key=lambda i: i.address)
        inside |= {b for b in lp.blocks}
        found.append(region("loop", body))
    for block in blocks:
        if block.id in inside or block.cold:
            continue
        start = 0
        for k, ins in enumerate(block.instructions):
            if ins.address in by_ins and not by_ins[ins.address].null and not ins.dead:
                found.append(region("unrolled", [i for i in block.instructions[start:k + 1] if not i.dead]))
                start = k + 1
    return tuple(sorted(found, key=lambda r: r.address))


def kernels_from_text(sass: str, cfg: str, res: str, names: str | None = None, lines_text: str | None = None,
                      life_text: str | None = None, arch: str | None = None) -> dict[str, Kernel]:
    """Every kernel of the tools' texts (`names`: `c++filt`'s answer, a line for each function of the listing in its
    order; none: the mangled name stands for the demangled one; `lines_text`: the disassembly with source-line marks, read for
    each instruction's line and its inline chain (`lines`, `frames`), none: the kernels know no source lines; `life_text`: the life-range listing (`nvdisasm --print-life-ranges`), none: an instruction's
    registers are its operands'; `arch`: the architecture to read every function as, else the one the listing names before it,
    `readers.sass_architectures`, else every architecture's table together). A function the listing holds and the graph or the resource report lacks is an error, and so is
    one the life-range listing lacks where one is given."""
    lines, graphs, usage = readers.sass_functions(sass), readers.cfg_functions(cfg), readers.res_usage(res)
    archs = readers.sass_architectures(sass)
    code = readers.sass_code(sass)
    encodings = readers.sass_encodings(sass)
    pretty = readers.demangled(names, list(lines)) if names is not None else {}
    places = readers.source_lines(lines_text) if lines_text is not None else {}
    chains = readers.inline_frames(lines_text) if lines_text is not None else {}
    ranges = readers.life_ranges(life_text) if life_text is not None else None
    kernels = {}
    for name, body in lines.items():
        if name not in graphs or name not in usage:
            raise ModelError(f"{name}: the listing has it, the graph or the resource report does not")
        if ranges is not None and name not in ranges:
            raise ModelError(f"{name}: the listing has it, the life-range listing does not")
        kernels[name] = replace(build_kernel(name, body, graphs[name], usage[name], pretty.get(name), places.get(name),
                                             ranges[name] if ranges is not None else None, arch or archs.get(name)),
                                code=code.get(name),
                                frames=dict(chains.get(name, {})),
                                controls={a: readers.control(w[1]) for a, w in encodings.get(name, {}).items()})
    return kernels
