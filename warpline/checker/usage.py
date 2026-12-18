"""THE RUN'S USAGE: what one launch EXECUTED, read from the profiler's source page (`ncu.source_rows`: a row an instruction,
its executions and the memory it touched) and summed for the kernel and, with the binary's line listing, for each of its
regions (`regions.placed`): the input of the run's floor (`warpline.floor.run_floor`, docs/specs/floor/floor.md#the-runs-floor).
Reads text, runs nothing.

AN INSTRUCTION IS CLASSED ONCE, by the checker's opcode table (`model.instruction_class`, the classes a static manifest's loops
are counted in, spelled as their `class/<name>` figures are: `integer_address`, `shared_load`, ...), and counted in its kind:

- `issue/<class>`: its warp instructions executed, every class but `tensor`, but a wait's RETRIES (`retries`);
- `tensor/<shape>.<dtype>`: a tensor instruction's executions, MMA warp instructions (a warpgroup MMA one of each of its 4
  warps'), its shape and its types read off its opcode (`tensor_key`: `HGMMA.64x64x16.F32.BF16` is `m64n64k16.bf16.f32`); a
  Blackwell step's (`tcgen05.mma`, `UTCHMMA`: no shape in its opcode) off its instruction descriptor where that is a constant
  the page's own graph holds (`tcgen05.steps`), with the situation it states, where its A comes from
  (`m128n64k16.bf16.f32@a_tmem=true`), or the SET of shapes its descriptor's constants decode to where it is one of several
  chosen at run time (`m128n72k16.bf16.f32|m64n72k16.bf16.f32@a_tmem=true`), which the floor prices at the cheapest of the
  set's rows; an MMA whose shape is read off neither is UNKEYED, `tensor/<opcode>` (`tensor/UTCHMMA`), which no card's row
  prices: the floor names it unpriced and counts its warp instructions at the front end's cap;
- `shared/read`, `shared/write`: the bytes of its shared-memory wavefronts (each the counters' bytes a wavefront,
  `warpline.floor.COUNTERS`), a store's (`STS`, `STSM`: what the counter of shared writes counts) written, every other's read
  (an atomic counted once), but an asynchronous copy's;
- `shared_port/<op>`: AN ASYNCHRONOUS COPY'S LANDING (`LDGSTS`), neither a shared read nor a write: the bytes it lands at the
  shared-memory port, its threads executed times its access's size (`LDGSTS.BYPASS` is `cp.async.cg`, `LDGSTS` `cp.async.ca`,
  the card's `shared.port` costs' ops). Its data-stage wavefronts (the page's L1 Wavefronts Shared: about 19 a 512-byte copy
  where 4 are ideal, on an H100) are no write the counter of shared writes counts, and are kept as a figure, never priced;
- `l2/bytes`: the bytes of the L2 sectors its global and local accesses asked for (the counters' bytes a sector), loads and
  stores alike (an L2 row prices both). The page's sectors are THEORETICAL: what the addresses ask, as if the L1 served none;
  where the L1 hits, they are more than the L2 moved.

A WAIT'S RETRIES are the executions of a barrier try-wait's retry loop (`retry_rows`: a branch back over a try-wait and nothing
but the wait's own moves, yields, sleeps and branches): how often a waiting warp tries again is the time it waited, and the
profiler's per-instruction counting stretches that time (on an H100 the page's retries were 18.7 million of its 85.2 million
instructions, where the hardware's counter of every instruction, `sm__inst_executed.sum`, read 66.4 million). The floor counts
them none, their least.

`page` (the floor's figures, not its usage): every instruction the page counted (`instructions`, the retries and the MMAs in
it), the retries (`retries`) and the copies' data-stage wavefronts (`copies/wavefronts`, `copies/ideal`). `kinds` (not written
to the manifest) is each class's opcodes' executions by their base (`integer_address/POPC`), the retries in them: what the floor
says of a kind slower than its class's row.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from .. import floor
from . import isa, model, ncu, regions as regions_mod, tcgen05
from .readers import ReaderError

#: a warpgroup MMA's shape modifier (`64x64x16`) and a warp MMA's (`16816`: m16 n8 k16)
_GROUP_SHAPE = re.compile(r"^(\d+)x(\d+)x(\d+)$")
_WARP_SHAPE = re.compile(r"^(16|8)(8)(\d+)$")
#: the types an MMA's opcode names, the accumulator's first and then the inputs'
_TYPES = ("F64", "F32", "F16", "BF16", "TF32", "S32", "S8", "U8", "S4", "U4", "E4M3", "E5M2", "B1")
#: what an MMA's inputs are where its opcode names its accumulator alone (`HMMA.16816.F32` multiplies halves)
_DEFAULT_INPUT = {"HMMA": "F16", "HGMMA": "F16", "DMMA": "F64"}
#: the opcodes (by their base) whose shared-memory wavefronts are writes: the stores the counter of shared writes counts
#: (`l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st`: STS, ST, STSM), never an asynchronous copy's landing
_SHARED_WRITES = frozenset({"STS", "STSM"})
#: an asynchronous copy's op as the card's `shared.port` costs name it: `LDGSTS.BYPASS` (16 bytes, past the L1) is
#: `cp.async.cg`, any other `LDGSTS` `cp.async.ca`
_COPY_OPS = {True: "cp.async.cg", False: "cp.async.ca"}
#: what a wait's retry loop holds besides its try-wait: the moves that form the barrier's address, the toolkit's yield and
#: sleep and the branches (the spin loop's of every architecture's table, `isa.JOINED.spin`, with the yield the toolkit places in an
#: out-of-line retry)
_RETRY_OPS = frozenset({*isa.JOINED.spin, "YIELD", "NANOSLEEP"})
#: a branch's target: the last address its source names (`@!P0 BRA 0x7808279e1c0`, ``BRA `(.L_x_0) 0x7808279e3b0``)
_TARGET = re.compile(r"0x([0-9a-fA-F]+)\s*$")
#: an instruction's bytes (every architecture since Volta's): the step between a function's consecutive instructions
_STEP = 16


def spelled(klass: str) -> str:
    """A class as a manifest's figures spell it: `integer/address` is `integer_address`."""
    return re.sub(r"[^A-Za-z0-9]+", "_", klass)


def tensor_key(opcode: str) -> tuple[str, str] | None:
    """A tensor instruction's shape and types as a card's `tensor` rows key them (`HGMMA.64x64x16.F32.BF16` is `("m64n64k16",
    "bf16.f32")`, `HMMA.16816.F32` `("m16n8k16", "f16.f32")`), or None where its opcode does not name them."""
    base, *mods = opcode.split(".")
    shape = next((m.groups() for x in mods if (m := _GROUP_SHAPE.match(x) or _WARP_SHAPE.match(x))), None)
    types = [x for x in mods if x in _TYPES]
    if shape is None or not types:
        return None
    accumulator, inputs = types[0], types[1:] or [_DEFAULT_INPUT.get(base, types[0])]
    return f"m{shape[0]}n{shape[1]}k{shape[2]}", f"{inputs[0].lower()}.{accumulator.lower()}"


def _per(stream: str) -> float:
    """The bytes a counted unit of `stream` is (`warpline.floor.COUNTERS`: a shared wavefront's, an L2 sector's)."""
    return next(c.per for c in floor.COUNTERS if c.stream == stream)


def copy_op(opcode: str) -> str | None:
    """The `shared.port` op of an asynchronous copy's opcode (`LDGSTS.E.BYPASS.128` is `cp.async.cg`, `LDGSTS.E`
    `cp.async.ca`), None for any other instruction."""
    base, *mods = opcode.split(".")
    return _COPY_OPS["BYPASS" in mods] if base == ncu.COPY_OPCODE else None


def retry_rows(rows: list[ncu.SourceRow]) -> frozenset[int]:
    """The addresses of the rows a wait's retry loop holds: each branch back (its target at or before it, the page's own
    address) whose span, the target to the branch, is the page's every instruction between them (one each `_STEP` bytes: a
    page cut short holds no loop it does not hold whole) and holds a try-wait and nothing but `_RETRY_OPS`."""
    ordered = sorted(rows, key=lambda r: r.address)
    out: set[int] = set()
    for i, row in enumerate(ordered):
        if row.opcode != "BRA" or not (found := _TARGET.search(row.source)):
            continue
        target = int(found[1], 16)
        if target > row.address:
            continue
        span = [r for r in ordered[:i + 1] if r.address >= target]
        whole = span[0].address == target and all(b.address - a.address == _STEP for a, b in zip(span, span[1:]))
        if whole and any(r.opcode == isa.JOINED.trywait for r in span) and all(r.opcode in _RETRY_OPS for r in span):
            out.update(r.address for r in span)
    return frozenset(out)


def tensor_name(op: str, step: tcgen05.Step | None = None) -> str:
    """A tensor instruction's usage key: its shape and types (`tensor_key`, or a Blackwell step's descriptor's with its
    situation, `step.key`, a set of constants' its members' joined), else its opcode's base, UNKEYED (`UTCHMMA`)."""
    if step is not None:
        return step.key or op.split(".")[0]
    key = tensor_key(op)
    return ".".join(key) if key else op.split(".")[0]


def blackwell_steps(rows: list[ncu.SourceRow]) -> dict[int, tcgen05.Step]:
    """The page's tcgen05 MMAs, each keyed off its instruction descriptor where the page's own graph holds it as a constant
    (`tcgen05.steps`); every one unkeyed where the page holds no graph."""
    if not any(r.opcode.split(".")[0] in tcgen05.STEPS for r in rows):
        return {}
    g = tcgen05.graph_of((r.address, r.source) for r in rows)
    if g is not None:
        return tcgen05.steps(g)
    return {r.address: tcgen05.Step(r.address, r.opcode, None, None, tcgen05.a_tmem(r.source.split(r.opcode, 1)[-1]), None,
                                    "the page holds no graph to follow its descriptor in")
            for r in rows if r.opcode.split(".")[0] in tcgen05.STEPS}


def usage_of(rows: list[ncu.SourceRow], sectors: bool, retries: frozenset[int] = frozenset(),
             steps: dict[int, tcgen05.Step] | None = None) -> dict:
    """The rows' usage (`issue`, `tensor`, `shared`, `shared_port`, `l2`; the L2's only where the page exports its sectors), the
    page's figures (`page`) and `kinds`; `retries` the addresses of a wait's retry loops (`retry_rows`, of the whole page) and
    `steps` its Blackwell steps (`blackwell_steps`, of the whole page)."""
    steps = steps or {}
    issue: dict[str, int] = {}
    tensor: dict[str, int] = {}
    kinds: dict[str, dict[str, int]] = {}
    shared = {"read": 0.0, "write": 0.0}
    port: dict[str, float] = {}
    l2 = 0.0
    page = {"instructions": 0, "retries": 0, "copies": {"wavefronts": 0, "ideal": 0}}
    for row in rows:
        op = row.opcode
        base = op.split(".")[0]
        if row.executed:
            klass = spelled(model.instruction_class(op))
            mine = kinds.setdefault(klass, {})
            mine[base] = mine.get(base, 0) + row.executed
            page["instructions"] += row.executed
            if row.address in retries:
                page["retries"] += row.executed
            elif klass == "tensor":
                name = tensor_name(op, steps.get(row.address))
                tensor[name] = tensor.get(name, 0) + row.executed
            else:
                issue[klass] = issue.get(klass, 0) + row.executed
        if (copy := copy_op(op)) is not None:
            if row.lanes:
                port[copy] = port.get(copy, 0.0) + row.lanes * row.size / 8
            page["copies"]["wavefronts"] += row.wavefronts
            page["copies"]["ideal"] += row.ideal
        elif row.wavefronts:
            shared["write" if base in _SHARED_WRITES else "read"] += row.wavefronts * _per("shared.read")
        if row.sectors:
            l2 += row.sectors * _per("l2")
    out = {"issue": dict(sorted(issue.items())), "tensor": dict(sorted(tensor.items())), "shared": shared,
           "shared_port": dict(sorted(port.items()))}
    if sectors:
        out["l2"] = {"bytes": l2}
    return out | {"page": page, "kinds": {k: dict(sorted(v.items())) for k, v in sorted(kinds.items())}}


def run_usage(texts: list[str], place: str | None, listing: str | None = None, root: Path | None = None,
              demangle: Callable[[list[str]], dict[str, str]] | None = None) -> tuple[dict, dict | None, list[str]]:
    """The launch's usage from its exports' source page of the kernel `place`: the kernel's, each region's where a line listing
    is given (its sources read under `root` for their markers; None without one), and the lines said."""
    page = regions_mod._page(texts, place)
    said = []
    if not page.sectors:
        said.append(f"note: floor: the source page exports no L2 sectors ({', '.join(ncu.L2_COLUMNS)}): the L2's stream is not "
                    f"counted from it")
    retries = retry_rows(list(page.rows))
    steps = blackwell_steps(list(page.rows))
    executed = {r.address for r in page.rows if r.executed}
    said += [f"note: floor: the {s.opcode} at {s.address:#x} is unkeyed (tensor/{s.opcode.split('.')[0]}): {s.why}; no tensor row "
             f"prices it, its warp instructions are counted at the front end's cap" for s in steps.values()
             if s.key is None and s.address in executed]
    kernel = usage_of(list(page.rows), page.sectors, retries, steps)
    if listing is None:
        return kernel, None, said
    if demangle is None:
        raise ReaderError("the regions of a listing of several functions need a demangler")
    _, table = regions_mod._function(listing, page.kernel, demangle)
    marked, _absent = regions_mod.marked_regions([file for chain in table.values() for file, _ in chain], root or Path("."))
    placed, _ = regions_mod.placed(page, table, marked)
    names = (*marked, regions_mod.OTHER)
    by = {n: [row for row, where in placed if where == n] for n in names}
    return kernel, {n: usage_of(by[n], page.sectors, retries, steps) for n in names}, said
