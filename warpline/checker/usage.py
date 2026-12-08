"""THE RUN'S USAGE: what one launch EXECUTED, read from the profiler's source page (`ncu.source_rows`: a row an instruction,
its executions and the memory it touched) and summed for the kernel and, with the binary's line listing, for each of its
regions (`regions.placed`): the input of the run's floor (`warpline.floor.run_floor`, docs/specs/floor/floor.md#the-runs-floor).
Reads text, runs nothing.

AN INSTRUCTION IS CLASSED ONCE, by the checker's opcode table (`model.instruction_class`, the classes a static manifest's loops
are counted in, spelled as their `class/<name>` figures are: `integer_address`, `shared_load`, ...), and counted in its kind:

- `issue/<class>`: its warp instructions executed, every class but `tensor`;
- `tensor/<shape>.<dtype>`: a tensor instruction's executions, MMA warp instructions (a warpgroup MMA one of each of its 4
  warps'), its shape and its types read off its opcode (`tensor_key`: `HGMMA.64x64x16.F32.BF16` is `m64n64k16.bf16.f32`);
- `shared/read`, `shared/write`: the bytes of its shared-memory wavefronts (each the counters' bytes a wavefront,
  `warpline.floor.COUNTERS`), a store's (`STS`, `STSM`, an async copy's landing, `LDGSTS`) written, every other's read (an
  atomic counted once);
- `l2/bytes`: the bytes of the L2 sectors its global and local accesses asked for (the counters' bytes a sector), loads and
  stores alike (an L2 row prices both). The page's sectors are THEORETICAL: what the addresses ask, as if the L1 served none;
  where the L1 hits, they are more than the L2 moved.

`kinds` (not written to the manifest) is each class's opcodes' executions by their base (`integer_address/POPC`): what the
floor says of a kind slower than its class's row.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from .. import floor
from . import model, ncu, regions as regions_mod
from .readers import ReaderError

#: a warpgroup MMA's shape modifier (`64x64x16`) and a warp MMA's (`16816`: m16 n8 k16)
_GROUP_SHAPE = re.compile(r"^(\d+)x(\d+)x(\d+)$")
_WARP_SHAPE = re.compile(r"^(16|8)(8)(\d+)$")
#: the types an MMA's opcode names, the accumulator's first and then the inputs'
_TYPES = ("F64", "F32", "F16", "BF16", "TF32", "S32", "S8", "U8", "S4", "U4", "E4M3", "E5M2", "B1")
#: what an MMA's inputs are where its opcode names its accumulator alone (`HMMA.16816.F32` multiplies halves)
_DEFAULT_INPUT = {"HMMA": "F16", "HGMMA": "F16", "DMMA": "F64"}
#: the warpgroup MMAs, whose shape is `MxNxK`
_GROUP = ("HGMMA", "IGMMA", "QGMMA", "BGMMA")
#: the opcodes (by their base) whose shared-memory wavefronts are writes
_SHARED_WRITES = frozenset({"STS", "STSM", "LDGSTS"})


def spelled(klass: str) -> str:
    """A class as a manifest's figures spell it: `integer/address` is `integer_address`."""
    return re.sub(r"[^A-Za-z0-9]+", "_", klass)


def tensor_key(opcode: str) -> tuple[str, str] | None:
    """A tensor instruction's shape and types as a card's `tensor` rows key them (`HGMMA.64x64x16.F32.BF16` is `("m64n64k16",
    "bf16.f32")`, `HMMA.16816.F32` `("m16n8k16", "f16.f32")`), or None where its opcode does not name them."""
    base, *mods = opcode.split(".")
    shape = next((m.groups() for x in mods if (m := (_GROUP_SHAPE if base in _GROUP else _WARP_SHAPE).match(x))), None)
    types = [x for x in mods if x in _TYPES]
    if shape is None or not types:
        return None
    accumulator, inputs = types[0], types[1:] or [_DEFAULT_INPUT.get(base, types[0])]
    return f"m{shape[0]}n{shape[1]}k{shape[2]}", f"{inputs[0].lower()}.{accumulator.lower()}"


def _per(stream: str) -> float:
    """The bytes a counted unit of `stream` is (`warpline.floor.COUNTERS`: a shared wavefront's, an L2 sector's)."""
    return next(c.per for c in floor.COUNTERS if c.stream == stream)


def usage_of(rows: list[ncu.SourceRow], sectors: bool) -> dict:
    """The rows' usage (`issue`, `tensor`, `shared`, `l2`; the L2's only where the page exports its sectors) and `kinds`."""
    issue: dict[str, int] = {}
    tensor: dict[str, int] = {}
    kinds: dict[str, dict[str, int]] = {}
    shared = {"read": 0.0, "write": 0.0}
    l2 = 0.0
    for row in rows:
        op = row.opcode
        base = op.split(".")[0]
        if row.executed:
            klass = spelled(model.instruction_class(op))
            mine = kinds.setdefault(klass, {})
            mine[base] = mine.get(base, 0) + row.executed
            if klass == "tensor" and (key := tensor_key(op)):
                name = ".".join(key)
                tensor[name] = tensor.get(name, 0) + row.executed
            else:
                issue[klass] = issue.get(klass, 0) + row.executed
        if row.wavefronts:
            shared["write" if base in _SHARED_WRITES else "read"] += row.wavefronts * _per("shared.read")
        if row.sectors:
            l2 += row.sectors * _per("l2")
    out = {"issue": dict(sorted(issue.items())), "tensor": dict(sorted(tensor.items())), "shared": shared}
    if sectors:
        out["l2"] = {"bytes": l2}
    return out | {"kinds": {k: dict(sorted(v.items())) for k, v in sorted(kinds.items())}}


def run_usage(texts: list[str], place: str | None, listing: str | None = None, root: Path | None = None,
              demangle: Callable[[list[str]], dict[str, str]] | None = None) -> tuple[dict, dict | None, list[str]]:
    """The launch's usage from its exports' source page of the kernel `place`: the kernel's, each region's where a line listing
    is given (its sources read under `root` for their markers; None without one), and the lines said."""
    page = regions_mod._page(texts, place)
    said = []
    if not page.sectors:
        said.append(f"note: floor: the source page exports no L2 sectors ({', '.join(ncu.L2_COLUMNS)}): the L2's stream is not "
                    f"counted from it")
    kernel = usage_of(list(page.rows), page.sectors)
    if listing is None:
        return kernel, None, said
    if demangle is None:
        raise ReaderError("the regions of a listing of several functions need a demangler")
    _, table = regions_mod._function(listing, page.kernel, demangle)
    marked, _absent = regions_mod.marked_regions([file for chain in table.values() for file, _ in chain], root or Path("."))
    placed, _ = regions_mod.placed(page, table, marked)
    names = (*marked, regions_mod.OTHER)
    by = {n: [row for row, where in placed if where == n] for n in names}
    return kernel, {n: usage_of(by[n], page.sectors) for n in names}, said
