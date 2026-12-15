"""A REGION'S LINES AND INSTRUCTIONS WITH THEIR SAMPLES: the profiler's source page (`ncu.source_rows`: a row an instruction, its
samples, executions and stall reasons) beside the binary's line listing (`readers.inline_frames`, `readers.listed_instructions`),
each instruction in its region as the run manifest's `regions` places it (`regions.placing`: the innermost line of its inline chain
a `@region` marker names), printed a region at a time. What the regions' totals hide -- one rolled loop of a few instructions, one
wait -- is read here, a source line and an instruction at a time. Reads text, runs nothing.

THE JOIN IS CHECKED, NEVER GUESSED: the source page's rows are the kernel's instructions in the listing's order, so row i is the
listing's instruction i, at the same offset from the function's first (the page's address less its first row's), with the same
opcode (`matched`). A page and a listing that differ in their count, in an opcode or in an offset are refused, naming the first
place they differ: the listing is of another build, or of another function, and no row is read against it.

THE TEXT (`report`), a region at a time, the most sampled first (or the one region asked):

- the region's head: its samples, its share of the kernel's, the warp instructions it executed and its instructions;
- its SOURCE LINES by samples: each line's share of the region's samples, its samples, its instructions, their executions and the
  line's text (read under the sources' root). An instruction's line is the one that places it in its region: an atom inlined
  from a file no region names is its caller's line; in `other`, the instruction's own;
- with `instructions`, its INSTRUCTIONS in the listing's order: the offset, samples, executions, the stall reasons' split of its
  samples, the SASS text and its line;
- a SUMMARY BY OPCODE (the opcode without its modifiers): samples, sites, executions and samples a thousand executions.

WITH NO PROFILE (`sass_view`) the verb prints one kernel's instructions, read from the listing alone: the kernel the demangled name
`place` (`manifest.same_kernel`) or the regex `kernel` names (one function of the listing, else refused), its instructions in address
order grouped by region (the sources' `@region` markers in the order of their files and lines, then `other`), each region a header
line and a line an instruction: its offset, the SASS (predicate, opcode, operands, a label a branch names left as the listing
spells it), its innermost source `file:line` (`frames`: the whole inline chain, innermost first) and `cold` where a converged warp
never runs it (`model.cold_addresses`: a `BRA.DIV` fallback). The listing's encodings, `//##` marks, padding and section headers
are left out.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import model, ncu, readers, regions as regions_mod
from .readers import ReaderError


@dataclass(frozen=True)
class Placed:
    """One instruction of the profile: its row, its offset in the function, its region and the line that places it there (in
    `other`, its own line; None where it has none)."""
    row: ncu.SourceRow
    offset: int
    region: str
    line: tuple[str, int] | None


def matched(page: ncu.SourceProfile, listed: list[tuple[int, str]]) -> None:
    """THE CORRESPONDENCE of a source page and the listing's function (`readers.listed_instructions`): as many rows as
    instructions, and row i at the listing's offset i with its opcode. Refused at the first place they differ."""
    if not page.rows:
        raise ReaderError(f"the source page of {page.kernel!r} has no instruction")
    if len(page.rows) != len(listed):
        raise ReaderError(f"the source page of {page.kernel!r} holds {len(page.rows)} instructions and the listing's function "
                          f"{len(listed)}: the listing is not of the profiled build")
    base = page.rows[0].address
    for i, (row, (offset, opcode)) in enumerate(zip(page.rows, listed)):
        if row.opcode != opcode or row.address - base != offset:
            raise ReaderError(f"instruction {i} differs: the source page's is {row.opcode} at {row.address - base:#06x}, the "
                              f"listing's {opcode} at {offset:#06x}: the listing is not of the profiled build")


def placed(texts: list[str], listing: str, root: Path, place: str | None,
           demangle: Callable[[list[str]], dict[str, str]]) -> tuple[list[Placed], dict[str, tuple[regions_mod.Span, ...]], list[str]]:
    """Each instruction of the profile of the kernel `place` (None: the exports' lone kernel) in its region, the kernel's
    regions (the markers of the sources the listing names, read under `root`) and the lines said; the page and the listing's
    function checked to correspond first (`matched`)."""
    page = regions_mod._page(texts, place)
    name, table = regions_mod._function(listing, page.kernel, demangle)
    listed = readers.listed_instructions(listing)[name]
    matched(page, listed)
    marked, said = regions_mod.marked_regions([file for chain in table.values() for file, _ in chain], root)
    out = []
    for row, (offset, _) in zip(page.rows, listed):
        region, _, line = regions_mod.placing(table.get(offset, ()), marked)
        out.append(Placed(row, offset, region, line))
    return out, marked, said


class _Text:
    """The sources' lines, read under the root once a file (`regions.find_source`); '' for a file that is not there."""

    def __init__(self, root: Path):
        self.root, self.files = root, {}

    def __call__(self, where: tuple[str, int] | None) -> str:
        if where is None:
            return ""
        if where[0] not in self.files:
            found = regions_mod.find_source(where[0], self.root)
            self.files[where[0]] = found.read_text(errors="replace").splitlines() if found else []
        lines = self.files[where[0]]
        return lines[where[1] - 1].strip() if 0 < where[1] <= len(lines) else ""


def _at(where: tuple[str, int] | None) -> str:
    return f"{Path(where[0]).name}:{where[1]}" if where else "(no line)"


def _share(part: float, whole: float) -> str:
    return f"{100 * part / whole:5.1f}%" if whole else "    -"


def _stalls(row: ncu.SourceRow, top: int = 3) -> str:
    """An instruction's samples by stall reason, the largest first, as shares of its samples."""
    if not row.samples:
        return ""
    found = sorted(row.stalls.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    return " ".join(f"{k} {100 * v / row.samples:.0f}%" for k, v in found)


def report(found: list[Placed], marked: dict[str, tuple[regions_mod.Span, ...]], root: Path, region: str | None = None,
           instructions: bool = False, top: int | None = None) -> str:
    """The text of the regions (every one, the most sampled first; or `region` alone): each region's head, its source lines by
    samples (the `top` most sampled where given), its instructions in order with `instructions`, and its summary by opcode."""
    names = [*marked, regions_mod.OTHER]
    if region is not None and region not in names:
        raise ReaderError(f"no region {region!r} in the kernel's sources (its regions: {', '.join(names)})")
    total = sum(p.row.samples for p in found)
    by = {n: [p for p in found if p.region == n] for n in names}
    chosen = [region] if region is not None else sorted(
        (n for n in names if by[n]), key=lambda n: (-sum(p.row.samples for p in by[n]), names.index(n)))
    text = _Text(root)
    out = [f"{total} samples, {len(found)} instructions in {len([n for n in names if by[n]])} region(s)"]
    for name in chosen:
        mine = by[name]
        samples = sum(p.row.samples for p in mine)
        out += ["", f"{name}: {samples} samples, {_share(samples, total).strip()} of the kernel's; "
                    f"{sum(p.row.executed for p in mine)} warp instructions executed; {len(mine)} instructions"]
        if not mine:
            continue
        lines: dict[tuple[str, int] | None, list[Placed]] = {}
        for p in mine:
            lines.setdefault(p.line, []).append(p)
        ranked = sorted(lines.items(), key=lambda kv: (-sum(p.row.samples for p in kv[1]), -sum(p.row.executed for p in kv[1]),
                                                       kv[1][0].offset))
        out.append(f"  {'share':>6} {'samples':>9} {'instr':>6} {'executed':>12}  line")
        for where, ps in ranked[:top] if top else ranked:
            s = sum(p.row.samples for p in ps)
            out.append(f"  {_share(s, samples):>6} {s:>9} {len(ps):>6} {sum(p.row.executed for p in ps):>12}  "
                       f"{_at(where)}  {text(where)}".rstrip())
        if top and len(ranked) > top:
            out.append(f"  ... {len(ranked) - top} more line(s)")
        if instructions:
            out.append(f"  {'offset':>8} {'samples':>9} {'executed':>12}  {'stalls':<36} {'sass':<48} line")
            for p in mine:
                out.append(f"  {p.offset:#08x} {p.row.samples:>9} {p.row.executed:>12}  {_stalls(p.row):<36} "
                           f"{' '.join(p.row.source.split()):<48} {_at(p.line)}")
        kinds: dict[str, list[Placed]] = {}
        for p in mine:
            kinds.setdefault(p.row.opcode.split(".")[0], []).append(p)
        out.append(f"  {'opcode':<12} {'samples':>9} {'sites':>6} {'executed':>12} {'samples/1k':>11}")
        for op, ps in sorted(kinds.items(), key=lambda kv: (-sum(p.row.samples for p in kv[1]), kv[0])):
            s, e = sum(p.row.samples for p in ps), sum(p.row.executed for p in ps)
            out.append(f"  {op:<12} {s:>9} {len(ps):>6} {e:>12} {f'{1000 * s / e:.2f}' if e else '-':>11}")
    return "\n".join(out) + "\n"


def _function_named(listing: str, place: str | None, kernel: str | None,
                    demangle: Callable[[list[str]], dict[str, str]]) -> tuple[str, str]:
    """The listing's one function that `place` (a demangled name, matched as a profile's kernel is: `manifest.same_kernel`) or
    `kernel` (a regex searched in the demangled and the mangled name) names, as (mangled, demangled); the lone function where neither is
    given and the listing holds one. Refused where none or several are named, naming what the listing holds."""
    from .manifest import same_kernel
    names = list(readers.listed_sass(listing))
    if not names:
        raise ReaderError("the listing holds no function (`nvdisasm` of the binary's cubin)")
    known = demangle(names)
    if place is not None:
        found = [n for n in names if same_kernel(place, known[n])]
        what = f"--place {place!r}"
    elif kernel is not None:
        try:
            pattern = re.compile(kernel)
        except re.error as e:
            raise ReaderError(f"--kernel {kernel!r}: {e}") from e
        found = [n for n in names if pattern.search(known[n]) or pattern.search(n)]
        what = f"--kernel {kernel!r}"
    elif len(names) == 1:
        found, what = names, ""
    else:
        raise ReaderError(f"the listing holds {len(names)} functions: name one (--place its demangled name, --kernel a regex)")
    if len(found) != 1:
        shown = lambda picked: ", ".join(known[n] for n in picked[:6]) + (f", ... ({len(picked)} in all)" if len(picked) > 6 else "")
        raise ReaderError(f"{what} names {len(found)} of the listing's {len(names)} functions, not one: "
                          f"{'it holds ' + shown(names) if not found else shown(found)}")
    return found[0], known[found[0]]


def placed_body(body: Sequence[readers.SassLine], table: dict[int, tuple[tuple[str, int], ...]],
                marked: dict[str, tuple[regions_mod.Span, ...]]) -> list[tuple[readers.SassLine, tuple[tuple[str, int], ...], str]]:
    """Each instruction of a listed function's body with its inline chain (`readers.inline_frames`) and its region (`regions.placing`),
    in the listing's order."""
    return [(ins, table.get(ins.address, ()), regions_mod.placing(table.get(ins.address, ()), marked)[0]) for ins in body]


def sass_view(listing: str, root: Path, place: str | None, kernel: str | None, region: str | None, frames: bool,
              demangle: Callable[[list[str]], dict[str, str]]) -> tuple[str, list[str]]:
    """ONE KERNEL'S INSTRUCTIONS, FROM ITS LISTING ALONE (`_function_named`), in address order grouped by region (the module's
    text), every region or `region` alone, and the lines said. The model and the regions are the checker's own:
    `readers.listed_sass`, `readers.inline_frames`, `regions.markers_of`, `regions.placing`, `model.cold_addresses`."""
    name, demangled = _function_named(listing, place, kernel, demangle)
    function = readers.listed_sass(listing)[name]
    table = readers.inline_frames(listing).get(name, {})
    marked, absent = regions_mod.markers_of([file for chain in table.values() for file, _ in chain], root)
    said = [f"note: regions: {len(absent)} source file(s) the line info names are not under {root} (their instructions are their "
            f"caller's, or `{regions_mod.OTHER}`)"] if absent and marked else []
    if not table:
        said.append(f"note: {demangled}: no line info in the listing (build with `--generate-line-info`): no source lines")
    elif not marked:
        said.append(f"note: no `@region NAME` marker in the sources under {root}: every instruction is in `{regions_mod.OTHER}`")
    names = [*marked, regions_mod.OTHER]
    if region is not None and region not in names:
        raise ReaderError(f"no region {region!r} in the kernel's sources (its regions: {', '.join(names)})")
    body = model.without_padding(function.instructions, function.labels)
    cold = model.cold_addresses(body, function.labels)
    by: dict[str, list[tuple[readers.SassLine, tuple[tuple[str, int], ...]]]] = {n: [] for n in names}
    for ins, chain, where in placed_body(body, table, marked):
        by[where].append((ins, chain))
    out = [f"// {demangled}: {len(body)} instructions, {len(cold)} cold"]
    for n in [region] if region is not None else [n for n in names if by[n]]:
        mine = by[n]
        out += ["", f"@{n}: {len(mine)} instructions, {sum(1 for i, _ in mine if i.address in cold)} cold"]
        shown = [" ".join(f"{i.predicate} {i.opcode} {i.operands}".split()) for i, _ in mine]
        width = max(map(len, shown), default=0)
        for (ins, chain), text in zip(mine, shown):
            where = " <- ".join(_at(w) for w in chain) if frames and chain else _at(chain[0] if chain else None)
            out.append(f"  {ins.address:#06x}  {text:<{width}}  {where}{'  [cold]' if ins.address in cold else ''}")
    return "\n".join(out) + "\n", said
