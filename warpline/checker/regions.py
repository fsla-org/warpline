"""LAYER 2, THE PROFILER'S SAMPLES GROUPED INTO THE KERNEL'S REGIONS: a source page's rows (`ncu.source_rows`: a row an instruction)
joined to the source lines the kernel's binary carries, and summed by the region the kernel declares each line in. Reads text,
runs nothing (`runner` makes the listing).

THE BREAKDOWN OF A KERNEL'S TIME comes from here: the profiler's per-instruction samples, grouped. Stamps give a timeline, never the
breakdown (docs/guides/run-layer.md).

THE REGIONS ARE MARKERS IN THE KERNEL'S SOURCE, found here: a comment line that is `@region NAME` and nothing else (`//: @region fold`,
`# @region load`) opens the region NAME at its line, and the region runs to the line before the file's next marker or to the
file's end; `@region end` closes one and opens none. So a marker at a file's top is the whole file, one region is open at a time (no
two overlap in a file), and a name marked in several places is one region of several spans. A name is a letter, then letters,
digits, `_`, `.` or `-`; `other` is reserved. There is no regions file: the binary's line info names the files a kernel's
instructions come from, and each is read under the sources' root (`find_source`: the longest trailing part of the listed path
that is a file there, since a listing spells the path its build compiled at). A file that is not under the root -- a toolkit's
own header -- marks nothing.

AN INSTRUCTION'S REGION is that of ITS INNERMOST LINE A REGION NAMES (`readers.inline_frames`: its source line, then each line it
was inlined at, outward). A region of a helper's file takes the helper's instructions wherever it is inlined; a helper no region
names -- an atom a kernel's every part calls: a wait, a copy's issue -- is counted where it was called, in the region of its
caller's line, so a region of a function's lines holds what that function does and not only the text written in it. The listing
that carries the callers is `nvdisasm --print-line-info-inline`'s; one without them (`--print-line-info`) places an instruction
by its own line alone. Each instruction is in exactly ONE region or in `other` (no line of its chain is named, or it has no line
of its own): a line two regions both name is refused, naming them, never counted twice.

THE JOIN: the source page's addresses are the profiler's; an instruction's offset in its function is its address less the page's
first (the function's first instruction), the offset the listing (`nvdisasm --print-line-info` of the binary built with
`--generate-line-info`) prints it at. A listing of several functions is read at the one named as the profiled kernel (`ncu.kernel_key`
of its demangled name).

THE SAME PLACING, STATICALLY: `with_sources` gives each kernel of the checker's model its marked regions (`Kernel.marked`), and the
rule `region_marks` holds them to the code with `placing`, before anything runs: an instruction no region holds is refused, and so
is a marker that holds none. `warpline lines` (`lines.py`) reads inside a region with the same placing.

THE FIGURES, a run manifest's `regions` part, a region a key (the declared order, then `other`):

    {"fold": {"samples": 6789, "share": 0.55, "executed": 120000, "wavefronts": 4096, "stalls": {"long_sb": 3000, "math": 2000}}, ...}

`samples` the warp state samples at its instructions (all, issued or not), `share` of all the page's samples, `executed` the warp
instructions executed, `wavefronts` the shared-memory wavefronts taken, `stalls` the samples by reason (a reason with none left
out). A page without the section `SourceCounters` and a binary without line info are refused, never read as one region.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from .. import manifest as formats
from . import ncu, readers
from .manifest import same_kernel
from .model import Kernel, line_of
from .readers import ReaderError

OTHER = "other"
END = "end"
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")
#: A MARKER: a comment line that is `@region NAME` and nothing else, in any language's line or block comment
_MARK = re.compile(r"^\s*(?://+[:!]?|#+|/\*+|\*+|--+|;+)\s*@region\s+([^\s*]+)\s*(?:\*+/)?\s*$")


@dataclass(frozen=True)
class Span:
    """A file as the binary's line info names it, and the lines of it a region holds."""
    file: str
    lines: tuple[int, int]

    def holds(self, path: str, line: int) -> bool:
        return path == self.file and self.lines[0] <= line <= self.lines[1]

    def __str__(self) -> str:
        return f"{self.file}:{self.lines[0]}-{self.lines[1]}"


def marked(text: str, where: str = "the source") -> list[tuple[str, int, int]]:
    """A source file's marked regions, `(name, first line, last line)` in the file's order: a `@region NAME` marker opens a region at
    its own line, which runs to the line before the file's next marker or to the file's end; `@region end` closes one and opens
    none. A marker at a file's top is the whole file. A name is refused where it is not one."""
    out: list[tuple[str, int, int]] = []
    lines = text.splitlines()
    opened: tuple[str, int] | None = None
    for i, line in enumerate(lines, 1):
        m = _MARK.match(line)
        if not m:
            continue
        if opened is not None:
            out.append((opened[0], opened[1], i - 1))
        name = m.group(1)
        if name == END:
            opened = None
            continue
        if not _NAME.match(name) or name == OTHER:
            raise ReaderError(f"{where}:{i}: region name {name!r}: a letter, then letters, digits, _ . -; `{OTHER}` is reserved for "
                              f"what no region names, `{END}` closes a region")
        opened = (name, i)
    if opened is not None:
        out.append((opened[0], opened[1], len(lines)))
    return out


def find_source(listed: str, root: Path) -> Path | None:
    """The file under `root` that the listing's path `listed` names: the longest trailing part of the path that is a file there (a
    listing names a file by the path its build compiled it at, a sandbox's or a remote executor's; the sources are where the reader
    keeps them)."""
    parts = [part for part in Path(listed).parts if part not in ("/", "")]
    for start in range(len(parts)):
        candidate = root.joinpath(*parts[start:])
        if candidate.is_file():
            return candidate
    return None


def markers_of(listed: list[str], root: Path) -> tuple[dict[str, tuple[Span, ...]], list[str]]:
    """The `@region` markers of the source files `listed` (each read under `root`: `find_source`), by name in the order of their
    files and lines, and the files that are not under `root`; no region where no file carries a marker."""
    regions: dict[str, list[Span]] = {}
    absent = []
    for path in sorted(set(listed)):
        found = find_source(path, root)
        if found is None:
            absent.append(path)
            continue
        for name, a, b in marked(found.read_text(errors="replace"), str(found)):
            regions.setdefault(name, []).append(Span(path, (a, b)))
    return {name: tuple(spans) for name, spans in regions.items()}, absent


def placing(chain: tuple[tuple[str, int], ...], regions: dict[str, tuple[Span, ...]]) -> tuple[str, Span | None, tuple[str, int] | None]:
    """AN INSTRUCTION'S REGION, from its inline chain (its source line, then each line it was inlined at, outward): the region of
    the innermost line of the chain a region names, the span (a marker's lines) that names it and that line; `OTHER`, no span and
    the instruction's own line (None where it has none) where no line of the chain is named. A line two regions name is refused."""
    for where in chain:
        names = [(n, s) for n, spans in regions.items() for s in spans if s.holds(*where)]
        if len(names) > 1:
            raise ReaderError(f"the line {where[0]}:{where[1]} is in {len(names)} regions ({', '.join(n for n, _ in names)}): a "
                              f"line is in one region")
        if names:
            return names[0][0], names[0][1], where
    return OTHER, None, chain[0] if chain else None


def with_sources(kernels: dict[str, Kernel], root: Path) -> dict[str, Kernel]:
    """Each kernel with its marked regions (`Kernel.marked`): the `@region` markers of the source files its inline chains
    (`Kernel.frames`) name, read under `root` (`markers_of`); none where they mark none. What the static rule `region_marks`
    reads."""
    return {name: replace(k, marked=markers_of([file for chain in k.frames.values() for file, _ in chain], root)[0])
            for name, k in kernels.items()}


def marked_regions(listed: list[str], root: Path) -> tuple[dict[str, tuple[Span, ...]], list[str]]:
    """THE KERNEL'S REGIONS, FOUND: the `@region` markers of the source files the binary's line info names (`listed`, each read
    under `root`: `find_source`), by name in the order of their files and lines, and what is said (the files that are not under
    `root`: a toolkit's own headers are none of the reader's, and their instructions are their caller's). Refused where no file
    carries a marker."""
    regions, absent = markers_of(listed, root)
    if not regions:
        raise ReaderError(f"no `@region NAME` marker in the kernel's sources under {root} ({len(set(listed)) - len(absent)} of the "
                          f"{len(set(listed))} files its line info names are there): mark the regions in the source (a comment "
                          f"line `@region NAME`, to the next marker or `@region {END}`)")
    said = [f"note: regions: {len(absent)} source file(s) the line info names are not under {root} (their instructions are "
            f"their caller's, or `{OTHER}`)"] if absent else []
    return regions, said


def _function(listing: str, kernel: str, demangle: Callable[[list[str]], dict[str, str]]
              ) -> tuple[str, dict[int, tuple[tuple[str, int], ...]]]:
    """The listing's function of the profiled kernel and its table of inline chains (an instruction's lines, the innermost
    first): the one function a listing holds, else the one whose demangled name is the kernel's (`ncu.kernel_key`). Refused
    where the function has no line info."""
    found = readers.inline_frames(listing)
    names = list(found)
    if not names:
        raise ReaderError("the listing holds no function (`nvdisasm --print-line-info` of the binary's cubin)")
    if len(names) == 1:
        pick = names[0]
    else:
        known = demangle(names)
        pick_all = [n for n in names if same_kernel(kernel, known[n])]
        if len(pick_all) != 1:
            raise ReaderError(f"the listing holds {len(names)} functions and {len(pick_all)} of them are the profiled kernel "
                              f"{kernel!r}: list the binary's one kernel (`nvdisasm --print-line-info` of its cubin)")
        pick = pick_all[0]
    if not found[pick]:
        raise ReaderError(f"the binary has no line info for {pick}: build it with `--generate-line-info` (nvcc -lineinfo), "
                          f"and list it with `nvdisasm --print-line-info`")
    return pick, found[pick]


def _page(texts: list[str], place: str | None) -> ncu.SourceProfile:
    """The one source page of the kernel `place` among the exports (`same_kernel`), or, where `place` is None, of the one kernel
    the pages are of (refused where they are of several, naming them)."""
    pages = [ncu.source_rows(t) for t in texts if ncu.kind_of(t) == "source"]
    if not pages:
        raise ReaderError(f"the profile has no source page: profile with the section {ncu.SOURCE_SECTION} (its metrics are the "
                          f"page's columns), and export the source page ({' '.join(ncu.PAGES['source'])})")
    kernels = {ncu.kernel_key(p.kernel): p.kernel for p in pages}
    if place is None and len(kernels) > 1:
        raise ReaderError(f"the source pages are of {len(kernels)} kernels ({'; '.join(sorted(kernels.values()))}): name the one "
                          f"the run is of (--place)")
    mine = [p for p in pages if place is None or same_kernel(p.kernel, place)]
    if not mine:
        raise ReaderError(f"no source page is of {place!r} (the pages are of {', '.join(sorted({p.kernel for p in pages}))})")
    if len(mine) > 1:
        raise ReaderError(f"{len(mine)} source pages of {mine[0].kernel!r}: a run manifest's regions are one launch's (select one "
                          f"with --launch)")
    return mine[0]


def placed(page: ncu.SourceProfile, table: dict[int, tuple[tuple[str, int], ...]], regions: dict[str, tuple[Span, ...]]
          ) -> tuple[list[tuple[ncu.SourceRow, str]], int]:
    """Each row of a source page with its region (`OTHER` where no line of its chain is named), and how many rows have no source
    line. `table` is the function's inline chains (`readers.inline_frames`); a row is placed by its offset from the page's first
    row, in the region of the innermost line of its chain a region names. Refused where no row is at an address of the
    listing's function."""
    if not page.rows:
        raise ReaderError(f"the source page of {page.kernel!r} has no instruction")
    base = page.rows[0].address
    out: list[tuple[ncu.SourceRow, str]] = []
    unplaced = 0
    for row in page.rows:
        chain = table.get(row.address - base, ())
        unplaced += not chain
        out.append((row, placing(chain, regions)[0]))
    if unplaced == len(page.rows):
        raise ReaderError(f"no instruction of the source page of {page.kernel!r} is at an address of the listing's function "
                          f"({unplaced} instructions): the listing is of another build, or of a function the page is not")
    return out, unplaced


def group(page: ncu.SourceProfile, table: dict[int, tuple[tuple[str, int], ...]], regions: dict[str, tuple[Span, ...]]
          ) -> tuple[dict, list[str]]:
    """A source page's rows summed by region (the module's figures), and the lines said; each row in its region (`placed`)."""
    rows, unplaced = placed(page, table, regions)
    acc = {name: {"samples": 0, "executed": 0, "wavefronts": 0, "stalls": {}} for name in (*regions, OTHER)}
    for row, name in rows:
        a = acc[name]
        a["samples"] += row.samples
        a["executed"] += row.executed
        a["wavefronts"] += row.wavefronts
        for reason, n in row.stalls.items():
            a["stalls"][reason] = a["stalls"].get(reason, 0) + n
    total = sum(a["samples"] for a in acc.values())
    if not total:
        raise ReaderError(f"the source page of {page.kernel!r} holds no samples (the section {ncu.SOURCE_SECTION} of a run long "
                          f"enough to sample)")
    said = []
    if unplaced:
        said.append(f"note: regions: {unplaced} of {len(page.rows)} instructions have no source line, counted in {OTHER}")
    said += [f"note: region {n} holds no instruction of the profile" for n in regions if not any(
        (acc[n]["samples"], acc[n]["executed"]))]
    figures = {n: {"samples": a["samples"], "share": round(a["samples"] / total, 6), "executed": a["executed"],
                   "wavefronts": a["wavefronts"], "stalls": dict(sorted(a["stalls"].items()))} for n, a in acc.items()}
    return figures, said


def regions_part(texts: list[str], listing: str, root: Path, place: str | None,
                 demangle: Callable[[list[str]], dict[str, str]]) -> formats.RunPart:
    """The run manifest's `regions` part from the profile's exports and the binary's line listing, of
    the kernel `place` (None: the exports' lone kernel): the regions are the markers of the sources the listing names, read under
    `root`. Its `lines` give each instruction's offset its source line (`model.line_of`), the line a profile rule's site at that
    offset takes (`manifest.run_manifest`)."""
    page = _page(texts, place)
    _, table = _function(listing, page.kernel, demangle)
    regions, absent = marked_regions([file for chain in table.values() for file, _ in chain], root)
    figures, said = group(page, table, regions)
    lines = {f"{offset:#06x}": line for offset, chain in table.items() if (line := line_of(chain))}
    return formats.RunPart(figures={"regions": figures}, said=tuple(absent + said), lines=lines)


def report(figures: dict) -> str:
    """The regions' text, a line each, the most sampled first: share of samples, executed instructions, shared wavefronts, and the
    top reasons."""
    total = sum(r["samples"] for r in figures.values())
    out = [f"{total} samples in {len(figures)} region(s)"]
    for name, r in sorted(figures.items(), key=lambda kv: -kv[1]["samples"]):
        top = ", ".join(f"{k} {100 * v / r['samples']:.0f}%" for k, v in sorted(r["stalls"].items(), key=lambda kv: -kv[1])[:7]) \
            if r["samples"] else ""
        out.append(f"{name:<12} {100 * r['share']:5.1f}% of samples  {r['samples']:>9} samples  {r['executed']:>11} instr  "
                   f"{r['wavefronts']:>9} wavefronts" + (f" | {top}" if top else ""))
    return "\n".join(out) + "\n"
