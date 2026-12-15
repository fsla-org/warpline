"""A BINARY'S OWN PER-INSTRUCTION COUNTERS beside its listing: the source pages of a profile (`:inspect.counters`' directory, where
`warpline run --profile` writes `source.<I>.csv` a launch and `details.csv`; or one export's file) read against the listing's function,
row for instruction, and held to it (`lines.matched`: the count, each opcode and each offset), so a profile of another build is refused.
What it gives is the profiler's OBSERVED figures of each instruction (`ncu.SourceRow`: warp instructions executed, stall samples by
reason). Counters belong to the binary they were taken on: a view of two binaries reads each its own and never carries one's to the
other, and no count is turned into cycles (a sample is one observation of a warp's state, not a duration)."""
from __future__ import annotations

from pathlib import Path

from . import lines, ncu, readers
from .readers import ReaderError


def texts_of(path: str) -> list[str]:
    """The exports under a directory (every `*.csv`, in name order) or the one file."""
    p = Path(path)
    if p.is_dir():
        found = sorted(p.glob("*.csv"))
        if not found:
            raise ReaderError(f"--counters {path}: no .csv export in the directory (`source.<I>.csv`, `details.csv`)")
        return [f.read_text() for f in found]
    return [p.read_text()]


def rows_for(texts: list[str], demangled: str, function: readers.Listed, launch: int | None = None,
             place: str | None = None) -> dict[int, ncu.SourceRow] | None:
    """The source rows of the kernel `demangled` (or `place`) by instruction offset, held to the listing's function; None where the
    exports hold no page of that kernel. A profile of several launches is refused unless `launch` selects one."""
    from .manifest import one_launch, same_kernel
    name = place or demangled
    if launch is not None:
        texts = one_launch(texts, name, launch)
    pages = [p for p in (ncu.source_rows(t) for t in texts if ncu.kind_of(t) == "source") if same_kernel(p.kernel, name)]
    if not pages:
        return None
    if len(pages) > 1:
        raise ReaderError(f"{len(pages)} source pages of {name!r}: select one launch (--launch I)")
    page = pages[0]
    listed = [(i.address, i.opcode) for i in function.instructions]
    lines.matched(page, listed)
    return {offset: row for row, (offset, _) in zip(page.rows, listed)}


def total(rows: dict[int, ncu.SourceRow], addresses: list[int]) -> dict:
    """The figures of a set of instructions: warp instructions executed, samples and the samples by stall reason (largest first)."""
    mine = [rows[a] for a in addresses if a in rows]
    stalls: dict[str, int] = {}
    for r in mine:
        for k, v in r.stalls.items():
            stalls[k] = stalls.get(k, 0) + v
    return {"executed": sum(r.executed for r in mine), "samples": sum(r.samples for r in mine),
            "stalls": dict(sorted(stalls.items(), key=lambda kv: (-kv[1], kv[0])))}


def said(figures: dict, top: int = 3) -> str:
    """A set's figures as text: `executed 524288, samples 209 (long_sb 93%, not_selected 5%)`, the shares of the samples."""
    s = figures["samples"]
    split = ", ".join(f"{k} {100 * v / s:.0f}%" for k, v in list(figures["stalls"].items())[:top]) if s else ""
    return f"executed {figures['executed']}, samples {s}" + (f" ({split})" if split else "")
