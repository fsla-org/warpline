"""THE CENSUS: a view of static manifests (`warpline census`), every kernel a binary carries by its function -- how many
instantiations, their registers, the CTAs an SM holds of each by its registers alone (the card's facts, `pricing.resident`), the
bytes the assembler spilled and the local accesses inside a loop -- and the kernels whose launch bound the assembler discarded
(the rule `launch_bound_discarded`: an entry compiled with no register limit at all). It reads the manifests' figures and
compiles and disassembles nothing: the figures are the build's (docs/guides/checking.md#the-census).

    fsla::k  4  40-64  4-6  0  0  0  0  0

A kernel's spill bytes are the assembler's report (`kernel/spill_stores`, `kernel/spill_loads`), present where the build's
notices were read: a manifest whose kernel has none is refused, since a census without them would say a spilling kernel spills
nothing.
"""
from __future__ import annotations

from dataclasses import dataclass

from .. import manifest as formats
from .. import pricing

#: the rule a discarded launch bound is counted under (the base ledger's)
DISCARDED = "launch_bound_discarded"


class CensusError(ValueError):
    """A manifest the census cannot read: a kernel with no spill bytes (its notices were not read)."""


def function(place: str) -> str:
    """A kernel's FUNCTION: its demangled name without its return type, its template arguments and its parameters
    (`void ns::k<1, 2>(Args)` is `ns::k`)."""
    depth, out = 0, []
    for ch in place:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif depth == 0:
            if ch == "(":
                break
            out.append(ch)
    return "".join(out).strip().split(" ")[-1]


@dataclass(frozen=True)
class Row:
    """One function's instantiations in one manifest: their registers, their register-side CTAs an SM, the bytes spilled
    (stores, loads, how many spill, the most one stores) and the local accesses a loop holds."""
    function: str
    count: int
    registers: tuple[int, int]
    ctas: tuple[int, int]
    spill_stores: int
    spill_loads: int
    spilling: int
    worst_stores: int
    in_loops: int


def rows(manifest: formats.Manifest, card, threads: int) -> tuple[list[Row], list[str]]:
    """The census of a static manifest at `threads` threads a CTA on `card` (a `facts.Card`): a row a function, and the
    kernels whose launch bound the assembler discarded."""
    groups: dict[str, list[dict]] = {}
    discarded = []
    for place in manifest.places:
        if not place.kernel:
            continue
        figures = (place.figures or {}).get("kernel", {})
        if "spill_stores" not in figures:
            raise CensusError(f"{place.place}: its manifest has no spill bytes -- the build's notices (`ptxas -v`) were not "
                              f"read for it, so the census cannot say it spills nothing")
        groups.setdefault(function(place.place), []).append(figures)
        found = place.rules.get(DISCARDED)
        if found is not None and found.count:
            discarded.append(place.place)
    out = []
    for name, found in sorted(groups.items()):
        regs = sorted(f["registers"] for f in found)
        ctas = sorted(pricing.resident(card, threads, r, 0) for r in regs)
        out.append(Row(name, len(found), (regs[0], regs[-1]), (ctas[0], ctas[-1]), sum(f["spill_stores"] for f in found),
                       sum(f["spill_loads"] for f in found), sum(1 for f in found if f["spill_stores"] or f["spill_loads"]),
                       max(f["spill_stores"] for f in found), sum(f["local_in_loops"] for f in found)))
    return out, sorted(discarded)


def _span(pair: tuple[int, int]) -> str:
    return f"{pair[0]}" if pair[0] == pair[1] else f"{pair[0]}-{pair[1]}"


def report(where: str, found: list[Row], discarded: list[str], threads: int) -> str:
    """The table of one manifest's census, its totals and its discarded launch bounds."""
    width = max([len(r.function) for r in found] + [8])
    lines = [f"{where}: {sum(r.count for r in found)} kernel(s), the CTAs an SM by registers at {threads} threads",
             f"{'function':{width}} {'n':>4} {'regs':>9} {'ctas(reg)':>9} {'spill st':>8} {'spill ld':>8} {'#spill':>6} "
             f"{'worst st':>8} {'hot':>5}"]
    for r in found:
        lines.append(f"{r.function:{width}} {r.count:>4} {_span(r.registers):>9} {_span(r.ctas):>9} {r.spill_stores:>8} "
                     f"{r.spill_loads:>8} {r.spilling:>6} {r.worst_stores:>8} {r.in_loops:>5}")
    lines.append(f"total {sum(r.count for r in found)} kernel(s): {sum(r.spill_stores for r in found)} bytes spill stored, "
                 f"{sum(r.spill_loads for r in found)} loaded, {sum(r.spilling for r in found)} spilling, "
                 f"{sum(r.in_loops for r in found)} local access(es) in loops, {len(discarded)} launch bound(s) discarded")
    for name in discarded:
        lines.append(f"  {DISCARDED}: {name}: compiled with its launch bound discarded, so the assembler spent registers as it liked")
    return "\n".join(lines) + "\n"
