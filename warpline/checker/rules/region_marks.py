"""region_marks: every instruction of a kernel is in a region its sources mark, and every marker holds an instruction.

A kernel's regions are the `@region NAME` markers of the sources its line info names (`regions.with_sources`: the sources' root
the check is given, `--source-root`, `warpline_check(sources = ...)`), the regions the run manifest's breakdown sums its samples
by. An instruction is in the region of the innermost line of its inline chain a marker holds (`regions.placing`, the breakdown's
own placing), so an atom inlined from a file no marker names is its caller's region. The findings:

- instructions no region holds: a finding a source line (their own innermost line; `where` the first one's address, its `line`
  that line, the count its instructions), and one for the instructions with no line at all (`where` the first one's address,
  no line);
- a marker that holds no instruction of the kernel: a finding at `kernel`, its `line` the marker's `file:line`, the count 1;
- a kernel whose sources mark no region: one finding at `kernel`, the count its every instruction.

Regions do not overlap by construction (a marker runs to the next). Without sources the rule reads nothing: the kernel's
`marked` is None, and it finds nothing."""
from __future__ import annotations

from ..model import Kernel
from ...manifest import Finding
from ..regions import OTHER, placing
from ..rule import Fixture, Rule


def check(kernel: Kernel) -> list[Finding]:
    if kernel.marked is None:
        return []
    if not kernel.marked:
        return [Finding("kernel", len(kernel.instructions), f"the sources the kernel's line info names mark no region: none of its "
                                                            f"{len(kernel.instructions)} instructions is in one")]
    outside: dict[tuple[str, int] | None, list[int]] = {}
    held = set()
    for ins in kernel.instructions:
        region, span, line = placing(kernel.frames.get(ins.address, ()), kernel.marked)
        if region == OTHER:
            outside.setdefault(line, []).append(ins.address)
        else:
            held.add(span)
    found = []
    for line, addresses in sorted(outside.items(), key=lambda kv: kv[1][0]):
        at = f"{line[0]}:{line[1]}" if line else None
        found.append(Finding(f"{addresses[0]:#06x}", len(addresses), f"{len(addresses)} instruction(s) "
                             f"{'at ' + at if at else 'with no line'} in no region, the first at {addresses[0]:#06x}",
                             kernel.source_line(addresses[0]) if at else None))
    for name, spans in kernel.marked.items():
        for span in spans:
            if span not in held:
                found.append(Finding("kernel", 1, f"the marker of region {name} at {span.file}:{span.lines[0]} holds no "
                                     f"instruction of the kernel (its lines {span})", f"{span.file}:{span.lines[0]}"))
    return found


RULE = Rule(
    name="region_marks",
    statement="an instruction no `@region` marker of the kernel's sources holds, or a marker that holds no instruction",
    check=check,
    refusal="the kernel's regions do not cover it: an instruction in no region is a profile's `other`, read in no region's "
            "breakdown, and a marker that holds no instruction names a region the kernel does not have",
    fix="mark the code the finding names (a `@region NAME` comment line above it, or move the `@region end` that closes the "
        "region before it), and remove a marker over code the kernel does not compile",
    fixtures=(Fixture("gaps", 15), Fixture("marked", 0)),
)
