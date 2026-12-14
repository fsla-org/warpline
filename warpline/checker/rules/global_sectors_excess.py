"""global_sectors_excess: L2 sectors of global accesses in excess of what their lanes need, by instruction (the global twin of
`shared_wavefronts_excess`).

A warp's global load, store, reduction or atomic asks the L2 for the 32-byte sectors its active lanes' addresses touch. The
profiler's source page states, for each instruction, the sectors it asked for (`L2 Theoretical Sectors Global`) and its ideal
(`... Ideal`: the sectors the addresses its lanes predicated on touched would take at its access size, perfectly coalesced),
and the difference (`... Excessive`). The finding of an instruction is that excess, EXECUTED: a count over the profiled window
(what a declaration allows is a count of that window, or zero): scattered or padded lanes, each extra sector a further L2
request. Where is the instruction's offset in the kernel (its address less the first row's).

Not seen here, a later stage: lanes clamped onto one address (fewer sectors than the lanes, serialized at the L2's atomic
unit: no excess) and lines that several CTAs touch at once; both need the L2's own atomic and line metrics. A page that does
not export the ideal and the excess (`ncu.GLOBAL_COLUMNS`) does not run the rule, and the run manifest says so."""
from __future__ import annotations

from ..ncu import Profile
from ...manifest import Finding
from ..rule import Fixture, ProfileRule


def check(profile: Profile) -> list[Finding]:
    if not profile.source:
        return []
    base = profile.source[0].address
    return [Finding(f"{row.address - base:#06x}", row.global_excess,
                    f"{row.source}: {row.global_sectors} L2 sectors, {row.global_ideal} for its lanes, {row.global_excess} in "
                    f"excess")
            for row in profile.source if row.global_excess]


PROFILE_RULE = ProfileRule(
    name="global_sectors_excess",
    statement="L2 sectors of global loads, stores and reductions in excess of what their lanes need, by instruction (executed, from a profile)",
    check=check,
    refusal="global accesses ask the L2 for more sectors than their active lanes and access size need: scattered or padded "
            "lanes, each extra sector a further L2 request",
    fix="make a warp's lanes touch contiguous words (a lane-major layout, a transposed index, a staging copy through shared "
        "memory), drop the lanes that move nothing, then profile again; a gather scattered by design declares its count for "
        "its window with the reason",
    fixtures=(Fixture("scattered", 131072), Fixture("coalesced", 0)),
    needs="sectors",
)
