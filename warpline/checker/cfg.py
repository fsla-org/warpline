"""THE CONTROL-FLOW GRAPH AS TEXT (`warpline cfg LISTING`): per function the tree of its loops (`graph.py`), each with its header, its
instructions a trip and their opcodes, its regions and source lines, its back edges, exits and optional paths, what one trip costs,
and its blocks; the code outside every loop after it. Reads the listing alone; with the counters of the same binary
(`counters.py`, `--counters`) each loop also shows what the profiler OBSERVED, apart from what the listing says.

THE PRICE of a path is its instructions: those a converged warp runs, counted over the loop's blocks with the inner loops once, along
the cheapest and the costliest way through the loop's acyclic body (back edges taken out), as `min` and `max` where optional paths
differ. Two paths are priced: CONTINUE (the header to a back edge: a trip that goes round again, which is one extra K step of a loop
over K, and one retry of a wait) and LEAVE (the header to an exit: the trip that ends the loop, its one successful trip where the loop
is a wait). Each price counts apart the instructions under a guard predicate (`@P0 ...`, which issue whether or not the guard holds:
masked-off lanes do no work, the issue slot is spent) and the conditional branches (each skips code when it is taken: untaken, the
code after it runs). A lane that is inactive costs the same as an active one and has no count here: it is a runtime fact, the
counters' (`executed` counts a warp's instructions, not its lanes).

`--region NAME` keeps the loops that hold an instruction of that region, and says how many of each loop's are. A loop whose header is
named `@0x0070` has no line info in the listing (`nvdisasm --print-line-info-inline`); the sources' `@region` markers are read under
`--source-root`.
"""
from __future__ import annotations

from collections import Counter

from . import counters as counters_mod, graph as graph_mod, isa as isa_mod, model


def _cost(block: model.Block) -> tuple[int, int, int]:
    live = [i for i in block.instructions if not i.dead]
    return (len(live), sum(1 for i in live if i.predicate not in ("", "@PT", "@UPT") and i.base != "BRA"),
            sum(1 for i in live if i.base == "BRA" and (model.conditional_branch(i) or i.predicate not in ("", "@PT", "@UPT"))))


def _add(a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[int, int, int]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _paths(graph: graph_mod.Graph, loop: graph_mod.Natural, goals: set[str]) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
    """The cheapest and the costliest path (instructions, guarded instructions, conditional branches) from the loop's header to a
    block of `goals`, through its blocks that a converged warp runs with every back edge taken out."""
    back = {(t, lp.header) for lp in graph.loops for t in lp.tails}
    blocks = {b.id: b for b in graph.blocks}
    memo: dict[str, tuple | None] = {}
    active: set[str] = set()

    def best(bid: str):
        if bid in memo:
            return memo[bid]
        if bid in active:
            return None
        active.add(bid)
        own = _cost(blocks[bid])
        found = [own] if bid in goals else []
        for nxt in blocks[bid].successors:
            if nxt in loop.blocks and (bid, nxt) not in back and not blocks[nxt].cold:
                if (sub := best(nxt)) is not None:
                    found += [_add(own, sub[0]), _add(own, sub[1])]
        active.discard(bid)
        memo[bid] = (min(found), max(found)) if found else None
        return memo[bid]

    return best(loop.header)


def _price(p) -> dict | None:
    if p is None:
        return None
    lo, hi = p
    one = lambda v: {"instructions": v[0], "guarded": v[1], "conditional_branches": v[2]}
    return {"min": one(lo), "max": one(hi)}


def describe(fn: graph_mod.Function, region: str | None = None, rows: dict | None = None) -> dict:
    """A function's graph as data: its blocks and its loops (see the module's text)."""
    g = fn.graph
    spin = isa_mod.JOINED.trywait
    loops = []
    names = {lp.header: f"L{k}" for k, lp in enumerate(g.loops)}
    for k, lp in enumerate(g.loops):
        trip, own = g.trip(lp), g.trip(lp, own=True)
        goals_exit = {a for a, _, _ in lp.exits}
        cont, leave = _price(_paths(g, lp, set(lp.tails))), _price(_paths(g, lp, goals_exit))
        waits = bool(spin) and any(p.ins.opcode == spin for p in trip)
        by_id = {b.id: b for b in g.blocks}
        retries = [t for t in lp.tails if by_id[t].instructions and
                   (model.conditional_branch(by_id[t].instructions[-1]) or by_id[t].instructions[-1].predicate not in ("", "@PT"))]
        taken = {b for b in lp.blocks if not by_id[b].cold}
        every = _on_every_path(g, lp)
        optional = [b for b in sorted(taken & set(lp.own), key=lambda b: by_id[b].start) if b not in every]
        entry = {"id": names[lp.header], "name": lp.name, "key": list(lp.key), "depth": lp.depth,
                 "parent": names[g.loops[lp.parent].header] if lp.parent is not None else None, "header": lp.header,
                 "address": hex(lp.address), "blocks": sorted(lp.blocks, key=lambda b: by_id[b].start),
                 "own_blocks": sorted(lp.own, key=lambda b: by_id[b].start), "tails": list(lp.tails),
                 "instructions": len(trip), "own_instructions": len(own),
                 "opcodes": dict(sorted(Counter(p.ins.base for p in own).items(), key=lambda kv: (-kv[1], kv[0]))),
                 "regions": dict(Counter(p.region for p in own).most_common()), "lines": graph_mod.lines_of(own),
                 "exits": [{"from": a, "to": b, "kind": kind, "line": graph_mod.short(g.placed[by_id[b].start].chain)
                            if by_id[b].instructions else None} for a, b, kind in lp.exits],
                 "retry_branches": retries, "wait": waits,
                 "price": {"continue": cont, "leave": leave}, "optional_blocks": optional,
                 "in_region": sum(1 for p in trip if p.region == region) if region else None}
        if rows is not None:
            entry["observed"] = {**counters_mod.total(rows, [p.ins.address for p in trip]),
                                 "header_executed": counters_mod.total(rows, [by_id[lp.header].start])["executed"]}
        loops.append(entry)
    if region is not None:
        loops = [lp for lp in loops if lp["in_region"]]
    blocks = []
    for b in g.blocks:
        mine = [g.placed[i.address] for i in b.instructions]
        blocks.append({"id": b.id, "start": hex(b.start), "end": hex(b.end), "instructions": len(b.instructions),
                       "regions": dict(Counter(p.region for p in mine).most_common()), "lines": graph_mod.lines_of(mine),
                       "loop": names.get(b.loop) if b.loop else None, "cold": b.cold,
                       "successors": [{"to": s, "kind": g.kinds.get((b.id, s), "?")} for s in b.successors],
                       "calls": [{"at": hex(a), "target": hex(t) if t is not None else None} for a, t in g.calls.get(b.id, ())]})
    return {"name": fn.demangled, "mangled": fn.name, "instructions": sum(len(b.instructions) for b in g.blocks),
            "blocks": blocks, "loops": loops}


def _on_every_path(graph: graph_mod.Graph, loop: graph_mod.Natural) -> set[str]:
    """The blocks of the loop that every trip passes through: those that dominate each of its back edges' sources."""
    from . import loops as loops_mod
    edges = [(b.id, s) for b in graph.blocks for s in b.successors if b.id in loop.blocks and s in loop.blocks and s != loop.header]
    idom = loops_mod.immediate_dominators(loop.header, edges)
    return {b for b in loop.blocks if all(loops_mod.dominates(idom, b, t) for t in loop.tails if t in idom)}


def _ops(opcodes: dict[str, int], top: int = 8) -> str:
    items = list(opcodes.items())
    return ", ".join(f"{v} {k}" for k, v in items[:top]) + (f", ... {len(items) - top} more" if len(items) > top else "")


def _path(p: dict | None) -> str:
    if p is None:
        return "no path"
    lo, hi = p["min"], p["max"]
    f = lambda v: f"{v['instructions']} ({v['guarded']} guarded, {v['conditional_branches']} branch(es))"
    return f(lo) if lo == hi else f"{f(lo)} to {f(hi)}"


def report(data: dict, max_blocks: int = 80) -> str:
    """The text of `describe`'s result for each function."""
    out: list[str] = []
    for f in data["functions"]:
        out += [f"== {f['name']}: {f['instructions']} instructions, {len(f['blocks'])} blocks, {len(f['loops'])} loop(s)"]
        blocks = {b["id"]: b for b in f["blocks"]}
        shown = 0

        def block_line(b: dict, pad: str) -> str:
            go = ", ".join(f"{s['to']} {s['kind']}" for s in b["successors"]) or "end"
            calls = "".join(f"; call at {c['at']} -> {c['target']}" for c in b["calls"])
            where = "/".join(b["regions"]) or ""
            return (f"{pad}{b['id']} {b['start']}-{b['end']} {b['instructions']} ins{'  cold' if b['cold'] else ''}  {b['lines']}  "
                    f"{'@' + where if where else ''}  -> {go}{calls}").replace("  ", "  ").rstrip()

        for lp in f["loops"]:
            pad = "  " * lp["depth"]
            inner = lp["instructions"] - lp["own_instructions"]
            out += ["", f"{pad[:-2]}loop {lp['id']} {lp['name']}  depth {lp['depth']}  header {lp['header']} {lp['address']}: "
                        f"{lp['instructions']} instructions a trip ({lp['own_instructions']} own" + (f", {inner} in inner loops" if inner else "") + ")"
                        + (f"  [{lp['in_region']} in region]" if lp["in_region"] is not None else "")]
            out += [f"{pad}opcodes   {_ops(lp['opcodes'])}",
                    f"{pad}regions   " + (", ".join(f"{k} {v}" for k, v in lp["regions"].items()) or "none") + f"   lines {lp['lines'] or 'none'}"]
            out.append(f"{pad}back edges from {', '.join(lp['tails'])}" +
                       (f"; conditional back edges (the retry or continue branches): {', '.join(lp['retry_branches'])}" if lp["retry_branches"] else "; no conditional back edge"))
            out += [f"{pad}exit {e['from']} -> {e['to']} ({e['kind']}){'  continues at ' + e['line'] if e['line'] else ''}" for e in lp["exits"]]
            if not lp["exits"]:
                out.append(f"{pad}exit none (a loop with no way out in the listing)")
            if lp["optional_blocks"]:
                out.append(f"{pad}optional paths: {', '.join(lp['optional_blocks'])} (blocks a trip may skip)")
            cont, leave = lp["price"]["continue"], lp["price"]["leave"]
            if lp["wait"]:
                out += [f"{pad}price (instructions)  one retry: {_path(cont)}", f"{pad}                      one successful trip: {_path(leave)}"]
            else:
                out += [f"{pad}price (instructions)  one more trip, one extra K step: {_path(cont)}",
                        f"{pad}                      the trip that leaves: {_path(leave)}"]
            if "observed" in lp:
                o = lp["observed"]
                out.append(f"{pad}observed (this binary's counters): header executed {o['header_executed']}; "
                           f"{counters_mod.said(o)} over the loop's instructions")
            out.append(f"{pad}blocks")
            for bid in lp["own_blocks"]:
                if shown < max_blocks:
                    out.append(block_line(blocks[bid], pad + "  "))
                shown += 1
        outside = [b for b in f["blocks"] if b["loop"] is None]
        out += ["", f"outside every loop: {len(outside)} block(s), {sum(b['instructions'] for b in outside)} instructions"]
        for b in outside:
            if shown < max_blocks:
                out.append(block_line(b, "  "))
            shown += 1
        if shown > max_blocks:
            out.append(f"  ... {shown - max_blocks} more block(s) (--max-blocks)")
        out.append("")
    return "\n".join(out)
