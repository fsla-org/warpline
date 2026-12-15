"""FOLLOW ONE DEPENDENCY (`warpline chain LISTING --at PC|FILE:LINE`): from one instruction, its producers backwards and its consumers
forwards through registers, predicates and uniform registers, over the function's control-flow graph (`graph.py`), reading the listing
alone and, given the counters of the same binary, what the profiler observed.

THE FLOW is `flow.reaching` over the graph with predicates added to what an instruction defines and reads: a producer of a value is
a definition that reaches the read along SOME path, so a loop's back edge brings its later definitions to the top of the next trip
(a `MOV` early in the loop that reads what an `LDG` late in it wrote, one trip before: found, where source order misses it). A
definition reaches a read ALONG EACH PREDECESSOR of the block (`via B3 (fall)`), or from the block itself. A predicated write does not
kill the definitions before it, so both are producers. A 64-bit pair or a vector (`R4.64`, `.128`, `IMAD.WIDE`) is its registers; a
read of one register of a pair or vector a wider write made is named so. What the listing cannot settle is said as UNCERTAIN, never
guessed: a register no definition of the function reaches (an input, or written by a callee), a function that calls a subroutine
(its writes are unknown).

EACH STEP is one line: its PC, the instruction, its source line, region and loop, how it is reached (`via` the register, the edge it
arrives on, `carried` where it comes round a back edge), the instructions between it and the step it feeds (`gap`) and how many of
those do not read the value (`free`: work the issue slot could have been given). Below it, kept apart:

- `inferred`: what the listing says WOULD happen: the instruction's class, the scoreboard barrier it sets (a variable-latency result),
  the barriers it waits on and the producer that set them, and the stall count its control bits give (`--encoding`-form listings
  only: `nvdisasm -hex`);
- `observed`: what the profiler counted at that instruction of this binary (`counters.py`), executions and stall samples by reason.

The walk stops at a depth (`--depth`) and at a LOOP BOUNDARY, an edge between instructions whose innermost loops differ (a value made
before a loop, or used after it), unless `--cross-loops`; both are marked at the step where it stops.
"""
from __future__ import annotations

import heapq
import re
from collections import deque
from pathlib import Path

from . import counters as counters_mod, flow, graph as graph_mod, model, readers
from .readers import ReaderError

_PREDICATE_TOKEN = re.compile(r"\bU?P\d+\b")
_COMPARE = re.compile(r"U?(?:[IFDH]SETP2?|PSETP|PLOP3)")
_CARRY = ("IADD3", "UIADD3", "LEA", "ULEA", "IMAD", "UIMAD")
_BARRIERS = 6


def _operands(ins: model.Instruction) -> list[str]:
    return [o.strip() for o in ins.operands.split(",")]


def predicate_defs(ins: model.Instruction) -> frozenset[str]:
    """The predicates an instruction writes: the first two operands of a compare (`ISETP.GE.AND P0, PT, R1, R2, PT`), the leading
    predicate operands of the rest (`LOP3.LUT P0, R6, ...`, `SHFL.IDX PT, R3, ...`), and the carry-outs after the destination of an add
    (`IADD3 R4, P0, R2, R3, RZ`). `PT` is none."""
    if ins.dead or ins.base in ins.isa.no_destination:
        return frozenset()
    ops = _operands(ins)
    if _COMPARE.fullmatch(ins.base):
        return frozenset(o for o in ops[:2] if _PREDICATE_TOKEN.fullmatch(o))
    named = lambda o: bool(_PREDICATE_TOKEN.fullmatch(o.lstrip("!"))) or o in ("PT", "UPT")
    found, at = [], 0
    while at < len(ops) and named(ops[at]):
        found.append(ops[at])
        at += 1
    if ins.base in _CARRY and at == 0:
        at = 1
        while at < len(ops) and named(ops[at]):
            found.append(ops[at])
            at += 1
    found = [o for o in found if o not in ("PT", "UPT")]
    return frozenset(found)


def predicate_uses(ins: model.Instruction) -> frozenset[str]:
    """The predicates an instruction reads: its guard and every predicate operand it does not write."""
    named = set(_PREDICATE_TOKEN.findall(f"{ins.predicate} {ins.operands}"))
    return frozenset(named) - predicate_defs(ins) if not ins.dead else frozenset()


class Flow:
    """The def-use of one function's graph: what each instruction defines and reads (registers, predicates, and, where the listing
    prints encodings, the scoreboard barriers `SB0`..`SB5` an instruction sets and one waits on), the definitions that reach each
    read and the instructions that read each definition."""

    def __init__(self, graph: graph_mod.Graph):
        self.graph = graph
        self.at = {i.address: (b.id, k) for b in graph.blocks for k, i in enumerate(b.instructions)}
        self.preds: dict[str, list[str]] = {b.id: [] for b in graph.blocks}
        for b in graph.blocks:
            for s in b.successors:
                self.preds[s].append(b.id)
        self.before = flow.reaching_before(graph, self.defs)
        self.after = flow.reaching_after(graph, self.defs)
        self.feeds: dict[int, dict[str, set[int]]] = {}
        for b in graph.blocks:
            for ins in b.instructions:
                if ins.dead:
                    continue
                for token, found in self.before(ins).items():
                    if token in self.uses(ins):
                        for d in found:
                            self.feeds.setdefault(d, {}).setdefault(token, set()).add(ins.address)

    def control(self, ins: model.Instruction) -> dict[str, int] | None:
        encoding = self.graph.placed[ins.address].encoding
        return readers.control(encoding[1]) if encoding and encoding[1] >= 0 else None

    def defs(self, ins: model.Instruction) -> frozenset[str]:
        if ins.dead:
            return frozenset()
        found = set(ins.writes) | predicate_defs(ins)
        if (c := self.control(ins)) is not None:
            found |= {f"SB{c[k]}" for k in ("wr", "rd") if c[k] < _BARRIERS}
        return frozenset(found)

    def uses(self, ins: model.Instruction) -> frozenset[str]:
        if ins.dead:
            return frozenset()
        found = set(ins.reads) | predicate_uses(ins)
        if (c := self.control(ins)) is not None:
            found |= {f"SB{k}" for k in range(_BARRIERS) if c["wait"] >> k & 1}
        return frozenset(found)

    def producers(self, ins: model.Instruction) -> dict[str, frozenset[int]]:
        return {t: d for t, d in self.before(ins).items() if t in self.uses(ins)}

    def by_predecessor(self, ins: model.Instruction, token: str) -> dict[str, frozenset[int]]:
        """Where the definitions of a token that reach an instruction come from: `""` for the instruction's own block (a definition
        before it there that no predecessor's definition outlives, or that a predicated one leaves room beside), else each predecessor
        block's id -> its definitions at its end."""
        block, k = self.at[ins.address]
        out: dict[str, frozenset[int]] = {}
        shadowed = []
        for i in reversed(self.graph.block(block).instructions[:k]):
            if token in self.defs(i):
                shadowed.append(i.address)
                if _killing(i):
                    return {"": frozenset(shadowed)}
        if shadowed:
            out[""] = frozenset(shadowed)
        for p in self.preds[block]:
            if found := self.after[p].get(token):
                out[p] = found
        return out

    def between(self, d: int, i: int) -> list[model.Instruction] | None:
        """The instructions along the shortest path from the one at `d` to the one at `i`, neither included; None where no path runs."""
        (bd, pd), (bi, pi) = self.at[d], self.at[i]
        blocks = {b.id: b for b in self.graph.blocks}
        if bd == bi and pd < pi:
            return list(blocks[bd].instructions[pd + 1:pi])
        head, tail = list(blocks[bd].instructions[pd + 1:]), list(blocks[bi].instructions[:pi])
        best: dict[str, int] = {}
        parent: dict[str, str | None] = {}
        queue = [(len(blocks[s].instructions), s, None) for s in blocks[bd].successors]
        heapq.heapify(queue)
        while queue:
            cost, b, via = heapq.heappop(queue)
            if b in best:
                continue
            best[b], parent[b] = cost, via
            if b == bi:
                path, at = [], b
                while at is not None:
                    path.append(at)
                    at = parent[at]
                middle = [x for blk in reversed(path[1:]) for x in blocks[blk].instructions]
                return head + middle + tail
            for s in blocks[b].successors:
                if s not in best:
                    heapq.heappush(queue, (cost + len(blocks[s].instructions), s, b))
        return None


def _killing(ins: model.Instruction) -> bool:
    return ins.predicate in ("", "@PT", "@UPT")


def _wide(ins: model.Instruction) -> bool:
    return len(ins.writes) > 1


def find(functions: dict[str, graph_mod.Function], at: str) -> list[tuple[graph_mod.Function, int]]:
    """The instructions `at` names (a PC, `0x8ce0`, or a `file:line`, the file by its name alone, matched at the innermost line of an
    instruction's chain) in the functions that have a graph: (function, address). A PC no function holds, a line no instruction has
    and a PC that several functions hold are refused, naming what was searched."""
    m = re.fullmatch(r"(?:0x)?([0-9a-fA-F]+)", at)
    found: list[tuple[graph_mod.Function, int]] = []
    if m and ":" not in at:
        pc = int(m.group(1), 16)
        found = [(f, pc) for f in functions.values() if f.graph is not None and pc in f.graph.placed]
        if len(found) > 1:
            raise ReaderError(f"--at {at}: the PC is in {len(found)} functions ({', '.join(f.demangled for f, _ in found[:4])}): "
                              f"name one with --function")
    elif ":" in at:
        file, _, line = at.rpartition(":")
        if not line.isdigit():
            raise ReaderError(f"--at {at!r}: a PC (0x8ce0) or file:line (copies.cuh:26)")
        for f in functions.values():
            if f.graph is None:
                continue
            for a, p in f.graph.placed.items():
                if p.chain and p.chain[0][1] == int(line) and Path(p.chain[0][0]).name == Path(file).name and not p.ins.dead:
                    found.append((f, a))
    else:
        raise ReaderError(f"--at {at!r}: a PC (0x8ce0) or file:line (copies.cuh:26)")
    if not found:
        raise ReaderError(f"--at {at}: no instruction there in {', '.join(f.demangled for f in functions.values()) or 'the listing'} "
                          f"(a function whose listing is cut short has no graph)")
    return found


def _text(ins: model.Instruction) -> str:
    return " ".join(f"{ins.predicate} {ins.opcode} {ins.operands}".split())


def _step(fl: Flow, rows: dict | None, address: int, depth: int) -> dict:
    """One step as data: where the instruction is and, kept apart, `inferred` (the listing) and `observed` (the counters)."""
    g = fl.graph
    p = g.placed[address]
    loop = g.loop_at(address)
    step = {"pc": hex(address), "text": _text(p.ins), "line": graph_mod.short(p.chain), "region": p.region,
            "loop": loop.name if loop else None, "depth": depth, "notes": []}
    inferred: dict = {"class": p.ins.klass}
    if (c := fl.control(p.ins)) is not None:
        inferred["stall"] = c["stall"]
        if c["wr"] < _BARRIERS:
            inferred["sets"] = f"sb{c['wr']}"
        if c["rd"] < _BARRIERS:
            inferred["reads_released"] = f"sb{c['rd']}"
        waits = [f"sb{k}" for k in range(_BARRIERS) if c["wait"] >> k & 1]
        if waits:
            inferred["waits"] = {w: [hex(d) for d in sorted(fl.producers(p.ins).get(w.upper(), ()))] for w in waits}
    step["inferred"] = inferred
    if rows is not None:
        offset = address
        if offset in rows:
            step["observed"] = counters_mod.total(rows, [offset])
    return step


def _edge(fl: Flow, producer: int, consumer: int, token: str) -> dict:
    """What one def-use edge is: how it arrives, whether it is carried round a back edge, the instructions between and how many of
    them do not read the value, and the notes of what is uncertain about it."""
    g = fl.graph
    cons, prod = g.placed[consumer].ins, g.placed[producer].ins
    via = [("this block" if not p else f"{p} ({g.kinds.get((p, fl.at[consumer][0]), '?')})")
           for p, found in fl.by_predecessor(cons, token).items() if producer in found]
    here, there = g.loop_at(consumer), g.loop_at(producer)
    carried = producer >= consumer and here is not None and there is not None and (there.header == here.header or there.blocks <= here.blocks or here.blocks <= there.blocks)
    crosses = (g.block_of(consumer).loop != g.block_of(producer).loop)
    between = fl.between(producer, consumer)
    made = {t for t in fl.defs(prod) if not t.startswith("SB")}
    free = None if between is None else sum(1 for i in between if not i.dead and not (fl.uses(i) & made))
    notes = []
    run = sorted(prod.writes, key=lambda r: (r[0:2] == "UR", int(re.sub(r"\D", "", r))))
    if _wide(prod) and token in prod.writes and token != run[0]:
        notes.append(f"{token} is part of the {len(run)}-register result {run[0]}..{run[-1]} of {_text(prod)}")
    if not _killing(prod):
        notes.append("a predicated write: the definition before it reaches too")
    return {"token": token, "via": via, "carried": carried, "crosses_loop": crosses,
            "gap": None if between is None else len(between), "free": free, "notes": notes}


def analyze(fn: graph_mod.Function, address: int, reg: str | None, depth: int, cross: bool, rows: dict | None, limit: int,
           fl: Flow | None = None) -> dict:
    """The chain of one instruction as data: its `producers` and `consumers`, each a list of steps with their `edge` to the step they
    reach, breadth first; and the `uncertain` things."""
    fl = fl or Flow(fn.graph)
    g = fl.graph
    root = g.placed[address].ins
    wanted = (lambda t: t == reg or t.startswith(reg + ".")) if reg else (lambda t: not t.startswith("SB"))
    result = {"function": fn.demangled, "at": _step(fl, rows, address, 0), "producers": [], "consumers": [], "uncertain": []}
    if g.calls:
        result["uncertain"].append(f"the function calls {len(sum(g.calls.values(), ()))} subroutine(s) (at "
                                   f"{', '.join(hex(a) for a, _ in sum(g.calls.values(), ())[:4])}): what a callee writes is unknown")
    for direction in ("producers", "consumers"):
        seen, queue = set(), deque([(address, 0)])
        out = result[direction]
        while queue and len(out) < limit:
            here, d = queue.popleft()
            ins = g.placed[here].ins
            if direction == "producers":
                edges = [(def_, here, t) for t, found in fl.producers(ins).items() if wanted(t) for def_ in sorted(found)]
                for t in sorted(fl.uses(ins)):
                    if wanted(t) and not t.startswith("SB") and t not in fl.producers(ins):
                        result["uncertain"].append(f"{t}: no definition in the function reaches the read at {hex(here)}: an input of "
                                                   f"the kernel, or written by a callee")
            else:
                edges = [(here, c, t) for t, found in fl.feeds.get(here, {}).items() if wanted(t) and not t.startswith("SB")
                         for c in sorted(found)]
            for p, c, t in edges:
                other = p if direction == "producers" else c
                edge = _edge(fl, p, c, t)
                if other in seen:
                    continue
                seen.add(other)
                step = _step(fl, rows, other, d + 1)
                step["edge"] = {**edge, "feeds" if direction == "producers" else "fed_by": hex(here)}
                out.append(step)
                if edge["crosses_loop"] and not cross:
                    step["notes"].append("loop boundary: not followed (--cross-loops)")
                elif d + 1 >= depth:
                    step["notes"].append("depth: not followed (--depth)")
                else:
                    queue.append((other, d + 1))
                if len(out) >= limit:
                    break
    return result


def _line(step: dict) -> str:
    where = " ".join(x for x in (step["line"], f"@{step['region']}" if step["region"] else None,
                                 f"loop {step['loop']}" if step["loop"] else None) if x)
    out = f"{'  ' * (step['depth'] + 1)}{step['pc']}  {step['text']}  {where}"
    if (e := step.get("edge")) is not None:
        how = [f"via {e['token']}"] + e["via"]
        if e["carried"]:
            how.append("carried round the back edge")
        if e["gap"] is not None:
            how.append(f"gap {e['gap']}, {e['free']} free")
        out += "\n" + f"{'  ' * (step['depth'] + 1)}      " + "; ".join(how)
    inferred = step["inferred"]
    bits = [f"class {inferred['class']}"]
    if "stall" in inferred:
        bits.append(f"stall {inferred['stall']}")
    if "sets" in inferred:
        bits.append(f"sets {inferred['sets']}")
    bits += [f"waits {w} <- {', '.join(d) or 'no setter reaches'}" for w, d in inferred.get("waits", {}).items()]
    pad = f"{'  ' * (step['depth'] + 1)}      "
    out += f"\n{pad}inferred: " + ", ".join(bits)
    if "observed" in step:
        out += f"\n{pad}observed: {counters_mod.said(step['observed'])}"
    for note in step["notes"] + (step.get("edge") or {}).get("notes", []):
        out += f"\n{pad}note: {note}"
    return out


def report(results: list[dict]) -> str:
    """The text of the chains: each root, its producers (the instructions it reads from, nearest first) and consumers."""
    out: list[str] = []
    for r in results:
        out += [f"== {r['function']}", _line(r["at"]).replace("\n", "\n"), ""]
        for what, title in (("producers", "producers (backwards: what the instruction reads)"),
                            ("consumers", "consumers (forwards: what reads what it writes)")):
            out.append(f"  {title}" + ("" if r[what] else ": none"))
            out += [_line(s) for s in r[what]]
        out += [f"  uncertain: {u}" for u in r["uncertain"]]
        out.append("")
    return "\n".join(out)
