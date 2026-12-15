"""THE CONTROL-FLOW GRAPH OF A LISTED FUNCTION, from its listing alone (`nvdisasm`'s, `warpline_listing`'s output; with the line marks
and their callers, `--print-line-info-inline`, each block and loop names its source lines): the basic blocks of the instructions
(`model.listed_blocks`), their edges, the natural loops (`loops.natural_loops`: a back edge's target dominates its source) and
each loop's name. The model's `Block` and `Loop` are what the graph holds, so the flows over a kernel (`flow.reaching`) read it as
they read a kernel. Reads text, runs nothing.

THE EDGES, a kind each: `taken` (a branch's target), `fall` (the next block: after an instruction that does not end the function
or jump, after a predicated branch, `@P0 EXIT` or `@P0 RET`, and after the convergence guards `BRA.DIV` and `BRA.CONV`), `converge`
(a `BSYNC`'s edge to the label of the `BSSY` that opened its barrier, the reconvergence). A call to a label of the function that
never returns (the toolkit's way out of a loop through a convergence barrier: its target runs on to an `EXIT`, not a `RET`) is a
`taken` jump, and `fall` too where it is predicated; any other `CALL` stays in its block, NOTED in `Graph.calls` (its address and
target), and adds no edge: the callee's body, which no edge reaches, is a block of the listing like any other. A branch under the
always-false predicate (`@!PT`) is dead and has no `taken` edge.

THE LOOPS are natural loops: one a header, its blocks the header and every block that reaches a back edge's source without passing
the header; nested where one's blocks hold another's. A loop's TRIP is its blocks' instructions that a converged warp runs (not
the cold blocks, `model.cold_blocks`: the `BRA.DIV` fallback; not an instruction under `@!PT`), the inner loops' once; its OWN
instructions are those outside its inner loops. Its EXITS are its blocks' edges to a block outside it. Its NAME is the source line
of its header (`name_of`: the first instruction of the header block that has a line, its innermost `file:line` and, for code
inlined into a caller, the next frame, `inlined at file:line`; with no line info the header's address, `@0x0070`) and its KEY is
the names of its enclosing loops and its own, each with its ordinal among the same-named loops of its parent in address order: the
name the diff matches on.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from . import loops as loops_mod, model, readers

Chain = tuple[tuple[str, int], ...]
#: a block's edge kinds, as the graph names them
KINDS = ("taken", "fall", "converge")


@dataclass(frozen=True)
class Placed:
    """One instruction of the graph with where it came from: its inline chain (`readers.inline_frames`, the innermost first), its
    region (`regions.placing`) and its encoding words where the listing prints them."""
    ins: model.Instruction
    chain: Chain
    region: str
    encoding: tuple[int, int] | None


@dataclass(frozen=True)
class Natural:
    """A loop of the graph: its `name` and `key`, header block and address, its `blocks` and the `own` ones (those outside its inner
    loops), the sources of its back edges (`tails`), its `exits` as (block, target block, kind), its `depth` (1 outermost) and its
    `parent`'s index among the graph's loops (None for an outermost one)."""
    name: str
    key: tuple[str, ...]
    header: str
    address: int
    blocks: frozenset[str]
    own: frozenset[str]
    tails: tuple[str, ...]
    exits: tuple[tuple[str, str, str], ...]
    depth: int
    parent: int | None


@dataclass(frozen=True)
class Graph:
    """A function's graph: its `blocks` in address order (the entry first; `model.Block`, whose `loop` is the header of the innermost loop
    around it and `cold` that a converged warp never runs it), the `kinds` of its edges ((source, target) -> kind), the calls each
    block makes (`calls`: block id -> (address, target address or None)), every instruction `placed` by address, and its natural
    `loops` (outer before inner, then by address)."""
    name: str
    blocks: tuple[model.Block, ...]
    kinds: dict[tuple[str, str], str]
    calls: dict[str, tuple[tuple[int, int | None], ...]]
    placed: dict[int, Placed]
    loops: tuple[Natural, ...]
    index: dict[str, model.Block]

    def block(self, id: str) -> model.Block:
        return self.index[id]

    def loop_at(self, address: int) -> Natural | None:
        """The innermost loop around the instruction at an address."""
        header = self.block_of(address).loop
        return next((lp for lp in self.loops if lp.header == header), None) if header else None

    def block_of(self, address: int) -> model.Block:
        return self.index[self.placed[address].ins.block]

    def trip(self, loop: Natural, own: bool = False) -> list[Placed]:
        """The loop's instructions a converged warp runs in a trip, in address order: those of its blocks (its `own` blocks alone, with
        `own`), the cold blocks' and dead instructions left out."""
        names = loop.own if own else loop.blocks
        return sorted((self.placed[i.address] for b in self.blocks if b.id in names and not b.cold for i in b.instructions if not i.dead),
                      key=lambda p: p.ins.address)


def short(chain: Chain) -> str | None:
    """An inline chain as `model.line_of` names it, the files by their names alone: `copies.cuh:26 inlined at copies.cuh:39`."""
    if not chain:
        return None
    here = f"{Path(chain[0][0]).name}:{chain[0][1]}"
    return here + (f" inlined at {Path(chain[1][0]).name}:{chain[1][1]}" if len(chain) > 1 else "")


def _predicated(ins: model.Instruction) -> bool:
    return ins.predicate not in ("", "@PT", "@UPT")


def _returns(body: list[model.Instruction], at: dict[int, int], target: int) -> bool:
    """Whether the code from `target` on, straight down, ends in a `RET` (a subroutine a `CALL` comes back from) and not an `EXIT` or a
    jump (the way out of a loop through a convergence barrier)."""
    for ins in body[at[target]:]:
        if ins.base == "RET":
            return True
        if ins.base == "EXIT" or (ins.base in ("BRA", "JMP") and not _predicated(ins) and not ins.dead):
            return False
    return False


def _barriers(body: list[model.Instruction]) -> dict[int, int]:
    """Each `BSYNC`'s address -> the target of the `BSSY` before it that names the same barrier register: where it reconverges."""
    open_: dict[str, int | None] = {}
    found: dict[int, int] = {}
    for ins in body:
        register = ins.operands.split(",")[0].strip()
        if ins.base == "BSSY" and ins.target is not None:
            open_[register] = ins.target
        elif ins.base == "BSYNC" and open_.get(register) is not None:
            found[ins.address] = open_[register]
    return found


def _successors(last: model.Instruction, nxt: str | None, owner: dict[int, str], jump: bool, sync: dict[int, int]) -> list[tuple[str, str]]:
    """The edges out of a block that ends in `last` (`nxt` the block after it): (target block, kind)."""
    target = owner.get(last.target) if last.target is not None else None
    out: list[tuple[str, str]] = []
    fall = [(nxt, "fall")] if nxt is not None else []
    if last.base in ("BRA", "JMP") or (last.base == "CALL" and jump):
        mods = last.opcode.split(".")[1:]
        if last.dead:
            return fall
        both = model.conditional_branch(last) or _predicated(last) or any(m in ("DIV", "CONV") for m in mods)
        if target is not None:
            out.append((target, "taken"))
        return out + (fall if both else [])
    if last.base in ("EXIT", "RET"):
        return fall if _predicated(last) or last.dead else []
    if last.base == "BSYNC":
        goes = owner.get(sync[last.address]) if last.address in sync else None
        if goes is None:
            return fall
        return [(goes, "converge")] + (fall if _predicated(last) else [])
    if last.base == "BRX":
        return []
    return fall


def build(name: str, labels: dict[str, int], placed: list[tuple[readers.SassLine, Chain, str]]) -> Graph | None:
    """The graph of a listed function (`readers.listed_sass`'s `labels`, its body `model.without_padding` placed by
    `lines.placed_body`); None where the listing is too short to hold one (no instruction, or a branch to a label it does not define)."""
    if not placed:
        return None
    body = [model.Instruction(s.address, s.predicate, s.opcode, model.resolved(s, labels), "") for s, _, _ in placed]
    if any(i.base in ("BRA", "BSSY", "CALL", "JMP") and ".L_" in i.operands for i in body):
        return None
    at = {i.address: k for k, i in enumerate(body)}
    jumps = frozenset(i.address for i in body if i.base == "CALL" and i.target in at and not _returns(body, at, i.target))
    by_block, owner = model.listed_blocks(body, jumps)
    sync = _barriers(body)
    order = list(by_block)
    kinds: dict[tuple[str, str], str] = {}
    successors: dict[str, list[str]] = {}
    calls: dict[str, tuple[tuple[int, int | None], ...]] = {}
    for k, bid in enumerate(order):
        last = by_block[bid][-1]
        nxt = order[k + 1] if k + 1 < len(order) else None
        edges = _successors(last, nxt, owner, last.address in jumps, sync)
        for target, kind in edges:
            kinds.setdefault((bid, target), kind)
        successors[bid] = list(dict.fromkeys(t for t, _ in edges))
        made = tuple((i.address, i.target) for i in by_block[bid] if i.base == "CALL" and i.address not in jumps)
        if made:
            calls[bid] = made
    entry = order[0]
    cold = model.cold_blocks(entry, by_block, successors)
    where = {p[0].address: (p[1], p[2], s.encoding) for p in placed for s in [p[0]]}
    graph_edges = [(a, b) for a, targets in successors.items() for b in targets]
    found = sorted(loops_mod.natural_loops(entry, graph_edges), key=lambda lp: by_block[lp.header][0].address)
    # the nesting: a loop's parent is the smallest loop whose blocks hold its own, and the innermost loop of a block the smallest holding it
    parent_of = {k: min((j for j in range(len(found)) if j != k and found[k].blocks < found[j].blocks),
                        key=lambda j: len(found[j].blocks), default=None) for k in range(len(found))}
    innermost: dict[str, int] = {}
    for k in sorted(range(len(found)), key=lambda k: -len(found[k].blocks)):
        for bid in found[k].blocks:
            innermost[bid] = k
    depth = {k: 1 + sum(1 for _ in _ancestors(parent_of, k)) for k in parent_of}
    heads = {k: _first_line(by_block[found[k].header], where) for k in range(len(found))}
    names = {k: heads[k] or f"@{hex(by_block[found[k].header][0].address)}" for k in range(len(found))}
    seen: Counter = Counter()
    keys: dict[int, tuple[str, ...]] = {}
    for k in sorted(range(len(found)), key=lambda k: (depth[k], by_block[found[k].header][0].address)):
        up = keys[parent_of[k]] if parent_of[k] is not None else ()
        n = seen[(up, names[k])]
        seen[(up, names[k])] += 1
        keys[k] = up + (f"{names[k]}#{n}",)
    holds = {k: frozenset().union(*(found[j].blocks for j in range(len(found)) if parent_of[j] == k)) for k in range(len(found))}
    loops = []
    for k in sorted(range(len(found)), key=lambda k: (depth[k], by_block[found[k].header][0].address)):
        lp = found[k]
        exits = tuple((a, b, kinds[(a, b)]) for a in order if a in lp.blocks for b in successors[a] if b not in lp.blocks)
        loops.append((k, Natural(names[k], keys[k], lp.header, by_block[lp.header][0].address, lp.blocks, lp.blocks - holds[k],
                                 tuple(lp.tails), exits, depth[k], None)))
    rank = {k: n for n, (k, _) in enumerate(loops)}
    loops = tuple(replace(lp, parent=rank[parent_of[k]] if parent_of[k] is not None else None) for k, lp in loops)
    header_of = {k: found[k].header for k in range(len(found))}
    blocks = tuple(model.Block(bid, by_block[bid][0].address, by_block[bid][-1].address,
                               tuple(replace(i, block=bid) for i in by_block[bid]), tuple(successors[bid]),
                               header_of[innermost[bid]] if bid in innermost else None, bid in cold) for bid in order)
    return Graph(name, blocks, kinds, calls,
                 {i.address: Placed(i, *where[i.address]) for b in blocks for i in b.instructions}, loops,
                 {b.id: b for b in blocks})


def _ancestors(parent_of: dict[int, int | None], k: int):
    while parent_of[k] is not None:
        k = parent_of[k]
        yield k


def _first_line(block: list[model.Instruction], where: dict[int, tuple[Chain, str, tuple[int, int] | None]]) -> str | None:
    """The source line of a block: its first live instruction that has one."""
    for ins in block:
        if not ins.dead and where[ins.address][0]:
            return short(where[ins.address][0])
    return None


def lines_of(placed: list[Placed]) -> str:
    """The innermost source lines of instructions, as `copies.cuh:26-28,30 other.cuh:5`: each file's lines in order, a run as a range."""
    found: dict[str, set[int]] = {}
    for p in placed:
        if p.chain:
            found.setdefault(Path(p.chain[0][0]).name, set()).add(p.chain[0][1])
    parts = []
    for file, numbers in found.items():
        runs: list[list[int]] = []
        for n in sorted(numbers):
            if runs and n == runs[-1][1] + 1:
                runs[-1][1] = n
            else:
                runs.append([n, n])
        parts.append(f"{file}:" + ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs))
    return " ".join(parts)


def functions(listing: str, root: Path, match, known) -> dict[str, "Function"]:
    """Every function of a listing (those whose mangled or demangled name `match`, a compiled regex or None, finds), each with its
    graph (None where the listing is too short for one), its listed form, its demangled name and its instructions placed in their
    regions under the sources' `@region` markers read from `root`. `known` demangles a list of names."""
    from . import lines, regions as regions_mod
    sass = readers.listed_sass(listing)
    frames = readers.inline_frames(listing)
    shown = known(list(sass))
    out = {}
    for name, function in sass.items():
        if match and not (match.search(name) or match.search(shown[name])):
            continue
        table = frames.get(name, {})
        marked, _ = regions_mod.markers_of([file for chain in table.values() for file, _ in chain], root)
        body = model.without_padding(function.instructions, function.labels)
        placed = lines.placed_body(body, table, marked)
        out[name] = Function(name, shown[name], function, placed, bool(table), build(name, function.labels, placed))
    return out


@dataclass(frozen=True)
class Function:
    """One function of a listing: its names, listed form, placed body (`lines.placed_body`), whether the listing has line info for it
    and its graph."""
    name: str
    demangled: str
    listed: readers.Listed
    placed: list
    has_lines: bool
    graph: Graph | None
