"""THE NORMALIZED DIFFERENCE OF TWO LISTINGS (`warpline sass-diff OLD NEW`): what a change did to a kernel's SASS, read without
rereading either listing. The two are `nvdisasm` listings (`warpline_listing`'s output; with `--print-line-info-inline`, source lines
and regions come with them); the old one is usually a copy kept from before the change. Reads text, runs nothing.

NORMALIZED BEFORE THEY ARE COMPARED, a function at a time: the addresses are gone; the registers (`R`, `UR`, `P`, `UP`, `B`) are
renamed by the order of their first use in the function, a class each, so a renumbering alone is no difference; a branch's label
(`.L_x_3`) is renamed by the order of its first mention, so a target that moved with the code is no difference; the constant-bank
offsets (`c[0x0][0x28]`) and the immediates are kept, they are meaning.

THE FUNCTIONS are paired by their (mangled) names. A function on one side only is listed as added or removed, never diffed against
another. A function's REGIONS are the checker's own (`lines.placed_body`, the sources' `@region` markers read under `--source-root`,
the same sources for both listings), so a change reads against the part of the kernel it landed in; with no marker every
instruction is in `other`.

THE TEXT, a function at a time (`--function REGEX` narrows, `--region NAME` narrows):

- the function's opcode deltas (`+6 LDS  -4 IMAD`: the opcode without its modifiers, the largest change first; a TRANSFER,
  `model.transfer`, counted as `transfer` and never as its opcode: `IMAD.MOV.U32 R1, RZ, RZ, R2`, `IMAD.U32 R2, RZ, RZ, UR4`, `UMOV`,
  `R2UR`, `P2R`, `R2P`, `MOV` and `CS2R Rd, SRZ` move values and do no integer work);
- its totals old -> new: instructions, transfers among them, registers (the highest `R` and `UR` named, wide operands counted: what
  the listing shows of the allocation, a floor of it), spills (`LDL` and `STL`), shared-memory instructions (`LDS`, `STS`, `LDSM`, `STSM`, `ATOMS`,
  `LDGSTS`) and barriers (`BAR`, `SYNCS`, `ARRIVES`);
- each region with a change: its opcode deltas, then its normalized unified diff, `--context N` lines around a change, the whole of
  a function's diffs cut at `--max-lines N` (the rest counted), each line with its source `file:line` where both listings carry
  line info.

THE TOOLKIT'S DUMMIES are netted out before anything is compared or counted, and reported on a line of their own (old -> new, by
kind), so a listing the assembler made compares honestly with a hand target that never had them: `dead`, an instruction under the
always-false predicate (`@!PT LDS RZ, [RZ]`, three before a block's first `LDGSTS`; `@!UPT UIADD3 URZ, ...` after a burst of `HMMA`),
which never executes; and `nop`, a `NOP` that is no convergence region's landing (the `NOP` before a `BSYNC` is the region's cost and
stays): the ones around `ARRIVES.LDGSTSBAR`, the one a `bar.warp.sync` or a tensor-memory fence leaves, the padding.

`--json` prints the same as data. `--encoding` also reads each instruction whose normalized text is the same on both sides and
whose ENCODING WORDS differ: the high word's top bits are the scheduling control (stall count, yield, the write and read scoreboard
barriers, the wait mask, the reuse flags), so a change there alters the timing with no visible change of instruction. `control`:
those bits differ, the fields that changed printed old -> new; `encoding`: the text is the same as written (not only as
normalized), no branch, and other bits differ. A branch's offset is no finding.
"""
from __future__ import annotations

import difflib
import hashlib
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import chain as chain_mod, counters as counters_mod, graph as graph_mod, model, readers, regions as regions_mod
from .readers import ReaderError, control

_REGISTER = re.compile(r"\b(UR|UP|R|P|B)(\d+)\b")
_WIDE = re.compile(r"\b(UR|R)(\d+)(?:\.(64|128)\b)?")
_LABEL = re.compile(r"\.L_\w+")
SPILLS = {"LDL", "STL"}
SHARED = {"LDS", "STS", "LDSM", "STSM", "ATOMS", "LDGSTS"}
BARRIERS = {"BAR", "SYNCS", "ARRIVES"}
Chain = tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Norm:
    """One instruction, normalized: its `text` (registers renamed by first use), its base opcode, the text as written, its region,
    its inline chain, its encoding words and whether it names a label; its `key`, what MATCHES it across builds (the opcode, its
    constants and, for each register it reads, what made the value: `dataflow_keys`), its `shape` (the opcode with its modifiers and
    whether a guard predicate holds it), its constants (`consts`: the operands with their registers taken out), its `distance` to its
    branch target in instructions (the toolkit's dummies not counted) and its address."""
    text: str
    base: str
    raw: str
    region: str
    chain: Chain
    encoding: tuple[int, int] | None
    branch: bool
    key: str = ""
    shape: str = ""
    consts: str = ""
    distance: int | None = None
    address: int = 0
    #: the toolkit's dummy it is (`dummy`): `dead` or `nop`; empty for an instruction that does work
    dummy: str = ""
    #: a TRANSFER (`model.transfer`: a move, a constant or zero set, a register into a uniform one), counted apart from integer work
    transfer: bool = False

    @property
    def counted(self) -> str:
        """What the opcode deltas count it as: `transfer` for a transfer (an `IMAD.MOV.U32` is no `IMAD`), else its base opcode."""
        return "transfer" if self.transfer else self.base


@dataclass(frozen=True)
class Side:
    """One function of one listing: its normalized instructions, the highest registers it names, whether the listing has line info
    for it, its graph (`graph.build`, None where the listing is too short) and the instructions of each of its loops by loop key."""
    body: tuple[Norm, ...]
    registers: dict[str, int]
    has_lines: bool
    graph: graph_mod.Graph | None = None
    inside: dict[tuple[str, ...], tuple[Norm, ...]] = field(default_factory=dict)
    #: the toolkit's dummies, netted out of `body` and `inside` (`dummy`)
    dummies: tuple[Norm, ...] = ()


def _wide(ins: readers.SassLine) -> dict[str, int]:
    """The highest register of each file the instruction names, plus one (a wide operand counts its registers)."""
    found: dict[str, int] = {}
    for m in _WIDE.finditer(f"{ins.predicate} {ins.operands}"):
        count = {"64": 2, "128": 4}.get(m.group(3), 1)
        found[m.group(1)] = max(found.get(m.group(1), 0), int(m.group(2)) + count)
    return found


_MENTION = re.compile(r"\b(UR|UP|R|P)(\d+)\b")
_BARE = re.compile(r"^!?(U?R\d+|U?P\d+)(?:\.\w+)?$")
def dataflow_keys(graph: graph_mod.Graph) -> dict[int, str]:
    """Each instruction's KEY, the name it is matched by across two builds: its opcode, its constants and immediates, and for each
    register or predicate it READS the opcode of the instruction that made the value (those that reach it, joined: a merge
    of two paths); a register it writes is no name at all. So a register renamed, or renumbered by an inserted instruction that takes a
    fresh one, changes no key, and a change reaches only the instructions that read from the changed one; a read that now comes from
    another instruction does change it. A value no definition reaches (an input) is named `in`. A branch's target is no part of its
    key (it is `Norm.distance`)."""
    fl = chain_mod.Flow(graph)

    def digest(text: str) -> str:
        return hashlib.blake2s(text.encode(), digest_size=6).hexdigest()

    def made_by(address: int) -> str:
        return graph.placed[address].ins.opcode

    def render(ins: model.Instruction) -> str:
        found = fl.producers(ins)

        def read(m: re.Match) -> str:
            return "{" + "|".join(sorted({made_by(d) for d in found[m.group(0)]})) + "}" if m.group(0) in found else "in"

        writes = fl.defs(ins)
        target = re.sub(r"0x[0-9a-f]+\s*$", "T", ins.operands) if ins.target is not None else ins.operands
        ops = [o.strip() for o in _LABEL.sub("T", target).split(",")]
        out, leading = [], True
        for o in ops:
            bare = _BARE.match(o)
            leading = leading and bool(bare and bare.group(1) in writes or o in ("PT", "UPT", "RZ", "URZ"))
            out.append("_" if leading and bare and bare.group(1) in writes else _MENTION.sub(read, o))
        return digest(f"{_MENTION.sub(read, ins.predicate)} {ins.opcode} {','.join(out)}")

    return {a: render(p.ins) for a, p in graph.placed.items()}


#: the toolkit's dummies by kind, as the text names them
DUMMIES = {"dead": "under @!PT or @!UPT", "nop": "NOP outside a convergence landing"}


def dummy(ins: readers.SassLine, after: readers.SassLine | None) -> str:
    """The toolkit's DUMMY an instruction is, `after` the one that follows it in the listing: `dead` (under the always-false
    predicate, `@!PT` or `@!UPT`: never executed), `nop` (a `NOP` that is no convergence region's landing, the `NOP` before a
    `BSYNC`), or empty."""
    if ins.predicate in ("@!PT", "@!UPT"):
        return "dead"
    if ins.opcode == "NOP" and not (after is not None and after.opcode.split(".")[0] == "BSYNC"):
        return "nop"
    return ""


def normalize(function: graph_mod.Function) -> Side:
    """A function normalized: registers and labels renamed by first use, addresses dropped, each instruction placed in its region and
    named by its dataflow key (`dataflow_keys`, the text where the listing is too short for a graph), the loops' instructions
    gathered by loop key."""
    names: dict[str, dict[str, int]] = {}
    labels: dict[str, int] = {}

    def register(m: re.Match) -> str:
        seen = names.setdefault(m.group(1), {})
        return f"{m.group(1)}{seen.setdefault(m.group(2), len(seen))}"

    def label(m: re.Match) -> str:
        return f"L{labels.setdefault(m.group(0), len(labels))}"

    graph = function.graph
    keys = dataflow_keys(graph) if graph is not None else {}
    following = {ins.address: nxt for (ins, _, _), (nxt, _, _) in zip(function.placed, function.placed[1:])}
    #: an instruction's place among those that do work (the toolkit's dummies not counted), what a branch's distance is measured in
    index, k = {}, 0
    for ins, _, _ in function.placed:
        index[ins.address] = k
        k += not dummy(ins, following.get(ins.address))
    registers: dict[str, int] = {}
    out = []
    for ins, chain, where in function.placed:
        for file, count in _wide(ins).items():
            registers[file] = max(registers.get(file, 0), count)
        operands = _LABEL.sub(label, _REGISTER.sub(register, ins.operands))
        predicate = _REGISTER.sub(register, ins.predicate)
        text = " ".join(f"{predicate} {ins.opcode} {operands}".split())
        raw = " ".join(f"{ins.predicate} {ins.opcode} {ins.operands}".split())
        target = function.listed.labels.get(m.group(0)) if (m := _LABEL.search(ins.operands)) else None
        distance = index[target] - index[ins.address] if target in index else None
        consts = " ".join(_MENTION.sub("#", ins.operands).split())
        shape = ins.opcode + ("@" if ins.predicate not in ("", "@PT") else "")
        out.append(Norm(text, ins.opcode.split(".")[0], raw, where, chain, ins.encoding, bool(_LABEL.search(ins.operands)),
                        keys.get(ins.address, text), shape, consts, distance, ins.address, dummy(ins, following.get(ins.address)),
                        model.transfer(ins.opcode, ins.operands)))
    inside: dict[tuple[str, ...], tuple[Norm, ...]] = {}
    if graph is not None:
        by_address = {n.address: n for n in out}
        for lp in graph.loops:
            inside[lp.key] = tuple(n for b in graph.blocks if b.id in lp.own for i in b.instructions
                                   if not (n := by_address[i.address]).dummy)
    return Side(tuple(n for n in out if not n.dummy), registers, function.has_lines, graph, inside,
                tuple(n for n in out if n.dummy))


def totals(side: Side) -> dict[str, int]:
    """A function's figures: its instructions (the toolkit's dummies netted out), its transfers among them, the registers it names, its
    spills, shared-memory instructions and barriers, and its dummies."""
    ops = Counter(n.base for n in side.body)
    return {"instructions": len(side.body), "transfers": sum(n.transfer for n in side.body),
            "registers": side.registers.get("R", 0), "uniform_registers": side.registers.get("UR", 0),
            "spills": sum(ops[o] for o in SPILLS), "shared": sum(ops[o] for o in SHARED), "barriers": sum(ops[o] for o in BARRIERS),
            "dummies": len(side.dummies)}


def dummies(side: Side, addresses: set[int] | None = None) -> dict[str, int]:
    """The toolkit's dummies of a side (those at `addresses` alone, where given) by kind, every kind named."""
    found = Counter(n.dummy for n in side.dummies if addresses is None or n.address in addresses)
    return {k: found[k] for k in DUMMIES}


def deltas(old: list[Norm] | tuple[Norm, ...], new: list[Norm] | tuple[Norm, ...]) -> dict[str, int]:
    """The change of each base opcode's count (those that changed), the largest change first; the transfers counted as `transfer`, never
    as their opcode (`Norm.counted`: an `IMAD.MOV.U32` is no integer multiply-add)."""
    a, b = Counter(n.counted for n in old), Counter(n.counted for n in new)
    found = {op: b[op] - a[op] for op in a.keys() | b.keys() if b[op] != a[op]}
    return dict(sorted(found.items(), key=lambda kv: (-abs(kv[1]), kv[0])))


def _encodings(a: Norm, b: Norm) -> dict | None:
    """The encoding finding of a pair of instructions of the same normalized text: `control` with its changed fields, or `encoding`,
    or None where the words agree (or the listing prints none)."""
    if a.encoding is None or b.encoding is None:
        return None
    before, after = control(a.encoding[1]), control(b.encoding[1])
    if before != after:
        return {"kind": "control", "changed": {k: [before[k], after[k]] for k in before if before[k] != after[k]}}
    if a.raw == b.raw and not a.branch and a.encoding != b.encoding:
        return {"kind": "encoding", "words": [[f"{w:#018x}" for w in a.encoding], [f"{w:#018x}" for w in b.encoding]]}
    return None


def _suffix(n: Norm, both: bool) -> str:
    return f"  {Path(n.chain[0][0]).name}:{n.chain[0][1]}" if both and n.chain else ""


def compare_region(old: list[Norm], new: list[Norm], context: int, encoding: bool, both: bool) -> tuple[list[str], list[dict]]:
    """A region's normalized unified diff (`context` lines around a change; the lines `  `, `- `, `+ `) and, with `encoding`, the
    findings of the pairs whose text is the same (`_encodings`)."""
    matcher = difflib.SequenceMatcher(None, [n.key for n in old], [n.key for n in new], autojunk=False)
    found = []
    if encoding:
        for i, j, size in matcher.get_matching_blocks():
            for k in range(size):
                if hit := _encodings(old[i + k], new[j + k]):
                    found.append({**hit, "text": new[j + k].text})
    out: list[str] = []
    for group in matcher.get_grouped_opcodes(context):
        out.append(f"@@ old {group[0][1] + 1} new {group[0][3] + 1} @@")
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                out += [f"  {n.text}{_suffix(n, both)}" for n in new[j1:j2]]
            else:
                out += [f"- {n.text}{_suffix(n, both)}" for n in old[i1:i2]] + [f"+ {n.text}{_suffix(n, both)}" for n in new[j1:j2]]
    return out, found


def classify(old: list[Norm], new: list[Norm], encoding: bool) -> dict:
    """WHAT CHANGED between two builds' instructions of one loop (or region), split by what it is. The instructions are aligned by
    their SHAPE (opcode with modifiers, and whether a guard holds it); an instruction of either side with no partner is EXTRA WORK
    (`added`, `removed`: instructions each trip runs that the other build does not). Each aligned pair is then:

    - RELOCATED BRANCH: a branch whose target is a different number of instructions away;
    - RENAMED REGISTERS: the same dataflow key (the same operation on the same values) written with other registers;
    - CHANGED DEPENDENCIES: a read now comes from another instruction (another key, the same constants);
    - CHANGED OPERANDS: the same shape with other constants or immediates;
    - SCHEDULING: with `encoding`, the control bits (stall, yield, barriers, wait mask, reuse) differ."""
    matcher = difflib.SequenceMatcher(None, [n.shape for n in old], [n.shape for n in new], autojunk=False)
    found = {"relocated_branches": [], "renamed_registers": [], "changed_dependencies": [], "changed_operands": [], "scheduling": [],
             "added": [], "removed": []}
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            found["removed"] += old[i1:i2]
            found["added"] += new[j1:j2]
            continue
        for a, b in zip(old[i1:i2], new[j1:j2]):
            if a.branch and b.branch and a.distance != b.distance:
                found["relocated_branches"].append((a, b))
            elif a.key == b.key and a.raw != b.raw and not a.branch:
                found["renamed_registers"].append((a, b))
            elif a.key != b.key and a.consts != b.consts:
                found["changed_operands"].append((a, b))
            elif a.key != b.key:
                found["changed_dependencies"].append((a, b))
            if encoding and a.encoding and b.encoding and (hit := _encodings(a, b)) and hit["kind"] == "control":
                found["scheduling"].append((a, b, hit))
    return found


def _pair(p: tuple, both: bool) -> dict:
    a, b = p[0], p[1]
    out = {"old": a.raw, "new": b.raw}
    if both and b.chain:
        out["line"] = f"{Path(b.chain[0][0]).name}:{b.chain[0][1]}"
    if a.branch and a.distance != b.distance:
        out["distance"] = [a.distance, b.distance]
    if len(p) > 2:
        out["changed"] = p[2]["changed"]
    return out


def _loop_pairs(a: Side, b: Side) -> tuple[list[tuple[graph_mod.Natural, graph_mod.Natural]], list[graph_mod.Natural], list[graph_mod.Natural]]:
    """The loops of two builds' graphs matched: by KEY (the names of the enclosing loops and its own, `graph.Natural.key`: its header's
    source line and nesting); then the rest by the header's source line alone and depth, in address order; then the rest by depth and
    opcode shape (the same opcodes in the same count), in address order. Matched, added (in the new build only), removed."""
    old, new = list(a.graph.loops), list(b.graph.loops)
    pairs = []

    def take(same) -> None:
        for x in list(old):
            y = next((y for y in new if same(x, y)), None)
            if y is not None:
                old.remove(x)
                new.remove(y)
                pairs.append((x, y))

    shape = lambda side, lp: sorted(n.shape for n in side.inside[lp.key])
    take(lambda x, y: x.key == y.key)
    take(lambda x, y: x.depth == y.depth and x.name == y.name and not x.name.startswith("@"))
    take(lambda x, y: x.depth == y.depth and shape(a, x) == shape(b, y))
    return sorted(pairs, key=lambda p: p[0].address), new, old


def _observed(rows: dict | None, side: Side, lp: graph_mod.Natural) -> dict | None:
    """What one binary's own counters say of one of its loops: the warp instructions its instructions executed, the samples by reason."""
    if rows is None:
        return None
    return {**counters_mod.total(rows, [p.ins.address for p in side.graph.trip(lp)]),
            "header_executed": counters_mod.total(rows, [side.graph.block(lp.header).start])["executed"]}


def compare_loop(a: Side, x: graph_mod.Natural, b: Side, y: graph_mod.Natural, context: int, encoding: bool, both: bool,
                 rows: tuple[dict | None, dict | None]) -> dict:
    """One matched loop of two builds: its instructions a trip, its own transfers, its opcode deltas, `classify`'s split, its bounded diff and each
    build's OWN observed counters (never carried across: they are side by side, two measurements of two binaries)."""
    before, after = list(a.inside[x.key]), list(b.inside[y.key])
    text, _ = compare_region(before, after, context, False, both)
    split = classify(before, after, encoding)
    work = lambda side, lp, own=False: [p for p in side.graph.trip(lp, own=own) if p.ins.address not in _dummy(side)]
    trip = lambda side, lp: {i.address for b in side.graph.blocks if b.id in lp.blocks and not b.cold for i in b.instructions}
    out = {"name": y.name, "key": list(y.key), "depth": y.depth, "old_key": list(x.key),
           "instructions": {"old": len(work(a, x)), "new": len(work(b, y))},
           "transfers": {"old": sum(n.transfer for n in before), "new": sum(n.transfer for n in after)},
           "own": {"old": len(work(a, x, True)), "new": len(work(b, y, True))},
           "dummies": {"old": dummies(a, trip(a, x)), "new": dummies(b, trip(b, y))},
           "opcodes": deltas(before, after),
           "extra_work": {"added": [n.raw for n in split["added"]], "removed": [n.raw for n in split["removed"]]},
           "diff": text, "observed": {"old": _observed(rows[0], a, x), "new": _observed(rows[1], b, y)}}
    for k in ("relocated_branches", "renamed_registers", "changed_dependencies", "changed_operands", "scheduling"):
        out[k] = [_pair(p, both) for p in split[k]]
    out["changed"] = bool(text or out["opcodes"] or any(out[k] for k in ("relocated_branches", "changed_dependencies",
                                                                           "changed_operands", "scheduling")))
    return out


def _dummy(side: Side) -> set[int]:
    """The addresses of a side's dummies."""
    return {n.address for n in side.dummies}


def _loop_summary(side: Side, lp: graph_mod.Natural) -> dict:
    return {"name": lp.name, "key": list(lp.key), "depth": lp.depth,
            "instructions": len([p for p in side.graph.trip(lp) if p.ins.address not in _dummy(side)]),
            "opcodes": deltas((), side.inside[lp.key])}


def diff(old_text: str, new_text: str, root: Path, known: Callable[[list[str]], dict[str, str]], function: str | None = None,
         region: str | None = None, context: int = 3, encoding: bool = False, old_counters: list[str] | None = None,
         new_counters: list[str] | None = None, launch: int | None = None) -> dict:
    """THE DIFFERENCE as data: `{"functions": {name: {"status": "changed" | "identical" | "added" | "removed", "name": demangled,
    "opcodes", "totals": {"old", "new"}, "loops": {"matched", "added", "removed"}, "regions": {region: {"opcodes", "diff",
    "encoding"}}, "unchanged": {"loops", "regions"}}}}`: the loops matched across the builds (`_loop_pairs`) and what changed in
    each (`compare_loop`), then the code outside every loop by region. A function whose listing is too short for a graph has no
    loops and every instruction in its regions. `old_counters` and `new_counters` are each build's own exports (`counters.texts_of`)."""
    try:
        match = re.compile(function) if function else None
    except re.error as e:
        raise ReaderError(f"--function {function!r}: {e}") from e
    old_f = graph_mod.functions(old_text, root, match, known)
    new_f = graph_mod.functions(new_text, root, match, known)
    old = {n: normalize(f) for n, f in old_f.items()}
    new = {n: normalize(f) for n, f in new_f.items()}
    if encoding and not any(n.encoding for side in (*old.values(), *new.values()) for n in side.body):
        raise ReaderError("--encoding: the listings carry no encoding words (`nvdisasm -hex` prints them after each instruction)")
    found: dict[str, dict] = {}
    for name in sorted(old.keys() | new.keys(), key=lambda n: (n not in new, n)):
        a, b = old.get(name), new.get(name)
        shown = (new_f.get(name) or old_f[name]).demangled
        if a is None or b is None:
            side = b or a
            found[name] = {"status": "added" if a is None else "removed", "name": shown, "totals": totals(side),
                           "opcodes": deltas((), side.body) if a is None else deltas(side.body, ())}
            continue
        both = a.has_lines and b.has_lines
        graphs = a.graph is not None and b.graph is not None
        pick = lambda side: side.body if not graphs else [n for n in side.body if n.address not in _inside(side)]
        rows = (counters_mod.rows_for(old_counters, old_f[name].demangled, old_f[name].listed, launch) if old_counters else None,
                counters_mod.rows_for(new_counters, new_f[name].demangled, new_f[name].listed, launch) if new_counters else None)
        loops = {"matched": [], "added": [], "removed": []}
        unchanged_loops: list[str] = []
        if graphs:
            pairs, added, removed = _loop_pairs(a, b)
            for x, y in pairs:
                if region is not None and not any(n.region == region for n in (*a.inside[x.key], *b.inside[y.key])):
                    continue
                one = compare_loop(a, x, b, y, context, encoding, both, rows)
                if one["changed"]:
                    loops["matched"].append(one)
                else:
                    unchanged_loops.append(y.name)
            loops["added"] = [_loop_summary(b, y) for y in added]
            loops["removed"] = [_loop_summary(a, x) for x in removed]
        old_out, new_out = pick(a), pick(b)
        names = list(dict.fromkeys(n.region for n in (*new_out, *old_out)))
        names.sort(key=lambda r: r == regions_mod.OTHER)
        if region is not None and region not in names and not loops["matched"] and not unchanged_loops:
            raise ReaderError(f"no region {region!r} in {shown} (its regions: {', '.join(sorted({n.region for n in (*a.body, *b.body)}))})")
        parts, same_regions = {}, []
        for r in [region] if region else names:
            before, after = [n for n in old_out if n.region == r], [n for n in new_out if n.region == r]
            text, hits = compare_region(before, after, context, encoding, both)
            ops = deltas(before, after)
            if ops or text or hits:
                parts[r] = {"opcodes": ops, "diff": text, "encoding": hits}
            elif before or after:
                same_regions.append(r)
        moved = bool(parts or loops["matched"] or loops["added"] or loops["removed"])
        found[name] = {"status": "changed" if moved else "identical", "name": shown, "opcodes": deltas(a.body, b.body),
                       "totals": {"old": totals(a), "new": totals(b)}, "dummies": {"old": dummies(a), "new": dummies(b)},
                       "loops": loops, "regions": parts,
                       "unchanged": {"loops": unchanged_loops, "regions": same_regions}}
    return {"functions": found}


def _inside(side: Side) -> set[int]:
    """The addresses of the instructions in any of a side's loops."""
    return {n.address for body in side.inside.values() for n in body}


def _ops(changes: dict[str, int]) -> str:
    return "  ".join(f"{v:+d} {k}" for k, v in changes.items()) or "no opcode count changes"


def _total(old: int, new: int) -> str:
    return f"{old} -> {new} ({new - old:+d})" if old != new else f"{new}"


def _cat(title: str, items: list[dict], out: list[str], pad: str, limit: int = 3) -> None:
    if not items:
        return
    out.append(f"{pad}{title} ({len(items)})")
    for it in items[:limit]:
        where = f"  {it['line']}" if it.get("line") else ""
        extra = f"  [{it['distance'][0]:+d} -> {it['distance'][1]:+d} instructions to the target]" if "distance" in it else ""
        extra += "  " + " ".join(f"{k} {a}->{b}" for k, (a, b) in it["changed"].items()) if "changed" in it else ""
        out.append(f"{pad}  {it['old']}  =>  {it['new']}{extra}{where}" if it["old"] != it["new"] else f"{pad}  {it['new']}{extra}{where}")
    if len(items) > limit:
        out.append(f"{pad}  ... {len(items) - limit} more")


def _dummies(found: dict[str, dict[str, int]], pad: str) -> list[str]:
    """The toolkit's dummies line, old -> new by kind (none where neither side has one)."""
    old, new = found["old"], found["new"]
    if not any(old.values()) and not any(new.values()):
        return []
    return [f"{pad}dummies  netted out, not counted above: {_total(sum(old.values()), sum(new.values()))}  "
            + "  ".join(f"{DUMMIES[k]} {_total(old[k], new[k])}" for k in DUMMIES)]


def report(result: dict, max_lines: int = 60) -> str:
    """The text of `diff`'s result: a function at a time, its opcode deltas and totals, then its LOOPS (each matched loop's trip
    and what changed in it, split as `classify` does, each build's own counters side by side; loops added and removed), then the code
    outside the loops by region, the diff lines cut at `max_lines` a function, and a line for what did not change."""
    out: list[str] = []
    functions = result["functions"]
    count = Counter(f["status"] for f in functions.values())
    out.append("// " + (", ".join(f"{count[s]} {s}" for s in ("changed", "identical", "added", "removed") if count[s]) or "no function"))
    for f in functions.values():
        if f["status"] in ("added", "removed"):
            out += ["", f"== {f['name']}: {f['status']} ({f['totals']['instructions']} instructions)", f"   opcodes  {_ops(f['opcodes'])}"]
            continue
        if f["status"] == "identical":
            out += ["", f"== {f['name']}: identical after normalization ({f['totals']['new']['instructions']} instructions)"]
            out += _dummies(f["dummies"], "   ")
            continue
        old, new = f["totals"]["old"], f["totals"]["new"]
        out += ["", f"== {f['name']}", f"   opcodes  {_ops(f['opcodes'])}",
                "   totals   " + "  ".join(f"{k.replace('_', ' ')} {_total(old[k], new[k])}" for k in old)]
        out += _dummies(f["dummies"], "   ")
        budget = max_lines
        loops = f["loops"]
        for lp in loops["matched"]:
            pad = "   "
            out.append(f"{pad}loop {lp['name']}  (depth {lp['depth']})  per trip {_total(lp['instructions']['old'], lp['instructions']['new'])} "
                       f"instructions, own {_total(lp['own']['old'], lp['own']['new'])}, transfers "
                       f"{_total(lp['transfers']['old'], lp['transfers']['new'])}  {_ops(lp['opcodes'])}")
            out += _dummies(lp["dummies"], pad + "  ")
            work = lp["extra_work"]
            if work["added"] or work["removed"]:
                out.append(f"{pad}  extra work a trip: +{len(work['added'])} -{len(work['removed'])}")
                out += [f"{pad}    + {t}" for t in work["added"][:3]] + [f"{pad}    - {t}" for t in work["removed"][:3]]
            _cat("changed dependencies", lp["changed_dependencies"], out, pad + "  ")
            _cat("changed operands", lp["changed_operands"], out, pad + "  ")
            _cat("relocated branches", lp["relocated_branches"], out, pad + "  ")
            _cat("scheduling controls", lp["scheduling"], out, pad + "  ")
            if lp["renamed_registers"]:
                out.append(f"{pad}  renamed registers: {len(lp['renamed_registers'])} instruction(s) the same operation on the same values")
            seen = lp["observed"]
            if seen["old"] or seen["new"]:
                say = lambda o: counters_mod.said(o) if o else "none given"
                out.append(f"{pad}  observed, each binary's own counters (not compared): old {say(seen['old'])}; new {say(seen['new'])}")
            shown = lp["diff"][:max(budget, 0)]
            budget -= len(shown)
            out += [f"{pad}  {line}" for line in shown]
            if len(shown) < len(lp["diff"]):
                out.append(f"{pad}  ... {len(lp['diff']) - len(shown)} more diff line(s) (--max-lines)")
        for kind, title in (("added", "loop only in the new build"), ("removed", "loop only in the old build")):
            for lp in loops[kind]:
                out.append(f"   {title}: {lp['name']} (depth {lp['depth']}, {lp['instructions']} instructions a trip)  {_ops(lp['opcodes'])}")
        if f["unchanged"]["loops"]:
            out.append(f"   loops unchanged: {', '.join(f['unchanged']['loops'])}")
        for name, part in f["regions"].items():
            out.append(f"   @{name} (outside the loops)  {_ops(part['opcodes'])}")
            shown = part["diff"][:max(budget, 0)]
            budget -= len(shown)
            out += [f"     {line}" for line in shown]
            if len(shown) < len(part["diff"]):
                out.append(f"     ... {len(part['diff']) - len(shown)} more diff line(s) (--max-lines)")
            for hit in part["encoding"]:
                if hit["kind"] == "control":
                    what = " ".join(f"{k} {a}->{b}" for k, (a, b) in hit["changed"].items())
                    out.append(f"     control   {hit['text']}  {what}")
                else:
                    out.append(f"     encoding  {hit['text']}  {hit['words'][0][0]} {hit['words'][0][1]} -> "
                               f"{hit['words'][1][0]} {hit['words'][1][1]}")
        if f["unchanged"]["regions"]:
            out.append(f"   unchanged regions outside the loops: {', '.join(f['unchanged']['regions'])}")
    return "\n".join(out) + "\n"
