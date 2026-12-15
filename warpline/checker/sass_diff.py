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

- the function's opcode deltas (`+6 LDS  -4 IMAD`: the opcode without its modifiers, the largest change first);
- its totals old -> new: instructions, registers (the highest `R` and `UR` named, wide operands counted: what the listing shows of
  the allocation, a floor of it), spills (`LDL` and `STL`), shared-memory instructions (`LDS`, `STS`, `LDSM`, `STSM`, `ATOMS`,
  `LDGSTS`) and barriers (`BAR`, `SYNCS`, `ARRIVES`);
- each region with a change: its opcode deltas, then its normalized unified diff, `--context N` lines around a change, the whole of
  a function's diffs cut at `--max-lines N` (the rest counted), each line with its source `file:line` where both listings carry
  line info.

`--json` prints the same as data. `--encoding` also reads each instruction whose normalized text is the same on both sides and
whose ENCODING WORDS differ: the high word's top bits are the scheduling control (stall count, yield, the write and read scoreboard
barriers, the wait mask, the reuse flags), so a change there alters the timing with no visible change of instruction. `control`:
those bits differ, the fields that changed printed old -> new; `encoding`: the text is the same as written (not only as
normalized), no branch, and other bits differ. A branch's offset is no finding.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import lines, model, readers, regions as regions_mod
from .readers import ReaderError

_REGISTER = re.compile(r"\b(UR|UP|R|P|B)(\d+)\b")
_WIDE = re.compile(r"\b(UR|R)(\d+)(?:\.(64|128)\b)?")
_LABEL = re.compile(r"\.L_\w+")
SPILLS = {"LDL", "STL"}
SHARED = {"LDS", "STS", "LDSM", "STSM", "ATOMS", "LDGSTS"}
BARRIERS = {"BAR", "SYNCS", "ARRIVES"}
#: the scheduling control, the high word's bits 41 up (the 128-bit instruction's 105 up): name, first bit, width
CONTROL = (("stall", 0, 4), ("yield", 4, 1), ("wr", 5, 3), ("rd", 8, 3), ("wait", 11, 6), ("reuse", 17, 4))
Chain = tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Norm:
    """One instruction, normalized: its text, its base opcode, the text as written, its region, its inline chain, its encoding
    words and whether it names a label."""
    text: str
    base: str
    raw: str
    region: str
    chain: Chain
    encoding: tuple[int, int] | None
    branch: bool


@dataclass(frozen=True)
class Side:
    """One function of one listing: its normalized instructions and its regions' names in order."""
    body: tuple[Norm, ...]
    registers: dict[str, int]
    has_lines: bool


def _wide(ins: readers.SassLine) -> dict[str, int]:
    """The highest register of each file the instruction names, plus one (a wide operand counts its registers)."""
    found: dict[str, int] = {}
    for m in _WIDE.finditer(f"{ins.predicate} {ins.operands}"):
        count = {"64": 2, "128": 4}.get(m.group(3), 1)
        found[m.group(1)] = max(found.get(m.group(1), 0), int(m.group(2)) + count)
    return found


def normalize(function: readers.Listed, table: dict[int, Chain], marked: dict[str, tuple[regions_mod.Span, ...]]) -> Side:
    """A listed function (`readers.listed_sass`) normalized: registers and labels renamed by first use, addresses dropped, each
    instruction placed in its region."""
    names: dict[str, dict[str, int]] = {}
    labels: dict[str, int] = {}

    def register(m: re.Match) -> str:
        seen = names.setdefault(m.group(1), {})
        return f"{m.group(1)}{seen.setdefault(m.group(2), len(seen))}"

    def label(m: re.Match) -> str:
        return f"L{labels.setdefault(m.group(0), len(labels))}"

    body = model.without_padding(function.instructions, function.labels)
    registers: dict[str, int] = {}
    out = []
    for ins, chain, where in lines.placed_body(body, table, marked):
        for file, count in _wide(ins).items():
            registers[file] = max(registers.get(file, 0), count)
        operands = _LABEL.sub(label, _REGISTER.sub(register, ins.operands))
        predicate = _REGISTER.sub(register, ins.predicate)
        text = " ".join(f"{predicate} {ins.opcode} {operands}".split())
        raw = " ".join(f"{ins.predicate} {ins.opcode} {ins.operands}".split())
        out.append(Norm(text, ins.opcode.split(".")[0], raw, where, chain, ins.encoding, bool(_LABEL.search(ins.operands))))
    return Side(tuple(out), registers, bool(table))


def totals(side: Side) -> dict[str, int]:
    """A function's figures: its instructions, the registers it names, its spills, shared-memory instructions and barriers."""
    ops = Counter(n.base for n in side.body)
    return {"instructions": len(side.body), "registers": side.registers.get("R", 0), "uniform_registers": side.registers.get("UR", 0),
            "spills": sum(ops[o] for o in SPILLS), "shared": sum(ops[o] for o in SHARED), "barriers": sum(ops[o] for o in BARRIERS)}


def deltas(old: list[Norm] | tuple[Norm, ...], new: list[Norm] | tuple[Norm, ...]) -> dict[str, int]:
    """The change of each base opcode's count (those that changed), the largest change first."""
    a, b = Counter(n.base for n in old), Counter(n.base for n in new)
    found = {op: b[op] - a[op] for op in a.keys() | b.keys() if b[op] != a[op]}
    return dict(sorted(found.items(), key=lambda kv: (-abs(kv[1]), kv[0])))


def control(word: int) -> dict[str, int]:
    """The scheduling fields of an instruction's high encoding word."""
    return {name: (word >> (41 + at)) & ((1 << width) - 1) for name, at, width in CONTROL}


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
    matcher = difflib.SequenceMatcher(None, [n.text for n in old], [n.text for n in new], autojunk=False)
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


def _sides(listing: str, root: Path, match: re.Pattern | None, known: Callable[[list[str]], dict[str, str]]
           ) -> tuple[dict[str, Side], dict[str, str], list[str]]:
    """Every function of the listing (those the pattern names) normalized, its demangled names and the lines said."""
    sass = readers.listed_sass(listing)
    frames = readers.inline_frames(listing)
    shown = known(list(sass))
    out, said = {}, []
    for name, function in sass.items():
        if match and not (match.search(name) or match.search(shown[name])):
            continue
        table = frames.get(name, {})
        marked, _ = regions_mod.markers_of([file for chain in table.values() for file, _ in chain], root)
        out[name] = normalize(function, table, marked)
    return out, shown, said


def diff(old_text: str, new_text: str, root: Path, known: Callable[[list[str]], dict[str, str]], function: str | None = None,
         region: str | None = None, context: int = 3, encoding: bool = False) -> dict:
    """THE DIFFERENCE as data: `{"functions": {name: {"status": "changed" | "identical" | "added" | "removed", "name": demangled,
    "opcodes", "totals": {"old", "new"}, "regions": {region: {"opcodes", "diff", "encoding"}}}}}`."""
    try:
        match = re.compile(function) if function else None
    except re.error as e:
        raise ReaderError(f"--function {function!r}: {e}") from e
    old, shown_old, _ = _sides(old_text, root, match, known)
    new, shown_new, _ = _sides(new_text, root, match, known)
    if encoding and not any(n.encoding for side in (*old.values(), *new.values()) for n in side.body):
        raise ReaderError("--encoding: the listings carry no encoding words (`nvdisasm`'s listing prints them after each instruction)")
    found: dict[str, dict] = {}
    for name in sorted(old.keys() | new.keys(), key=lambda n: (n not in new, n)):
        a, b = old.get(name), new.get(name)
        shown = shown_new.get(name) or shown_old[name]
        if a is None or b is None:
            side = b or a
            found[name] = {"status": "added" if a is None else "removed", "name": shown, "totals": totals(side),
                           "opcodes": deltas((), side.body) if a is None else deltas(side.body, ())}
            continue
        both = a.has_lines and b.has_lines
        names = list(dict.fromkeys(n.region for n in (*b.body, *a.body)))
        names.sort(key=lambda r: r == regions_mod.OTHER)
        if region is not None and region not in names:
            raise ReaderError(f"no region {region!r} in {shown} (its regions: {', '.join(names)})")
        parts = {}
        for r in [region] if region else names:
            before, after = [n for n in a.body if n.region == r], [n for n in b.body if n.region == r]
            text, hits = compare_region(before, after, context, encoding, both)
            ops = deltas(before, after)
            if ops or text or hits:
                parts[r] = {"opcodes": ops, "diff": text, "encoding": hits}
        found[name] = {"status": "changed" if parts else "identical", "name": shown, "opcodes": deltas(a.body, b.body),
                       "totals": {"old": totals(a), "new": totals(b)}, "regions": parts}
    return {"functions": found}


def _ops(changes: dict[str, int]) -> str:
    return "  ".join(f"{v:+d} {k}" for k, v in changes.items()) or "no opcode count changes"


def _total(old: int, new: int) -> str:
    return f"{old} -> {new} ({new - old:+d})" if old != new else f"{new}"


def report(result: dict, max_lines: int = 60) -> str:
    """The text of `diff`'s result: a function at a time, its opcode deltas, its totals and its regions, the diff lines cut at
    `max_lines` a function."""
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
            continue
        old, new = f["totals"]["old"], f["totals"]["new"]
        out += ["", f"== {f['name']}", f"   opcodes  {_ops(f['opcodes'])}",
                "   totals   " + "  ".join(f"{k.replace('_', ' ')} {_total(old[k], new[k])}" for k in old)]
        budget = max_lines
        for name, part in f["regions"].items():
            out.append(f"   @{name}  {_ops(part['opcodes'])}")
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
    return "\n".join(out) + "\n"
