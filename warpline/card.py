"""A CARD READ FOR A PERSON (`warpline card`, docs/guides/commands.md#the-common-card): a card's file (`warpline.facts`) printed as
its identity, then every entry of its rates -- each priced ROW with its points, each COST, each MEASURE -- under its KEY as code
and docs cite it, with its value, its unit and the meaning the facts' schema states (`warpline/facts/schema.json`), in text or
markdown. Nothing is derived: a value is the file's, a meaning the schema's or none (`meaning: none stated`).

THE KEYS: a fact its name (`sm_count`); a row its label (`Rate.label`: `hbm.read`, `issue.float`, `l2.shared@131072`,
`tensor m64n64k16 bf16.f32`); a cost its label (`Cost.label`: `shared.port cp.async.cg`); a measure its label
(`Measure.label`: the measure's name and its key's values in the schema's order, `issue.placed LDS 4 1 8`); a row or a measure
measured on fewer SMs than the table's adds ` on <N> SMs` (`l2.atomic atom.global.add.u32 1 1 on 4 SMs`), as the reader's
refusals name it. Every key of the file is one entry, printed once; the entries are sorted by key within their group (numbers
as numbers), so the same file prints the same bytes.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import facts

#: the sections a reader may ask for, in their order on the page
SECTIONS = ("rows", "costs", "measures")
FORMATS = ("text", "markdown")
#: what an entry the schema gives no meaning prints
NONE_STATED = "none stated"


class CardError(ValueError):
    """A card that cannot be read, or a key it does not hold, in words."""


@dataclass(frozen=True)
class Entry:
    """One key of the card: its section (`facts`, `rows`, `costs`, `measures`), its group (the fact's, stream's, cost's or
    measure's name in the schema), its key and what it holds: a fact's value, a row's points, a cost's cycles, a measure's
    rate and the values beside it."""
    section: str
    group: str
    key: str
    sms: int | None = None
    #: a fact's or a cost's or a measure's one value
    value: float | int | None = None
    #: a fact's provenance, `(kind, text)`
    provenance: tuple[str, str] | None = None
    #: a row's points: `(situation pairs in the stream's order, clock in GHz or None, rate)`
    points: tuple[tuple[tuple[tuple[str, object], ...], float | None, float], ...] = ()
    #: a cost's or a measure's key, `(name, value)` in the schema's order
    named: tuple[tuple[str, object], ...] = ()
    #: a measure's values beside its rate, `(name, value)`
    beside: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class Group:
    """What the schema says of a group of entries: its unit, what tells its entries apart, its meaning (`""` where the schema
    states none) and, for a stream, what it covers and the situations its points are in."""
    section: str
    name: str
    unit: str
    keyed_by: tuple[str, ...] = ()
    doc: str = ""
    covers: tuple[str, ...] = ()
    situations: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Card:
    """A card's file read for a person: its identity, its groups and its entries, each section's in its order."""
    slug: str
    device: str
    architecture: str | None
    source: str
    about: str
    entries: tuple[Entry, ...]
    groups: dict = field(default_factory=dict)

    def keys(self) -> list[str]:
        return [e.key for e in self.entries]


def _natural(text: str) -> tuple:
    """A key's sort order: its digits as numbers, so `m64n8k16` comes before `m64n16k16`."""
    return tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"(\d+)", text) if p)


def _on(sms: int, table: int) -> str:
    return "" if sms == table else f" on {sms} SMs"


def _rows(rates: facts.Rates) -> tuple[list[Entry], dict]:
    entries, groups = [], {}
    for r in rates.rows:
        spec = facts.SCHEMA.streams[r.stream]
        order = spec.situated_by
        points = tuple((tuple(sorted(p.situation, key=lambda kv: order.index(kv[0]))), p.clock_ghz, p.rate)
                       for p in (r.points or (facts.Point(r.rate),)))
        entries.append(Entry("rows", r.stream, r.label + _on(r.sms, rates.sms), sms=r.sms, points=points))
        groups[("rows", r.stream)] = Group(
            "rows", r.stream, f"{spec.unit} {facts.SCOPE_UNITS[spec.scope]}", spec.keyed_by, spec.doc, spec.covers,
            tuple((k, facts.SCHEMA.situations[k].doc) for k in order))
    return entries, groups


def _costs(rates: facts.Rates) -> tuple[list[Entry], dict]:
    entries, groups = [], {}
    for c in rates.costs:
        spec = facts.SCHEMA.costs[c.name]
        entries.append(Entry("costs", c.name, c.label, value=c.cycles, named=tuple(zip(spec.keyed_by, c.key))))
        groups[("costs", c.name)] = Group("costs", c.name, spec.unit, spec.keyed_by, spec.doc)
    return entries, groups


def _measures(rates: facts.Rates) -> tuple[list[Entry], dict]:
    entries, groups = [], {}
    for m in rates.measures:
        spec = facts.SCHEMA.measures[m.name]
        names = tuple(k for k, _ in spec.keyed_by)
        entries.append(Entry("measures", m.name, m.label + _on(m.sms, rates.sms), sms=m.sms, value=m.rate,
                             named=tuple(zip(names, m.key)), beside=m.values))
        groups[("measures", m.name)] = Group("measures", m.name, spec.unit, names, spec.doc)
    return entries, groups


def _facts(card: facts.Card) -> tuple[list[Entry], dict]:
    entries, groups = [], {}
    for name, f in card.facts.items():
        spec = facts.SCHEMA.card[name]
        entries.append(Entry("facts", name, name, value=f.value, provenance=(f.provenance, f.said)))
        groups[("facts", name)] = Group("facts", name, spec.unit, (), spec.doc)
    return entries, groups


def read(given: str) -> Card:
    """The card a name or a path gives: a card's facts file, a rates table (no facts, no architecture), or a shipped card by
    its name or its device's."""
    try:
        path = Path(given)
        if not path.is_file():
            known = facts.cards()
            found = known.get(given) or known.get(facts.slug(given))
            if found is None:
                raise CardError(f"{given!r} is no file and no shipped card (the shipped: {', '.join(known) or 'none'})")
            path = found
        text = path.read_text()
        doc = json.loads(text)
        got = facts.load(text, given) if isinstance(doc, dict) and doc.get("format") == facts.FORMAT else facts.rates_from(doc)
    except (facts.FactsError, ValueError, OSError) as e:
        raise CardError(str(e)) from e
    if isinstance(got, facts.Architecture):
        raise CardError(f"{given}: an architecture's facts, not a card's")
    card, rates = (got, got.rates) if isinstance(got, facts.Card) else (None, got)
    if rates is None:
        raise CardError(f"{given}: the card holds no rates (its recording has not measured them)")
    entries, groups = [], {}
    for part in ((_facts(card) if card else ([], {})), _rows(rates), _costs(rates), _measures(rates)):
        entries += part[0]
        groups.update(part[1])
    order = {s: i for i, s in enumerate(("facts", *SECTIONS))}
    fact_order = list(facts.SCHEMA.card)
    entries.sort(key=lambda e: (order[e.section], fact_order.index(e.key) if e.section == "facts" else 0,
                                _natural(e.group), _natural(e.key)))
    keys = [e.key for e in entries]
    twice = sorted({k for k in keys if keys.count(k) > 1})
    if twice:
        raise CardError(f"{given}: the keys {', '.join(twice)} name two entries")
    #: the table's own provenance line, its `about`, as the file states it (none where it states none)
    about = str((doc.get("rates", {}) if card else doc).get("about", ""))
    return Card(card.slug if card else facts.slug(rates.device), card.device if card else rates.device,
                card.architecture.name if card else None, rates.said, about, tuple(entries), groups)


def nearest(card: Card, key: str, n: int = 3) -> list[str]:
    """The card's keys nearest a key it does not hold, nearest first."""
    keys = card.keys()
    close = difflib.get_close_matches(key, keys, n=n, cutoff=0.0)
    return close or keys[:n]


def select(card: Card, sections: tuple[str, ...], keys: list[str]) -> list[Entry]:
    """The entries to print: those of KEYS (each refused, naming the nearest keys, where the card holds none), else every
    fact and every entry of the sections asked."""
    if keys:
        held = {e.key: e for e in card.entries}
        unknown = [k for k in keys if k not in held]
        if unknown:
            k = unknown[0]
            raise CardError(f"{card.slug} holds no key {k!r}; the nearest: {', '.join(nearest(card, k))}")
        wanted = set(keys)
        return [e for e in card.entries if e.key in wanted]
    return [e for e in card.entries if e.section == "facts" or e.section in sections]


def _number(v) -> str:
    """A value as the file holds it: an integer as one, a number at the float's shortest exact spelling, a flag `true` or
    `false`, a text as it is."""
    if isinstance(v, bool):
        return "true" if v else "false"
    return repr(v) if isinstance(v, float) else str(v)


def _situation(pairs) -> str:
    return ", ".join(f"{k} {_number(v)}" for k, v in pairs)


def _clock(clock) -> str:
    return "every clock" if clock is None else f"{_number(clock)} GHz"


# ------------------------------------------------------------------------------------------------ text

def _text_group(g: Group) -> list[str]:
    head = {"rows": "stream", "costs": "cost", "measures": "measure"}[g.section]
    said = [g.unit]
    if g.covers and g.covers != (g.name,):
        said.append("covers " + ", ".join(g.covers))
    if g.keyed_by:
        said.append("keyed by " + ", ".join(g.keyed_by))
    out = [f"{head} {g.name}: {'; '.join(said)}", f"  meaning: {g.doc or NONE_STATED}"]
    out += [f"  situation {k}: {doc}" for k, doc in g.situations]
    return out


def _text_entry(e: Entry, g: Group) -> list[str]:
    if e.section == "facts":
        return [f"  {e.key} = {_number(e.value)} {g.unit} ({e.provenance[0]}: {e.provenance[1]})",
                f"    meaning: {g.doc or NONE_STATED}"]
    if e.section == "rows":
        out = [f"  {e.key} ({e.sms} SMs)"]
        for situation, clock, rate in e.points:
            where = ", ".join(filter(None, (_situation(situation), f"at {_clock(clock)}")))
            out.append(f"    {where}: {_number(rate)}")
        return out
    named = "; ".join(filter(None, (_situation(e.named), f"{e.sms} SMs" if e.sms else "")))
    beside = "".join(f", {k} {_number(v)}" for k, v in e.beside)
    return [f"  {e.key} = {_number(e.value)} {g.unit}{beside} ({named})"]


def text(card: Card, entries: list[Entry]) -> str:
    out = [f"card {card.slug}: {card.device}" + (f", architecture {card.architecture}" if card.architecture else ""),
           f"  source: {card.source}"]
    if card.about:
        out.append(f"  about: {card.about}")
    for e in (e for e in entries if e.section == "facts"):
        out += _text_entry(e, card.groups[("facts", e.group)])
    for section in SECTIONS:
        chosen = [e for e in entries if e.section == section]
        if not chosen:
            continue
        out += ["", section]
        group = None
        for e in chosen:
            if e.group != group:
                group = e.group
                out += _text_group(card.groups[(section, group)])
            out += _text_entry(e, card.groups[(section, group)])
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------ markdown

def _cell(v) -> str:
    return str(v).replace("|", "\\|")


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return (["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] +
            ["| " + " | ".join(_cell(c) if c else "" for c in row) + " |" for row in rows])


def _md_group(g: Group) -> list[str]:
    said = [f"Unit: {g.unit}."]
    if g.covers and g.covers != (g.name,):
        said.append("Covers " + ", ".join(f"`{c}`" for c in g.covers) + ".")
    if g.keyed_by:
        said.append("Keyed by " + ", ".join(f"`{k}`" for k in g.keyed_by) + ".")
    out = ["", f"### `{g.name}`", "", " ".join(said), "", f"Meaning: {g.doc or NONE_STATED}."]
    if g.situations:
        out += ["", "Situations:", ""] + [f"- `{k}`: {doc}" for k, doc in g.situations]
    return out


def _md_rows(g: Group, chosen: list[Entry]) -> list[str]:
    head = ["key", "SMs", *(k for k, _ in g.situations), "clock (GHz)", "rate"]
    rows = []
    for e in chosen:
        for i, (situation, clock, rate) in enumerate(e.points):
            at = dict(situation)
            rows.append([f"`{e.key}`" if i == 0 else "", str(e.sms) if i == 0 else "",
                         *(_number(at[k]) if k in at else "any" for k, _ in g.situations),
                         "every" if clock is None else _number(clock), _number(rate)])
    return _table(head, rows)


def _md_values(g: Group, chosen: list[Entry]) -> list[str]:
    beside = list(dict.fromkeys(k for e in chosen for k, _ in e.beside))
    value = "cycles" if g.section == "costs" else "rate"
    head = ["key", *g.keyed_by, *(["SMs"] if g.section == "measures" else []), value, *beside]
    rows = []
    for e in chosen:
        named, extra = dict(e.named), dict(e.beside)
        rows.append([f"`{e.key}`", *(_number(named[k]) for k in g.keyed_by),
                     *([str(e.sms)] if g.section == "measures" else []), _number(e.value),
                     *(_number(extra[k]) if k in extra else "" for k in beside)])
    return _table(head, rows)


def markdown(card: Card, entries: list[Entry]) -> str:
    out = [f"# {card.device}", "",
           f"The card `{card.slug}` read for a person by `warpline card`: each entry's key as code and docs cite it, its value "
           "as the card's file holds it, its unit and the meaning the facts' schema states. Nothing on this page is derived "
           "from the file, and a generated page is never edited: the card's file is.", ""]
    out += _table(["", ""], [["card", f"`{card.slug}`"], ["device", card.device],
                             *([["architecture", f"`{card.architecture}`"]] if card.architecture else []),
                             ["source", card.source], *([["about", card.about]] if card.about else [])])
    chosen_facts = [e for e in entries if e.section == "facts"]
    if chosen_facts:
        out += ["", "## Facts", ""]
        out += _table(["key", "value", "unit", "provenance", "meaning"],
                      [[f"`{e.key}`", _number(e.value), card.groups[("facts", e.group)].unit,
                        f"{e.provenance[0]}: {e.provenance[1]}", card.groups[("facts", e.group)].doc or NONE_STATED]
                       for e in chosen_facts])
    for section in SECTIONS:
        chosen = [e for e in entries if e.section == section]
        if not chosen:
            continue
        out += ["", f"## {section.capitalize()}"]
        for name in dict.fromkeys(e.group for e in chosen):
            g = card.groups[(section, name)]
            mine = [e for e in chosen if e.group == name]
            out += _md_group(g) + [""] + (_md_rows(g, mine) if section == "rows" else _md_values(g, mine))
    return "\n".join(out) + "\n"


def render(given: str, form: str = "text", section: str = "all", keys: list[str] | None = None) -> str:
    """The card `given` names, printed in `form` (`text`, `markdown`): every fact and the entries of `section` (`rows`,
    `costs`, `measures` or `all`), or the entries of `keys` alone."""
    if form not in FORMATS:
        raise CardError(f"no format {form!r} (the formats: {', '.join(FORMATS)})")
    if section != "all" and section not in SECTIONS:
        raise CardError(f"no section {section!r} (the sections: {', '.join(SECTIONS)}, all)")
    card = read(given)
    chosen = select(card, SECTIONS if section == "all" else (section,), list(keys or []))
    return (text if form == "text" else markdown)(card, chosen)
