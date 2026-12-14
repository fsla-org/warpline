"""THE MANIFESTS: what warpline learned of a kernel, as one stable JSON file, in two formats of one family, and their reader.
A manifest is data, not a verdict: the checkers (`checkers.py`, `declare.py`, `warpline compare`) are the only readers that
judge. This file holds what is about the files and not about where they came from: their form, their reading and writing,
their validation and their fields. It imports neither module; the checker writes the static manifest, and a run manifest's
parts are given by the module that reads each input (docs/specs/run/run-manifest.md).

- THE STATIC MANIFEST, `warpline-manifest/1`, a build output: per PLACE (a kernel, or the function or file a notice names)
  each rule's count and sites and, for a kernel, its FIGURES: totals and, for each loop, what it holds and does
  (docs/specs/checker/manifest.md).

      {"format": "warpline-manifest/1", "notices": 6, "said": [],
       "places": [{"place": "sample::tile()", "kernel": true, "name": "_ZN6sample4tileEv",
                   "figures": {"kernel": {...}, "code": 3297162815426021, "loops_keyed_by": "source file and position",
                               "loops": {...}},
                   "rules": {"stack_memory": {"count": 128, "bound": false, "default": 0, "declarable": true,
                                              "message": "...", "fix": "...",
                                              "sites": [{"where": "0x0020", "count": 128, "what": "..."}]}}}]}

- THE RUN MANIFEST, `warpline-run-manifest/2`, one file a run of a kernel: the same shape where the meaning is the same.
  The place is the static manifest's (the demangled kernel name, given by the caller); its `figures` are the run's (the
  recorder's `summary` of the record(s) and their `twin`: the same kernel with its stamps compiled out, timed in the same
  session, `plain` and `recorded` (a record's place among several, from 1, keys each record's); and the profiler's
  `counters`: each metric it collected on the launch, by name, and `instances`: an instanced metric's instances, by metric and
  the profiler's key; its samples grouped into the kernel's `regions`; and THE RUN'S FLOOR, `floor`: what the run executed,
  by stream, priced at a card's best rates, the binding stream named), its `rules` the profile rules' findings; `said` says
  what was not run or not measured. A figure that was not measured is absent, never 0. A `warpline-run-manifest/1` file (no
  `floor`) is read as its `/2` equal.

      {"format": "warpline-run-manifest/2", "said": ["note: waits not stamped for role consumer ..."],
       "places": [{"place": "sample::tile()", "kernel": true,
                   "figures": {"health": {...}, "launch": {...}, "window": {...}, "roles": {...},
                               "twin": {"plain": 6500, "recorded": 6620},
                               "counters": {"dram__bytes_read.sum": 1107417088, "sass__inst_executed_per_opcode": 6301, ...},
                               "instances": {"sass__inst_executed_per_opcode": {"IMAD": 2048, "LDS": 1024, ...}}},
                   "rules": {"shared_wavefronts_excess": {...}}}]}

Neither holds a time, a path, a host or a run's identity, and both are written in a fixed order: the same inputs write the
same bytes. Each names THE BUILD it is of where it was made from the binary (`build`: the sha256 of the binary's bytes, the
file the kernel ran from or was read from), and a reader of two files of different builds together refuses them (`one_build`);
a file with none says so (`NO_BUILD`) and is read as before. A LINE LISTING names its binary on its first line (`LISTING_MARK`,
`listing_build`), and a profiler's export the build its run recorded beside it (`profile_build`). A FIELD is a number of a place's figures or the count of a rule, named by its path (`kernel/registers`,
`loops/held_many.cu/1/live`, `window/period`, `roles/producer/phases/load/cycles`, `rules/stack_memory`): what a bound or a
hash names and what coverage lists (`fields`). Text in the figures (a loop's `at`, the window's `anchor`, the run's floor's
`binding` rows and `sources`) is a note, never a field.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

FORMAT = "warpline-manifest/1"
RUN_FORMAT = "warpline-run-manifest/2"
#: the run manifest's earlier format, read as its `/2` equal: the same parts but the run's floor (`floor`)
RUN_FORMAT_1 = "warpline-run-manifest/1"
#: how a static manifest's loops are keyed (docs/specs/checker/manifest.md)
KEYS = ("source file and position", "nesting path")
#: the run figures that are integers of the kernel's structure, not measurements that vary from run to run: the only run
#: figures a bound may hold `exactly` (the lanes and roles a launch has, the stamps a ring dropped, the scopes whose launch
#: edges the grid's span is over)
STRUCTURAL = ("health/lanes", "health/roles", "health/dropped", "launch/scopes")
#: the parts of a run's figures, in the file's order: the recorder's four and the records' twin, then the profiler's counters
#: and its instanced metrics' instances, then its samples grouped into the kernel's regions (`regions`: a region a key, with its
#: `samples`, `share`, `executed`, `wavefronts` and `stalls` by reason), then THE RUN'S FLOOR (`floor`: its usage by stream,
#: each stream's cycles and nanoseconds at the card's best rates, the floor and its binding row, for the kernel and each region)
RUN_PARTS = ("health", "launch", "window", "roles", "twin", "counters", "instances", "regions", "floor")
#: the text a run's figures may hold, each a note and never a field: the window's anchor, a floor's binding row, and what each
#: part of a run's floor's usage was read from (`floor/sources/<part>`: a counter's metric, or `page`)
_RUN_TEXT = re.compile(r"^(?:window/anchor|floor/binding|floor/regions/[^/]+/binding|floor/sources/[^/]+)$")
#: the parts only a record gives: a run manifest that holds one is a STAMPED run's (`stamped`)
RECORDED = ("health", "launch", "window", "roles")
#: what a reader says of a file that names no build: one written before files named theirs, or made from no binary
NO_BUILD = "no build digest recorded"
#: the first line of a line listing (`warpline_listing`): the sha256 of the binary it lists, and that binary's name
LISTING_MARK = "// warpline-listing: sha256 "
#: where a run (`warpline run`, a session) writes its run manifest, beside the profiler's exports it read
RUN_MANIFEST = "run.manifest.json"
_DIGEST = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError):
    """A manifest file that is not valid."""


class InputError(ValueError):
    """An input that the module reading it could not read (a record, a profiler's export, a notice ledger), in words."""


@dataclass(frozen=True)
class Finding:
    """A SITE of a rule's findings: `where` (an address, an offset, the kernel, a profiler's rule name), `count` (how many sites
    or units it stands for: what a declaration allows is the sum over a rule's sites), `what` (the instance in a line) and
    `line`, its SOURCE LINE where the line info gives one (`file:line`, then ` inlined at file:line` for code inlined into its
    caller: the innermost inlined frame's place), None where it gives none: the finding keeps `where` alone and says so."""
    where: str
    count: int
    what: str
    line: str | None = None

    @property
    def site(self) -> str:
        """The site as a person reads it: its line and its `where` (`tile.cuh:88 [0x0420]`), or its `where` and that it has
        no source line."""
        return f"{self.line} [{self.where}]" if self.line else f"{self.where} (no source line)"


@dataclass(frozen=True)
class RuleFindings:
    count: int
    sites: tuple[Finding, ...]
    message: str
    fix: str
    bound: bool = False
    default: int | None = 0
    declarable: bool = True


@dataclass(frozen=True)
class Place:
    place: str
    kernel: bool
    rules: dict[str, RuleFindings]
    #: the mangled name (a static manifest's kernel); None for any other place
    name: str | None = None
    #: a kernel's figures (a static manifest's, or a run's); None for any other place
    figures: dict | None = None


@dataclass(frozen=True)
class Manifest:
    places: tuple[Place, ...]
    said: tuple[str, ...] = ()
    #: the notices read from the build's messages (a static manifest's); None where none were given
    notices: int | None = None
    format: str = FORMAT
    #: THE BUILD: the sha256 of the binary the kernel ran from (a run's) or was read from (a static manifest's); None where
    #: the file was made from no binary, or before files named theirs
    build: str | None = None


@dataclass(frozen=True)
class RunPart:
    """What a module gives a run manifest from its inputs: the place's figures (the recorder's, from the records), its
    counters, instances and rules (the checker's, from a profiler's exports: each metric collected on the launch, by name, an
    instanced metric's instances by metric and key, and the profile rules' findings), the places a profile names that are not
    the place, and the lines on what was not run or not measured. `lines`: a site's `where` (an instruction's offset in the
    kernel) to its source line, given by the module that reads the binary's line listing (`--lines`): every rule site of the place
    with no line of its own whose `where` it holds takes that line (`run_manifest`)."""
    figures: dict | None = None
    counters: dict[str, int | float] | None = None
    instances: dict[str, dict[str, int | float]] | None = None
    rules: dict[str, RuleFindings] = field(default_factory=dict)
    others: tuple[Place, ...] = ()
    said: tuple[str, ...] = ()
    lines: dict[str, str] = field(default_factory=dict)


def run_manifest(place: str, parts: list[RunPart | str], build: str | None = None) -> Manifest:
    """The run manifest of one run of the kernel `place`, from the parts the modules gave, in order (a text in place of a part
    is a line said: an input not given), of the build `build` (the sha256 of the binary it ran from, `digest_of`). The place's
    figures are `{}` where no part gives any. A rule site of the place with no line of its own takes the line a part's `lines`
    gives its `where`."""
    figures: dict = {}
    rules: dict[str, RuleFindings] = {}
    others: list[Place] = []
    said: list[str] = []
    lines: dict[str, str] = {}
    for part in parts:
        if isinstance(part, str):
            said.append(part)
            continue
        figures.update(part.figures or {})
        if part.counters:
            figures.setdefault("counters", {}).update(part.counters)
        if part.instances:
            figures.setdefault("instances", {}).update(part.instances)
        rules.update(part.rules)
        others += part.others
        said += part.said
        lines.update(part.lines)
    if lines:
        rules = {name: replace(r, sites=tuple(s if s.line or s.where not in lines else replace(s, line=lines[s.where])
                                              for s in r.sites)) for name, r in rules.items()}
    return Manifest((Place(place, True, rules, None, figures), *others), tuple(said), None, RUN_FORMAT, build)


class BuildMismatch(ManifestError):
    """Two files of different builds read together."""


def digest_of(path: str | Path) -> str:
    """THE BUILD of a binary: the sha256 of its bytes, as hex."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def short(build: str | None) -> str:
    """A build as a person reads it: `sha256 <its first 12 hex digits>`, or `NO_BUILD`."""
    return f"sha256 {build[:12]}" if build else NO_BUILD


def listing_build(path: str | Path) -> str | None:
    """The build a line listing names on its first line (`LISTING_MARK`), or None where it names none."""
    with open(path, errors="replace") as f:
        first = f.readline()
    found = first[len(LISTING_MARK):].split()[:1] if first.startswith(LISTING_MARK) else []
    return found[0] if found and _DIGEST.match(found[0]) else None


def profile_build(paths: list[str]) -> str | None:
    """The build a profiler's exports are of: the one the run that exported them recorded beside them (its run manifest in
    their directory, `RUN_MANIFEST`), or None where none is there or it names none. Exports of several runs are refused."""
    found = {}
    for path in paths:
        beside = Path(path).parent / RUN_MANIFEST
        if beside.is_file():
            found[str(beside)] = loads(beside.read_text()).build
    if len(set(found.values())) > 1:
        raise BuildMismatch("the profiler's exports are of different builds: " +
                            ", ".join(f"{p} {short(b)}" for p, b in sorted(found.items())))
    return next(iter(found.values()), None)


def one_build(named: list[tuple[str, str | None]], what: str = "files read together") -> list[str]:
    """Files read together are ONE BUILD: `named` is each file's name and its build (None where it names none). Two named
    builds that differ are refused, naming each file and its build; the lines returned say which files name none."""
    builds = sorted({b for _, b in named if b})
    if len(builds) > 1:
        raise BuildMismatch(f"{what} are of different builds, refused: " +
                            "; ".join(f"{name} is of build sha256 {b}" if b else f"{name}: {NO_BUILD}" for name, b in named))
    return [f"note: {name}: {NO_BUILD}" for name, b in named if not b]


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def valid(figures, where: str) -> str | None:
    """Why a static manifest's figures read from a file are not figures (None where they are): the shape of the form above,
    every figure a count and the only text a loop's `at`."""
    if not (isinstance(figures, dict) and isinstance(figures.get("kernel"), dict) and isinstance(figures.get("loops"), dict)
            and figures.get("loops_keyed_by") in KEYS):
        return f"{where}: figures need kernel, loops and loops_keyed_by ({' or '.join(KEYS)})"
    def walk(node, path):
        for k, v in node.items():
            if isinstance(v, dict):
                if (bad := walk(v, f"{path}/{k}")):
                    return bad
            elif not (_count(v) or (k == "at" and isinstance(v, str) and path.startswith("loops/"))):
                return f"{where}: {path}/{k} must be a count, 0 or more"
    if "code" in figures and not _count(figures["code"]):
        return f"{where}: code must be a count, 0 or more"
    return walk(figures["kernel"], "kernel") or walk(figures["loops"], "loops")


def valid_run(figures, where: str) -> str | None:
    """Why a run's figures read from a file are not figures (None where they are): an object of the parts `health`, `launch`,
    `window`, `roles`, `twin`, `counters` and `instances` (each absent where not measured), every figure a finite number, the
    structural ones counts, the twin's times above 0 in pairs (`twins`), and the only text the window's `anchor`, the run's
    floor's binding rows (`floor/binding`, `floor/regions/<region>/binding`) and its sources (`floor/sources/<part>`)."""
    if not isinstance(figures, dict) or set(figures) - set(RUN_PARTS):
        return f"{where}: a run's figures are an object of {', '.join(RUN_PARTS)}"
    def walk(node, path):
        if not isinstance(node, dict):
            return f"{where}: {path} must be an object"
        for k, v in node.items():
            p = f"{path}/{k}"
            if isinstance(v, dict):
                if (bad := walk(v, p)):
                    return bad
            elif _RUN_TEXT.match(p):
                if not isinstance(v, str):
                    return f"{where}: {p} is a name (the anchor's, the binding row's, a source's)"
            elif not _number(v) or (p in STRUCTURAL and not _count(v)):
                return f"{where}: {p} must be {'a count, 0 or more' if p in STRUCTURAL else 'a number'}"
    for part, node in figures.items():
        if (bad := walk(node, part)):
            return bad
    if "twin" in figures and _pairs(figures["twin"]) is None:
        return f"{where}: twin is {{plain, recorded}} (times above 0), or one such pair a record"
    return None


def _pairs(node) -> dict[str, tuple[float, float]] | None:
    """A twin part's pairs, by record (`""` for the one record's), or None where it is not pairs of times above 0."""
    pair = lambda n: isinstance(n, dict) and set(n) == {"plain", "recorded"} and all(_number(v) and v > 0 for v in n.values())  # noqa: E731
    if pair(node):
        return {"": (node["plain"], node["recorded"])}
    if isinstance(node, dict) and node and all(pair(v) for v in node.values()):
        return {k: (v["plain"], v["recorded"]) for k, v in node.items()}
    return None


def stamped(place: Place) -> bool:
    """Whether a run manifest's place is a stamped run's: its figures hold a part only a record gives (`RECORDED`)."""
    return any(part in (place.figures or {}) for part in RECORDED)


def twins(place: Place) -> dict[str, tuple[float, float]]:
    """A run's twin, (plain, recorded) by record: `""` keys the one record's, a record's place among several (`"1"`, ...)
    each of theirs; none where the run carries no twin."""
    return _pairs((place.figures or {}).get("twin")) or {}


#: A STAMPED RUN'S EFFECTIVE SM CLOCK, GHz: its first scope's launch cycles over its nanoseconds (`launch/clock_ghz`, which
#: the recorder writes beside them: docs/specs/run/run-manifest.md), what a floor is judged at (warpline.floor)
CLOCK = "launch/clock_ghz"


def clock_of(found: dict[str, int | float]) -> float | None:
    """A kernel's effective SM clock, GHz, from its fields (`fields`): its `launch/clock_ghz`, or, where a manifest written
    before it was carries none, its first scope's `launch/cycles` over its `launch/ns`; None where neither is measured."""
    if found.get(CLOCK):
        return float(found[CLOCK])
    cycles, ns = found.get("launch/cycles"), found.get("launch/ns")
    return cycles / ns if cycles and ns else None


def fields(place: Place) -> dict[str, int | float]:
    """Every numeric field of a place's figures and every rule's count, by path (`kernel/registers`, `loops/<key>/live`,
    `window/period`, `rules/<rule>`): in the figures' own order, then the rules'. Text (a loop's `at`, the window's `anchor`)
    is not a field."""
    out: dict[str, int | float] = {}
    def walk(node, path):
        for k, v in node.items():
            p = f"{path}/{k}" if path else k
            if isinstance(v, dict):
                walk(v, p)
            elif _number(v):
                out[p] = v
    walk(place.figures or {}, "")
    out.update({f"rules/{name}": r.count for name, r in place.rules.items()})
    return out


def report(manifest: Manifest, pattern: str | None = None) -> str:
    """The text of `--text`: for each kernel (those whose name matches `pattern`, all if none) every field, one `path = value` a
    line: what a bound or a hash names, what coverage lists. A static manifest's kernel says how its loops are keyed and each
    loop's `at` note follows its key (its class counts that are zero are left out of this text; they are in the file); a run's
    says its window's anchor. The lines the manifest says close the text."""
    out = []
    for place in manifest.places:
        if place.figures is None or (pattern and not re.search(pattern, place.place)):
            continue
        figures = place.figures
        if "loops_keyed_by" in figures:
            out.append(f"{place.place}  (loops keyed by {figures['loops_keyed_by']})")
        else:
            anchor = figures.get("window", {}).get("anchor")
            out.append(f"{place.place}  (a run" + (f"; windows anchored on {anchor}" if anchor else "") + ")")
        notes = {f"loops/{k}/": v["at"] for k, v in figures.get("loops", {}).items() if "at" in v}
        last = None
        for path, value in fields(place).items():
            if not value and "/class/" in path:
                continue
            prefix = next((p for p in notes if path.startswith(p)), None)
            if prefix and prefix != last:
                out.append(f"  # {prefix[6:-1]} at {notes[prefix]}")
            last = prefix
            out.append(f"  {path} = {value}")
    if out:
        out += list(manifest.said)
    return "\n".join(out) + ("\n" if out else "")


def _rule_data(r: RuleFindings) -> dict:
    return {"count": r.count, "bound": r.bound, "default": r.default, "declarable": r.declarable, "message": r.message,
            "fix": r.fix, "sites": [{"where": s.where, **({"line": s.line} if s.line else {}), "count": s.count, "what": s.what}
                                    for s in r.sites]}


def to_data(manifest: Manifest) -> dict:
    if manifest.format == RUN_FORMAT:
        return {"format": RUN_FORMAT, **({"build": manifest.build} if manifest.build else {}), "said": list(manifest.said),
                "places": [{
            "place": p.place, "kernel": p.kernel, **({"figures": p.figures} if p.figures is not None else {}),
            "rules": {name: _rule_data(r) for name, r in p.rules.items()}} for p in manifest.places]}
    return {
        "format": FORMAT,
        **({"build": manifest.build} if manifest.build else {}),
        "notices": manifest.notices,
        "said": list(manifest.said),
        "places": [{
            "place": p.place, "kernel": p.kernel, "name": p.name,
            **({"figures": p.figures} if p.figures is not None else {}),
            "rules": {name: _rule_data(r) for name, r in p.rules.items()},
        } for p in manifest.places],
    }


def merge(manifests: list[Manifest]) -> Manifest:
    """THE ONE STATIC MANIFEST of a program's units, each read alone (`warpline merge-manifests`): the places of every manifest, by place name, in the
    order of their names; a place two manifests give joins its rules (a notice-only place and the kernel it counts under, or the same rule
    found in two units, counted once: the first's), and a kernel two units define must have the one name and figures in both. The notices
    are summed, where any manifest counted them; the build is the units' one where they name one, else none (units are files
    of their own). Only static manifests merge."""
    _need(manifests, "nothing to merge")
    _need(all(m.format == FORMAT for m in manifests), f"only static manifests ({FORMAT!r}) merge")
    places: dict[str, Place] = {}
    for m in manifests:
        for p in m.places:
            held = places.get(p.place)
            if held is None:
                places[p.place] = p
                continue
            if held.kernel and p.kernel:
                _need((held.name, held.figures) == (p.name, p.figures), f"{p.place}: a kernel two units define differently")
            places[p.place] = Place(p.place, held.kernel or p.kernel, {**p.rules, **held.rules} if held.kernel else {**held.rules, **p.rules},
                                    held.name or p.name, held.figures if held.figures is not None else p.figures)
    _need(any(p.kernel for p in places.values()), "no unit holds a kernel")
    counted = [m.notices for m in manifests if m.notices is not None]
    builds = {m.build for m in manifests}
    return Manifest(tuple(places[name] for name in sorted(places)), tuple(dict.fromkeys(line for m in manifests for line in m.said)),
                    sum(counted) if counted else None, FORMAT, builds.pop() if len(builds) == 1 else None)


def dumps(manifest: Manifest) -> str:
    """The manifest as JSON text: the same manifest always writes the same bytes (fixed order, no timestamps)."""
    return json.dumps(to_data(manifest), indent=1, ensure_ascii=False) + "\n"


def _need(cond: bool, what: str) -> None:
    if not cond:
        raise ManifestError(f"manifest: {what}")


def _site_count(value, what: str) -> int:
    _need(_count(value), f"{what} must be a count, 0 or more")
    return value


def _rules(p: dict) -> dict[str, RuleFindings]:
    rules = {}
    for name, r in p["rules"].items():
        where = f"{p['place']}: {name}"
        _need(isinstance(r, dict) and isinstance(r.get("sites"), list), f"{where}: needs sites")
        _need(all(s.get("line") is None or isinstance(s["line"], str) for s in r["sites"]), f"{where}: a site's line is a text")
        sites = tuple(Finding(str(s["where"]), _site_count(s["count"], f"{where}: a site's count"), str(s["what"]), s.get("line"))
                      for s in r["sites"])
        _need(_site_count(r.get("count"), f"{where}: count") == sum(s.count for s in sites), f"{where}: count is not the sites' sum")
        default = r.get("default", 0)
        _need(default is None or _site_count(default, f"{where}: default") >= 0, f"{where}: default")
        rules[name] = RuleFindings(r["count"], sites, str(r.get("message", "")), str(r.get("fix", "")),
                                   bool(r.get("bound", False)), default, bool(r.get("declarable", True)))
    return rules


def loads(text: str) -> Manifest:
    """The manifest of a JSON text, of either format, validated: the format, every place's rules, their counts and sites (a
    rule's count is its sites' sum), a kernel's figures in its format's form (a kernel has figures, no other place has). A
    `warpline-run-manifest/1` file is read as its `/2` equal (it holds no `floor`)."""
    try:
        doc = json.loads(text)
    except ValueError as e:
        raise ManifestError(f"manifest: not JSON ({e})") from e
    _need(isinstance(doc, dict) and doc.get("format") in (FORMAT, RUN_FORMAT, RUN_FORMAT_1),
          f"not a manifest (format {FORMAT!r}, {RUN_FORMAT!r} or {RUN_FORMAT_1!r})")
    run = doc["format"] != FORMAT
    _need(isinstance(doc.get("places"), list) and isinstance(doc.get("said", []), list), "places and said are lists")
    notices = doc.get("notices")
    build = doc.get("build")
    _need(build is None or (isinstance(build, str) and bool(_DIGEST.match(build))), "build is a sha256, 64 hex digits")
    _need(notices is None or (not run and isinstance(notices, int)), "notices is a count or null (a run manifest has none)")
    places = []
    for i, p in enumerate(doc["places"]):
        _need(isinstance(p, dict) and isinstance(p.get("place"), str) and isinstance(p.get("rules"), dict),
              f"place {i} needs a name and rules")
        rules = _rules(p)
        found = p.get("figures")
        _need(bool(p.get("kernel", False)) == (found is not None), f"{p['place']}: a kernel has figures and no other place does")
        why = None if found is None else (valid_run if run else valid)(found, p["place"])
        _need(why is None, why or "")
        _need(doc["format"] != RUN_FORMAT_1 or "floor" not in (found or {}),
              f"{p['place']}: a {RUN_FORMAT_1!r} file has no run's floor (`floor` is {RUN_FORMAT!r}'s)")
        places.append(Place(p["place"], bool(p.get("kernel", False)), rules, None if run else p.get("name"), found))
    return Manifest(tuple(places), tuple(str(s) for s in doc.get("said", [])), notices, RUN_FORMAT if run else FORMAT, build)
