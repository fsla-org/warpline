"""THE COMMON VERBS, in every command (`command.py`), whichever modules are present. Exit 0 when nothing is refused, 1 on a
refusal, 2 when an input, the declarations, notes, ledger or a manifest file is not usable.

- `warpline compare <manifest> [<manifest> ...] --declare FILE [--declare FILE ...]`: manifests, static or run, against the
  project's declarations (`declare.compare`): the one verdict. Several manifests are judged as one (a binary's manifest and its
  kernels' run manifests), and several declarations files are read as one (`declare.joined`: a floor's bound and the
  project's coverage and waivers). Manifests judged as one are one build (`manifest.one_build`): two of different builds are
  refused, naming each.
- `warpline run-manifest [--record R]... [--profile CSV]... [--place NAME] [--launch I] [--binary FILE] [--lines LISTING
  [--source-root DIR]] [--rates CARD [--clock GHZ] [--grid CTAS] [--unit NAME=COUNT]] [-o FILE] [--text]`: the RUN MANIFEST
  of one launch of the kernel that ran (docs/specs/run/run-manifest.md; `run_place`: NAME where given, held to the profile's
  one kernel, else the profile's one kernel; records alone name none and need NAME), from what the modules present give: the recorder the figures of
  the record(s), the checker the profile rules' findings, counters and instances on a profiler's exports, of the kernel's
  I-th launch in them with `--launch`; with `--lines` (the binary's line listing; `--source-root` where its sources are read),
  the profile's samples grouped into the kernel's regions, the `@region` markers of its sources (`regions`, docs/guides/run-layer.md);
  with `--rates`, THE RUN'S FLOOR (`floor`, docs/specs/floor/floor.md#the-runs-floor): what the launch executed (the checker's
  `RUN_USAGE`) priced at the card's best rates (`floor.run_floor`); with `--binary` (the file the kernel ran from), the
  manifest's BUILD, its sha256, and a listing of another build refused. At least one input; an input whose module is absent
  is refused by name.
- `warpline run [--stamps] [--profile SPEC]... [--place NAME] [--launch I] -o DIR -- <command>`: the user's command run once,
  instrumented (`run.py`, docs/guides/run-layer.md): its records and the profiler's exports collected into DIR, and, where the
  place is named (`--place`) or read from what ran (the profile's one kernel, the run's conditions' `kernel`), the run manifest
  written there from them (`DIR/run.manifest.json`, by `run-manifest`'s code). At least one instrument; an
  instrument whose module is absent is refused by name.
- `warpline session SPEC -o DIR`: a SESSION (`session.py`, docs/guides/run-layer.md#a-session): one build run under
  one setting of the instruments (stamped, profiled or both), its call `reps` times, into DIR with its run manifest,
  `session.json` (the conditions it ran under, what it collected) and its summary (`summary.txt`, printed as it finishes),
  each naming the build it profiled (the sha256 of its spec's `binary`).
- `warpline overlap SESSION... -o DIR`: an OVERLAP of sessions of one identity (the caller's name, its builds at their own places): the
  variant set built from them (exactly one plain) and merged by the recorder (`SESSION_MERGE`), every session's conditions
  beside it (`sessions.json`); sessions of different builds are refused.
- `warpline floor <work> --rates FILE|DEVICE --clock GHZ|--timing PATH [--param NAME=VALUE]... [--parameters FILE] [--json] [-o FILE] [--bound FILE
  --factor F [--tolerance T] [--twin-tolerance T] [--kernel REGEX] [--figure launch/grid_ns|launch/ns|launch/cycles] [--reason TEXT]]`: a kernel's
  FLOOR (`floor.py`, docs/specs/floor/floor.md), its work (a declaration's file, or a work function `module.path:function` called with
  the kernel's descriptor, `--descriptor FILE`, and the cell the parameters make) over a card's rates (a rates table's file, a card's facts file, or a shipped card's name:
  `facts.rates_of`, docs/specs/facts/hardware-facts.md), at the SM clock `--clock` (the floor is a function of it: the chain's cycles, the
  device's nanoseconds and the clock they cross at are printed beside it), by phase, the stream that binds it and the
  counters it expects; with `--bound`, the declarations a run's manifests are judged by (`compare`): the time against the
  floor at each run's own clock, each counter (its band at `--clock`) and every stamped run's twin, written to FILE; with
  `--time NS --factor F`, a plain run's measured time at that clock judged against the floor (`floor.judge_time`): exit 1 when it
  is over F times the floor or under it; `--timing PATH` in place of `--clock` and `--time`, a kernel's time from a timing session's
  output (fsla-devtools' `device_session`'s sample directory, `floor.timed`) judged at the clock it ran at; `--owed WHY`, the bound owed (`floor.judge_owed`, a strict
  expected failure): exit 0 while the time is over it, exit 1 once it is within it; `--run MANIFEST|SESSION` in place of a work,
  THE RUN'S FLOOR of a run manifest priced again at the clock of the time it is compared with (`--time` with `--clock`,
  `--timing`, `--stamped`), and the time over it (`floor.judge_run`), judged with `--factor` (`floor.judge_run_time`) and
  owed with `--owed`; a `--stamped` run manifest of another build than `--run`'s is refused.
- `warpline card-header <card> [--source TEXT] [-o FILE]`: a card's GENERATED FACTS HEADER (`pricing.header`,
  docs/specs/floor/floor.md#the-pricing-primitive): its facts and rates as the pricing primitive (`include/warpline/pricing.hpp`) reads
  them, a `constexpr` value callable on the host and the device.
- `warpline card [--card NAME|FILE] [--format text|markdown] [--section rows|costs|measures|all] [-o FILE] [KEY ...]`: a card
  READ FOR A PERSON (`card.py`): its identity and facts, then each priced row with its points, each cost and each measure under
  its key as code and docs cite it, with its value, its unit and the meaning the facts' schema states, nothing derived; with
  KEYs, those entries alone, a key the card does not hold refused with the nearest keys (exit 2). `--card` is a shipped card's
  name, a card's facts file or a rates table; absent, the one shipped card that holds rates (with several, refused, naming them).

A module gives what it can through its `cli`: `RUN_GIVES`, a flag of `run-manifest` to a function `(paths, place) ->
manifest.RunPart` (the `SELECTED` input's also takes `launch`, `--launch I`); `RUN_PLACE`, `--profile` to a function `(profile
paths, place or None) -> (the place, lines said)`, the kernel that ran; `RUN_REGIONS`, `--lines` to a function `(profile paths,
listing, source root, place[, launch]) -> manifest.RunPart`; `RUN_USAGE`, `--profile` to a function `(profile paths, place, launch,
listing, source root) -> (the kernel's usage, each region's, lines said)`; `RUN_TAKES`, a flag of `run` to what it does with a run (`run.Takes`); `SESSION_MERGE`, `--stamps` to the function that merges a
session's variant set (`(set manifest, session directory) -> lines said`); `SESSION_SUMMARY`, `--stamps` to the function that gives
a session's summary its sections (`(session directory, its session.json) -> [(title, lines)]`); and `rule_names(ledger)`, the rule
names a declaration may name (with the project's ledger, `--ledger`). This file imports neither module: it asks the modules the
command was assembled from (`args.modules`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from . import card as card_mod, checkers, declare, facts, floor as floor_mod, manifest as manifest_mod, pricing, run as run_mod
from . import session as session_mod

HEADING = "common: a run of a task, its manifest, a kernel's floor, and manifests judged against the project's declarations"
#: the inputs of the common verbs, each read by one module: a flag of an absent module is refused by name
NEEDS = {"--record": "recorder", "--profile": "checker", "--ledger": "checker", "--stamps": "recorder", "--lines": "checker"}
#: where `run` writes the run manifest in the run's directory
RUN_MANIFEST = manifest_mod.RUN_MANIFEST
#: what a run manifest says of an input not given
NOT_GIVEN = {"--record": "note: no record given: the run's figures are not measured",
             "--profile": "note: profile rules not run (no --profile)"}
#: the input `--launch` selects in: a profile holds every launch its region captured, a record is one launch's (the caller
#: gives that launch's record)
SELECTED = "--profile"
_USER_ERRORS = (declare.DeclarationError, checkers.CheckerError, manifest_mod.ManifestError, manifest_mod.InputError,
                run_mod.RunError, session_mod.SessionError, floor_mod.FloorError, facts.FactsError, pricing.PricingError,
                card_mod.CardError, OSError)


class _Refused(Exception):
    """An input the command cannot take: an absent module's, or none at all."""


def _gathered(modules, name: str) -> dict:
    out = {}
    for m in modules:
        out.update(getattr(m, name, {}))
    return out


def _needs(flag: str) -> _Refused:
    return _Refused(f"{flag} needs the {NEEDS[flag]} module, which this installation does not have")


def _known_rules(a, manifests) -> list[str]:
    """The rule names a declaration may name: those of the modules present (with the project's ledger) and those the manifests
    hold."""
    found = [m.rule_names for m in a.modules if hasattr(m, "rule_names")]
    if getattr(a, "ledger", None) and not found:
        raise _needs("--ledger")
    return sorted({*declare.manifest_rules(manifests), *(n for names in found for n in names(getattr(a, "ledger", None)))})


def judge(a, manifests: list[manifest_mod.Manifest], files: list[str] | None = None) -> int:
    """Compare the manifests (of the `files` named) with the declarations (`a.declare`) and notes, print the result, and return
    the exit status. Manifests judged as one are one build (`manifest.one_build`)."""
    if len(manifests) > 1:
        named = files or [f"manifest {i}" for i in range(1, len(manifests) + 1)]
        for line in manifest_mod.one_build([(n, m.build) for n, m in zip(named, manifests)], "the manifests judged as one"):
            print(line, file=sys.stderr)
    names = _known_rules(a, manifests)
    given = a.declare if isinstance(a.declare, list) else [a.declare] if a.declare else []
    text = declare.joined([Path(f).read_text() for f in given], given) if given else '{"declarations": []}'
    declarations = declare.load_declarations(text, names)
    notes = declare.load_notes(text, names)
    if getattr(a, "notes", None):
        notes.update(declare.load_notes(Path(a.notes).read_text(), names))
    checks = checkers.load(text)
    result = declare.compare(manifests, declarations, notes, checks)
    if getattr(a, "summary", False):
        print("summary (a kernel a line: its registers and stack, each rule's count of what is allowed, each bound):")
        print("\n".join(declare.summary(manifests, declarations, checks)))
    for refusal in result.refusals:
        print("\n".join(refusal.lines()))
    for stale in result.stale:
        print(f"note: the declaration for {stale.rule} on {stale.kernel.pattern!r} names no kernel")
    if result.figures:
        print(f"{len(result.figures)} figure(s) of a bound rule, with no bound declared:")
        print("\n".join(result.figures))
    for line in result.stale_checks:
        print(line)
    for line in result.said:
        print(line)
    kernels = len({p.place for m in manifests for p in m.places if p.kernel})
    rules = len({name for m in manifests for p in m.places for name in p.rules})
    counted = [m.notices for m in manifests if m.notices is not None]
    extra = f", {sum(counted)} notice(s)" if counted else ""
    print(f"{kernels} kernel(s), {rules} rule(s){extra}: {len(result.refusals)} refusal(s)")
    return 1 if result.refusals else 0


def _fail(e: Exception) -> int:
    print(f"warpline: {e}", file=sys.stderr)
    return 2


def compare_manifests(a) -> int:
    """`compare`: manifest files against the declarations."""
    try:
        return judge(a, [manifest_mod.loads(Path(p).read_text()) for p in a.manifest_file], a.manifest_file)
    except (_Refused, *_USER_ERRORS) as e:
        return _fail(e)


@dataclass(frozen=True)
class Priced:
    """What a run manifest's floor is priced with (`--rates`, `--clock`, `--unit`, `--grid`): the card's rates, the SM clock
    and the grid's CTAs asked where the profile measured none, and the unit of work (its name and its count in the launch) the
    instructions are counted a."""
    rates: facts.Rates
    clock_ghz: float | None = None
    unit: tuple[str, float] | None = None
    grid: int | None = None


def run_place(modules, given: dict[str, list[str]], place: str | None, named: str | None = None,
              identity: str | None = None) -> tuple[str, tuple[str, ...]]:
    """A RUN'S PLACE IS WHAT RAN, and the lines said of it. A profile names the kernel that ran: the module that reads it
    (`RUN_PLACE`) gives its one kernel where no `place` is given (refused where it holds several, naming them) and holds a
    `place` given to it (refused by name where its one kernel is another). A run no profile names (records alone: a record
    does not name its kernel) is at the `place` given, else at the kernel the run's conditions name (`named`: the launched
    kernel's name, `run.conditions`), else at the caller's `identity` (a session's), said; refused where none is given."""
    if given.get(SELECTED):
        resolve = _gathered(modules, "RUN_PLACE").get(SELECTED)
        if resolve is None:
            raise _needs(SELECTED)
        return resolve(given[SELECTED], place)
    if place is not None:
        return place, ()
    if named is not None:
        return named, (f"note: place: {named!r}, the kernel the run's conditions name",)
    if identity is not None:
        return identity, (f"note: place: {identity!r} is the session's identity, the caller's own name: nothing the run "
                          f"wrote names the kernel (no profile, and no `kernel` in the run's conditions)",)
    raise _Refused("a record does not name its kernel: give --place (the kernel's demangled name, the static manifest's "
                   "place) or --profile (a profile names the kernel that ran)")


def made_run_manifest(modules, given: dict[str, list[str]], place: str | None,
                      said: dict[str, tuple[str, ...]] | None = None, launch: int | None = None,
                      regions: tuple[str | None, str | None] = (None, None), priced: Priced | None = None,
                      build: str | None = None, named: str | None = None, identity: str | None = None
                      ) -> manifest_mod.Manifest:
    """The run manifest of one launch of the kernel that ran (`run_place`: `place` where given and held to the profile, else
    what the profile, the run's conditions (`named`) or the caller's `identity` names) from the inputs given (`run-manifest`'s
    flags to their files), each read by the module that gives it, with the lines `said` of an input after its part (the profiler's version, from `run`); with
    `launch`, the profile read as the kernel's `launch`-th launch in it (`SELECTED`). `regions`: the binary's line listing and
    where its sources are read (`--lines`, `--source-root`), which group the profile's samples into the kernel's regions, the
    markers of those sources (the module's `RUN_REGIONS`; the profile's source page is the samples). `priced`: THE RUN'S FLOOR
    written beside them (`floor`, `floor.run_floor`): what the launch executed (the module's `RUN_USAGE`, from the source page)
    and its counters, priced at the card's best rates. `build`: the sha256 of the binary the kernel ran from, the manifest's
    BUILD; the listing is of it, or refused (`manifest.one_build`)."""
    if not any(given.values()):
        raise _Refused("a run manifest needs at least one input: --record (the stamps' record) or --profile "
                       "(a profiler's export)")
    if launch is not None and not given.get(SELECTED):
        raise _Refused(f"--launch selects a launch in a profile: give {SELECTED} (a record is one launch's: give that "
                       f"launch's record)")
    gives = _gathered(modules, "RUN_GIVES")
    for flag, paths in given.items():
        if paths and flag not in gives:
            raise _needs(flag)
    place, placed = run_place(modules, given, place, named, identity)
    parts: list = [*placed]
    for flag in NOT_GIVEN:
        paths = given.get(flag) or []
        selected = {"launch": launch} if flag == SELECTED and launch is not None else {}
        parts += [gives[flag](paths, place, **selected) if paths else NOT_GIVEN[flag], *(said or {}).get(flag, ())]
    if regions[0]:
        profile = given.get(SELECTED) or []
        ran = ("the binary the kernel ran from", build) if build else \
            (f"the profile ({', '.join(profile)})", manifest_mod.profile_build(profile))
        for line in manifest_mod.one_build([ran, (f"the listing ({regions[0]})", manifest_mod.listing_build(regions[0]))],
                                           "the run and its listing"):
            print(line, file=sys.stderr)
        parts.append(_regions_part(modules, given.get(SELECTED) or [], regions, place, launch))
    if priced is not None:
        parts.append(_floor_part(modules, given.get(SELECTED) or [], regions, place, launch, priced, parts))
    return manifest_mod.run_manifest(place, parts, build)


def _floor_part(modules, profile: list[str], regions: tuple[str | None, str | None], place: str, launch: int | None,
                priced: Priced, parts: list) -> manifest_mod.RunPart:
    """THE RUN'S FLOOR: the launch's usage, by the module that reads the profile (`RUN_USAGE`), and its counters (the details
    page's, from the parts already given), priced (`floor.run_floor`)."""
    if not profile:
        raise _Refused(f"--rates prices what the launch executed: give {SELECTED} (its source page)")
    gives = _gathered(modules, "RUN_USAGE")
    if SELECTED not in gives:
        raise _needs(SELECTED)
    kernel, by_region, said = gives[SELECTED](profile, place, launch, regions[0], regions[1])
    counters: dict = {}
    for part in parts:
        if isinstance(part, manifest_mod.RunPart) and part.counters:
            counters.update(part.counters)
    figures, more = floor_mod.run_floor(kernel, by_region, counters, priced.rates, priced.clock_ghz, priced.unit, priced.grid)
    which = f"launch {launch} of the profile's" if launch is not None else "the profile's one launch"
    return manifest_mod.RunPart(figures={"floor": figures},
                                said=(*said, f"note: floor: the counts are {which}, on {priced.rates.device} "
                                             f"({priced.rates.said})", *more))


def _regions_part(modules, profile: list[str], regions: tuple[str | None, str | None], place: str, launch: int | None):
    """The profile's samples grouped into the kernel's regions, by the module that reads the profile (`RUN_REGIONS`)."""
    if not profile:
        raise _Refused(f"--lines groups a profile's samples into the kernel's regions: give {SELECTED} (the source page)")
    gives = _gathered(modules, "RUN_REGIONS")
    if "--lines" not in gives:
        raise _needs("--lines")
    selected = {"launch": launch} if launch is not None else {}
    return gives["--lines"](profile, regions[0], regions[1], place, **selected)


def _unit(text: str | None) -> tuple[str, float] | None:
    """`--unit NAME=COUNT`: the unit of work the instructions are counted a, and how many the launch holds."""
    if text is None:
        return None
    name, sep, count = text.partition("=")
    try:
        value = float(count)
    except ValueError:
        value = 0.0
    if not sep or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", name) or value <= 0:
        raise floor_mod.FloorError(f"--unit {text!r}: NAME=COUNT, a name (`window`) and how many the launch holds (above 0)")
    return name, value


def _priced(rates: str | None, clock: float | None, unit: str | None, grid: int | None) -> Priced | None:
    """What `--rates`, `--clock`, `--unit` and `--grid` price a run manifest's floor with; None without `--rates`."""
    if rates is None:
        if clock is not None or unit is not None or grid is not None:
            raise _Refused("--clock, --unit and --grid price the run's floor: give --rates (the card the run ran on)")
        return None
    if grid is not None and grid < 1:
        raise floor_mod.FloorError(f"--grid {grid}: the launch's CTAs, 1 or more")
    return Priced(facts.rates_of(rates), clock, _unit(unit), grid)


def write_run_manifest(a) -> int:
    """`run-manifest`: the run manifest of the kernel that ran (`--place`, else the profile's one kernel) from the inputs given, written to `-o FILE` (else stdout), or
    with `--text` every field as a line."""
    try:
        made = made_run_manifest(a.modules, {"--record": a.record or [], "--profile": a.profile or []}, a.place,
                                 launch=a.launch, regions=(a.lines, a.source_root), priced=_priced(a.rates, a.clock, a.unit, a.grid),
                                 build=manifest_mod.digest_of(a.binary) if a.binary else None)
        text = (manifest_mod.report(made) or "no kernel\n") if a.text else manifest_mod.dumps(made)
        if a.out:
            Path(a.out).write_text(text)
        else:
            sys.stdout.write(text)
    except (_Refused, *_USER_ERRORS) as e:
        return _fail(e)
    return 0


def run_task(a) -> int:
    """`run`: the command run once under the instruments asked for, their files collected into `-o DIR`, and the run manifest
    written there, of the kernel that ran (`run_place`: `--place` where given, else what the profile or the run's conditions
    name); where nothing names it (records alone, no place) or the profile holds several kernels and no place is given, no run
    manifest is written and the reason is said."""
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    asked = [(flag, values) for flag, values in (("--stamps", [] if a.stamps else None), ("--profile", a.profile))
             if values is not None]
    try:
        if not asked:
            raise _Refused("a run takes an instrument: --stamps (the task's records), --profile SPEC (the profiler), or both")
        if a.lines and a.profile is None:
            raise _Refused("--lines groups the profile's samples into the run manifest's regions: give --profile")
        takes = _gathered(a.modules, "RUN_TAKES")
        for flag, _ in asked:
            if flag not in takes:
                raise _needs(flag)
        out, collected = run_mod.run(a.out, [(flag, takes[flag], values) for flag, values in asked], command)
        for flag, got in collected.items():
            print(f"{flag}: {', '.join(os.path.relpath(p, out) for p in (*got.paths, *got.beside))}")
        given = {takes[flag].gives: list(got.paths) for flag, got in collected.items()}
        said = {takes[flag].gives: got.said for flag, got in collected.items()}
        named = run_mod.conditions(out).get("kernel")
        if a.place is None:
            try:
                run_place(a.modules, given, None, named)
            except (_Refused, manifest_mod.InputError) as e:
                inputs = " ".join(f"{flag} {p}" for flag, paths in given.items() for p in paths)
                print(f"no run manifest written: {e}; it is `warpline run-manifest {inputs} --place NAME [--launch I]`")
                return 0
        path = out / RUN_MANIFEST
        path.write_text(manifest_mod.dumps(made_run_manifest(a.modules, given, a.place, said, a.launch, (a.lines, a.source_root),
                                                             named=named)))
        print(f"wrote {path}")
    except (_Refused, *_USER_ERRORS) as e:
        return _fail(e)
    return 0


def run_session(a) -> int:
    """`session`: one build of the kernel run under one setting of the instruments into `-o DIR`, its call `reps` times back to
    back: its run manifest, `session.json` (what it ran under, what it collected) and THE SESSION'S SUMMARY (`session.summary`),
    printed and written as `summary.txt`: the modules' sections (`SESSION_SUMMARY`) and, where it priced its run, the run's floor
    and its regions (`floor.run_report`)."""
    try:
        spec = session_mod.read_spec(Path(a.spec).read_text())
        takes = _gathered(a.modules, "RUN_TAKES")
        made = {}

        def write_manifest(s, where, got, build, named):
            #: a session's run manifest is one launch's: with a record a rep, the first rep's (the overlay reads them all)
            given = {takes[flag].gives: list(c.paths)[:1] if flag == "--stamps" else list(c.paths) for flag, c in got.items()}
            said = {takes[flag].gives: c.said for flag, c in got.items()}
            priced = Priced(facts.rates_of(s.rates), None, s.unit) if s.rates else None
            if priced is not None:
                said.setdefault(SELECTED, ())
                said[SELECTED] = (*said[SELECTED], f"note: floor: the session ran {s.reps} rep(s); its counts are one launch's")
            made["manifest"] = made_run_manifest(a.modules, given, s.place, said, s.launch, (s.lines, s.source_root), priced,
                                                 build, named, s.identity)
            (where / RUN_MANIFEST).write_text(manifest_mod.dumps(made["manifest"]))
            print(f"{s.name}: wrote {where / RUN_MANIFEST}")
            return next(p.place for p in made["manifest"].places if p.kernel)

        root, doc = session_mod.run(spec, a.out, takes, write_manifest)
        print(f"{spec.name}: wrote {root / session_mod.SESSION_FILE}")
        sections = [part for give in _gathered(a.modules, "SESSION_SUMMARY").values() for part in give(root, doc)]
        kernels = [p for p in made["manifest"].places if p.kernel]
        part = (kernels[0].figures or {}).get("floor") if kernels else None
        if spec.rates and part:
            sections.append(("the run's floor", floor_mod.run_report(floor_mod.judge_run(part, facts.rates_of(spec.rates)))
                             .rstrip("\n").splitlines()))
        text = session_mod.summary(doc, sections)
        (root / session_mod.SUMMARY_FILE).write_text(text)
        sys.stdout.write("\n" + text)
        print(f"{spec.name}: wrote {root / session_mod.SUMMARY_FILE}")
    except (_Refused, *_USER_ERRORS) as e:
        return _fail(e)
    return 0


def run_overlap(a) -> int:
    """`overlap`: sessions of one kernel composed into `-o DIR` -- the variant set built from them and merged by the module that
    merges a set (`SESSION_MERGE`, the recorder's): the promise checked, the stamped sessions merged, the samples laid under
    the stamps -- with every session's conditions beside it."""
    try:
        root, _ = session_mod.overlap(a.sessions, a.out)
        merge = _gathered(a.modules, "SESSION_MERGE").get("--stamps")
        if merge is None:
            print(f"wrote {root / session_mod.SET_MANIFEST}; no merge: the recorder module merges a set")
            return 0
        for line in merge(root / session_mod.SET_MANIFEST, root):
            print(line)
    except (_Refused, *_USER_ERRORS) as e:
        return _fail(e)
    return 0


def _given(a) -> dict:
    """The CELL given: a JSON object's fields (`--parameters`, a cell's description), then each `--param` (a number where its
    value reads as one, else the text). A work declaration's expressions read the numbers; a work function reads the whole."""
    given: dict = {}
    if a.parameters:
        try:
            doc = json.loads(Path(a.parameters).read_text())
        except ValueError as e:
            raise floor_mod.FloorError(f"{a.parameters}: not JSON ({e})") from e
        if not isinstance(doc, dict):
            raise floor_mod.FloorError(f"{a.parameters}: the parameters are a JSON object")
        given.update(doc)
    for item in a.param or []:
        name, sep, value = item.partition("=")
        if not sep or not name:
            raise floor_mod.FloorError(f"--param {item!r}: NAME=VALUE")
        try:
            given[name] = float(value)
        except ValueError:
            given[name] = value
    return given


def _descriptor(a) -> dict | None:
    """`--descriptor FILE`: the kernel's descriptor, a JSON object, the work function's first argument."""
    if not a.descriptor:
        return None
    try:
        doc = json.loads(Path(a.descriptor).read_text())
    except ValueError as e:
        raise floor_mod.FloorError(f"{a.descriptor}: not JSON ({e})") from e
    if not isinstance(doc, dict):
        raise floor_mod.FloorError(f"{a.descriptor}: the descriptor is a JSON object")
    return doc


def _card_of(given: str) -> facts.Card | None:
    """The card `--rates` names, where it names one (a card's facts file, or a shipped card): its facts place a footprint's
    CTAs (`floor.Work.footprint`); a rates table alone has none."""
    path = Path(given)
    if path.is_file():
        doc = json.loads(path.read_text())
        found = facts.load(path.read_text(), given) if isinstance(doc, dict) and doc.get("format") == facts.FORMAT else None
        return found if isinstance(found, facts.Card) else None
    return facts.card(given)


def _timed(a) -> dict | None:
    """`--timing PATH`: a kernel's time from a timing session's output (`floor.timed`: its `ns`, the `clock_ghz` it ran at, its
    `run` and `member`), which gives the time and the clock; `--time` beside it is refused."""
    if not a.timing:
        return None
    if a.time is not None:
        raise floor_mod.FloorError("--timing gives the time and its clock: --time beside it is refused")
    return floor_mod.timed(a.timing)


def write_floor(a) -> int:
    """`floor`: the floor of the work declared at the rates, printed (or `--json`); with `--bound`, the declarations written;
    with a time (`--time`, or `--timing`'s, at its own clock) the time judged, an owed bound with `--owed`; with `--run` in
    place of a work, the run's floor (`write_run_floor`)."""
    if a.run is not None:
        return write_run_floor(a)
    try:
        if a.work is None or (a.clock is None and a.timing is None):
            raise floor_mod.FloorError("floor: give the kernel's work (or --run) and the clock it is asked at (--clock, or "
                                       "--timing's)")
        if a.stamped is not None:
            raise floor_mod.FloorError("--stamped is a run's time, compared with the run's floor: give --run")
        cell = _given(a)
        timed = _timed(a)
        clock = timed["clock_ghz"] if timed else a.clock
        time = timed["ns"] if timed else a.time
        if a.owed is not None and time is None:
            raise floor_mod.FloorError("--owed judges a time: give --time or --timing")
        work = floor_mod.work_of(a.work, cell, _descriptor(a))
        result = floor_mod.floor(work, facts.rates_of(a.rates), cell, clock, _card_of(a.rates))
        if a.bound:
            kernel = a.kernel or work.kernel
            if not kernel:
                raise floor_mod.FloorError("--bound needs the kernel's pattern: --kernel, or the declaration's `kernel`")
            if a.factor is None:
                raise floor_mod.FloorError("--bound needs --factor, the project's (1.15: within 15% of the floor)")
            decl = floor_mod.declarations(result, kernel, a.factor, a.figure, a.reason or "", a.tolerance, a.twin_tolerance)
            Path(a.bound).write_text(json.dumps(decl, indent=1) + "\n")
        verdict = None
        if time is not None:
            if a.factor is None:
                raise floor_mod.FloorError("--time needs --factor, the project's (1.3: within 30% of the floor)")
            verdict = (floor_mod.judge_time(result, time, a.factor) if a.owed is None
                       else floor_mod.judge_owed(result, time, a.factor, a.owed))
        said = f"the timed session: {timed.get('member')}, run {timed.get('run')}\n" if timed else ""
        if a.json:
            data = floor_mod.to_data(result)
            if verdict:
                data["time"] = {"ns": time, "factor": a.factor, "within": verdict[0], "said": verdict[1]}
            text = json.dumps(data, indent=1) + "\n"
        else:
            text = floor_mod.report(result) + said + (verdict[1] + "\n" if verdict else "")
        if a.out:
            Path(a.out).write_text(text)
        else:
            sys.stdout.write(text)
        if verdict and not verdict[0]:
            return 1
    except (_Refused, *_USER_ERRORS) as e:
        return _fail(e)
    return 0


def _run_part(given: str) -> tuple[dict, str | None]:
    """`--run`: the run's floor part (`floor`) of a run manifest, or of a session directory's `run.manifest.json`, and its
    build."""
    path = Path(given)
    path = path / RUN_MANIFEST if path.is_dir() else path
    made = manifest_mod.loads(path.read_text())
    kernels = [p for p in made.places if p.kernel]
    if not kernels or "floor" not in (kernels[0].figures or {}):
        raise floor_mod.FloorError(f"--run {given}: its run manifest has no `floor` part (write it with `run-manifest --rates`, "
                                   f"or a session with `rates`)")
    return kernels[0].figures["floor"], made.build


def _stamped_time(given: str, run: tuple[str, str | None]) -> tuple[float, float]:
    """`--stamped`: a stamped run manifest's launch, ns (its grid's span, else its first scope's), and its clock, GHz; of the
    build of the run (`run`: `--run` and its build) it is compared with, or refused (`manifest.one_build`)."""
    made = manifest_mod.loads(Path(given).read_text())
    for line in manifest_mod.one_build([(f"--run {run[0]}", run[1]), (f"--stamped {given}", made.build)],
                                       "the run and the stamped run"):
        print(line, file=sys.stderr)
    found = manifest_mod.fields(next(p for p in made.places if p.kernel))
    ns = found.get("launch/grid_ns") or found.get("launch/ns")
    clock = manifest_mod.clock_of(found)
    if not ns or not clock:
        raise floor_mod.FloorError(f"--stamped {given}: a stamped run manifest with its launch's time and clock "
                                   f"(launch/grid_ns or launch/ns, launch/clock_ghz)")
    return float(ns), float(clock)


def write_run_floor(a) -> int:
    """`floor --run`: THE RUN'S FLOOR of a run manifest priced at `--rates` and the clock of the time it is compared with, and
    that time over it (`floor.judge_run`), as text or `--json`; with `--factor`, the time judged within it and not under the
    floor (`floor.judge_run_time`), an owed bound with `--owed`: exit 1 where the verdict fails."""
    try:
        if a.work is not None or a.bound:
            raise floor_mod.FloorError("--run prices a run's own floor: no work or --bound beside it")
        if a.owed is not None and a.factor is None:
            raise floor_mod.FloorError("--owed judges a time within --factor: give both")
        part, build = _run_part(a.run)
        timed = _timed(a)
        if timed:
            ns, clock = timed["ns"], timed["clock_ghz"]
        elif a.stamped:
            ns, clock = _stamped_time(a.stamped, (a.run, build))
        else:
            if a.time is not None and a.clock is None:
                raise floor_mod.FloorError("--time is a launch at the clock --clock gives: give both")
            ns, clock = a.time, a.clock
        data = floor_mod.judge_run(part, facts.rates_of(a.rates), clock, ns, a.factor)
        verdict = floor_mod.judge_run_time(data, a.factor, a.owed) if a.factor is not None else None
        if verdict:
            data["verdict"] = {"passes": verdict[0], "said": verdict[1], "owed": a.owed}
        said = f"the timed session: {timed.get('member')}, run {timed.get('run')}\n" if timed else ""
        text = (json.dumps(data, indent=1) + "\n" if a.json else
                floor_mod.run_report(data) + said + (verdict[1] + "\n" if verdict else ""))
        if a.out:
            Path(a.out).write_text(text)
        else:
            sys.stdout.write(text)
        if verdict and not verdict[0]:
            return 1
    except (_Refused, *_USER_ERRORS) as e:
        return _fail(e)
    return 0


def write_card_header(a) -> int:
    """`card-header`: a card's GENERATED FACTS HEADER (`pricing.header`): its facts and rates as the pricing primitive reads
    them, on the host or the device."""
    try:
        path = Path(a.card)
        if path.is_file():
            doc = json.loads(path.read_text())
            given = facts.load(path.read_text(), a.card) if doc.get("format") == facts.FORMAT else facts.rates_from(doc)
        else:
            given = facts.card(a.card)
        text = pricing.header(given, a.source or a.card)
        if a.out:
            Path(a.out).write_text(text)
        else:
            sys.stdout.write(text)
    except (_Refused, *_USER_ERRORS, ValueError) as e:
        return _fail(e)
    return 0


def write_card(a) -> int:
    """`card`: a card read for a person (`card.render`), or the entries of the keys given."""
    try:
        given = a.card
        if given is None:
            shipped = list(facts.rated_cards())
            if len(shipped) != 1:
                raise card_mod.CardError(f"name the card (--card): warpline ships rates for {', '.join(shipped) or 'none'}")
            given = shipped[0]
        text = card_mod.render(given, a.format, a.section, a.key)
        if a.out:
            Path(a.out).write_text(text)
        else:
            sys.stdout.write(text)
    except (_Refused, *_USER_ERRORS) as e:
        return _fail(e)
    return 0


def execute(a) -> int:
    return a.fn(a)


def register(sub) -> None:
    cp = sub.add_parser("compare", help="MANIFEST files (a static one, run ones) against the project's declarations: the "
                                        "refusals (exit 1)")
    cp.add_argument("manifest_file", metavar="manifest", nargs="+",
                    help="a manifest file (`warpline manifest`, `warpline run-manifest`); several are judged as one")
    cp.add_argument("--declare", metavar="FILE", required=True, action="append",
                    help="the project's declarations (JSON); repeated, the files are read as one (`declare.joined`)")
    cp.add_argument("--notes", metavar="FILE", help="the project's notes per rule, printed after a refusal's fix")
    cp.add_argument("--ledger", metavar="FILE", help="the project's notice ledger, for the rule names its rows count under "
                                                     "(the checker's)")
    cp.add_argument("--summary", action="store_true",
                    help="first print THE SUMMARY, refused or not: a line a kernel, its registers and stack bytes, each rule "
                         "it has a finding of or a declaration names as its count of what is allowed, each bound declared on it")
    cp.set_defaults(fn=compare_manifests)
    rm = sub.add_parser("run-manifest", help="the RUN MANIFEST of one run of a kernel: the record's figures and the profile "
                                             "rules' findings, as JSON (--text: every field, a line each)")
    rm.add_argument("--record", metavar="R", action="append",
                    help="a record the stamps wrote (the recorder's); repeat for several records of one run (a detail each)")
    rm.add_argument("--profile", metavar="CSV", action="append",
                    help="a Nsight Compute export (`--page details --csv`, or `--page source --print-source sass --csv`; "
                         "the checker's); repeat for both pages")
    rm.add_argument("--place", metavar="NAME",
                    help="the kernel the run is of: its demangled name, the static manifest's place (`sample::tile()`); "
                         "default: what ran, the profile's one kernel (a profile of several is refused, naming them; a profile "
                         "of one kernel that is not NAME is refused by name); records alone, which name no kernel, need it")
    rm.add_argument("--launch", metavar="I", type=int,
                    help="the kernel's I-th launch in the profile (0 the first, in the order its regions captured them): "
                         "its counters, instances and rules alone (a profile of several launches writes no counters without it)")
    rm.add_argument("--binary", metavar="FILE",
                    help="the binary the kernel ran from (the library, program or cubin the profiler's pages list): the "
                         "manifest names its BUILD, the sha256 of its bytes, and refuses a --lines listing of another")
    rm.add_argument("--lines", metavar="LISTING",
                    help="the binary's disassembly with source-line marks and their callers (`nvdisasm --print-line-info-inline` of "
                         "its cubin, built with `--generate-line-info`): the profile's samples grouped into the kernel's regions, "
                         "the `@region` markers of the sources it names, written as the run manifest's `regions` (the checker's)")
    rm.add_argument("--source-root", metavar="DIR",
                    help="with --lines: where the sources the listing names are read for their markers (default: here)")
    rm.add_argument("--rates", metavar="FILE|DEVICE",
                    help="THE RUN'S FLOOR (`floor`): what the launch executed (the profile's source page, by region with "
                         "--lines) and counted, priced at this card's best rates (its facts file, a rates table, or a shipped "
                         "card's name) at the run's SM clock (the checker's usage, the common pricing)")
    rm.add_argument("--clock", metavar="GHZ", type=float,
                    help="with --rates: the SM clock the floor is priced at where the profile measured none "
                         "(sm__cycles_elapsed.avg.per_second)")
    rm.add_argument("--grid", metavar="CTAS", type=int,
                    help="with --rates: the launch's CTAs where the profile counted none (launch__grid_size): its work spreads "
                         "over that many SMs, at most the card's")
    rm.add_argument("--unit", metavar="NAME=COUNT",
                    help="with --rates: the unit of work (`window=64`: the launch holds 64): the warp instructions a unit, "
                         "by class")
    rm.add_argument("-o", "--out", metavar="FILE", help="write the run manifest here (default: stdout)")
    rm.add_argument("--text", action="store_true", help="print every field as `path = value` (what a bound or coverage names)")
    rm.set_defaults(fn=write_run_manifest)
    rn = sub.add_parser("run", help="a RUN of the task: the command run once, stamped, profiled or both, its records and the "
                                    "profiler's exports collected into a directory, with the run manifest of the kernel that ran")
    rn.add_argument("--stamps", action="store_true",
                    help="collect the records the task writes (the recorder's): `Record::write_to_run` in the task")
    rn.add_argument("--profile", metavar="SPEC", action="append",
                    help="run the task under Nsight Compute, limited to its marked regions (the checker's): a comma list of "
                         "section identifiers and metrics (an item with `__` is a metric) and at most one "
                         "`clock-control=base|none` (the profiler's --clock-control) and one `cache-control=all|none` (its "
                         "--cache-control); repeat to add")
    rn.add_argument("--place", metavar="NAME",
                    help="the kernel the run is of (its demangled name), as `run-manifest --place` takes it; default: what "
                         "ran, the profile's one kernel or the `kernel` the run's conditions name (WARPLINE_CONDITIONS)")
    rn.add_argument("--launch", metavar="I", type=int,
                    help="the kernel's I-th launch in the profile, as `run-manifest --launch` reads it")
    rn.add_argument("--lines", metavar="LISTING",
                    help="the binary's disassembly with source-line marks and their callers (`nvdisasm --print-line-info-inline` of "
                         "its cubin, built with `--generate-line-info`): the profile's samples grouped into the kernel's regions, "
                         "the `@region` markers of the sources it names, written as the run manifest's `regions` (the checker's)")
    rn.add_argument("--source-root", metavar="DIR",
                    help="with --lines: where the sources the listing names are read for their markers (default: here)")
    rn.add_argument("-o", "--out", metavar="DIR", required=True, help="the run's directory: made, refused when not empty")
    rn.add_argument("command", nargs=argparse.REMAINDER, help="after `--`: the task's command and its arguments")
    rn.set_defaults(fn=run_task)
    se = sub.add_parser("session", help="a SESSION: one build of a kernel run under one setting of the instruments, its call "
                                        "`reps` times, all they yield collected with the conditions it ran under "
                                        "(docs/guides/run-layer.md#a-session)")
    se.add_argument("spec", help="the session's spec (`warpline-session/5`): its identity, its binary, its command, its "
                                 "instruments")
    se.add_argument("-o", "--out", metavar="DIR", required=True, help="the session's directory: made, refused when not empty")
    se.set_defaults(fn=run_session)
    ov = sub.add_parser("overlap", help="an OVERLAP: sessions of one identity composed into one view, the promise between "
                                        "their builds checked, the stamped ones merged, the samples laid under the stamps")
    ov.add_argument("sessions", nargs="+", metavar="SESSION", help="a session's directory (`warpline session -o`)")
    ov.add_argument("-o", "--out", metavar="DIR", required=True, help="the overlap's directory: made, refused when not empty")
    ov.set_defaults(fn=run_overlap)
    fl = sub.add_parser("floor", help="a kernel's FLOOR: its declared work over a device's measured rates, by phase, the "
                                      "stream that binds (--bound: the declarations a run manifest is judged by)")
    fl.add_argument("work", nargs="?",
                    help="the kernel's work: a declaration's file (`warpline-work/1`, docs/specs/floor/floor.md), or a work "
                         "function `module.path:function` called with the descriptor and the cell (or --run)")
    fl.add_argument("--run", metavar="MANIFEST|SESSION",
                    help="in place of a work, THE RUN'S FLOOR: a run manifest with a `floor` part (`run-manifest --rates`), or "
                         "a session's directory (its run.manifest.json): what the launch executed, priced again at --rates "
                         "and the clock of the time it is compared with (--time with --clock, --timing, --stamped; else the "
                         "run's own clock), and the time over it")
    fl.add_argument("--rates", metavar="FILE|DEVICE", required=True,
                    help="the card's rates: a rates table's file (`warpline-rates/2`, the probes'), a card's facts file "
                         f"(`warpline-facts/1` with its rates), or a shipped card's name ({', '.join(facts.cards()) or 'none'})")
    at = fl.add_mutually_exclusive_group()
    at.add_argument("--clock", metavar="GHZ", type=float,
                    help="the SM clock the floor is asked at, GHz (a run's own: its manifest's launch/clock_ghz; the bound "
                         "judges each run at its own, and this clock prices the counters' bands)")
    at.add_argument("--timing", metavar="PATH",
                    help="a kernel's TIME from a TIMING SESSION'S OUTPUT (fsla-devtools' `device_session`: its sample directory, "
                         "or its session.json): its one member's median GPU time, judged (needs --factor) at the SM clock it ran "
                         "at, which the floor is asked at")
    at.add_argument("--stamped", metavar="MANIFEST",
                    help="with --run: a stamped run manifest of the same build, whose launch (`launch/grid_ns`, else "
                         "`launch/ns`) at its own clock (`launch/clock_ghz`) is the time compared")
    fl.add_argument("--param", metavar="NAME=VALUE", action="append", help="a field of the cell (a number where it reads as one)")
    fl.add_argument("--parameters", metavar="FILE", help="the cell, a JSON object (the --param fields after it)")
    fl.add_argument("--descriptor", metavar="FILE", help="the kernel's descriptor, a JSON object: a work function's first "
                                                         "argument, beside the cell (default {})")
    fl.add_argument("--json", action="store_true", help="the floor as data")
    fl.add_argument("-o", "--out", metavar="FILE", help="write the floor (text, or --json) here (default: stdout)")
    fl.add_argument("--bound", metavar="FILE", help="write the bound declarations here (`compare` judges a run manifest by them)")
    fl.add_argument("--factor", type=float, help="the bound's factor over the floor, the project's (1.15)")
    fl.add_argument("--time", type=float, metavar="NS",
                    help="a MEASURED TIME, ns: a plain run's launch at the clock --clock gives, judged within --factor of the "
                         "floor and not under it (exit 1 when not)")
    fl.add_argument("--owed", metavar="WHY",
                    help="the time's bound is OWED, a strict expected failure: the kernel is known to be over it (WHY), so a "
                         "time over it passes (exit 0) and a time within it fails (exit 1: remove the owed mark)")
    fl.add_argument("--tolerance", type=float, default=floor_mod.TOLERANCE,
                    help="the counters' band, a share of the floor priced at each stream's rate "
                         f"(default {floor_mod.TOLERANCE})")
    fl.add_argument("--twin-tolerance", type=float, default=floor_mod.TWIN,
                    help="the twin's band: every stamped run's time within this share of its plain twin's "
                         f"(default {floor_mod.TWIN})")
    fl.add_argument("--kernel", metavar="REGEX", help="the kernel the bound names (default: the declaration's `kernel`)")
    fl.add_argument("--figure", default="launch/grid_ns", choices=floor_mod.FIGURES,
                    help="the run manifest's figure the bound is on (default launch/grid_ns: every scope's launch at once)")
    fl.add_argument("--reason", metavar="TEXT", help="the project's words, written after the floor's in each bound's reason")
    fl.set_defaults(fn=write_floor)
    ch = sub.add_parser("card-header", help="a card's GENERATED FACTS HEADER: its facts and rates as the pricing primitive "
                                            "(include/warpline/pricing.hpp) reads them, on the host or the device")
    ch.add_argument("card", help="a card's facts file (`warpline-facts/1`), a rates table, or a shipped card's name "
                                 f"({', '.join(facts.cards()) or 'none'})")
    ch.add_argument("--source", metavar="TEXT", help="the name the header's first line gives its source (default: CARD)")
    ch.add_argument("-o", "--out", metavar="FILE", help="write the header here (default: stdout)")
    ch.set_defaults(fn=write_card_header)
    cd = sub.add_parser("card", help="a CARD READ FOR A PERSON: its identity, its priced rows, costs and measures, each under "
                                     "its key with its value, unit and the schema's meaning, nothing derived")
    cd.add_argument("key", nargs="*", metavar="KEY",
                    help="print only these entries (`issue.float`, `shared.port cp.async.cg`, `issue.placed LDS 4 1 8`); a key the "
                         "card does not hold is refused, naming the nearest keys")
    cd.add_argument("--card", metavar="NAME|FILE",
                    help="a shipped card's name or its device's, a card's facts file (`warpline-facts/1`) or a rates table "
                         f"(default: the one shipped card that holds rates; shipped: {', '.join(facts.cards()) or 'none'})")
    cd.add_argument("--format", default="text", choices=card_mod.FORMATS, help="text (default) or markdown")
    cd.add_argument("--section", default="all", choices=(*card_mod.SECTIONS, "all"),
                    help="the facts and this section's entries (default all)")
    cd.add_argument("-o", "--out", metavar="FILE", help="write it here (default: stdout)")
    cd.set_defaults(fn=write_card)
