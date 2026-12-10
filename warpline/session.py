"""THE SESSION AND THE OVERLAP (docs/guides/run-layer.md#a-session). A SESSION, `warpline session SPEC -o DIR`, runs ONE build of a
kernel under ONE setting of the instruments -- plain or stamped, profiled or not -- its call `reps` times back to back, and
collects all its instruments yield: its records (one a rep), its sampled pages (one a launch), its run manifest, and the
CONDITIONS it ran under (`session.json`). An OVERLAP, `warpline overlap DIR... -o OUT`, composes sessions of one IDENTITY -- the
builds of one kernel, which differ only in how they are instrumented -- into one view: the recorder's variant set built from them and merged
(`SESSION_MERGE`: the promise between the builds checked, the stamped sessions merged, the samples laid under the stamps), with
every session's conditions beside it.

THE SPEC, `warpline-session/5`:

    {"format": "warpline-session/5", "identity": "csrc/k@cell-64", "name": "plain_counters",
     "binary": "lib/k.so", "plain": true, "command": ["./task"], "profile": ["SourceCounters,PmSampling"], "lines": "l.txt", "source_root": ".",
     "launch": 0, "reps": 30, "rates": "h100-80gb-hbm3", "unit": {"name": "window", "count": 64},
     "conditions": {"flush": "l2", "warmup": 3}}

`identity` (THE SESSION'S IDENTITY: the caller's own name for what its sessions are of -- a kernel's package and a cell, say --
any text, one for every build an overlap composes, whatever instruments are compiled into each; what an overlap compares, and
never read as a kernel's name), optionally `place` (THIS BUILD'S KERNEL, as `run --place` takes it: held to what ran, and given
only to name one kernel of a profile that holds several; without it the run manifest's place is WHAT RAN, the profile's one
kernel, else the `kernel` the run's conditions name, else the identity, said: `cli.run_place`), `binary` (THE BUILD: the
file the command runs the kernel from, the library, program or cubin whose instructions the profiler's pages list; the session
records the sha256 of its bytes, `manifest.digest_of`, in every file it writes, and a `lines` listing of another build is
refused before the run), `name` (a directory name: the session in an overlap), `command` (run in the directory the session was started in, told its repetitions by
`WARPLINE_REPS`), at least one instrument (`stamps`, `profile`: the specs `run --profile` takes), optionally `plain` (the build
the others promise to be: exactly one session of an overlap), `lines` (with `profile`: the binary's line listing, by which the
profile's samples are grouped into the kernel's regions -- the `@region` markers of its sources, read under `source_root`, the
directory the session was started in by default -- in its run manifest), `launch` (the launch of the kernel its run manifest is
of), `reps` (default 1), `rates` (with `profile`: the card the session runs on, a shipped card's name or a facts file -- its run
manifest then holds THE RUN'S FLOOR, what the launch executed priced at the card's best rates, and the profile collects what
that floor reads, `warpline.floor.run_metrics`: the counted streams' metrics, the SM clock, the grid), `unit` (with `rates`: the
unit of work and how many the launch holds, the instructions counted a unit) and `conditions` (what the caller ran the reps
under: a flush, a clock, a warm-up; recorded, never interpreted).

A `warpline-session/4` spec (its identity under the key `kernel`, its `place` required) is read as its `/5` equal.

THE SESSION'S DIRECTORY `DIR`: the run (its records, the profiler's pages, `run.manifest.json`, which names the build and the
place that ran), `session.json` (`warpline-session-dir/4`: the identity, THE PLACE ITS RUN MANIFEST IS OF, the build, the
name, `plain`, the reps, the instruments, the conditions -- the spec's, and the run's own where its task wrote them,
`run.conditions` -- and the records and sampled pages by their paths in `DIR`) and `summary.txt`, THE SESSION'S SUMMARY
(`summary`), which the session also prints when it finishes, its build on its second line. A failed run fails the session. A
`warpline-session-dir/3` directory is read with its `kernel` as its identity, and a `/2` one, written before sessions named
their build, as one of no build too (`manifest.NO_BUILD`).

THE OVERLAP'S DIRECTORY `OUT`: `set.manifest.json` (the recorder's variant set, a variant a session, its paths relative to
`OUT`, its `kernel` the sessions' one identity), `sessions.json` (the identity, and every session's name, THE PLACE ITS RUN WAS
OF -- builds of one kernel instrumented differently are different compiled names, each its own -- build, instruments and
conditions) and what the merge writes. Sessions of different identities are refused, whatever their places, and so are sessions of
different BUILDS: an overlap's sessions are arms of one binary (a stamp level is a template argument of one library, its plain
and stamped arms the same bytes), so ONE BUILD is the binary's digest, never the arm's place; a session that names no build is
said and composed as before. Sessions whose conditions differ are kept side by side, the merge laying samples under phases only
where the promise holds.

THE BINARY OF A TIMING ENTRY (`entry_binary`): a session run over a timing entry (`warpline_session`) finds its binary in the
entry's own description, never in a label the caller types: the one compiled module among the modules the entry's worker
must load from inside its bundle (`binds`), at its path under the bundle's root, where the worker imports it.
"""
from __future__ import annotations

import importlib.machinery
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import floor as floor_mod, manifest as manifest_mod, run as run_mod

FORMAT = "warpline-session/5"
#: the spec before the identity was named so (its `kernel`) and the place was read from what ran: read as its `/5` equal
FORMAT_4 = "warpline-session/4"
#: a session's own record of itself in its directory; the one before (its identity under `kernel`) and the one written before
#: it named its build (read as of none)
DIR_FORMAT = "warpline-session-dir/4"
DIR_FORMAT_3 = "warpline-session-dir/3"
DIR_FORMAT_2 = "warpline-session-dir/2"
SESSION_FILE = "session.json"
#: the session's summary in its directory, the text it prints when it finishes
SUMMARY_FILE = "summary.txt"
#: where the overlap writes the variant set's manifest and the sessions' conditions
SET_MANIFEST = "set.manifest.json"
SESSIONS_FILE = "sessions.json"
_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_FIELDS = {"format", "identity", "place", "binary", "name", "command", "plain", "stamps", "profile", "lines", "source_root", "launch", "reps",
           "rates", "unit", "conditions"}

#: the variable a kernel's task reads its repetitions from: it runs its call that many times back to back in the profiler's
#: region, and a stamped task writes a record a repetition
REPS = "WARPLINE_REPS"


class SessionError(ValueError):
    """A session or an overlap that cannot be read, run or collected, in words."""


@dataclass(frozen=True)
class Spec:
    #: THE SESSION'S IDENTITY: the caller's own name for what its sessions are of, never read as a kernel's name
    identity: str
    #: the kernel the run is of where the caller names one (held to what ran), else None: what ran names it
    place: str | None
    name: str
    command: tuple[str, ...]
    #: THE BUILD: the file the command runs the kernel from
    binary: str = ""
    plain: bool = False
    stamps: bool = False
    profile: tuple[str, ...] = ()
    lines: str | None = None
    source_root: str | None = None
    launch: int | None = None
    reps: int = 1
    conditions: dict = field(default_factory=dict)
    rates: str | None = None
    unit: tuple[str, float] | None = None

    @property
    def profiled(self) -> tuple[str, ...]:
        """The profile's specs as the run collects them: the spec's, and, where the session prices its run's floor (`rates`),
        what that floor reads (`warpline.floor.run_metrics`)."""
        return (*self.profile, ",".join(floor_mod.run_metrics())) if self.profile and self.rates else self.profile


def read_spec(text: str) -> Spec:
    """The session's spec from its JSON text, refused in words where it is not one."""
    try:
        doc = json.loads(text)
    except ValueError as e:
        raise SessionError(f"the spec is not JSON ({e})") from e
    if not isinstance(doc, dict) or doc.get("format") not in (FORMAT, FORMAT_4):
        raise SessionError(f"the spec's format is {FORMAT!r} (or {FORMAT_4!r}, read as its equal)")
    if doc["format"] == FORMAT_4:
        if not isinstance(doc.get("place"), str) or not doc["place"]:
            raise SessionError(f"a {FORMAT_4!r} spec names its build's place (`place`)")
        doc = {("identity" if k == "kernel" else k): v for k, v in doc.items()}
    unknown = set(doc) - _FIELDS
    if unknown:
        raise SessionError(f"the spec has unknown fields {sorted(unknown)}")
    identity, place, name = doc.get("identity"), doc.get("place"), doc.get("name")
    if not isinstance(identity, str) or not identity:
        raise SessionError("the spec names its identity (`identity`: the caller's own name for what its sessions are of, one "
                           "for every build an overlap composes)")
    if place is not None and (not isinstance(place, str) or not place):
        raise SessionError("`place` names the kernel the run is of (as `run --place` takes it), where given")
    if not isinstance(name, str) or not _NAME.match(name):
        raise SessionError(f"the session's name is a directory name (letters, digits, `_.-`), not {name!r}")
    binary = doc.get("binary")
    if not isinstance(binary, str) or not binary:
        raise SessionError("the spec names its build's binary (`binary`: the file the command runs the kernel from, whose "
                           "sha256 the session records)")
    command = doc.get("command")
    if not isinstance(command, list) or not command or not all(isinstance(c, str) for c in command):
        raise SessionError("its command is a list of strings")
    profile = doc.get("profile") or []
    if not isinstance(profile, list) or not all(isinstance(p, str) for p in profile):
        raise SessionError("its profile is a list of specs (as `run --profile` takes them)")
    stamps = bool(doc.get("stamps", False))
    if not stamps and not profile:
        raise SessionError("a session takes an instrument (`stamps`, `profile`)")
    lines, source_root = doc.get("lines"), doc.get("source_root")
    if (lines is not None and not profile) or (source_root is not None and lines is None):
        raise SessionError("`lines` groups a profile's samples into the kernel's regions: it is given with `profile`, and "
                           "`source_root` with it")
    launch = doc.get("launch")
    if launch is not None and (not isinstance(launch, int) or launch < 0):
        raise SessionError("`launch` is a launch's index")
    reps = doc.get("reps", 1)
    if not isinstance(reps, int) or reps < 1:
        raise SessionError(f"the spec's `reps` is a count of at least 1, not {reps!r}")
    conditions = doc.get("conditions", {})
    if not isinstance(conditions, dict):
        raise SessionError("its `conditions` is an object (what the caller ran the reps under)")
    rates, unit = doc.get("rates"), doc.get("unit")
    if rates is not None and (not isinstance(rates, str) or not rates or not profile):
        raise SessionError("`rates` names the card the run's floor is priced at (a shipped card's name or a facts file), with "
                           "`profile` (its source page is what the launch executed)")
    if unit is not None and (rates is None or not isinstance(unit, dict) or set(unit) != {"name", "count"}
                             or not isinstance(unit["name"], str) or not _NAME.match(unit["name"])
                             or not isinstance(unit["count"], (int, float)) or unit["count"] <= 0):
        raise SessionError("`unit` is {\"name\": a name, \"count\": how many the launch holds}, with `rates`")
    return Spec(identity, place, name, tuple(command), binary, bool(doc.get("plain", False)), stamps, tuple(profile), lines, source_root,
                launch, reps, conditions, rates, (unit["name"], float(unit["count"])) if unit else None)


def run(spec: Spec, out: str, takes: dict[str, run_mod.Takes], write_manifest) -> tuple[Path, dict]:
    """The session's run into `out` under the instruments it asks for (`takes`, the modules' `RUN_TAKES`), its run manifest
    written by `write_manifest(spec, run directory, collected, build, named)` (`named`: the kernel the run's conditions name,
    or None), which returns the place it is of, then its `session.json`: each of THE BUILD, the sha256 of the spec's binary,
    read before the run, a listing (`lines`) of another build refused there; THE PLACE, what ran; and the conditions, the
    spec's and the run's own. Returns the directory and that record."""
    asked = [(flag, values) for flag, values in (("--stamps", [] if spec.stamps else None),
                                                 ("--profile", list(spec.profiled) if spec.profile else None)) if values is not None]
    missing = [flag for flag, _ in asked if flag not in takes]
    if missing:
        raise SessionError(f"session {spec.name}: {', '.join(missing)} needs a module this installation has not got")
    try:
        build = manifest_mod.digest_of(spec.binary)
    except OSError as e:
        raise SessionError(f"session {spec.name}: its binary {spec.binary} cannot be read ({e})") from e
    if spec.lines:
        for line in manifest_mod.one_build([(f"its binary ({spec.binary})", build),
                                            (f"its listing ({spec.lines})", manifest_mod.listing_build(spec.lines))],
                                           f"session {spec.name}'s binary and listing"):
            print(line)
    try:
        os.environ[REPS] = str(spec.reps)
        where, got = run_mod.run(out, [(flag, takes[flag], values) for flag, values in asked], list(spec.command))
    except run_mod.RunError as e:
        raise SessionError(f"session {spec.name}: {e}") from e
    try:
        ran = run_mod.conditions(where)
    except run_mod.RunError as e:
        raise SessionError(f"session {spec.name}: {e}") from e
    place = write_manifest(spec, where, got, build, ran.get("kernel"))
    records = sorted(p for p in (got["--stamps"].paths if "--stamps" in got else ()))
    if spec.stamps and not records:
        raise SessionError(f"session {spec.name}: its run wrote no record; a stamped session writes one a rep")
    samples = sorted((p for p in (got["--profile"].beside if "--profile" in got else ()) if Path(p).name.startswith("raw.")),
                     key=lambda p: int(Path(p).name.split(".")[1]))
    doc = {"format": DIR_FORMAT, "identity": spec.identity, "place": place, "build": build, "name": spec.name,
           "plain": spec.plain,
           "reps": spec.reps, "instruments": {"stamps": spec.stamps, "profile": list(spec.profiled)},
           "conditions": {**spec.conditions, **ran},
           "records": [os.path.relpath(r, where) for r in records], "samples": [os.path.relpath(p, where) for p in samples]}
    (where / SESSION_FILE).write_text(json.dumps(doc, indent=1) + "\n")
    return where, doc


def summary(doc: dict, sections: list[tuple[str, list[str]]]) -> str:
    """THE SESSION'S SUMMARY (docs/guides/run-layer.md#a-session), whatever its instruments: its identity, the place it ran, its
    reps and instruments and the conditions it ran under (its `session.json`, `doc`), then each SECTION the modules and the
    floor give it (`(title, lines)`: the stamps' launch and phases, the sampled launch, the run's floor and its regions), each
    as its own code computes it; a section with no lines is left out, never printed empty. Its second line is the binary's
    build, its sha256's first 12 hex digits, so a copied directory says what it is of."""
    instruments = doc["instruments"]
    used = (["stamps"] if instruments.get("stamps") else []) + \
           ([f"profile ({'; '.join(instruments['profile'])})"] if instruments.get("profile") else [])
    conditions = dict(doc.get("conditions") or {})
    clock = conditions.pop("clock_mhz", None)
    said = [f"the SM clock locked at {clock} MHz" if clock else "the card's own SM clock"]
    said += [f"{k} {v}" for k, v in sorted(conditions.items()) if v is not None]
    out = [f"session {doc['name']}: {doc['identity']}",
           f"  binary: {manifest_mod.short(doc.get('build'))}",
           f"  ran: {doc['place']}" + (" (plain)" if doc.get("plain") else ""),
           f"  {doc['reps']} rep(s) under {', '.join(used) or 'no instrument'}",
           f"  conditions: {'; '.join(said)}"]
    for title, lines in sections:
        if lines:
            out += ["", f"{title}:"] + [f"  {line}" for line in lines]
    return "\n".join(out) + "\n"


def read_session(directory: str) -> dict:
    """A session's record of itself (`session.json` in its directory), refused in words where it is not one; one written
    before the identity was named so (`DIR_FORMAT_3`, `DIR_FORMAT_2`) is read with its `kernel` as its identity, and one written
    before sessions named their build (`DIR_FORMAT_2`) with none (`build` None)."""
    path = Path(directory) / SESSION_FILE
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise SessionError(f"{directory} is not a session's directory ({e})") from e
    if not isinstance(doc, dict) or doc.get("format") not in (DIR_FORMAT, DIR_FORMAT_3, DIR_FORMAT_2):
        raise SessionError(f"{path}'s format is {DIR_FORMAT!r} (or {DIR_FORMAT_3!r} and {DIR_FORMAT_2!r}, written before)")
    if doc["format"] != DIR_FORMAT:
        doc = {**{k: v for k, v in doc.items() if k != "kernel"}, "identity": doc.get("kernel")}
    return {**doc, "build": doc.get("build")}


def entry_binary(tree: Path, entry: str) -> Path:
    """THE BINARY OF A TIMING ENTRY: of the modules its description (`entry`, its path under `tree`, the entry's runfiles)
    binds its worker to load from inside its bundle (`binds`), the one that is a compiled module, at its path under the
    bundle's root (`bundle.root`, the worker's import path): the file the worker runs the kernel from. Refused where none or
    several are."""
    try:
        doc = json.loads((tree / entry).read_text())
        root, binds = tree / doc["bundle"]["root"], list(doc.get("binds") or [])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SessionError(f"{entry} is not a timing entry's description ({e})") from e
    found = []
    for name in binds:
        *package, module = name.split(".")
        where = root.joinpath(*package)
        found += sorted(where / f"{module}{suffix}" for suffix in importlib.machinery.EXTENSION_SUFFIXES
                        if (where / f"{module}{suffix}").is_file())
    if len(found) != 1:
        raise SessionError(f"{entry}: of the modules it binds ({', '.join(binds) or 'none'}), {len(found)} are compiled "
                           f"({', '.join(str(p.relative_to(tree)) for p in found) or 'none'}): a session's binary is the one "
                           f"its kernel runs from")
    return found[0]


def overlap(directories: list[str], out: str) -> tuple[Path, dict]:
    """The sessions in `directories` composed into `out`: their variant set's manifest (a variant a session, its paths relative
    to `out`, its `kernel` the sessions' one identity) and every session's conditions and the place its run was of. Sessions of
    more than one identity (the caller's own name: builds of one kernel at different places, instrumented differently, are one)
    are refused, as two of one name, and a set without exactly one plain session. Returns the directory and the set's
    manifest."""
    if not directories:
        raise SessionError("an overlap composes at least one session's directory")
    sessions = [(Path(d).resolve(), read_session(d)) for d in directories]
    identities = sorted({doc["identity"] for _, doc in sessions})
    if len(identities) != 1:
        raise SessionError(f"an overlap's sessions are of one identity (the caller's own name, which every build shares), not "
                           f"{identities}")
    try:
        said = manifest_mod.one_build([(f"session {doc['name']}", doc["build"]) for _, doc in sessions],
                                      "an overlap's sessions (arms of one binary)")
    except manifest_mod.BuildMismatch as e:
        raise SessionError(str(e)) from e
    for line in said:
        print(line)
    names = [doc["name"] for _, doc in sessions]
    if len(set(names)) != len(names):
        raise SessionError(f"two sessions share a name: {sorted(n for n in set(names) if names.count(n) > 1)}")
    if sum(bool(doc["plain"]) for _, doc in sessions) != 1:
        raise SessionError("exactly one session is plain (`plain: true`): the build the others promise to be")
    root = Path(out).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise SessionError(f"{out} exists and is not an empty directory: an overlap's directory holds that overlap alone")
    root.mkdir(parents=True, exist_ok=True)
    variants = []
    for where, doc in sessions:
        variants.append({"name": doc["name"], "plain": bool(doc["plain"]),
                         "stamps": [os.path.relpath(where / r, root) for r in doc["records"]] or None,
                         "samples": [os.path.relpath(where / p, root) for p in doc["samples"]]})
    made = {"kernel": identities[0], "variants": variants}
    (root / SET_MANIFEST).write_text(json.dumps(made, indent=1) + "\n")
    conditions = [{"name": doc["name"], "place": doc["place"], "build": doc["build"], "plain": bool(doc["plain"]),
                   "reps": doc["reps"],
                   "instruments": doc["instruments"], "conditions": doc["conditions"], "directory": os.path.relpath(where, root)}
                  for where, doc in sessions]
    (root / SESSIONS_FILE).write_text(json.dumps({"identity": identities[0], "sessions": conditions}, indent=1) + "\n")
    return root, made
