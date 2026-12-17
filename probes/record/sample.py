"""A CARD'S RECORDING AS A SAMPLE OF THE RESULTS STORE (docs/specs/floor/floor.md#the-probes, the store form of `//probes/record:h100`).

    python -m sample --label @warpline//probes/record:h100 --out DIR h100_0900 h100_1050 ...

Writes `DIR` as a SAMPLE DIRECTORY, the contract every measuring action writes its result in (fsla-devtools'
`fsla_devtools.results.store_step`: `sample.json` beside the files it names), from a recording's directories (`--out`'s: a
`rates.json` each, one a locked SM clock): the output `recording.json` (the probe, the card, the commit, the locks, the
part each lock's table is, and the locks with no table or a table of no rows, named) and the parts `<directory>/rates.json`,
unchanged. The store judges nothing: every table written is stored, whatever it holds, and the card's writer judges it. The sample's semantics are what the recording
measures (the probe's file, the card, the locks); its provenance names the checkout and the commit the probe ran at (the tables' own
`source.probe`: one commit, not `-dirty`), so the store refuses nothing a timing needs. The store step stores it at its label
(`records/<workspace>/<package>/<target>/<run>.json`, its folder `<run>/` the parts), where `record_card --from` reads it
back (`<run>/h100_*`) and cites it. `--diagnostics` lays out a card's diagnostics' directories the same way (`build_diagnostics`:
each directory's case files, manifest and summary its parts, and a profiled pass's run directories' files beneath). Standard library alone; the store step is fsla-devtools' (`store_samples`,
`//probes/record:h100.store`), run in the graph on warpline's environment of fsla-devtools'.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

#: the sample description's fields (`fsla_devtools.results.store_step.write_sample`'s)
SAMPLE = "sample.json"
OUTPUT = "recording.json"


def build(label: str, recordings: list[Path], out: Path, extra: dict | None = None, run: str | None = None) -> Path:
    """The sample directory `out` of `recordings`' directories, each a lock's (`rates.json`): EVERY TABLE WRITTEN IS STORED,
    whatever it holds (the card's writer judges it, never the store); a lock whose directory holds no table, or a table of no
    rows (every fact lost), is named in the output (`missing`, `empty`) and refuses nothing. The tables that hold rows name one
    probe commit (not `-dirty`), one card and distinct locks: a stored number names its commit and its card."""
    by_name = {where.name: where for where in recordings}
    tables, missing = {}, []
    for name, where in sorted(by_name.items()):
        try:
            tables[name] = json.loads((where / "rates.json").read_text())
        except (OSError, json.JSONDecodeError):
            missing.append(name)
    if not tables:
        raise SystemExit(f"sample: no recording holds a table ({', '.join(missing) or 'none given'}): nothing to store")
    full = {name: t for name, t in tables.items() if t.get("rows")}
    empty = sorted(set(tables) - set(full))
    held = full or tables
    commits = {t.get("source", {}).get("probe", "") for t in held.values()}
    if len(commits) != 1 or "" in commits:
        raise SystemExit(f"sample: the recordings name probe commits {sorted(commits)}, not one")
    commit = commits.pop()
    if commit.endswith("-dirty"):
        raise SystemExit(f"sample: the recordings were made by a dirty tree ({commit}): a stored number names a commit")
    cards = {t.get("device", "") for t in held.values()}
    if len(cards) != 1:
        raise SystemExit(f"sample: the recordings are of cards {sorted(cards)}, not one")
    locks = {name: t.get("locked_mhz") for name, t in tables.items()}
    known = [m for m in locks.values() if m is not None]
    if len(set(known)) != len(known):
        raise SystemExit(f"sample: the recordings' locks are {locks}: each a recording at its own locked clock")
    first = next(iter(held.values()))
    probe_file = first.get("about", "").split(":")[0]
    out.mkdir(parents=True, exist_ok=True)
    for name in tables:
        (out / name).mkdir(exist_ok=True)
        (out / name / "rates.json").write_bytes((by_name[name] / "rates.json").read_bytes())
    lost = {name: list(dict.fromkeys(x["fact"] for x in t.get("lost") or [])) for name, t in tables.items() if t.get("lost")}
    (out / OUTPUT).write_text(json.dumps(
        {"format": "warpline-recording/1", "label": label, "card": cards.pop(), "probe": probe_file, "commit": commit,
         "locks_mhz": sorted(m for n, m in locks.items() if n in full and m is not None),
         "tables": {str(mhz): f"{name}/rates.json" for name, mhz in sorted(locks.items(), key=lambda x: x[1] or 0)},
         **({"missing": missing} if missing else {}), **({"empty": empty} if empty else {}), **({"lost": lost} if lost else {})},
        indent=1, sort_keys=True) + "\n")
    semantics = {"measures": "a card's rates and costs by the probe at locked SM clocks", "probe": probe_file,
                 "card": first.get("device"), "locks_mhz": sorted(m for m in locks.values() if m is not None)}
    provenance = {"checkouts": {"warpline": {"checkout": "warpline", "branch": None, "git_sha": commit, "diff_sha256": None}},
                  "device": first.get("device"), "inputs": {}}
    (out / SAMPLE).write_text(json.dumps(
        {"label": label, "semantics": semantics, "provenance": provenance, "run": run, "output": OUTPUT,
         "error": None, "parts": sorted(f"{name}/rates.json" for name in tables), "extra": extra or {}, "timing": True,
         "unless_stored": False}, indent=1, sort_keys=True) + "\n")
    return out


def build_diagnostics(label: str, recordings: list[Path], out: Path, run: str | None = None) -> Path:
    """The sample directory `out` of a card's diagnostics' directories (`probe_diagnostics`'s: each its case files, its
    manifest and its summary `diagnostics.json`): the output `recording.json` (the label, the card, the commit, the lock, each
    directory's summary) and every file of each directory a part, unchanged."""
    summaries = {}
    for where in recordings:
        try:
            summaries[where.name] = json.loads((where / "diagnostics.json").read_text())
        except (OSError, json.JSONDecodeError):
            #: a directory with no summary is stored as it is (its case lines are its data), named with no summary
            summaries[where.name] = {"no_summary": "no diagnostics.json"}
    if not summaries:
        raise SystemExit("sample: no diagnostics given")
    commits = {s.get("commit", "") for s in summaries.values() if "no_summary" not in s}
    if len(commits) != 1 or "" in commits:
        raise SystemExit(f"sample: the diagnostics name probe commits {sorted(commits)}, not one")
    commit = commits.pop()
    if commit.endswith("-dirty"):
        raise SystemExit(f"sample: the diagnostics were made by a dirty tree ({commit}): a stored number names a commit")
    cards = {s.get("card") for s in summaries.values()} - {None}
    if len(cards) > 1:
        raise SystemExit(f"sample: the diagnostics are of cards {sorted(cards)}, not one")
    card = cards.pop() if cards else None
    parts = []
    out.mkdir(parents=True, exist_ok=True)
    for where in sorted(recordings, key=lambda w: w.name):
        (out / where.name).mkdir(exist_ok=True)
        #: every file, a profiled pass's run directories' (a case's own, beneath) too
        for f in sorted(where.rglob("*")):
            if f.is_file():
                rel = f.relative_to(where)
                (out / where.name / rel).parent.mkdir(parents=True, exist_ok=True)
                (out / where.name / rel).write_bytes(f.read_bytes())
                parts.append(f"{where.name}/{rel.as_posix()}")
    first = next(iter(summaries.values()))
    (out / OUTPUT).write_text(json.dumps(
        {"format": "warpline-diagnostics-recording/1", "label": label, "card": card, "probe": first.get("program"), "commit": commit,
         "summaries": {name: {k: v for k, v in s.items() if k != "states"} for name, s in sorted(summaries.items())}},
        indent=1, sort_keys=True) + "\n")
    semantics = {"measures": "a card's diagnostic cases by the probe at one locked SM clock", "probe": first.get("program"),
                 "card": card, "locked_mhz": sorted({s.get("locked_mhz") for s in summaries.values()} - {None})}
    provenance = {"checkouts": {"warpline": {"checkout": "warpline", "branch": None, "git_sha": commit, "diff_sha256": None}},
                  "device": card, "inputs": {}}
    (out / SAMPLE).write_text(json.dumps(
        {"label": label, "semantics": semantics, "provenance": provenance, "run": run, "output": OUTPUT, "error": None,
         "parts": parts, "extra": {}, "timing": True, "unless_stored": False}, indent=1, sort_keys=True) + "\n")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sample", description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True, help="the label the sample is stored at (`@warpline//probes/record:h100`)")
    ap.add_argument("--out", required=True, type=Path, help="the sample directory to write")
    ap.add_argument("--run", help="the run's name (`<YYYYMMDDTHHMMSSZ>-<token>`), where the recording was made before it was stored")
    ap.add_argument("--extra", help="JSON the sample keeps as given (a backfilled sample's `backfilled` and `utc`)")
    ap.add_argument("--diagnostics", action="store_true", help="the directories are a card's diagnostics' (`build_diagnostics`)")
    ap.add_argument("recordings", nargs="+", type=Path, help="the recording's directories, one a locked clock")
    a = ap.parse_args(argv)
    if a.diagnostics:
        print(f"wrote {build_diagnostics(a.label, a.recordings, a.out, a.run)}")
        return 0
    print(f"wrote {build(a.label, a.recordings, a.out, json.loads(a.extra) if a.extra else None, a.run)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
