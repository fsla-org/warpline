"""A CARD'S DIAGNOSTICS (docs/specs/probes/diagnostics.md): its architecture's probe program's diagnostic cases run on the card at one
locked SM clock, every case's line kept, and the result read back as tables.

    python -m diagnose --probe-bin sm100a.bin --out DIR --commit C --phase check            # the correctness pass
    python -m diagnose --probe-bin sm100a.bin --out DIR --commit C --phase full --checked D  # the cases behind it
    python -m diagnose --read DIR [DIR ...]                                                  # the tables of a result

THE PASS (`check`): every case of the manifest (`<probe> --cases`) once with its work cut short and its checks whole
(`--quick`): first the ISOLATED cases (the manifest's `isolated`: a shape whose acceptance by the hardware is unproven), each in
a process of its own (`DIR/check-isolated.jsonl`), then the rest group by group (`DIR/check-g<group>.jsonl`). THE RUN (`full`):
the core cases of every group first, then the sweeps, then the optional refinements, each (tier, group) one process
(`DIR/<tier>-g<group>.jsonl`), an isolated case in a process of its own; a case that killed its process in the pass
(`--checked`) is not run again, its line saying so. A process that dies or passes its timeout loses only the case it was
running: its line says how (`crashed`, `timed out`), and the cases after it run in a new process. Past the deadline the cases
left are written `skipped`. NOTHING IS DROPPED: an omitted item, a failed check, a throttled clock, a crash and a skip are
each a line with its flag. `DIR/diagnostics.json` sums the run up: the card, the commit, the lock, each case's file
and state, and the flagged cases. The run always exits 0 once the manifest is read, so the device actions behind it on the
box (the card's locks) still run; 2 where there is no manifest.

THE TABLES (`--read`): group 1's cycles a step by width, depth and placement with R = 2 c(halves) / c(full) at the same N and
the samples' spread, Full 8 columns wider beside it, and the issuer's floor X (the M64 N8 steps' cycles a step at the depth: the
issue's own cost), a thread's issue and then the warp's; then every case's series (its median, spread and unit), its validity,
checks and flags, and THE READER'S FLAGS: `issue-bound` (a step's cycles below 1.5 X; R where 2 X / c(full) passes 0.8: the
ratio is the issuer's, not the tensor pipe's), `unsaturated` (a deeper commit group of the same shape at least 5% faster per
step, or the deepest still 5% faster than the one before it) and group 5's clock (L2 and HBM work counted in SM cycles at the
lock)."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

TIERS = ("core", "sweep", "optional")
#: a process's timeout: this many seconds, and a few times each of its cases' expected seconds (`seconds` in the manifest)
PROCESS_SLACK_S = 60
FORMAT = "warpline-diagnostics/1"


def manifest(probe: Path, out: Path) -> dict:
    """The probe's case manifest (`--cases`), written into `out` and read."""
    path = out / "cases.json"
    subprocess.run([str(probe), "--cases", str(path)], check=True)
    return json.loads(path.read_text())


def lines(path: Path) -> list[dict]:
    """A case file's lines, each a JSON object (a line cut short by a dying process is dropped: its case is the crash's)."""
    out = []
    if path.exists():
        for text in path.read_text().splitlines():
            try:
                out.append(json.loads(text))
            except json.JSONDecodeError:
                continue
    return out


def lost(case: dict, how: str, quick: bool) -> dict:
    """The line of a case that did not write its own: how it was lost."""
    return {"case": case["case"], "group": case["group"], "tier": case["tier"], "params": case.get("params", {}), "quick": quick,
            "valid": False, "checks": [], "flags": [how], "series": {}}


def run_cases(probe: Path, path: Path, cases: list[dict], commit: str, quick: bool, deadline: float, log) -> None:
    """THE CASES `cases` in their order, appended to `path` by the probe, a process at a time: a process that dies or passes
    its timeout costs the case it was running (written lost) and the rest run in the next; past `deadline` the rest are written
    skipped."""
    todo = list(cases)
    while todo:
        left = deadline - time.monotonic()
        if left <= 0:
            with path.open("a") as f:
                for c in todo:
                    f.write(json.dumps(lost(c, "skipped: the session's deadline passed", quick)) + "\n")
            return
        budget = min(left, PROCESS_SLACK_S + sum((2 if quick else 6) * max(c.get("seconds", 1), 0.2) for c in todo))
        before = {x["case"] for x in lines(path)}
        args = [str(probe), "--diagnose", str(path), commit, *(["--quick"] if quick else []), *(c["case"] for c in todo)]
        log(f"diagnose: {len(todo)} case(s) from {todo[0]['case']}, {budget:.0f} s")
        try:
            done = subprocess.run(args, timeout=budget, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            how = None if done.returncode == 0 else f"crashed: the process exited {done.returncode}"
            tail = done.stdout[-2000:]
        except subprocess.TimeoutExpired as e:
            how = f"timed out: the process passed {budget:.0f} s"
            tail = (e.stdout or b"")[-2000:].decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")[-2000:]
        written = {x["case"] for x in lines(path)} - before
        todo = [c for c in todo if c["case"] not in written]
        if how is None:
            if todo:
                how = "crashed: the process ended without its line"
            else:
                return
        log(f"diagnose: {how}\n{tail}")
        if todo:
            with path.open("a") as f:
                f.write(json.dumps({**lost(todo[0], how, quick), "output": tail[-800:]}) + "\n")
            todo = todo[1:]


def ordered(cases: list[dict], phase: str) -> list[tuple[str, list[dict]]]:
    """The session's files and their cases in order: the pass's isolated cases first, then the pass by group; the run by tier,
    then group."""
    groups = sorted({c["group"] for c in cases})
    if phase == "check":
        alone = [c for c in cases if c.get("isolated")]
        return ([("check-isolated.jsonl", alone)] if alone else []) + [
            (f"check-g{g}.jsonl", [c for c in cases if c["group"] == g and not c.get("isolated")]) for g in groups]
    return [(f"{t}-g{g}.jsonl", [c for c in cases if c["group"] == g and c["tier"] == t]) for t in TIERS for g in groups
            if any(c["group"] == g and c["tier"] == t for c in cases)]


def processes(cases: list[dict]) -> list[list[dict]]:
    """A file's cases in the processes that run them, in order: an isolated case alone, the cases between them together."""
    out, run = [], []
    for c in cases:
        if c.get("isolated"):
            out += ([run] if run else []) + [[c]]
            run = []
        else:
            run.append(c)
    return out + ([run] if run else [])


def crashed_in(checked: Path | None) -> dict[str, str]:
    """The cases the correctness pass lost to a crash or a timeout, with how."""
    out = {}
    if checked:
        for p in sorted(checked.glob("check-*.jsonl")):
            for x in lines(p):
                for f in x.get("flags", []):
                    if f.startswith(("crashed", "timed out")):
                        out[x["case"]] = f
    return out


def summary(out: Path, doc: dict, phase: str, commit: str) -> dict:
    """THE SUMMARY of a directory's case files: every case's state (valid, flagged and how) and file."""
    states, flagged, card, lock = {}, [], None, None
    for p in sorted(out.glob("*.jsonl")):
        for x in lines(p):
            states[x["case"]] = {"file": p.name, "valid": bool(x.get("valid")), "flags": x.get("flags", [])}
            if x.get("flags"):
                flagged.append({"case": x["case"], "flags": x["flags"]})
            lock = (x.get("clock") or {}).get("locked_mhz", lock)
            card = x.get("device", card)
    missing = [c["case"] for c in doc["cases"] if c["case"] not in states]
    valid = sum(s["valid"] for s in states.values())
    return {"format": FORMAT, "phase": phase, "program": doc.get("program"), "commit": commit, "card": card,
            "locked_mhz": int(os.environ.get("FSLA_GPU_CLOCK_MHZ", "0") or 0) or lock, "cases": len(doc["cases"]),
            "written": len(states), "valid": valid, "missing": missing, "flagged": flagged, "states": states}


def run(probe: Path, out: Path, commit: str, phase: str, checked: Path | None, deadline_s: float) -> int:
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "diagnose.log"

    def log(text: str) -> None:
        with log_path.open("a") as f:
            f.write(text.rstrip() + "\n")
        print(text, flush=True)

    try:
        doc = manifest(probe, out)
    except (subprocess.CalledProcessError, OSError, json.JSONDecodeError) as e:
        log(f"diagnose: no case manifest from {probe}: {e}")
        return 2
    deadline = started + deadline_s
    gone = crashed_in(checked)
    try:
        for name, cases in ordered(doc["cases"], phase):
            path = out / name
            if phase == "full":
                with path.open("a") as f:
                    for c in cases:
                        if c["case"] in gone:
                            f.write(json.dumps(lost(c, f"not run: the correctness pass lost it ({gone[c['case']]})", False)) + "\n")
                cases = [c for c in cases if c["case"] not in gone]
            for chunk in processes(cases):
                run_cases(probe, path, chunk, commit, phase == "check", deadline, log)
    except Exception as e:  # the cases written stand; the box's next actions still run
        log(f"diagnose: the runner stopped: {e!r}")
    (out / "diagnostics.json").write_text(json.dumps(summary(out, doc, phase, commit), indent=1) + "\n")
    log(f"diagnose: {phase} done in {time.monotonic() - started:.0f} s")
    return 0


# ---- the tables


def _median(x: list) -> float | None:
    v = [s for s in x if isinstance(s, (int, float))]
    return statistics.median(v) if v else None


def _spread(x: list) -> float | None:
    v = [s for s in x if isinstance(s, (int, float))]
    m = statistics.median(v) if v else 0
    return (max(v) - min(v)) / m if v and m else None


def _fmt(v, digits: int = 4) -> str:
    return "-" if v is None else f"{v:.{digits}g}"


#: THE READER'S THRESHOLDS: a step's cycles below ISSUE_NEAR x the issuer's floor are the issuer's; R whose floor share
#: (2 X / c(full)) passes R_ISSUE is the issuer's; a deeper commit group faster by UNSATURATED is a depth that did not saturate
ISSUE_NEAR, R_ISSUE, UNSATURATED = 1.5, 0.8, 0.05


def _cycles(x: dict | None) -> list:
    return ((x or {}).get("series", {}).get("cycles_per_step") or {}).get("samples", [])


def _depthless(case: str) -> tuple[str, int] | None:
    """A sequence case's identifier without its depth (`g1.m64.fixed.n72.d8` -> (`g1.m64.fixed.n72`, 8))."""
    head, _, tail = case.rpartition(".d")
    return (head, int(tail)) if head and tail.isdigit() else None


def flags_of(by: dict[str, dict]) -> dict[str, list[str]]:
    """THE READER'S FLAGS of every case: issue-bound (near its issue's floor at its depth), unsaturated (a deeper commit group
    of the same shape faster a step, or the deepest still falling), group 5's clock."""
    out: dict[str, list[str]] = {k: [] for k in by}
    floors = {}
    for issue, prefix in (("thread", "g1.m64.fixed.n8.d"), ("warp", "g1.warp.m64.fixed.n8.d")):
        for k, x in by.items():
            if k.startswith(prefix) and _median(_cycles(x)):
                floors[(issue, int(k[len(prefix):]))] = _median(_cycles(x))
    shapes: dict[str, dict[int, float]] = {}
    for k, x in by.items():
        c = _median(_cycles(x))
        dl = _depthless(k)
        if c is None or dl is None:
            continue
        shapes.setdefault(dl[0], {})[dl[1]] = c
        floor = floors.get(("warp" if k.startswith("g1.warp.") else "thread", dl[1]))
        if floor and ".n8." not in k and c < ISSUE_NEAR * floor:
            out[k].append(f"issue-bound: {c:.4g} cycles a step, below {ISSUE_NEAR} x the issuer's floor {floor:.4g} at depth {dl[1]}")
    for head, by_depth in shapes.items():
        depths = sorted(by_depth)
        for i, d in enumerate(depths):
            deeper = [e for e in depths[i + 1:] if by_depth[e] < (1 - UNSATURATED) * by_depth[d]]
            if deeper:
                e = deeper[0]
                out[f"{head}.d{d}"].append(f"unsaturated: depth {e} is {100 * (1 - by_depth[e] / by_depth[d]):.0f}% faster a step")
        if len(depths) > 1 and by_depth[depths[-1]] < (1 - UNSATURATED) * by_depth[depths[-2]]:
            out[f"{head}.d{depths[-1]}"].append(f"unsaturated: still {100 * (1 - by_depth[depths[-1]] / by_depth[depths[-2]]):.0f}% "
                                                f"faster than depth {depths[-2]} at the deepest: saturation not shown")
    for k, x in by.items():
        if x.get("group") == 5 and x.get("series"):
            out[k].append(f"clock: {(x.get('params') or {}).get('source', 'L2/HBM')}-served work counted in SM cycles at the lock "
                          f"({(x.get('clock') or {}).get('locked_mhz')} MHz): moves with the SM clock as the L2's and HBM's do not")
    return out


def _table(by: dict[str, dict], prefix: str, issue: str) -> list[str]:
    """Group 1's comparison of one issue (`prefix` its cases' head): per N and depth the placements, Full at the same N and 8
    columns wider, R at the same N and its spread, the issuer's floor X and its share of R (2 X / c(full))."""
    out = [f"{'N':>4} {'depth':>5} {'fixed':>9} {'columns':>9} {'halves':>9} {'full':>9} {'full N+8':>9} {'R':>6} {'R spread':>8} "
           f"{'X':>7} {'2X/full':>7} {'clock MHz':>9}"]
    rows = sorted({(x["params"].get("n"), x["params"].get("depth")) for k, x in by.items()
                   if k.startswith(prefix + "m64.") and x.get("params", {}).get("n") not in (None, 8)})
    for n, depth in rows:
        def c(mode: str, m: int = 64, width: int = n):
            x = by.get(f"{prefix}m{m}.{mode}.n{width}.d{depth}")
            return _cycles(x), x
        fixed, _ = c("fixed")
        cols, _ = c("columns")
        halves, hx = c("halves")
        full, _ = c("full", 128)
        wider, _ = c("full", 128, n + 8)
        floor = _median(_cycles(by.get(f"{prefix}m64.fixed.n8.d{depth}")))
        r = [2 * h / f for h, f in zip(halves, full) if isinstance(h, (int, float)) and isinstance(f, (int, float)) and f]
        share = 2 * floor / _median(full) if floor and _median(full) else None
        clock = (hx or {}).get("clock", {}).get("card_mhz")
        out.append(f"{n:>4} {depth:>5} {_fmt(_median(fixed)):>9} {_fmt(_median(cols)):>9} {_fmt(_median(halves)):>9} "
                   f"{_fmt(_median(full)):>9} {_fmt(_median(wider)):>9} {_fmt(_median(r), 3):>6} {_fmt(_spread(r), 2):>8} "
                   f"{_fmt(floor):>7} {_fmt(share, 2):>7} {_fmt(clock, 5):>9}"
                   + (f"  R ISSUE-BOUND ({issue}'s floor share {share:.2f} > {R_ISSUE})" if share and share > R_ISSUE else ""))
    return out


def read(dirs: list[Path]) -> str:
    """THE TABLES of the directories' case lines (the full run's over the pass's where a case has both)."""
    by: dict[str, dict] = {}
    for d in dirs:
        for p in sorted(d.glob("*.jsonl")):
            for x in lines(p):
                if x["case"] in by and not by[x["case"]].get("quick") and x.get("quick"):
                    continue
                by[x["case"]] = x
    out = ["GROUP 1: cycles a step (median of the samples, spread = (max - min) / median); R = 2 c(halves) / c(full), both at N;",
           "X the issuer's floor (M64 N8 at the depth); 2X/full its share of R", "", "ONE THREAD'S ISSUE"]
    out += _table(by, "g1.", "a thread")
    if any(k.startswith("g1.warp.") for k in by):
        out += ["", "THE WARP'S ISSUE (warp 0 whole, elect.sync once)"] + _table(by, "g1.warp.", "the warp")
    reader = flags_of(by)
    out += ["", "EVERY CASE: series median (spread) unit; valid; checks; flags; READER: the reader's flags", ""]
    for name in sorted(by, key=lambda k: (by[k].get("group", 9), k)):
        x = by[name]
        series = "; ".join(f"{k} {_fmt(_median(s.get('samples', [])))} ({_fmt(_spread(s.get('samples', [])), 2)}) {s.get('unit', '')}"
                           for k, s in x.get("series", {}).items())
        out.append(f"{name}: {'valid' if x.get('valid') else 'INVALID'}{' (quick)' if x.get('quick') else ''}"
                   f"{'; ' + series if series else ''}{'; checks: ' + ' | '.join(x.get('checks', [])) if x.get('checks') else ''}"
                   f"{'; FLAGS: ' + ' | '.join(x.get('flags', [])) if x.get('flags') else ''}"
                   f"{'; READER: ' + ' | '.join(reader[name]) if reader.get(name) else ''}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="diagnose", description=__doc__.split("\n\n")[0])
    ap.add_argument("--probe-bin", type=Path, help="the card's architecture's probe program")
    ap.add_argument("--out", type=Path, help="the directory the case files and the summary are written to")
    ap.add_argument("--commit", default="", help="the probe's commit (the device action's)")
    ap.add_argument("--phase", choices=("check", "full"), default="full")
    ap.add_argument("--checked", type=Path, help="the correctness pass's directory (the full run's)")
    ap.add_argument("--deadline-s", type=float, default=3300, help="the seconds the cases get before the rest are skipped")
    ap.add_argument("--read", nargs="+", type=Path, help="print the tables of result directories, run nothing")
    a = ap.parse_args(argv)
    here = Path(os.environ.get("BUILD_WORKING_DIRECTORY", "."))
    if a.read:
        print(read([here / d for d in a.read]))
        return 0
    if not a.probe_bin or not a.out or not a.commit:
        raise SystemExit("diagnose: give --probe-bin, --out and --commit (or --read)")
    probe = a.probe_bin if a.probe_bin.exists() else here / a.probe_bin
    return run(probe.resolve(), a.out, a.commit, a.phase, a.checked, a.deadline_s)


if __name__ == "__main__":
    sys.exit(main())
