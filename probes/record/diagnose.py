"""A CARD'S DIAGNOSTICS (docs/specs/probes/diagnostics.md): its architecture's probe program's diagnostic cases run on the card at one
locked SM clock, every case's line kept, and the result read back as tables.

    python -m diagnose --probe-bin sm100a.bin --out DIR --commit C --phase check            # the correctness pass
    python -m diagnose --probe-bin sm100a.bin --out DIR --commit C --phase full --checked D  # the cases behind it
    python -m diagnose --read DIR [DIR ...]                                                  # the tables of a result
    python -m diagnose --probe-bin sm100a.bin --out DIR --commit C --phase profile --cases CASE ... \
        --warpline WARPLINE --ncu-home NCU_DIR --profile-spec SPEC ...                       # the profiled pass
    python -m diagnose --read-profile DIR                                                    # its counters

`--groups G ...` takes the manifest's cases of those groups alone, the pass's and the run's (a session of its own for a group);
the summary names the groups (`groups`), and a case of another group is no case of the run (never `missing`). `--cases C ...` with the pass or the
run takes those cases alone (a session of a few cases at a lock of its own: `unknown_cases` names one the manifest lacks); the run needs no pass
behind it where its cases were passed in a session of theirs (no `--checked`).

THE PASS (`check`): every case of the manifest (`<probe> --cases`) once with its work cut short and its checks whole
(`--quick`): first the ISOLATED cases (the manifest's `isolated`: a shape whose acceptance by the hardware is unproven), each in
a process of its own (`DIR/check-isolated.jsonl`), then the rest group by group (`DIR/check-g<group>.jsonl`). THE RUN (`full`):
the core cases of every group first, then the sweeps, then the optional refinements, each (tier, group) one process
(`DIR/<tier>-g<group>.jsonl`), an isolated case in a process of its own; a case that killed its process in the pass
(`--checked`: its lost lines, `how` `crashed` or `timed out`) is not run again, its line saying so. A probe process's standard
input is empty and its output a file read at the runner's own offset (`child_output`). A process that dies or passes its
timeout loses only the case it was running: its line says how (`crashed`, `timed out`), and the cases after it run in a new
process. A process that has not begun its first case within START_S (`not started`: the card held by an earlier process), or
one killed at its timeout that cannot be reaped (REAP_S: a CUDA process whose kernel wedged the card, `unkillable`), starts
no other: every case left is written `skipped`, and the run ends with its summary. Past the deadline the cases left are
written `skipped`. NOTHING IS DROPPED AND NOTHING JUDGED: the probe's lines are observations, and a case the runner lost is a
line saying how (`how`). `DIR/diagnostics.json` sums up what the run did: the card, the commit, the lock, each case's file
and how it was lost where it was, the cases no line names, the processes that failed after their last line
(`process_failures`). The run exits 0 with its summary (no manifest: a summary that says so); the device action ends when
every process of its sandbox has, so a process the driver holds still fails it at its timeout
(docs/specs/probes/diagnostics.md#the-session).

THE TABLES (`--read`, the directories in any order), THE READER'S JUDGMENT: a case's line the full run's over the pass's, but
never a lost line (`how`, no series: skipped, not run, crashed) over an observation: the pass's kept, the full run's loss
named beside it; every
line judged (`judged`: valid, and its flags: a check that did not hold, the
waits that gave up, a throttled clock, a light load, how the runner lost it); group 1's cycles a step by width, depth and
placement with R = 2 c(halves) / c(full) at the same N and the samples' spread, M128's two chains and Full 8 columns wider
beside it, and the issuer's floor X (the least of the M64 N8 one- and two-chain steps' cycles a step at the depth: the issue's
own cost), a thread's issue and then the warp's, every number of valid full-run lines alone (`_cycles`: never of an invalid
line, the pass's quick one or a throttled one, whose cell is `-` and why, MARKS; R only where both its lines are taken); then
every case's series (its median, spread and unit), its validity,
checks and flags, and THE READER'S FLAGS: `issue-bound` (a step's cycles below 1.5 X, the floor's own cases exempt; R where
2 X / c(full) passes 0.8: the ratio is the issuer's, not the tensor pipe's), `unsaturated` (a deeper commit group of the same shape at least 5% faster per
step, or the deepest still 5% faster than the one before it) and group 5's clock (L2 and HBM work counted in SM cycles at the
lock), the first two of the taken lines alone.

THE PROFILED PASS (`profile`, docs/specs/probes/diagnostics.md#the-profiled-pass): a named set of cases (`--cases`), each in a
run of the run layer of its own (`warpline run --profile SPEC -o DIR/<case> -- <probe> --diagnose DIR/<case>/case.jsonl COMMIT
--profiled CASE`: the case's warm-up, then one launch inside the profiler's region, its checks whole), so a case the profiler
or the card loses costs that case alone, as a process of the other phases does (its line `how`), and none starts after one that
did not start or could not be reaped; the profiler is the one `--ncu-home` holds (`CUDA_HOME` of the run). The summary is
`DIR/diagnostics.json` (phase `profile`). THE COUNTERS (`--read-profile DIR`, `read_profile`): each case's line judged as the
tables judge it, then from its run's exports (warpline's readers, `warpline.checker.ncu`): the launch's counters (the L2's
sectors from L1TEX by operation and its hit rate, L1's hit rate, DRAM bytes read and written, shared wavefronts, the cycles),
the scheduler's (active, eligible and issued warps a scheduler a cycle, the cycles no warp was eligible), the stall samples by
reason over every instruction, and A TRAFFIC PC's row each (an instruction of the traffic: a global access, an asynchronous
copy, a bulk or tensor copy, a reduction): its executed warp instructions, lanes, L1 tag requests and their count a warp
instruction, shared and excess wavefronts, and the theoretical L2 sectors of its global accesses (and their ideal and excess),
beside the observers' (SHFL, LDS) samples by reason. Nothing is judged but the line."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import child_output

TIERS = ("core", "sweep", "optional")
#: a process's timeout: this many seconds, and a few times each of its cases' expected seconds (`seconds` in the manifest)
PROCESS_SLACK_S = 60
#: the seconds a process killed at its timeout is waited for before it is left unreaped (UNKILLABLE): no process starts after it
REAP_S = 30
#: THE SECONDS a probe process has to start its first case (its `case NAME` line): its CUDA start and its table's fill take
#: seconds, so a process past this has not reached the card (one an earlier process wedged, in this action or one before it):
#: it is stopped and no process is started after it
START_S = 120
#: how often a running process's output is read (its `case` lines) and its bounds compared
POLL_S = 0.5
FORMAT = "warpline-diagnostics/1"


def manifest(probe: Path, out: Path) -> dict:
    """The probe's case manifest (`--cases`, which reaches no card), written into `out` and read: its standard input empty, its
    output kept, stopped past START_S."""
    path = out / "cases.json"
    subprocess.run([str(probe), "--cases", str(path)], check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=START_S)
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
    """The line of a case that did not write its own: how it was lost (`how`, what the runner saw)."""
    return {"case": case["case"], "group": case["group"], "tier": case["tier"], "params": case.get("params", {}), "quick": quick,
            "how": how, "checks": [], "series": {}}


#: THE READER'S JUDGMENTS of a line (the probe writes observations alone): a case's clock THROTTLED below this fraction of the
#: lock its process ran under; a launch's cycle counter a LIGHT LOAD below this fraction of the card's clock
#: (docs/specs/probes/clocks.md#light-load)
THROTTLE, UNDERCOUNT = 0.97, 0.8


def _check_held(c) -> bool:
    """A check's observation held: it compared something and nothing differed (a line before observations: its words begin
    `exact`)."""
    if isinstance(c, str):
        return c.startswith("exact")
    return c.get("checked", 0) > 0 and c.get("wrong", 1) == 0


def _check_words(c) -> str:
    if isinstance(c, str):
        return c
    return f"{c.get('wrong')} of {c.get('checked')} {c.get('what')} differ"


def judged(x: dict) -> tuple[bool, list[str]]:
    """A LINE'S VALIDITY AND FLAGS, the reader's: valid where it was run (no `how`, not omitted), every check held, no wait gave
    up and its launches did not stop; flagged with how it was lost, each check that did not hold, the waits that gave up, a
    throttled clock and a light load. A line written before observations states its own `valid` and `flags`, read as they are."""
    if "valid" in x:
        return bool(x["valid"]), list(x.get("flags", []))
    flags = []
    if x.get("how"):
        flags.append(x["how"])
    if "omitted" in x:
        flags.append("omitted")
    bad = [c for c in x.get("checks", []) if not _check_held(c)]
    flags += [f"check failed: {_check_words(c)}" for c in bad]
    if x.get("waits_gave_up"):
        flags.append(f"{x['waits_gave_up']} waits gave up" + ("; its launches stopped" if x.get("stopped") else ""))
    clock = x.get("clock") or {}
    card, lock = clock.get("card_mhz") or 0, clock.get("locked_mhz") or 0
    if lock and card and card < THROTTLE * lock:
        flags.append(f"throttled: the card ran at {card:.0f} MHz under a lock of {lock}")
    if card and any(g and g < UNDERCOUNT * card / 1000 for g in clock.get("counter_ghz") or []):
        flags.append(f"light load: the cycle counter read below {UNDERCOUNT} of the card's clock (its cycles are the card's)")
    ran = not x.get("how") and "omitted" not in x and bool(x.get("checks"))
    return ran and not bad and not x.get("waits_gave_up") and not x.get("stopped"), flags


class Halt(Exception):
    """A probe process after which no process is started (`why`): it did not start its first case within START_S, or it was
    killed at its timeout and was still alive REAP_S later; `how` how it ended."""

    def __init__(self, why: str, how: str):
        super().__init__(f"{why}: {how}")
        self.why, self.how = why, how


def _process(args: list[str], budget: float) -> tuple[str | None, str, str | None]:
    """One probe process, its standard input empty and its output to a file (never a pipe a dead child could hold, never the
    action's own streams; read by `child_output.Lines`), stopped past `budget` seconds, or where it has not started its first
    case (its `case` line) START_S after it began: how it ended (None: exit 0), its output's tail, and why no process may be
    started after it (None: one may): it did not start, or it was killed and could not be reaped within REAP_S."""
    with tempfile.TemporaryFile("w+b") as out:
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        output = child_output.Lines(out, echo=None)
        t0, started, how, halt = time.monotonic(), False, None, None
        while True:
            try:
                code = proc.wait(timeout=POLL_S)
            except subprocess.TimeoutExpired:
                code = None
            started = any(line.startswith("case ") for line in output.read(code is not None)) or started
            if code is not None:
                how = None if code == 0 else f"crashed: the process exited {code}"
                break
            now = time.monotonic() - t0
            if now >= budget:
                how = f"timed out: the process passed {budget:.0f} s"
            elif not started and now >= START_S:
                how = f"not started: the process began no case within {START_S} s and was stopped"
                halt = f"a probe process did not start its first case within {START_S} s (the card held)"
            else:
                continue
            proc.kill()
            try:
                proc.wait(timeout=REAP_S)
            except subprocess.TimeoutExpired:
                how += f"; unkillable: still alive {REAP_S} s after it was killed (the card wedged)"
                halt = "a probe process could not be reaped (the card wedged)"
            break
        return how, output.tail(), halt


def run_cases(probe: Path, path: Path, cases: list[dict], commit: str, quick: bool, deadline: float, log,
              failures: list[dict] | None = None) -> None:
    """THE CASES `cases` in their order, appended to `path` by the probe, a process at a time: a process that dies or passes
    its timeout costs the case it was running (written lost) and the rest run in the next; past `deadline` the rest are written
    skipped; a process that fails after its last case's line is appended to `failures` (no case to blame). A process after
    which none may start (`_process`: it did not start, or it cannot be reaped) costs its case, the rest are written skipped,
    and `Halt` is raised."""
    failures = [] if failures is None else failures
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
        how, tail, halt = _process(args, budget)
        written = {x["case"] for x in lines(path)} - before
        todo = [c for c in todo if c["case"] not in written]
        if how is None:
            if todo:
                how = "crashed: the process ended without its line"
            else:
                return
        elif not todo:
            #: every line written, then the process failed (an error at its context's end): no case to blame, the run's own
            failures.append({"cases": [c["case"] for c in cases], "how": how, "output": tail[-800:]})
            log(f"diagnose: {how} after its last line\n{tail}")
            return
        log(f"diagnose: {how}\n{tail}")
        if todo:
            with path.open("a") as f:
                f.write(json.dumps({**lost(todo[0], how, quick), "output": tail[-800:]}) + "\n")
            todo = todo[1:]
        if halt:
            with path.open("a") as f:
                for c in todo:
                    f.write(json.dumps(lost(c, f"skipped: {halt}, so none was started after it", quick)) + "\n")
            raise Halt(halt, how)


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
    """The cases the correctness pass lost to a crash or a timeout, with how: its lost lines' `how` (`run_cases`), and a line
    before observations' `flags`."""
    out = {}
    if checked:
        for p in sorted(checked.glob("check-*.jsonl")):
            for x in lines(p):
                for f in [x.get("how") or "", *x.get("flags", [])]:
                    if f.startswith(("crashed", "timed out")):
                        out[x["case"]] = f
                        break
    return out


def summary(out: Path, doc: dict, phase: str, commit: str, failures: list[dict], stopped: str | None = None,
            groups: list[int] | None = None) -> dict:
    """THE SUMMARY of a directory's case files, what the run did: every case's file and how it was lost where it was (`how`, the
    runner's), the cases no line names (`missing`), the processes that failed after their last line (`process_failures`) and
    why the runner stopped where it did (`stopped`); the lines' validity is the reader's (`judged`)."""
    states, card, lock = {}, None, None
    for p in sorted(out.glob("*.jsonl")):
        for x in lines(p):
            states[x["case"]] = {"file": p.name, **({"how": x["how"]} if x.get("how") else {})}
            lock = (x.get("clock") or {}).get("locked_mhz", lock)
            card = x.get("device", card)
    missing = [c["case"] for c in doc.get("cases", []) if c["case"] not in states]
    return {"format": FORMAT, "phase": phase, "program": doc.get("program"), "commit": commit, "card": card,
            "locked_mhz": int(os.environ.get("FSLA_GPU_CLOCK_MHZ", "0") or 0) or lock, "cases": len(doc.get("cases", [])),
            "written": len(states), "missing": missing, "process_failures": failures, **({"groups": groups} if groups else {}),
            **({"unknown_cases": doc["unknown_cases"]} if doc.get("unknown_cases") else {}),
            **({"stopped": stopped} if stopped else {}), "states": states}


def run(probe: Path, out: Path, commit: str, phase: str, checked: Path | None, deadline_s: float, groups: list[int] | None = None,
        only: list[str] | None = None) -> int:
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "diagnose.log"

    def log(text: str) -> None:
        with log_path.open("a") as f:
            f.write(text.rstrip() + "\n")
        print(text, flush=True)

    failures: list[dict] = []
    try:
        doc = manifest(probe, out)
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError) as e:
        #: no manifest, no case: the summary says so and the run still ends (the box's next actions run behind it)
        log(f"diagnose: no case manifest from {probe}: {e}")
        (out / "diagnostics.json").write_text(json.dumps(summary(out, {}, phase, commit, failures, f"no case manifest: {e}", groups),
                                                         indent=1) + "\n")
        return 0
    if groups:
        doc = {**doc, "cases": [c for c in doc["cases"] if c["group"] in groups]}
    if only:
        #: a session of named cases alone (`--cases`: a lock of its own for a few cases); a name the manifest lacks is no case of the run, and the summary names it
        known = {c["case"] for c in doc["cases"]}
        doc = {**doc, "cases": [c for c in doc["cases"] if c["case"] in only], "unknown_cases": [n for n in only if n not in known]}
    deadline = started + deadline_s
    gone = crashed_in(checked)
    stopped, why = None, None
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
                if stopped:
                    with path.open("a") as f:
                        for c in chunk:
                            f.write(json.dumps(lost(c, f"skipped: {why}, so none was started after it", phase == "check")) + "\n")
                    continue
                try:
                    run_cases(probe, path, chunk, commit, phase == "check", deadline, log, failures)
                except Halt as e:
                    why, stopped = e.why, f"{e.why}: {e.how}; no process was started after it"
                    log(f"diagnose: {stopped}")
    except Exception as e:  # the cases written stand, and the summary is written
        stopped = f"the runner stopped: {e!r}"
        log(f"diagnose: {stopped}")
    (out / "diagnostics.json").write_text(json.dumps(summary(out, doc, phase, commit, failures, stopped, groups), indent=1) + "\n")
    log(f"diagnose: {phase} done in {time.monotonic() - started:.0f} s")
    return 0


# ---- the profiled pass

#: a profiled case's process: its seconds at most (the profiler replays the launch once a pass of its metrics, and a kernel
#: replay saves and restores the memory the launch writes)
PROFILE_S = 600


def run_profile(probe: Path, out: Path, commit: str, cases: list[str], warpline: Path, ncu_home: Path, specs: list[str],
                deadline_s: float) -> int:
    """THE PROFILED PASS: each case a run of the run layer of its own (`warpline run --profile SPEC... -o OUT/<case> -- <probe>
    --diagnose OUT/<case>/case.jsonl COMMIT --profiled CASE`), in order; a run that fails (its process, the profiler, the card)
    costs its case (`how`), one that did not start or could not be reaped starts no other; the summary `diagnostics.json`."""
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "diagnose.log"

    def log(text: str) -> None:
        with log_path.open("a") as f:
            f.write(text.rstrip() + "\n")
        print(text, flush=True)

    os.environ["CUDA_HOME"] = str(ncu_home)
    states: dict[str, dict] = {}
    stopped = None
    for case in cases:
        left = deadline_s - (time.monotonic() - started)
        if stopped or left <= 0:
            states[case] = {"how": "skipped: " + (stopped or "the session's deadline passed")}
            continue
        run_dir = out / case
        args = [str(warpline), "run", *[a for spec in specs for a in ("--profile", spec)], "-o", str(run_dir), "--", str(probe),
                "--diagnose", str(run_dir / "case.jsonl"), commit, "--profiled", case]
        log(f"diagnose: profiling {case}")
        how, tail, halt = _process(args, min(left, PROFILE_S))
        line = lines(run_dir / "case.jsonl")
        if how is None and not line:
            how = "crashed: the run wrote no line of its case"
        states[case] = {"dir": case, **({"how": how, "output": tail[-800:]} if how else {})}
        if how:
            log(f"diagnose: {case}: {how}\n{tail}")
        if halt:
            stopped = f"{halt}, so none was started after it"
    summary = {"format": FORMAT, "phase": "profile", "program": str(probe.name), "commit": commit, "card": None,
               "locked_mhz": int(os.environ.get("FSLA_GPU_CLOCK_MHZ", "0") or 0) or None, "cases": len(cases),
               "written": sum(1 for v in states.values() if "how" not in v), "missing": [], "process_failures": [],
               "profile": specs, **({"stopped": stopped} if stopped else {}), "states": states}
    for v in states.values():
        x = lines(out / v.get("dir", "") / "case.jsonl") if v.get("dir") else []
        if x:
            summary["card"] = x[-1].get("device")
            summary["locked_mhz"] = summary["locked_mhz"] or (x[-1].get("clock") or {}).get("locked_mhz")
            break
    (out / "diagnostics.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(f"diagnose: profile done in {time.monotonic() - started:.0f} s")
    return 0


#: THE PROFILED PASS'S LAUNCH COUNTERS (`--metrics`, the details page's names as collected) and the words a reading prints
LAUNCH_METRICS = (
    ("sm__cycles_elapsed.avg", "SM cycles"),
    ("lts__t_sectors_srcunit_tex.sum", "L2 sectors from L1TEX"),
    ("lts__t_sectors_srcunit_tex_op_read.sum", "of them reads"),
    ("lts__t_sectors_srcunit_tex_op_write.sum", "writes"),
    ("lts__t_sectors_srcunit_tex_op_red.sum", "reductions"),
    ("lts__t_sector_hit_rate.pct", "L2 hit %"),
    ("l1tex__t_sector_hit_rate.pct", "L1 hit %"),
    ("dram__bytes_read.sum", "DRAM bytes read"),
    ("dram__bytes_write.sum", "DRAM bytes written"),
    ("l1tex__data_pipe_lsu_wavefronts_mem_shared.sum", "shared wavefronts"),
)
SCHEDULER_METRICS = (
    ("smsp__warps_active.avg.per_cycle_active", "active warps"),
    ("smsp__warps_eligible.avg.per_cycle_active", "eligible warps"),
    ("smsp__issue_active.avg.per_cycle_active", "issued"),
    ("smsp__issue_inst0.avg.pct_of_peak_sustained_active", "no eligible %"),
)
#: an instruction of the traffic (its opcode's base), and an observer's
TRAFFIC_OPS = ("LDGSTS", "LDG", "STG", "RED", "REDG", "ATOMG", "UTMALDG", "UTMASTG", "UTMAREDG", "UBLKCP", "UBLKRED", "UBLKPF")
OBSERVER_OPS = ("SHFL", "LDS")


def _base(source: str) -> str:
    words = [w for w in source.split() if not w.startswith("@")]
    return words[0].split(".")[0] if words else ""


def _n(v) -> str:
    return "-" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))


def read_profile(dirs: list[Path]) -> str:
    """THE PROFILED PASS'S COUNTERS of its directories: each case's line judged (`judged`), its launch's and the scheduler's
    counters, its stall samples by reason, its traffic PCs and its observers' (warpline's readers of the profiler's exports)."""
    from warpline.checker import ncu
    from warpline.checker.readers import ReaderError

    out = ["THE PROFILED PASS: a case's one profiled launch (counters, not timing); a traffic PC's row: executed warp instructions,",
           "lanes (threads predicated on), L1 tag requests (a warp instruction), shared wavefronts (excess), the theoretical L2 sectors",
           "of its global accesses (ideal, excess), its stall samples; the launch's measured L2 sectors and DRAM bytes beside", ""]
    for d in dirs:
        summary = {}
        if (d / "diagnostics.json").exists():
            summary = json.loads((d / "diagnostics.json").read_text())
        out.append(f"{d.name}: {summary.get('phase', '?')} pass, profile {summary.get('profile')}")
        for case, state in sorted((summary.get("states") or {}).items()):
            run = d / state.get("dir", case)
            line = lines(run / "case.jsonl")
            x = line[-1] if line else None
            if x is None:
                out.append(f"{case}: LOST ({state.get('how', 'no line')})")
                continue
            ok, flags = judged(x)
            out.append(f"{case}: {'valid' if ok else 'INVALID'}{'; FLAGS: ' + ' | '.join(flags) if flags else ''}"
                       f"{'; ' + state['how'] if state.get('how') else ''}")
            try:
                details = (run / "details.csv").read_text()
                values = ncu.details_values(details)
                metrics = values[0][2] if values else {}
                source = ncu.source_rows((run / "source.0.csv").read_text())
            except (OSError, ReaderError) as e:
                out.append(f"  no counters: {e}")
                continue
            out.append(f"  kernel {source.kernel}")
            out.append("  launch: " + "; ".join(f"{w} {_n(metrics.get(m))}" for m, w in LAUNCH_METRICS))
            out.append("  scheduler (a scheduler a cycle): " + "; ".join(f"{w} {_n(metrics.get(m))}" for m, w in SCHEDULER_METRICS))
            total: dict[str, int] = {}
            samples = 0
            for r in source.rows:
                samples += r.samples
                for k, v in r.stalls.items():
                    total[k] = total.get(k, 0) + v
            ranked = sorted(total.items(), key=lambda kv: -kv[1])
            out.append(f"  stall samples: {samples} in all; " + ", ".join(f"{k} {v} ({100 * v / max(samples, 1):.1f}%)" for k, v in ranked))
            out.append(f"  {'traffic PC':<38} {'executed':>10} {'lanes':>11} {'tag req':>10} {'tag/instr':>9} {'shared wf':>10} "
                       f"{'excess':>8} {'L2 th.':>10} {'ideal':>10} {'excess':>8} {'samples':>8}")
            for r in source.rows:
                if _base(r.source) in TRAFFIC_OPS and r.executed:
                    out.append(f"  {hex(r.address)[-6:] + ' ' + r.opcode:<38} {r.executed:>10} {r.lanes:>11} {_n(r.tag_requests):>10} "
                               f"{_n(r.tag_requests / r.executed if r.tag_requests is not None else None):>9} {r.wavefronts:>10} "
                               f"{r.excess:>8} {_n(r.global_sectors):>10} {_n(r.global_ideal):>10} {_n(r.global_excess):>8} {r.samples:>8}")
            for r in source.rows:
                if _base(r.source) in OBSERVER_OPS and r.executed:
                    top = ", ".join(f"{k} {v}" for k, v in sorted(r.stalls.items(), key=lambda kv: -kv[1])[:4])
                    out.append(f"  observer {hex(r.address)[-6:]} {r.opcode}: executed {r.executed}, samples {r.samples}: {top}")
        out.append("")
    return "\n".join(out)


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


#: WHY A LINE'S CYCLES ARE NOT THE TABLES' (a cell's mark, its legend): the tables, R, the issuer's floor and the reader's flags
#: take cycles from valid full-run lines alone, never from a line the reader judged invalid (lost, a check that did not hold, a
#: wait that gave up, its launches stopped), the pass's (`quick`: its work cut short) or a throttled clock's
MARKS = {"invalid": "i", "quick": "q", "throttled": "t"}


def _not_taken(x: dict | None) -> str | None:
    """Why a line's cycles are not taken (a key of MARKS), None where they are or there is no line."""
    if x is None:
        return None
    ok, flags = judged(x)
    if not ok:
        return "invalid"
    if x.get("quick"):
        return "quick"
    if any(f.startswith("throttled") for f in flags):
        return "throttled"
    return None


def _cycles(x: dict | None) -> list:
    """A line's cycles a step where they are taken (`_not_taken`), none of any other line."""
    return [] if _not_taken(x) else ((x or {}).get("series", {}).get("cycles_per_step") or {}).get("samples", [])


def _cell(x: dict | None) -> str:
    """A table's cell of a line: its median cycles a step, or `-` and the mark of why they are not taken (MARKS)."""
    why = _not_taken(x)
    return f"-{MARKS[why]}" if why else _fmt(_median(_cycles(x)))


def _depthless(case: str) -> tuple[str, int] | None:
    """A sequence case's identifier without its depth (`g1.m64.fixed.n72.d8` -> (`g1.m64.fixed.n72`, 8))."""
    head, _, tail = case.rpartition(".d")
    return (head, int(tail)) if head and tail.isdigit() else None


#: the issuer's floor cases at a depth (M64 N8, one chain and two): a row's own floor is never flagged against itself
FLOORS = {"thread": ("g1.m64.fixed.n8.d", "g1.m64.halves.n8.d"), "warp": ("g1.warp.m64.fixed.n8.d", "g1.warp.m64.halves.n8.d")}


def floors_of(by: dict[str, dict]) -> dict[tuple[str, int], float]:
    """THE ISSUER'S FLOOR X of each issue and depth: the least median cycles a step of its M64 N8 cases (Fixed, one chain, and
    Halves, two: the issue's own cost, not one chain's accumulate latency), of their valid full-run lines alone (`_cycles`)."""
    floors: dict[tuple[str, int], float] = {}
    for issue, prefixes in FLOORS.items():
        for prefix in prefixes:
            for k, x in by.items():
                tail = k[len(prefix):]
                if k.startswith(prefix) and tail.isdigit() and _median(_cycles(x)):
                    key = (issue, int(tail))
                    floors[key] = min(floors.get(key, float("inf")), _median(_cycles(x)))
    return floors


def flags_of(by: dict[str, dict]) -> dict[str, list[str]]:
    """THE READER'S FLAGS of every case: issue-bound (near its issue's floor at its depth; the floor's own cases exempt),
    unsaturated (a deeper commit group of the same shape faster a step, or the deepest still falling), group 5's clock; the
    first two of valid full-run lines alone (`_cycles`): a line whose cycles are not taken is neither flagged nor compared."""
    out: dict[str, list[str]] = {k: [] for k in by}
    floors = floors_of(by)
    exempt = tuple(p for ps in FLOORS.values() for p in ps)
    shapes: dict[str, dict[int, float]] = {}
    for k, x in by.items():
        c = _median(_cycles(x))
        dl = _depthless(k)
        if c is None or dl is None:
            continue
        shapes.setdefault(dl[0], {})[dl[1]] = c
        floor = floors.get(("warp" if k.startswith("g1.warp.") else "thread", dl[1]))
        if floor and not k.startswith(exempt) and c < ISSUE_NEAR * floor:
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
    """Group 1's comparison of one issue (`prefix` its cases' head): per N and depth the placements, Full at the same N, M128's
    two chains (Columns at M128) and Full 8 columns wider, R at the same N and its spread, the issuer's floor X (the least of its
    M64 N8 one- and two-chain cases) and its share of R (2 X / c(full)): every number of valid full-run lines alone (`_cycles`),
    a cell of any other line `-` and why (MARKS), R and its spread only where Halves and Full both are taken."""
    out = [f"{'N':>4} {'depth':>5} {'fixed':>9} {'columns':>9} {'halves':>9} {'full':>9} {'full 2ch':>9} {'full N+8':>9} {'R':>6} "
           f"{'R spread':>8} {'X':>7} {'2X/full':>7} {'clock MHz':>9}"]
    floors = floors_of(by)
    rows = sorted({(x["params"].get("n"), x["params"].get("depth")) for k, x in by.items()
                   if k.startswith(prefix + "m64.") and x.get("params", {}).get("n") not in (None, 8)})
    for n, depth in rows:
        def line(mode: str, m: int = 64, width: int = n) -> dict | None:
            return by.get(f"{prefix}m{m}.{mode}.n{width}.d{depth}")
        hx, fx = line("halves"), line("full", 128)
        halves, full = _cycles(hx), _cycles(fx)
        floor = floors.get((issue, depth))
        r = [2 * h / f for h, f in zip(halves, full) if isinstance(h, (int, float)) and isinstance(f, (int, float)) and f]
        #: R where Halves and Full are both taken, else `-` and why each is not (Halves's mark, then Full's)
        why = "".join(dict.fromkeys(MARKS[w] for w in (_not_taken(hx), _not_taken(fx)) if w))
        share = 2 * floor / _median(full) if floor and _median(full) else None
        clock = (hx or {}).get("clock", {}).get("card_mhz")
        out.append(f"{n:>4} {depth:>5} {_cell(line('fixed')):>9} {_cell(line('columns')):>9} {_cell(hx):>9} {_cell(fx):>9} "
                   f"{_cell(line('columns', 128)):>9} {_cell(line('full', 128, n + 8)):>9} "
                   f"{'-' + why if why else _fmt(_median(r), 3):>6} {'-' + why if why else _fmt(_spread(r), 2):>8} "
                   f"{_fmt(floor):>7} {_fmt(share, 2):>7} {_fmt(clock, 5):>9}"
                   + (f"  R ISSUE-BOUND ({issue}'s floor share {share:.2f} > {R_ISSUE})" if share and share > R_ISSUE else ""))
    return out


def _observed(x: dict) -> bool:
    """A line that observed its case: no runner's loss (`how`), or a series beside it."""
    return not x.get("how") or bool(x.get("series"))


def _kept(had: dict, x: dict) -> dict:
    """OF TWO LINES OF ONE CASE, the one the reader keeps, whichever order they are read in: an observation over a lost line
    (`how`, no series), a full run's loss named beside the pass's observation (`later`); else the full run's over the pass's."""
    if _observed(had) != _observed(x):
        seen, other = (had, x) if _observed(had) else (x, had)
        return {**seen, "later": other["how"]} if seen.get("quick") and not other.get("quick") else seen
    return had if not had.get("quick") and x.get("quick") else x


def read(dirs: list[Path]) -> str:
    """THE TABLES of the directories' case lines, in any order (`_kept`: the full run's over the pass's where a case has both,
    but a lost line, `how` and no series, never over an observation: the pass's is kept, the full run's loss named beside it as
    `later`), every line judged (`judged`), and the processes that failed after their last line (each directory's summary)."""
    by: dict[str, dict] = {}
    failures = []
    for d in dirs:
        for p in sorted(d.glob("*.jsonl")):
            for x in lines(p):
                had = by.get(x["case"])
                by[x["case"]] = x if had is None else _kept(had, x)
        summary_path = d / "diagnostics.json"
        if summary_path.exists():
            failures += json.loads(summary_path.read_text()).get("process_failures") or []
    out = ["GROUP 1: cycles a step (median of the samples, spread = (max - min) / median); R = 2 c(halves) / c(full), both at N;",
           "full 2ch: M128 two D tiles alternating (Full's two-chain control); X the issuer's floor (the least of M64 N8 fixed and",
           "halves at the depth); 2X/full its share of R. Every number is of valid full-run lines alone: a cell of a line whose",
           "cycles are not taken is - and why (" + ", ".join(f"{m} {w}" for w, m in MARKS.items()) + "), R only where halves and",
           "full both are taken; every line is listed below", "", "ONE THREAD'S ISSUE"]
    out += _table(by, "g1.", "thread")
    if any(k.startswith("g1.warp.") for k in by):
        out += ["", "THE WARP'S ISSUE (warp 0 whole, elect.sync once)"] + _table(by, "g1.warp.", "warp")
    reader = flags_of(by)
    out += ["", "EVERY CASE: series median (spread) unit; valid; checks; flags; READER: the reader's flags", ""]
    for name in sorted(by, key=lambda k: (by[k].get("group", 9), k)):
        x = by[name]
        ok, flags = judged(x)
        series = "; ".join(f"{k} {_fmt(_median(s.get('samples', [])))} ({_fmt(_spread(s.get('samples', [])), 2)}) {s.get('unit', '')}"
                           for k, s in x.get("series", {}).items())
        checks = [_check_words(c) for c in x.get("checks", [])]
        out.append(f"{name}: {'valid' if ok else 'INVALID'}{' (quick)' if x.get('quick') else ''}"
                   f"{'; ' + series if series else ''}{'; checks: ' + ' | '.join(checks) if checks else ''}"
                   f"{'; FLAGS: ' + ' | '.join(flags) if flags else ''}"
                   f"{'; THE FULL RUN LOST IT: ' + x['later'] if x.get('later') else ''}"
                   f"{'; READER: ' + ' | '.join(reader[name]) if reader.get(name) else ''}")
    for f in failures:
        out.append(f"PROCESS FAILED after its last line ({', '.join(f.get('cases', [])[:3])}{', ...' if len(f.get('cases', [])) > 3 else ''}): "
                   f"{f.get('how')}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="diagnose", description=__doc__.split("\n\n")[0])
    ap.add_argument("--probe-bin", type=Path, help="the card's architecture's probe program")
    ap.add_argument("--out", type=Path, help="the directory the case files and the summary are written to")
    ap.add_argument("--commit", default="", help="the probe's commit (the device action's)")
    ap.add_argument("--phase", choices=("check", "full", "profile"), default="full")
    ap.add_argument("--cases", nargs="+", help="the profiled pass's cases, in order; with the pass or the run, those cases alone")
    ap.add_argument("--warpline", type=Path, help="the run layer's runner (`warpline`), the profiled pass's")
    ap.add_argument("--ncu-home", type=Path, help="the directory of the profiler's `ncu` (the run's CUDA_HOME)")
    ap.add_argument("--profile-spec", action="append", default=[], help="a `warpline run --profile` spec; repeat to add")
    ap.add_argument("--read-profile", nargs="+", type=Path, help="print a profiled pass's counters, run nothing")
    ap.add_argument("--checked", type=Path, help="the correctness pass's directory (the full run's)")
    ap.add_argument("--deadline-s", type=float, default=3300, help="the seconds the cases get before the rest are skipped")
    ap.add_argument("--groups", nargs="+", type=int, help="the manifest's cases of these groups alone (default: every group)")
    ap.add_argument("--read", nargs="+", type=Path, help="print the tables of result directories, run nothing")
    a = ap.parse_args(argv)
    here = Path(os.environ.get("BUILD_WORKING_DIRECTORY", "."))
    if a.read:
        print(read([here / d for d in a.read]))
        return 0
    if a.read_profile:
        print(read_profile([here / d for d in a.read_profile]))
        return 0
    if not a.probe_bin or not a.out or not a.commit:
        raise SystemExit("diagnose: give --probe-bin, --out and --commit (or --read)")
    probe = a.probe_bin if a.probe_bin.exists() else here / a.probe_bin
    if a.phase == "profile":
        if not a.cases or not a.warpline or not a.ncu_home or not a.profile_spec:
            raise SystemExit("diagnose: the profiled pass takes --cases, --warpline, --ncu-home and --profile-spec")
        return run_profile(probe.resolve(), a.out, a.commit, a.cases, a.warpline.resolve(), a.ncu_home.resolve(), a.profile_spec,
                           a.deadline_s)
    return run(probe.resolve(), a.out, a.commit, a.phase, a.checked, a.deadline_s, a.groups, a.cases)


if __name__ == "__main__":
    sys.exit(main())
