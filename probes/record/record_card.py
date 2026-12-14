"""RECORD A CARD'S FACTS (docs/specs/facts/hardware-facts.md#a-card, docs/specs/floor/floor.md#the-probes): its architecture's probe program run on the card,
its table written into the card's facts file (`warpline/facts/cards/<device>.json`) as the card's `rates`, the card facts the
probe measured (`sm_count`, `l2_bytes`: a runtime attribute each) as the card's own, each `measured_by` the probe at its
commit, and the architecture facts it measured held to its architecture's file (a card that differs is refused). The card's
file names the card and its architecture before its first recording (docs/specs/facts/hardware-facts.md#a-card); a card with no file is refused.
THE PROBE RECORDS, THE WRITER JUDGES (docs/specs/floor/floor.md#the-probes): a probe's table (`warpline-observations/1`) holds
observations alone, and the writer judges them (`judged`): each count's clock settled, the count taken, the plateau, and
whether each row, cost and measure is VALID (every check compared something and nothing differed, no wait gave up, its sweep
reached its plateau or rose to its resource's limit); an invalid one is refused, named with why (`invalid`): the hardware's
peak may be above it, so a kernel could beat a floor priced at it. The card is written from the rest (`refused`): a row
refused at one lock is refused at every lock, and each refused row, cost and measure is listed. A recording of a probe before
observations (the H100's) states its verdicts itself and is read as it is.

A RECORDING ALWAYS ENDS WITH ITS TABLE (`probe_table`), within its deadline (`--deadline-s`, the device action's): the program
writes its table after each measure; a fact is bounded in time, one bound across every process that runs it (FACT_MIN_S, and
past it the time the facts after it are kept); a run that dies (a CUDA error, a signal), passes a fact's bound or the deadline
keeps every measure it finished, loses the measure it was on, and the fact runs on from the measure after it while its bound
holds, then each fact after it, a process each under the time left; the tables joined and the measures and facts not
finished listed (`lost`), so a fault or a hang costs its measure, never the fact's other measures nor the lock's recording. A
process that has not started its first fact within START_S, or a killed one that cannot be reaped (REAP_S), starts no other,
its facts left written lost. A probe process's standard input is empty and its output a file read at the recording's own
offset (`child_output`). The recording judges nothing and exits 0; the device action ends when every process of its
sandbox has, so a process the driver holds still fails it at its timeout (docs/specs/probes/diagnostics.md#the-session).

THE MEASURES (`hbm.scatter`, `l2.atomic`: facts no floor prices yet) are the card's `measures`, each its key, its SMs and its rate
(`KEEP`); the DRAM bytes a scattered read moved, which no probe program reads of itself, are the profiler's: `--ncu NCU` runs
the probe again under `ncu` with `WARPLINE_PROBE_COUNTERS=1` (`dram_per_read`, `with_counters`) and writes each
`hbm.scatter` measure's `dram_bytes_per_read` into the recording, from which `merged` takes it whatever lock it was run at.

THE CARD RECORDS FACTS ONLY (docs/specs/facts/hardware-facts.md#a-card): a row is its stream and key, its SMs and its rate, or its points, each
just `{"clock_ghz", "rate"}`; a cost its name, key and cycles; one provenance line (the table's `source`, and its `about`:
the probe's file and commit, the locks). How a fact was measured (its runs, its sweep and plateau, the count in flight, the
lock asked, the probe's words and its check) stays in the recordings (`rates.json`).

THE CLOCK'S POINTS (`merged`): the card's probe is recorded at several locked SM clocks (the H100's: 8, 900 to 1980 MHz,
`//probes/record:h100`), and a clock-dependent fact is a LIST OF POINTS (docs/specs/facts/hardware-facts.md#the-rates): each row of the card
holds one point a recording, its count that did the most work in time at its lock (`_in_time`): the SM clock that
count's launch actually ran at (`clock_ghz`: a card under load may throttle below its lock) and its rate there in the
stream's native unit; a fact that does not move with the clock (every point's rate equal) is its value, a `rate`. The
card's costs and facts are the highest lock's recording's. The floor reads no lock: the clock a point ran at is the one it
prices by (`locked_mhz` stays in the recording).

    bazel build --gpu_work //probes/record:h100 --define=probe_commit=$(git rev-parse HEAD)   # the H100 at 8 locked clocks
    bazel run //probes/record:card -- --from .bazel/bin/probes/record/h100_*       # their points into the checkout's card
    bazel run //probes/record:card -- --probe-bin probes/sm90a.bin   # on a machine with the card: one clock, at once

`--out DIR` runs the probe alone into `DIR/rates.json` (what the device action runs: the clock level its action locked,
`FSLA_GPU_CLOCK_MHZ`, written as the table's `locked_mhz`; below the highest lock `--clocked-only`, the facts the clock moves:
the clocked streams, costs and measures, `clocked_facts`, a clocked cost or measure a card's points at every lock; `--facts`,
named facts alone: a fact recorded again at a lock, beside the lock's every-fact table); `--from DIR...` writes recordings'
tables into the checkout's card, each fact held to its table's probe commit (`by_fact`: the files that measure it unchanged
since, `measuring_files`), a fact recorded again at a lock taken from its own table."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import child_output
from warpline import facts


#: THE PROBE'S OWN FILES: what measures (the primitives, the descriptors and their build), not this writer
PROBE_FILES = ("probes/common", "probes/sm100a.cu", "probes/sm90a.cu", "probes/sm80.cu", "probes/BUILD.bazel")
#: THE PROGRAM'S SHARED FILES: every fact's measurement runs through them beside its own primitives' headers (`measuring_files`):
#: the program (its main, the facts' order, the table's writer) and the probes' build
PROGRAM_FILES = ("probes/common/program.cuh", "probes/BUILD.bazel")


def probe_commit(checkout: Path) -> str:
    """The probe's commit: the checkout's HEAD, `-dirty` where the probe's own files (`PROBE_FILES`) differ from it."""
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(checkout), "status", "--porcelain", "--", *PROBE_FILES], check=True,
                           capture_output=True, text=True)
    return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def _code(text: str) -> str:
    """C++ source with its comments removed (string literals kept, whatever they hold)."""
    return re.sub(r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*.*?\*/', lambda m: m.group(1) or " ", text, flags=re.S)


def answers(text: str) -> dict[str, str]:
    """THE DESCRIPTOR'S ANSWERS: each fact's entry of its `Answer` table (`constexpr Answer k...[] = {...}`, probes/common/
    descriptor.cuh), the entry's text with comments removed and its whitespace collapsed (a comment or a line break moves no
    answer)."""
    code = _code(text)
    start = re.search(r"constexpr\s+Answer\s+\w+\[\]\s*=\s*\{", code)
    if start is None:
        raise SystemExit("record_card: the descriptor holds no `constexpr Answer k...[] = {...}`")
    out, depth, entry, quoted, i = {}, 1, None, False, start.end()
    while depth and i < len(code):
        c = code[i]
        if quoted:
            if c == "\\":
                i += 1
            elif c == '"':
                quoted = False
        elif c == '"':
            quoted = True
        elif c == "{":
            depth += 1
            if depth == 2:
                entry = i
        elif c == "}":
            if depth == 2 and entry is not None:
                text_of = " ".join(code[entry:i + 1].split())
                out[re.match(r'\{\s*"([^"]+)"', text_of).group(1)] = text_of
            depth -= 1
        i += 1
    return out


def _includes(checkout: Path, files: list[str]) -> set[str]:
    """The files and every file they include (`#include "..."`, beside the including file or under `include/`), as
    checkout-relative paths; a file the checkout lacks is kept, its includes unknown."""
    seen: set[str] = set()
    todo = list(files)
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        path = checkout / f
        if not path.is_file():
            continue
        for inc in re.findall(r'^\s*#\s*include\s+"([^"]+)"', path.read_text(), re.M):
            for base in (Path(f).parent, Path("include")):
                there = os.path.normpath(base / inc)
                if (checkout / there).is_file():
                    todo.append(there)
                    break
    return seen


def measuring_files(checkout: Path, descriptor: str, fact: str) -> tuple[list[str], str]:
    """THE FILES THAT MEASURE A FACT (docs/specs/floor/floor.md#the-probes): the headers of `probes/common/` defining the primitives
    the descriptor answers it by (each `constexpr <type> <primitive>(` its answer calls) and every file they include, and the
    program's shared files (`PROGRAM_FILES`); and the descriptor's answer for it (`answers`), which the descriptor's other
    answers, its diagnostics and its comments do not move. Refused where the descriptor answers no such fact or calls a
    primitive no header defines."""
    entry = answers((checkout / descriptor).read_text()).get(fact)
    if entry is None:
        raise SystemExit(f"record_card: {descriptor} answers no fact {fact}")
    called = set(re.findall(r"\b([A-Za-z_]\w*)\s*(?:<[^()]*?>)?\s*\(", re.sub(r'"(?:\\.|[^"\\])*"', '""', entry)))
    headers = sorted((checkout / "probes" / "common").glob("*.cuh"))
    defined = {}
    for h in headers:
        for name in re.findall(r"\bconstexpr\s+[\w:<>]+\s+([A-Za-z_]\w*)\s*\(", _code(h.read_text())):
            defined.setdefault(name, h.relative_to(checkout).as_posix())
    missing = sorted(called - defined.keys())
    if missing:
        raise SystemExit(f"record_card: {descriptor} answers {fact} by {', '.join(missing)}, which no header of probes/common "
                         f"defines")
    return sorted(_includes(checkout, sorted({defined[n] for n in called})) | set(PROGRAM_FILES)), entry


def _git(checkout: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(checkout), *args], capture_output=True, text=True)


def changed_since(checkout: Path, commit: str, files: list[str]) -> list[str]:
    """The files of `files` the checkout's working tree holds otherwise than `commit` (changed, added, removed, or untracked)."""
    diff = _git(checkout, "diff", "--name-only", commit, "--", *files)
    if diff.returncode:
        raise SystemExit(f"record_card: git diff against {commit} failed: {diff.stderr.strip()}")
    loose = _git(checkout, "ls-files", "--others", "--exclude-standard", "--", *files)
    return sorted({*diff.stdout.split(), *loose.stdout.split()})


def descriptor_at(checkout: Path, commit: str, descriptor: str) -> str | None:
    """The descriptor's text at `commit` (None where the commit has none)."""
    shown = _git(checkout, "show", f"{commit}:{descriptor}")
    return shown.stdout if shown.returncode == 0 else None


def stale(checkout: Path, commit: str, descriptor: str, fact: str, at: dict) -> list[str]:
    """WHAT MOVED A FACT SINCE ITS TABLE (docs/specs/floor/floor.md#the-probes): the files measuring it (`measuring_files`) that
    the checkout holds otherwise than the table's probe commit, and its descriptor's answer where that changed; none where the
    table's probe is the checkout's own (`probe_commit`, a recording just made from it). `at` caches the descriptor's answers by
    commit and each fact's verdict. A commit recorded with uncommitted changes (`-dirty`) moves every fact; one this checkout
    does not hold is refused (fetch it)."""
    if (commit, fact) in at:
        return list(at[(commit, fact)])
    if "own" not in at:
        at["own"] = probe_commit(checkout)
    if commit == at["own"]:
        return []
    if commit.endswith("-dirty"):
        return [f"its probe {commit} had uncommitted changes, which no checkout holds"]
    if not descriptor.startswith("probes/") or not (checkout / descriptor).is_file():
        raise SystemExit(f"record_card: a table of the probe at {commit} names no descriptor of this checkout's probes "
                         f"({descriptor!r}, its `about`'s first word): its facts' files cannot be told")
    if commit not in at:
        if _git(checkout, "cat-file", "-e", f"{commit}^{{commit}}").returncode:
            raise SystemExit(f"record_card: the probe commit {commit} is not in this checkout's history: fetch it")
        text = descriptor_at(checkout, commit, descriptor)
        at[commit] = answers(text) if text is not None else {}
    files, entry = measuring_files(checkout, descriptor, fact)
    moved = list(changed_since(checkout, commit, files))
    if at[commit].get(fact) != entry:
        moved.append(f"{descriptor} (its answer for {fact})")
    at[(commit, fact)] = moved
    return list(moved)


def invalid(table: dict) -> list[str]:
    """The rows and costs a recording does not state valid (`"valid": true`), each named with its key and the reason the
    recording gave (a failed check, a sweep of the work in flight that reached no plateau, or none stated)."""
    out = []
    for kind in ("rows", "costs", "measures"):
        for r in table.get(kind) or []:
            if r.get("valid") is True:
                continue
            key = " ".join(str(r[k]) for k in (*(k for k in KEEP[3:] if k not in ("sms", "dram_bytes_per_read")), "sms")
                           if k in r and (kind == "measures" or k != "sms"))
            out.append(f"{r.get('stream', r.get('cost', r.get('measure')))}{' ' + key if key else ''} ({r.get('invalid') or 'the recording does not say it is valid'})")
    return out


#: what a card's row or cost keeps of a recording's: what it prices and its key (every key the schema's streams, costs and
#: measures are keyed by), its SMs and a measure's values; the rate or cycles are added
KEEP = tuple(dict.fromkeys(
    ("stream", "cost", "measure", "footprint", "shape", "dtype", "op", "rows", "sms", "read_bytes", "grain", "lanes", "counters",
     "warps", "subcores", "chains", "beside", "subcore", "age", "form", "every", "batch", "dram_bytes_per_read",
     *(k for x in facts.SCHEMA.streams.values() for k in x.keyed_by), *(k for x in facts.SCHEMA.costs.values() for k in x.keyed_by),
     *(k for x in facts.SCHEMA.measures.values() for k, _ in x.keyed_by), *(v for x in facts.SCHEMA.measures.values() for v in x.values))))


#: THE SITUATION a recording's row states past the clock (the schema's `situations`: a tensor row's warpgroups issuing at
#: once and whether its steps form a chain): a probe writes a row a situation, the card a row its points in each
SITUATION = tuple(facts.SCHEMA.situations)


def all_facts() -> list[str]:
    """THE FACTS LIST in its order (the schema's: an architecture's facts, a card's, the streams, the costs, the measures),
    the names a probe's `--facts=` takes (`probes/common/facts.cuh` holds the same list)."""
    return [*facts.SCHEMA.architecture, *facts.SCHEMA.card, *facts.SCHEMA.streams, *facts.SCHEMA.costs, *facts.SCHEMA.measures]


def joined(tables: list[dict], lost: list[dict]) -> dict:
    """Probe tables of disjoint facts and measures (one process a fact, or a fact from a measure) as one: the first's header,
    every row, cost and measure, every fact the card states, and the facts and measures whose process died (`lost`)."""
    out = {k: v for k, v in tables[0].items() if k not in ("rows", "costs", "measures", "facts")}
    for kind in ("rows", "costs", "measures"):
        out[kind] = [r for t in tables for r in t.get(kind) or []]
    out["facts"] = {k: v for t in tables for k, v in (t.get("facts") or {}).items()}
    out["measured"] = [f for t in tables for f in t.get("measured") or []]
    if lost:
        out["lost"] = lost
    return out


#: THE PROBE'S TABLE FORMAT: its observations (probes/common/program.cuh), which `judged` reads into a judged recording (the
#: `warpline-rates/2` form a probe before observations wrote itself)
OBSERVATIONS = "warpline-observations/1"
#: THE WRITER'S JUDGMENTS (the probe records, the writer judges, so a policy change is a re-run of the writer on the stored
#: recording): a sweep's PLATEAU (its largest count's worst run within this of any smaller count's best), the counts' clocks
#: agreeing within THROTTLE of the fastest's (a throttle between them: the rate a cycle judges the plateau too), and a count's
#: cycle counter UNDERCOUNTING below this fraction of the card's own reported clock (a light load: its clock is the card's,
#: docs/specs/probes/clocks.md#light-load)
PLATEAU, THROTTLE, UNDERCOUNT = 0.01, 0.9, 0.8
#: THE TOLERANCE of the probe's clock against the card's own: a launch's clock (a CTA's `clock64()` over its `globaltimer`)
#: within this fraction of the SM clock NVML reported during it agrees (docs/specs/probes/clocks.md#light-load); a device
#: stream's count beyond it takes the card's (docs/specs/probes/clocks.md#device-streams)
CLOCK_TOLERANCE = 0.05


def _device(name: str) -> bool:
    """Whether a result is the DEVICE's (HBM's and the L2's, and the copy engine's rows from HBM, `bulk.rows`): its runs the work
    a nanosecond, every SM at once; else an SM's own, its runs the work a cycle an SM at the counter's clock (the probe's
    `device_scope`)."""
    return name.startswith(("hbm", "l2", "bulk."))


def _plateau_of(points: list[tuple[float, list[float]]], higher: bool) -> bool:
    """THE PLATEAU of a sweep's counts (each its value and runs, in the order of their counts): the best is below the largest
    count, or the largest's worst run is within PLATEAU of the best run of any smaller count."""
    if len(points) < 2 or not points[-1][1]:
        return False
    values = [v for v, _ in points]
    best = values.index(max(values) if higher else min(values))
    if best + 1 < len(points):
        return True
    before = [x for _, runs in points[:-1] for x in runs]
    if not before:
        return False
    if higher:
        return min(points[-1][1]) <= max(before) * (1 + PLATEAU)
    return max(points[-1][1]) >= min(before) * (1 - PLATEAU)


def _settled(p: dict, device: bool, cost: bool) -> dict | None:
    """A count's point, judged: its runs at the clock they ran at, SETTLED where the cycle counter undercounted (their mean below
    UNDERCOUNT of NVML's: each run of an SM's own stream, or a cost, rescaled to the card's clock and the clock written the card's,
    the counter's own beside it as `counter_ghz`), and A DEVICE STREAM'S where its best run's counter clock disagrees with NVML's
    beyond CLOCK_TOLERANCE (docs/specs/probes/clocks.md#device-streams: its runs the work a nanosecond, which no clock moves, the
    point at the card's own clock); its value the best run (a rate's most, a cost's least), the clock of that run, and an SM's
    rate a cycle there (`per_cycle`). None where it holds no run (its launches stopped before one)."""
    runs, clocks, nvml = list(p.get("runs") or []), list(p.get("run_clocks") or []), p.get("nvml_sm_ghz")
    if not runs:
        return None
    out = {"in_flight": p.get("in_flight", 0)}
    settled = bool(clocks) and bool(nvml) and sum(clocks) / len(clocks) < UNDERCOUNT * nvml
    if settled and not device:
        runs = [x * c / nvml if not cost else x * nvml / c for x, c in zip(runs, clocks)]
    best = (min if cost else max)(range(len(runs)), key=lambda i: runs[i])
    if device and clocks and nvml and abs(clocks[best] / nvml - 1) > CLOCK_TOLERANCE:
        settled = True
    value = runs[best]
    out["cycles" if cost else "rate"] = value
    if clocks:
        clock = nvml if settled else clocks[best]
        out["clock_ghz"] = round(clock, 6)
        if nvml:
            out["nvml_sm_ghz"] = nvml
        if settled:
            out["counter_ghz"] = round(sum(clocks) / len(clocks), 6)
        if not cost:
            out["per_cycle"] = value / (clock * p.get("sms", 1)) if device else value
    out["runs"] = runs
    return out


def _judged_result(r: dict, kind: str) -> dict:
    """ONE RESULT JUDGED from its observations: its points settled (`_settled`), the count taken (the most work in time: an
    SM's own rate a cycle x its clock; a device's rate; a cost's fewest cycles), its plateau (one count by design is one;
    an SM's own sweep judged in time, and in the rate a cycle where its clocks agree within THROTTLE), and VALID where every
    check compared something and nothing differed, no wait gave up, its sweep did not stop, every cost run is above zero, and
    it reached its plateau or rose to its resource's limit; else `invalid`, why."""
    cost = kind == "costs"
    name = r.get("stream") or r.get("cost") or r.get("measure") or ""
    device = _device(name) and not cost
    own = not device and not cost
    points = [x for x in (_settled(p, device, cost) for p in r.get("sweep") or []) if x is not None]
    value = "cycles" if cost else "rate"
    score = lambda q: q[value] * (q.get("clock_ghz", 1.0) if own else 1.0)  # noqa: E731
    out = {k: v for k, v in r.items() if k not in ("sweep", "checks", "waits_gave_up", "one_count", "stopped", "limit")}
    checks = r.get("checks") or []
    bad = [c for c in checks if not (c.get("checked", 0) > 0 and c.get("wrong", 1) == 0)]
    out["check"] = "; ".join(f"{c.get('wrong')} of {c.get('checked')} {c.get('what')} differ" for c in checks)
    why = []
    if not checks:
        why.append("no check was made")
    if bad:
        why.append("its check failed: " + "; ".join(f"{c.get('wrong')} of {c.get('checked')} {c.get('what')} differ" for c in bad))
    if r.get("waits_gave_up"):
        why.append(f"{r['waits_gave_up']} bounded waits gave up (a hang){': its sweep stopped there' if r.get('stopped') else ''}")
    if not points:
        why.append("no run was measured")
    if points:
        taken = (min if cost else max)(points, key=score)
        out[value] = taken[value]
        out["runs"] = taken["runs"]
        out["in_flight"] = taken["in_flight"]
        if r.get("one_count"):
            plateau = True
        else:
            higher = not cost
            timed = [(score(q), [x * (q.get("clock_ghz", 1.0) if own else 1.0) for x in q["runs"]]) for q in points]
            clocks = [q.get("clock_ghz", 0.0) for q in points]
            agree = max(clocks) > 0 and min(clocks) >= THROTTLE * max(clocks)
            plateau = _plateau_of(timed, higher) or (own and agree and _plateau_of([(q[value], q["runs"]) for q in points], higher))
        rising = not plateau and taken is points[-1]
        if not plateau and not (r.get("limit") and rising):
            why.append("the sweep of the work in flight reached no plateau")
        if not r.get("one_count"):
            out["plateau"] = plateau
        if r.get("limit") and rising:
            out["limit"] = r["limit"]
        if cost and any(x <= 0 for q in points for x in q["runs"]):
            why.append("a run's cost is at or below zero (the effect within its noise)")
        out["sweep"] = points
    out["valid"] = not why
    if why:
        out["invalid"] = "; ".join(why)
    return out


def judged(table: dict) -> dict:
    """A PROBE'S TABLE JUDGED (`warpline-observations/1`, the probe's observations): every row, cost and measure judged
    (`_judged_result`) into a recording's judged form (`warpline-rates/2`: `valid`, `invalid`, the rate taken, its count, its
    plateau, each count's settled clock), and every fact the run did not reach (`measured` names the facts it finished, `lost`
    the ones the writer's run lost) listed lost. A table of a probe before observations is judged already: read as it is."""
    if table.get("format") != OBSERVATIONS:
        return table
    out = {k: v for k, v in table.items() if k not in ("rows", "costs", "measures", "measured")}
    out["format"] = facts.RATES_FORMAT
    for kind in ("rows", "costs", "measures"):
        if kind in table:
            out[kind] = [_judged_result(r, kind) for r in table[kind]]
    return out


#: THE MARGIN a recording keeps of its deadline: the writing of its table after the probe's last process
DEADLINE_MARGIN_S = 30
#: A FACT'S TIME BOUND (`_bound`): a fact the probe started (its first `fact NAME` line, in whichever process) is stopped once it
#: has run FACT_MIN_S and the time left falls under FACT_RESERVE_S for each fact after it, ONE BOUND A FACT ACROSS EVERY PROCESS
#: THAT RUNS IT (its first start carried to the processes that resume it), so a hang outside any wait, in one measure or in
#: each, costs its own fact's time and never the later facts': its process is killed, the run goes on from the measure after
#: the one it was on while the bound holds, and past it the fact's measures left are written lost and the next fact starts
FACT_MIN_S, FACT_RESERVE_S = 300, 60
#: THE SECONDS a probe process has to start its first fact (its `fact NAME` line): its CUDA start and its tables' fill take
#: seconds, so a process past this has not reached the card (one an earlier process wedged, in this action or one before it):
#: it is stopped, no process is started after it, and every fact left is written lost
START_S = 120
#: THE SECONDS a killed probe process is waited for: a CUDA process killed while its kernel is wedged may sit in the driver's
#: teardown for long or for good; past this it is left (UNKILLABLE), no process is started after it, and every fact not finished
#: is written lost, so the recording still writes its table (the device action ends only when every process of its sandbox has:
#: docs/specs/probes/diagnostics.md#the-session)
REAP_S = 30
#: how often a running probe's output is read (its `fact` lines) and its bounds compared
POLL_S = 0.5


def _bound(fact: str, began: dict[str, float], end: float, after: dict[str, int]) -> float:
    """THE TIME (time.monotonic) `fact` is stopped at: FACT_MIN_S after its first start (`began`, carried across its processes),
    or later while the time left keeps FACT_RESERVE_S for each fact after it."""
    return max(began[fact] + FACT_MIN_S, end - FACT_RESERVE_S * after.get(fact, 0))


def _was_in(table: dict | None, on: str | None, fact: str) -> bool:
    """Whether a process ended inside `fact`: its last `fact` line names it, or its table's `partial` does (the measures of
    the fact under way: the table, written after each measure, decides where the output was not read to its end)."""
    return on == fact or ((table or {}).get("partial") or {}).get("fact") == fact


def _probe_run(probe: Path, path: Path, commit: str, only: list[str], end: float, after: dict[str, int],
               began: dict[str, float], start: int = 0) -> tuple[str, dict | None, str | None, str | None]:
    """ONE PROCESS of the probe into `path` (`only` its facts, else every fact; `start` the measure its one fact starts from),
    its standard input empty and its output to a file of the runner's (read by `child_output.Lines`, its `fact` lines each
    fact's first start into `began`), stopped at `end` (time.monotonic), where it has not started its first fact START_S after
    it began, or where the fact it is on passes its bound (`_bound`): how it ended ("" where it ended itself with 0), the table
    it left (the program writes it after each measure, so a process that dies or is stopped leaves every measure before), the
    fact it was on (its last `fact` line), and why no process may be started after it (None: one may): it did not start its
    first fact, or it was killed and was still alive REAP_S later."""
    path.unlink(missing_ok=True)
    flag = ([f"--facts={','.join(only)}"] if only else []) + ([f"--from-measure={start}"] if start else [])
    if end - time.monotonic() <= 0:
        return "not run: the recording's deadline passed", None, None, None
    with tempfile.TemporaryFile("w+b") as out:
        try:
            proc = subprocess.Popen([str(probe), str(path), commit, *flag], stdin=subprocess.DEVNULL, stdout=out, stderr=out)
        except OSError as e:
            return f"the probe did not start: {e}", None, None, None
        output = child_output.Lines(out)
        on, how, halt, t0 = None, "", None, time.monotonic()

        def seen(final: bool = False) -> None:
            nonlocal on
            for line in output.read(final):
                if line.startswith("fact "):
                    on = line[len("fact "):].strip()
                    began.setdefault(on, time.monotonic())

        while True:
            try:
                code = proc.wait(timeout=POLL_S)
            except subprocess.TimeoutExpired:
                code = None
            seen(final=code is not None)
            if code is not None:
                how = "" if code == 0 else f"the probe exited {code}"
                break
            now = time.monotonic()
            if now >= end:
                how = f"the probe passed its {end - t0:.0f} s (the recording's deadline) and was stopped"
            elif on is None and now - t0 >= START_S:
                how = f"the probe did not start its first fact within {START_S} s and was stopped"
                halt = f"a probe process did not start its first fact within {START_S} s (the card held)"
            elif on is not None and now >= _bound(on, began, end, after):
                how = (f"the fact {on} passed its bound ({now - began[on]:.0f} s since it began, the time left kept for the "
                       f"{after.get(on, 0)} facts after it) and its process was stopped")
            else:
                continue
            proc.kill()
            try:
                proc.wait(timeout=REAP_S)
            except subprocess.TimeoutExpired:
                how += f"; the process could not be reaped within {REAP_S} s (unkillable: the card wedged)"
                halt = "a probe process could not be reaped (the card wedged)"
            seen(final=True)
            break
    try:
        table = json.loads(path.read_text()) if path.exists() else None
    except json.JSONDecodeError:
        table = None
    return how, table, on, halt


def _resume_at(table: dict | None, fact: str, start: int) -> int:
    """The measure of `fact` a process that ended inside it was on: its table's `partial` next where it names the fact, else
    the measure the process started from."""
    part = (table or {}).get("partial") or {}
    return int(part.get("next", start)) if part.get("fact") == fact else start


def probe_table(probe: Path, path: Path, commit: str, only: list[str], deadline_s: float | None = None) -> dict:
    """THE PROBE'S TABLE at `path`, ALWAYS WRITTEN within `deadline_s` seconds (None: no deadline): the probe run once (`only` the
    facts it measures, else every fact); where it ended before its last fact (an exit, a signal, a fact past its bound, the
    deadline), every measure it finished is kept (its table's `measured` facts and the `partial` fact's measures before the one
    it was on), the MEASURE it ended in is lost, and the fact runs on in a process of its own FROM THE MEASURE AFTER IT
    (`--from-measure`), again past each measure a process ends in while the fact's bound holds (`_bound`: one a fact, across
    its processes; past it the fact's measures left are lost), then each fact after it a process of its own under the time
    left; the tables joined (`joined`) and every measure and fact not finished `lost`, with how. A process that did not start
    its first fact or cannot be reaped (`_probe_run`) starts no other: every fact left is lost. It judges nothing: every result
    is kept as the probe wrote it, and the writer judges (`judged`)."""
    end = time.monotonic() + (deadline_s if deadline_s is not None else 1e9)
    wanted = only or all_facts()
    after = {f: len(wanted) - 1 - i for i, f in enumerate(wanted)}
    began: dict[str, float] = {}
    how, table, on, halt = _probe_run(probe, path, commit, only, end, after, began)
    done = set((table or {}).get("measured") or [])
    if not how and table is not None and all(f in done for f in wanted):
        return table
    print(f"record_card: {how or 'the probe left facts unmeasured'}: the facts it did not finish, each again in a process of its "
          f"own from the measure after the one it ended in", file=sys.stderr, flush=True)
    tables, lost = ([table] if table is not None else []), []
    ended_in = next((f for f in wanted if f not in done), None)
    for name in wanted:
        if name in done:
            continue
        start = 0
        if name == ended_in and how and _was_in(table, on, name):
            #: the measure the whole run ended in is lost; the fact goes on past it
            start = _resume_at(table, name, 0)
            lost.append({"fact": name, "measure": start, "how": f"{how}, in this measure"})
            print(f"record_card: {name}: measure {start} lost ({lost[-1]['how']})", file=sys.stderr, flush=True)
            start += 1
        while True:
            if halt:
                lost.append({"fact": name, **({"measure": start} if start else {}),
                             "how": f"not run: {halt}, so none was started after it"})
                break
            if name in began and time.monotonic() >= _bound(name, began, end, after):
                #: THE FACT'S BOUND PASSED across its processes: its measures from this one are not run
                lost.append({"fact": name, "measure": start,
                             "how": f"not run: the fact's bound passed ({time.monotonic() - began[name]:.0f} s since it began, "
                                    f"the time left kept for the {after.get(name, 0)} facts after it), its measures from this one"})
                print(f"record_card: {name}: {lost[-1]['how']}", file=sys.stderr, flush=True)
                break
            part = path.with_name(f"rates.{name}.{start}.json")
            one_how, one, one_on, halt = _probe_run(probe, part, commit, [name], end, after, began, start)
            part.unlink(missing_ok=True)
            if one is not None and (one.get("rows") or one.get("costs") or one.get("measures") or one.get("facts")
                                    or name in (one.get("measured") or [])):
                tables.append(one)
            if one is not None and name in (one.get("measured") or []):
                break
            said = one_how or "the probe wrote no table of it"
            if not _was_in(one, one_on, name):
                #: the process ended before the fact began (the deadline, a start that failed): the fact's measures left, lost
                lost.append({"fact": name, **({"measure": start} if start else {}), "how": f"{said}, before it began"
                             if one_how and not one_how.startswith("not run") else said})
                print(f"record_card: {name}: lost ({said})", file=sys.stderr, flush=True)
                break
            at = _resume_at(one, name, start)
            lost.append({"fact": name, "measure": at, "how": f"alone from measure {start}: {said}, in this measure"})
            print(f"record_card: {name}: measure {at} lost ({lost[-1]['how']})", file=sys.stderr, flush=True)
            start = at + 1
    if tables:
        table = joined(tables, lost)
    else:
        #: no fact's table: the recording is its lost facts alone (the probe's header, the card's name, what it can say)
        table = {"format": OBSERVATIONS, "device": "", "sms": 0, "source": {"kind": "measured", "card": "", "probe": commit},
                 "rows": [], "lost": lost}
    table["measured"] = [f for t in tables for f in t.get("measured") or []]
    table.pop("partial", None)
    path.write_text(json.dumps(table, indent=1) + "\n")
    return table


def fact_of(r: dict) -> str:
    """The fact a probe's result answers: a row's stream (an issue row's, `issue.*`, `issue`), a cost's or a measure's name."""
    if "stream" in r:
        return "issue" if r["stream"].startswith("issue.") else r["stream"]
    return r.get("cost") or r.get("measure") or ""


def _held(t: dict) -> set[str]:
    """The facts a probe's table holds: its results', the card's and architecture's facts it states, and its `measured`."""
    return ({fact_of(r) for kind in ("rows", "costs", "measures") for r in t.get(kind) or []}
            | set(t.get("facts") or {}) | set(t.get("measured") or []))


def by_fact(given: list[tuple[Path, dict]], checkout: Path) -> tuple[list[dict], list[str]]:
    """EACH FACT FROM THE TABLE THAT MEASURED IT AT ITS PROBE (docs/specs/floor/floor.md#the-probes): the probe's tables (`given`,
    each its directory) as one table a lock, each fact held to the files that measure it (`stale`: unchanged between its table's
    probe commit and the checkout). SEVERAL TABLES AT ONE LOCK are one: each fact taken from the table whose files hold (a fact
    recorded again after its files changed, beside the lock's every-fact table), in the order of the table of the most facts,
    whose header it keeps; a fact two tables at one lock hold at their probes is refused whole (give one). A fact whose files
    moved since every table of it at its lock is REFUSED, naming them: its results removed (it stays `measured`, so
    `holds_every_fact` reads the lock as having measured it) and listed. Each lock's table names the commits its facts were
    measured at other than its header's (`probes`: commit, its facts), which the card cites (`merged`). Returns the locks'
    tables and the refusals."""
    order = {f: i for i, f in enumerate(all_facts())}
    at: dict = {}
    locks: dict = {}
    for where, t in given:
        locks.setdefault(t.get("locked_mhz"), []).append((where, t))
    out, why = [], []
    for lock, group in sorted(locks.items(), key=lambda x: x[0] or 0):
        group.sort(key=lambda x: -len(_held(x[1])))
        home = group[0][1]
        named = f"{lock} MHz: " if lock else ""
        descriptor = (home.get("about") or "").split(":")[0]
        source: dict[str, dict] = {}
        for fact in sorted({f for _, t in group for f in _held(t)}, key=lambda f: order.get(f, len(order))):
            holding, moved = [], []
            for where, t in group:
                if fact in _held(t):
                    commit = (t.get("source") or {}).get("probe", "")
                    m = stale(checkout, commit, descriptor, fact, at)
                    (moved if m else holding).append((where, t, commit, m))
            if len(holding) > 1:
                raise SystemExit(f"record_card: {named}{fact} is measured at its probe by {', '.join(str(w) for w, *_ in holding)}: "
                                 f"give one")
            if holding:
                source[fact] = holding[0][1]
                continue
            why.append(f"{named}{fact}: its files changed since its table's probe {', '.join(sorted({c[:12] for *_, c, _ in moved}))}: "
                       f"{', '.join(sorted({f for *_, m in moved for f in m}))} (record it again from this checkout)")
        t = {k: v for k, v in home.items() if k not in ("rows", "costs", "measures", "facts", "measured", "lost", "probes")}
        for kind in ("rows", "costs", "measures"):
            if not any(kind in x for _, x in group):
                continue
            t[kind], done = [], set()
            for _, x in group:
                for r in x.get(kind) or []:
                    f = fact_of(r)
                    if f in source and f not in done:
                        done.add(f)
                        t[kind] += [q for q in source[f].get(kind) or [] if fact_of(q) == f]
        t["facts"] = {k: v for _, x in group for k, v in (x.get("facts") or {}).items() if source.get(k) is x}
        if any("measured" in x for _, x in group):
            t["measured"] = sorted({f for _, x in group for f in x.get("measured") or []}, key=lambda f: order.get(f, len(order)))
        lost = [e for _, x in group for e in x.get("lost") or [] if source.get(e["fact"], x) is x]
        if lost:
            t["lost"] = lost
        own = (home.get("source") or {}).get("probe")
        cited: dict[str, list[str]] = {}
        for f, x in source.items():
            c = (x.get("source") or {}).get("probe")
            if c != own:
                cited.setdefault(c, []).append(f)
        if cited:
            t["probes"] = cited
        out.append(t)
    return out, why


def lost_name(x: dict) -> str:
    """A lost entry's name: its fact, and the measure of it where one measure was lost (`measure`, its index in the fact's)."""
    return x["fact"] + (f" measure {x['measure']}" if "measure" in x else "")


def refused(tables: list[dict]) -> tuple[list[dict], list[str]]:
    """THE TABLES' VALID RESULTS and what is refused: every cost and measure not stated valid, and every row not stated valid
    at some lock, or (its stream moved by the SM clock, and measured below the highest lock) missing from a lock, removed
    from every table; each named with its lock and reason (`invalid`), and every fact a lock lost (`lost`)."""
    keyed = lambda r: (_ident(r), tuple(sorted(_where(r).items())))  # noqa: E731
    out, why = [], []
    bad_rows: set = set()
    for t in tables:
        lock = f"{t.get('locked_mhz')} MHz: " if t.get("locked_mhz") else ""
        why += [f"{lock}{b}" for b in invalid(t)]
        why += [f"{lock}{lost_name(x)}: lost ({x['how']})" for x in t.get("lost") or []]
        bad_rows |= {keyed(r) for r in t.get("rows") or [] if r.get("valid") is not True}
    if len(tables) > 1:
        #: a clocked row is a point at every lock: one a lock lacks is refused as a whole
        have = [{keyed(r) for r in t.get("rows") or []} for t in tables]
        for t, keys in zip(tables, have):
            for r in t.get("rows") or []:
                k = keyed(r)
                if _clocked(r) and k not in bad_rows and any(k not in h for h in have):
                    bad_rows.add(k)
                    why.append(f"{r['stream']} {_where(r) or ''} {_ident(r)[1:4]}: missing at a lock (a point at every lock or none)")
    bad_results: set = set()
    for t in tables:
        bad_results |= {_result_key(r) for kind in ("costs", "measures") for r in t.get(kind) or [] if r.get("valid") is not True}
    if len(tables) > 1:
        #: a clocked cost or measure is a point at every lock where any lock below the highest recorded it (a recording whose
        #: lower locks measured it: B200's); one a lock lacks is refused as a whole
        have = [{_result_key(r) for kind in ("costs", "measures") for r in t.get(kind) or []} for t in tables]
        lower = [h for t, h in sorted(zip(tables, have), key=lambda x: x[0].get("locked_mhz") or 0)][:-1]
        for t, keys in zip(tables, have):
            for kind in ("costs", "measures"):
                for r in t.get(kind) or []:
                    k = _result_key(r)
                    if (_clocked(r) and k not in bad_results and any(k in h for h in lower)
                            and any(k not in h for h in have)):
                        bad_results.add(k)
                        why.append(f"{k[1]} {' '.join(map(str, k[2]))}: missing at a lock (a point at every lock or none)")
    for t in tables:
        keep = dict(t)
        keep["rows"] = [r for r in t.get("rows") or [] if keyed(r) not in bad_rows]
        for kind in ("costs", "measures"):
            if kind in t:
                keep[kind] = [r for r in t[kind] if _result_key(r) not in bad_results]
        out.append(keep)
    return out, why


def clocked_facts() -> list[str]:
    """THE FACTS THE SM CLOCK MOVES: the streams the schema situates by the clock (`Stream.clocked`: HBM's and the L2's), and the
    costs and measures it situates so (`CostSpec.clocked`, `MeasureSpec.clocked`: the L2- and HBM-bound ones, whose cycles or
    rate in an SM's cycles the clock moves), the facts a recording at each lock below the highest measures; every other row,
    cost, measure and fact is the highest lock's."""
    return ([name for name, stream in facts.SCHEMA.streams.items() if stream.clocked]
            + [name for name, c in facts.SCHEMA.costs.items() if c.clocked]
            + [name for name, m in facts.SCHEMA.measures.items() if m.clocked])


def _clocked(r: dict) -> bool:
    """Whether the SM clock moves a recording's row, cost or measure (the schema's: a stream's, a cost's, a measure's at its
    key, `MeasureSpec.clocked_at`)."""
    if "cost" in r:
        return r["cost"] in facts.SCHEMA.costs and facts.SCHEMA.costs[r["cost"]].clocked
    if "measure" in r:
        return r["measure"] in facts.SCHEMA.measures and facts.SCHEMA.measures[r["measure"]].clocked_at(r)
    stream = "issue" if r["stream"].startswith("issue.") else r["stream"]
    return stream in facts.SCHEMA.streams and facts.SCHEMA.streams[stream].clocked


def _result_key(r: dict) -> tuple:
    """A cost's or a measure's identity: its name and its every key (the schema's `keyed_by`), its SMs."""
    name = r.get("cost") or r.get("measure")
    keys = (facts.SCHEMA.costs[name].keyed_by if name in facts.SCHEMA.costs
            else tuple(k for k, _ in facts.SCHEMA.measures[name].keyed_by) if name in facts.SCHEMA.measures else ())
    return ("cost" if "cost" in r else "measure", name, tuple(r.get(k) for k in keys), r.get("sms"))


def _clock_of(r: dict) -> float | None:
    """The SM clock a judged cost's or measure's taken count ran at (its sweep's point at `in_flight`), None where none."""
    for p in r.get("sweep") or []:
        if p.get("in_flight") == r.get("in_flight") and "clock_ghz" in p:
            return p["clock_ghz"]
    return None


def _facts(r: dict) -> dict:
    """A recording's row or cost as the card states it: its key, its SMs and its rate (its cycles), no more."""
    out = {k: v for k, v in r.items() if k in KEEP}
    out.update({k: r[k] for k in ("rate", "cycles") if k in r})
    return out


def _measure_key(m: dict) -> tuple:
    return tuple(m.get(k) for k in ("measure", "read_bytes", "grain", "op", "lanes", "counters", "sms"))


def _ident(r: dict) -> tuple:
    return (r.get("stream"), r.get("footprint"), r.get("shape"), r.get("dtype"), r.get("sms"))


def _where(r: dict) -> dict:
    """A recording's row's situation past the clock (`SITUATION`): the keys it states."""
    return {k: r[k] for k in SITUATION if k in r}


def _in_time(r: dict) -> dict:
    """A recording's row's count that did the most work IN TIME at its lock: an SM's own stream's rate a cycle x the clock
    its launch ran at, a device's rate (a nanosecond's). An SM's cycle counter undercounts while its warps idle, so a count
    that keeps too little in flight reads a clock below the lock the others ran at and a rate a cycle above theirs (the
    H100's mma.sync with 2 accumulators: 0.84 a cycle at 0.56 x the lock, the slowest in time); its point would sit at a
    clock no kernel at that lock runs at."""
    if "sweep" not in r and "in_flight" not in r:
        #: a row the probe measured in the SM's own cycles alone (a chain's step), timed at no clock: its rate holds at every
        #: clock
        return {"rate": r["rate"]}
    stream = "issue" if r["stream"].startswith("issue.") else r["stream"]
    own = facts.SCHEMA.streams[stream].scope == "sm"
    counts = [p for p in r.get("sweep", []) if "clock_ghz" in p] or [_taken(r)]
    return max(counts, key=lambda p: p["rate"] * (p["clock_ghz"] if own else 1.0))


def _taken(r: dict) -> dict:
    """A row's taken count's point of its sweep: the SM clock its launch ran at and its rate a cycle an SM there."""
    found = [p for p in r.get("sweep", []) if p.get("in_flight") == r.get("in_flight") and "clock_ghz" in p]
    if not found:
        raise SystemExit(f"record_card: {_ident(r)}: the row carries no clock its taken count ran at (a probe before "
                         f"warpline-rates/2's sweeps): record it again")
    return found[0]


def _rows(points: dict[tuple, list[dict]], first: dict[tuple, dict]) -> list[dict]:
    """The card's rows of their points (a row's every situation's): a row of one point of no clock and no situation is that
    `rate`; else its `points`, each its situation, its clock where it has one, and its rate."""
    rows = []
    for ident, given in points.items():
        row = {k: v for k, v in _facts(first[ident]).items() if k not in ("rate", *SITUATION)}
        if len(given) == 1 and set(given[0]) == {"rate"}:
            row["rate"] = given[0]["rate"]
        else:
            row["points"] = given
        rows.append(row)
    return rows


#: A SATURATED COUNT (docs/specs/probes/clocks.md#saturation): an SM's own stream's count whose rate a cycle sits within this fraction of
#: its row's plateau, the probes' own `kPlateau` (probes/common/core.cuh)
SATURATION = 0.01


def _plateaus(tables: list[dict]) -> dict[tuple, float]:
    """Each row's PLATEAU (a row and its situation): the most its counts did a cycle at any lock of the recording, of the counts
    whose two clocks agree and whose counter did not undercount (`counter_ghz`: `settle_clock` took the card's clock); an SM's own
    stream's alone (a device stream's rate a cycle is no clock's: its work a nanosecond moves with the clock)."""
    out: dict[tuple, float] = {}
    for t in tables:
        for r in t.get("rows", []):
            stream = "issue" if r["stream"].startswith("issue.") else r["stream"]
            if stream not in facts.SCHEMA.streams or facts.SCHEMA.streams[stream].scope != "sm":
                continue
            key = (_ident(r), tuple(sorted(_where(r).items())))
            for p in r.get("sweep", []):
                if "per_cycle" not in p or "counter_ghz" in p:
                    continue
                if "nvml_sm_ghz" in p and abs(p["clock_ghz"] / p["nvml_sm_ghz"] - 1) > CLOCK_TOLERANCE:
                    continue
                out[key] = max(out.get(key, 0.0), p["per_cycle"])
    return out


def clock_evidence(tables: list[dict]) -> list[dict]:
    """THE CARD'S OWN SM CLOCK BESIDE THE PROBE'S (docs/specs/probes/clocks.md#light-load): each recording's every sweep count that
    carries both clocks (`clock_ghz`, the probe's, and `nvml_sm_ghz`, NVML's sampled while its launches ran), the row, its
    situation and lock, the two clocks, their ratio and whether they `agree` within `CLOCK_TOLERANCE`; `taken` marks the count
    a row's point reads (`_in_time`). A count the cycle counter undercounted (`counter_ghz`: the probe settled its clock to the
    card's, `settle_clock`) agrees, the counter's own reading beside it. A recording of a probe before this reading has none.
    SATURATED (docs/specs/probes/clocks.md#saturation): the count's counter did not undercount and its rate a cycle (`per_cycle`, at
    the probe's clock) sits within `SATURATION` of its row's plateau (`_plateaus`): a saturated pipe of a known step is itself a
    clock, so its disagreement with the card's is the card's reading lagging a throttle, logged, never a refusal."""
    out = []
    plateaus = _plateaus(tables)
    for t in sorted(tables, key=lambda t: t.get("locked_mhz") or 0):
        for r in t.get("rows", []):
            counts = [p for p in r.get("sweep", []) if "clock_ghz" in p and "nvml_sm_ghz" in p]
            if not counts:
                continue
            taken = _in_time(r) if "sweep" in r else {}
            plateau = plateaus.get((_ident(r), tuple(sorted(_where(r).items()))), 0.0)
            for p in counts:
                ratio = p["clock_ghz"] / p["nvml_sm_ghz"]
                saturated = (plateau > 0 and "counter_ghz" not in p and "per_cycle" in p
                             and abs(p["per_cycle"] / plateau - 1) <= SATURATION)
                out.append({"locked_mhz": t.get("locked_mhz"), "stream": r["stream"],
                            **{k: r[k] for k in ("footprint", "shape", "dtype") if k in r}, **_where(r),
                            "in_flight": p.get("in_flight"), "probe_ghz": p["clock_ghz"], "nvml_ghz": p["nvml_sm_ghz"],
                            **({"counter_ghz": p["counter_ghz"]} if "counter_ghz" in p else {}),
                            "ratio": round(ratio, 4), "agree": abs(ratio - 1) <= CLOCK_TOLERANCE,
                            **({"per_cycle": p["per_cycle"], "plateau": plateau} if plateau > 0 and "per_cycle" in p else {}),
                            "saturated": saturated, "taken": p is taken or p == taken})
    return out


def _said(e: dict) -> str:
    where = ", ".join(f"{k} {str(e[k]).lower()}" for k in SITUATION if k in e)
    return (f"{e['stream']} {e.get('shape', '')} {e.get('dtype', '')}{' (' + where + ')' if where else ''} at {e['locked_mhz']} MHz, "
            f"{e.get('in_flight')} in flight: the probe read {e['probe_ghz']} GHz, the card reported {e['nvml_ghz']} GHz").replace("  ", " ")


def clock_disagreements(evidence: list[dict]) -> list[str]:
    """The counts a POINT IS TAKEN FROM whose probe clock disagrees with the card's own and that do NOT saturate their pipe: a
    count that does not saturate cannot give the clock, so the card's reported clock is the cross-check and the point would sit
    at a clock the card did not run at: the probe's clock measurement is fixed (docs/specs/probes/clocks.md#light-load) before the
    points are kept. A saturated count's disagreement is `clock_throttled`'s."""
    return [_said(e) for e in evidence if e["taken"] and not e["agree"] and not e.get("saturated")]


def clock_throttled(evidence: list[dict]) -> list[str]:
    """THE THROTTLED COUNTS (docs/specs/probes/clocks.md#saturation): a point is taken from them at the probe's own clock, a
    saturated pipe being itself a clock, and their disagreement with the card's reported clock is logged with both readings,
    never a refusal."""
    return [_said(e) + f": saturated, {e['per_cycle']:.6g} a cycle at the row's plateau {e['plateau']:.6g}, taken at the probe's clock"
            for e in evidence if e["taken"] and not e["agree"] and e.get("saturated")]


def recording_cited(recorded: list[Path]) -> str | None:
    """THE RECORDING A CARD IS BUILT FROM, as the results store holds it: where `recorded` (`--from`'s directories) are the parts
    of stored samples (`<records>/<workspace>/<package>/<target>/<run>/<lock>`, each sample's file `<run>.json` beside its
    folder: one sample of every lock, the H100's, or a sample a lock, the B200's), each sample's label and run and the path a
    citation of the data takes (`data:records/...`), joined; None where any is a loose directory (a recording not stored, which
    a card must not claim to be one)."""
    cited = []
    for folder in sorted({r.resolve().parent for r in recorded}):
        sample = folder.parent / f"{folder.name}.json"
        if not sample.is_file():
            return None
        doc = json.loads(sample.read_text())
        if doc.get("run") != folder.name or "label" not in doc:
            return None
        parts = folder.parts
        if "records" not in parts:
            return None
        root = len(parts) - 1 - parts[::-1].index("records")
        cited.append(f"{doc['label']} sample {doc['run']} ({'data:' + '/'.join(parts[root:])})")
    return "; ".join(cited) or None


def _at_clocks(r: dict, tables: list[dict], value: str) -> dict:
    """A cost or a measure of the highest lock's recording as the card states it (`_facts`); one the SM clock moves (`_clocked`)
    that every lock recorded at the clock its launches ran at (a recording whose lower locks measured it) as its POINTS, each
    lock's `{"clock_ghz", value}`, in place of its one value; else (one lock, or recordings that kept no clock of it: the
    H100's) its one value, the highest lock's."""
    out = _facts(r)
    if len(tables) < 2 or not _clocked(r):
        return out
    points = []
    for t in tables:
        o = next((x for kind in ("costs", "measures") for x in t.get(kind) or [] if _result_key(x) == _result_key(r)), None)
        clock = _clock_of(o) if o else None
        if clock is None or value not in o:
            return out
        points.append({"clock_ghz": clock, value: o[value]})
    if len({p["clock_ghz"] for p in points}) != len(points):
        return out
    out.pop(value, None)
    out["points"] = sorted(points, key=lambda p: p["clock_ghz"])
    return out


def _cited(tables: list[dict]) -> dict[str, list[str]]:
    """The commits facts were measured at other than their lock's table's (`by_fact`'s `probes`), each its facts, of every lock."""
    out: dict[str, list[str]] = {}
    for t in tables:
        for c, fs in (t.get("probes") or {}).items():
            out.setdefault(c, [])
            out[c] += [f for f in fs if f not in out[c]]
    return out


def merged(tables: list[dict], recording: str | None = None) -> dict:
    """THE CLOCK'S POINTS: recordings at several locked SM clocks as one table of facts (`KEEP`), each row the list of its
    points, one a recording and a situation (`SITUATION`: a probe writes a row a situation, the card one row a stream and
    key): the SM clock its taken launch ran at and its rate there (its native unit), and its situation, nothing else; a
    situation whose points' rates are all equal is one rate of no clock, and a row of one such and no situation that `rate`.
    The costs, facts and source are the highest lock's recording's; a row another recording lacks is refused (they are one
    probe's), and so is one recording given twice. One recording is its rates, each row a situation's best rate (no clock
    to say). A row of a stream the SM clock does not move (`_clocked`: its `situated_by` names no `clock`) that only the highest
    lock recorded (the locks below it measured the clocked facts alone, `clocked_facts`) is one rate of no clock in each
    situation; one every lock recorded (the H100's recordings, every fact at every lock) is its points as any row's."""
    tables = sorted(tables, key=lambda t: t.get("locked_mhz") or 0)
    locks = [t.get("locked_mhz") for t in tables]
    home = tables[-1]
    base = {k: v for k, v in home.items() if k not in ("locked_mhz", "rows", "costs", "measures", "probes")}
    costs = [_at_clocks(c, tables, "cycles") for c in home.get("costs", [])]
    if costs:
        base["costs"] = costs
    measures = [_at_clocks(m, tables, "rate") for m in home.get("measures", [])]
    #: the DRAM bytes a read moved (`with_counters`) are one recording's, at whatever lock the profiler ran: kept from any
    for m in measures:
        for t in tables:
            for o in t.get("measures", []):
                if "dram_bytes_per_read" in o and _measure_key(o) == _measure_key(m):
                    m["dram_bytes_per_read"] = o["dram_bytes_per_read"]
    if measures:
        base["measures"] = measures
    points: dict[tuple, list[dict]] = {}
    first: dict[tuple, dict] = {}
    if len(tables) == 1:
        for r in home.get("rows", []):
            first.setdefault(_ident(r), r)
            points.setdefault(_ident(r), []).append({**_where(r), "rate": r["rate"]})
        return {**base, "rows": _rows(points, first)}
    if None in locks or len(set(locks)) != len(locks):
        raise SystemExit(f"record_card: the recordings' locks are {locks}: each a recording at its own locked clock "
                         f"(`locked_mhz`, the device action's)")
    others = [{(_ident(r), tuple(sorted(_where(r).items()))): r for r in t.get("rows", [])} for t in tables]
    for r in home.get("rows", []):
        where = _where(r)
        key = (_ident(r), tuple(sorted(where.items())))
        if not _clocked(r) and all(key not in by for by, t in zip(others, tables) if t is not home):
            #: A CLOCK-INDEPENDENT ROW RECORDED ONCE (its stream's `situated_by` names no `clock`, and only the highest lock
            #: measured it, `clocked_facts`): one rate of no clock in its situation
            first.setdefault(_ident(r), r)
            points.setdefault(_ident(r), []).append({**where, "rate": _in_time(r)["rate"]})
            continue
        clocked = []
        for t, by in zip(tables, others):
            o = by.get((_ident(r), tuple(sorted(where.items()))))
            if o is None:
                raise SystemExit(f"record_card: the recording at {t['locked_mhz']} MHz holds no row {_ident(r)}"
                                 f"{' at ' + str(where) if where else ''}: the recordings are one probe's")
            best = _in_time(o)
            clocked.append({**where, **({"clock_ghz": best["clock_ghz"]} if "clock_ghz" in best else {}), "rate": best["rate"]})
        if len({p["rate"] for p in clocked}) == 1:
            clocked = [{**where, "rate": clocked[0]["rate"]}]
        elif any("clock_ghz" not in p for p in clocked):
            raise SystemExit(f"record_card: {_ident(r)}{' at ' + str(where) if where else ''} was timed at no clock and its "
                             f"rates differ between the locks: a rate that moves with the clock needs the clock it ran at")
        clocked.sort(key=lambda p: p.get("clock_ghz", 0.0))
        first.setdefault(_ident(r), r)
        points.setdefault(_ident(r), []).extend(clocked)
    base["rows"] = _rows(points, first)
    base["about"] = (f"{home.get('about', '').split(':')[0]} at {home.get('source', {}).get('probe', '?')[:12]}, recorded at {len(tables)} locked SM "
                     f"clocks ({', '.join(map(str, locks))} MHz): a row a list of points (each its situation: the SM clock "
                     f"its launch ran at, where it moves with it, and the stream's situation keys; and its rate there), "
                     f"the rows of the streams the SM clock does not move, and the costs and measures it does not, the "
                     f"{home['locked_mhz']} MHz recording's (a cost or a measure it moves its points at every lock)"
                     + "".join(f"; {', '.join(fs)} measured by the probe at {c[:12]}" for c, fs in _cited(tables).items())
                     + (f"; built from the recording {recording}" if recording else ""))
    return base


#: THE PROBES BEFORE SITUATIONS: a recording of the probe at one of these commits states no situation and holds the
#: `wgmma.step` costs the schema no longer has; `legacy` reads it as that probe ran it (the H100's card's recordings)
LEGACY = ("e6b937de205e3233ef308d5bf09a601fd99c4a71",)
#: the situations of a legacy recording's tensor rows, as its probe ran them: `mma_rate`, 16 warps a CTA (4 warpgroups'
#: warps) each of independent accumulators; `wgmma_rate`, 4 warpgroups a CTA each alternating 2 accumulators
_LEGACY_TENSOR = {("m16n8k16", "f16.f32"): {"warpgroups": 4, "chain": False},
                  ("m64n64k16", "bf16.f32"): {"warpgroups": 4, "chain": False}}


def legacy(table: dict) -> dict:
    """A recording of a probe before situations (`LEGACY`) as that probe ran it: its `tensor` rows in their situation
    (`_LEGACY_TENSOR`), and each `wgmma.step` cost (one warpgroup an SM, its steps a chain into one accumulator, a group of 8
    less a group of 4, over 4, in the SM's own cycles) as a `tensor` row of `warpgroups` 1 and `chain` true, its rate a
    step's 4 warp instructions over its cycles, timed at no clock; each row and cost VALID as that probe said it (it wrote
    no `valid`: its check exact and, swept, its `plateau`); the rest as it is. A recording of another probe is refused."""
    if table.get("source", {}).get("probe") not in LEGACY:
        raise SystemExit(f"record_card: --legacy reads recordings of the probe at {', '.join(LEGACY)}, not at "
                         f"{table.get('source', {}).get('probe')}")
    out = dict(table)

    def said(r: dict) -> dict:
        ok = str(r.get("check", "")).startswith("exact") and r.get("plateau", True) is True
        return {**r, "valid": ok, **({} if ok else {"invalid": "its check is not exact, or its sweep reached no plateau"})}

    table = {**table, "rows": [said(r) for r in table.get("rows", [])], "costs": [said(c) for c in table.get("costs", [])]}
    rows = []
    for r in table.get("rows", []):
        if r.get("stream") == "tensor":
            r = {**r, **_LEGACY_TENSOR[(r["shape"], r["dtype"])]}
        rows.append(r)
    costs = []
    for c in table.get("costs", []):
        if c.get("cost") != "wgmma.step":
            costs.append(c)
            continue
        rows.append({"stream": "tensor", "shape": c["shape"], "dtype": c["dtype"], "warpgroups": 1, "chain": True,
                     "valid": c.get("valid"), **({"invalid": c["invalid"]} if "invalid" in c else {}),
                     "rate": 4 / c["cycles"], "sms": table["sms"], "runs": [4 / x for x in c.get("runs", [])],
                     "probe": f"{c.get('probe', '')} (its wgmma.step cost, {c['cycles']} cycles: 4 warp instructions over them)",
                     "check": c.get("check", "")})
    out["rows"], out["costs"] = rows, costs
    return out


#: THE PROFILER'S COUNTER of the scattered reads (`probes/common/scatter.cuh`): the DRAM bytes a launch read
DRAM_METRIC = "dram__bytes_read.sum"


def dram_per_read(output: str) -> dict[tuple[int, int], float]:
    """The DRAM bytes a scattered read moved, by (read bytes, grain), from the output of `ncu` around the probe run with
    `WARPLINE_PROBE_COUNTERS=1`: the probe's `scatter-launch I read_bytes R grain G reads N` lines (one launch a pair, in
    order) and ncu's CSV (`--csv --print-units base --metrics dram__bytes_read.sum`), one `scatter_read` launch's DRAM bytes
    each, in the same order: a launch's bytes over its reads. Refused where the launches and the counters are not as many."""
    launches = []
    for line in output.splitlines():
        w = line.split()
        if w[:1] == ["scatter-launch"] and len(w) == 8:
            launches.append((int(w[3]), int(w[5]), int(w[7])))
    header, counters = None, []
    for row in csv.reader(line for line in output.splitlines() if line.startswith('"')):
        if "Metric Name" in row:
            header = row
        elif header and len(row) == len(header):
            r = dict(zip(header, row))
            if r["Metric Name"] == DRAM_METRIC and "scatter_read" in r["Kernel Name"]:
                counters.append(float(r["Metric Value"].replace(",", "")))
    if not launches or len(launches) != len(counters):
        raise SystemExit(f"record_card: the profiler's run holds {len(launches)} scatter launches and {len(counters)} "
                         f"{DRAM_METRIC} counters: they pair one to one, in order")
    return {(read, grain): bytes_ / reads for (read, grain, reads), bytes_ in zip(launches, counters)}


def with_counters(table: dict, output: str) -> dict:
    """A recording's table with each `hbm.scatter` measure's `dram_bytes_per_read` written from the profiler's run
    (`dram_per_read`); a measure with no counter is refused, none is made up."""
    per = dram_per_read(output)
    out = []
    for m in table.get("measures", []):
        if m.get("measure") == "hbm.scatter":
            key = (m["read_bytes"], m["grain"])
            if key not in per:
                raise SystemExit(f"record_card: the profiler's run holds no counter for hbm.scatter read {key[0]} grain {key[1]}")
            m = {**m, "dram_bytes_per_read": per[key]}
        out.append(m)
    return {**table, "measures": out}


def write_card(card: Path, table: dict) -> None:
    """The card's file with the table as its `rates` and the facts the probe measured: a card fact as the card's, an
    architecture fact held to the architecture's file; read back as a card (its rates of the card, on its SMs)."""
    if not card.is_file():
        raise SystemExit(f"record_card: no card {card.name}: write the card's name and architecture first "
                         f"(docs/specs/facts/hardware-facts.md#a-card), then record it")
    doc = json.loads(card.read_text())
    table = dict(table)
    measured = table.pop("facts", {})
    architecture = facts.architecture(doc.get("architecture"))
    differ = []
    for name, fact in measured.items():
        if name in facts.SCHEMA.card:
            doc.setdefault("facts", {})[name] = {"value": fact["value"], "measured_by": fact["measured_by"]}
        elif architecture.get(name) != fact["value"]:
            differ.append(f"{name}: the card measures {fact['value']}, {architecture.name} states {architecture.get(name)}")
    if differ:
        raise SystemExit(f"record_card: {card.name} differs from its architecture's facts "
                         f"(warpline/facts/architectures/{architecture.name}.json): " + "; ".join(differ))
    doc["rates"] = table
    text = json.dumps(doc, indent=1) + "\n"
    facts.load(text, card.name)
    card.write_text(text)


def report(recorded: list[Path], checkout: Path) -> int:
    """WHAT `--from` WOULD REFUSE, written nothing: the facts whose files changed since their tables (`by_fact`), each
    recording's invalid rows and costs and measures, each named with its reason, per lock, and the card's own clock beside the
    probe's (`clock_evidence`) where the two disagree. Always exits 0."""
    raws, moved = by_fact([(w, json.loads((w / "rates.json").read_text())) for w in recorded], checkout)
    for m in moved:
        print(f"refused: {m}")
    tables = [judged(t) for t in raws]
    for t in sorted(tables, key=lambda t: t.get("locked_mhz") or 0):
        bad = invalid(t)
        print(f"{t.get('locked_mhz')} MHz: {len(bad)} invalid, {len(t.get('lost') or [])} lost")
        for b in bad:
            print(f"  {b}")
        for x in t.get("lost") or []:
            print(f"  {lost_name(x)}: lost ({x['how']})")
    evidence = clock_evidence(tables)
    print(f"clock evidence: {len(evidence)} counts, {sum(not e['agree'] for e in evidence)} disagree")
    for e in evidence:
        if not e["agree"]:
            print(f"  {e['locked_mhz']} MHz {e['stream']} {e.get('shape', '')} {e.get('dtype', '')} in_flight={e.get('in_flight')}: "
                  f"probe {e['probe_ghz']} GHz, card {e['nvml_ghz']} GHz, ratio {e['ratio']}, taken={e['taken']}, "
                  f"saturated={e.get('saturated')}")
    off = clock_disagreements(evidence)
    print(f"clock: {len(off)} taken and unsaturated (the writer refuses them), {len(clock_throttled(evidence))} taken and "
          f"saturated (throttled: taken at the probe's clock, logged)")
    return 0


def holds_every_fact(tables: list[dict]) -> None:
    """THE CARD'S HOME, the highest lock read (`merged` takes its costs, facts and clock-independent rows), refused where it did
    not measure every fact (the facts list's, `all_facts`): each must be in its `measured` or named lost (a lost fact is refused
    and listed, `refused`). A lock below the highest is `--clocked-only`, the clocked facts alone, so a set whose every-fact lock
    is missing (failed, or not given) would else be written as a card of clocked rows with a lower lock as its top. `tables`
    are the probe's as it wrote them (`judged` keeps no `measured`); a table before observations lists none: every fact at
    every lock, the H100's."""
    top = max(tables, key=lambda t: t.get("locked_mhz") or 0)
    if "measured" not in top:
        return
    stated = {*top["measured"], *(x["fact"] for x in top.get("lost") or [])}
    missing = [f for f in all_facts() if f not in stated]
    if missing:
        raise SystemExit(f"record_card: the highest lock read, {top.get('locked_mhz')} MHz, did not measure "
                         f"{', '.join(missing)} (a lock below the every-fact lock measures the clocked facts alone): the "
                         f"every-fact lock is missing, so no card is written: record it, then write the card from every lock")


def written_from(recorded: list[Path], checkout: Path, old: bool = False) -> int:
    """Recordings' directories (`--out`'s: `rates.json`) into the checkout's card, several at their locked clocks as one
    table of points (`merged`), the rows, costs and measures a recording states invalid (or lost) refused and listed
    (`refused`), and EACH FACT HELD TO ITS PROBE (`by_fact`): a fact whose measuring files changed since its table's probe
    commit refused, naming them, and a lock's fact recorded again since (a table of that fact alone at the lock) taken from
    it. Refused whole where a directory holds no table (`rates.json`: not a lock's recording, the diagnostics' directories
    among them), and where the highest lock read did not measure every fact (`holds_every_fact`: a lower lock measures the
    clocked facts alone, so a set whose every-fact lock is missing is no card). `old`: the recordings are of a probe before
    situations (`legacy`), their commit kept as the card's source."""
    given = []
    for where in recorded:
        path = where / "rates.json"
        if not path.is_file():
            raise SystemExit(f"record_card: {where} holds no table (rates.json): not a lock's recording (the diagnostics' "
                             f"directories are none): give the locks' alone")
        given.append((where, json.loads(path.read_text())))
    raws, moved = ([t for _, t in given], []) if old else by_fact(given, checkout)
    tables, probed = [], []
    for raw in raws:
        table = judged(raw)
        if old:
            table = legacy(table)
        if not table.get("rows"):
            #: A LOCK THAT LOST EVERY ROW (its every fact lost, or a table of no rows): named and not read, so its loss refuses
            #: no other lock's points
            print(f"record_card: the {table.get('locked_mhz')} MHz recording holds no row "
                  f"({', '.join(x['fact'] for x in table.get('lost') or []) or 'none lost'}): not read")
            continue
        tables.append(table)
        probed.append(raw)
    if not tables:
        raise SystemExit("record_card: no recording holds a row: no card is written")
    #: of the probe's tables as it wrote them (`judged` keeps no `measured`)
    holds_every_fact(probed)
    tables, refusals = refused(tables)
    refusals = moved + refusals
    for r in refusals:
        print(f"refused: {r}")
    if refusals:
        print(f"record_card: {len(refusals)} refused (a failed check is a probe's bug; a sweep with no plateau needs a wider "
              f"one, probes/common/; a fact whose files changed is recorded again): the card is written from the rest")
    table = merged(tables, recording_cited(recorded))
    evidence = clock_evidence(tables)
    off = clock_disagreements(evidence)
    if off:
        raise SystemExit("record_card: a point's clock disagrees with the card's own SM clock (NVML's, sampled during its "
                         "launches): " + "; ".join(off) + ": the probe's clock measurement is the fault "
                         "(docs/specs/probes/clocks.md#light-load)")
    slug = facts.slug(facts.rates_from(table).device)
    card = checkout / "warpline" / "facts" / "cards" / f"{slug}.json"
    write_card(card, table)
    if evidence:
        where = checkout / "probes" / "record" / "clocks" / f"{slug}.json"
        where.parent.mkdir(parents=True, exist_ok=True)
        throttled = clock_throttled(evidence)
        where.write_text(json.dumps({"about": "the probe's clock beside the card's own reported SM clock, each sweep count of each "
                                              "row at each lock (docs/specs/probes/clocks.md#light-load); throttled: the taken "
                                              "counts that saturate their pipe and disagree with the card's clock, taken at the "
                                              "probe's own (docs/specs/probes/clocks.md#saturation)",
                                     "tolerance": CLOCK_TOLERANCE, "saturation": SATURATION, "throttled": throttled,
                                     "counts": evidence}, indent=1) + "\n")
        light = [e for e in evidence if not e["agree"]]
        print(f"wrote {where.relative_to(checkout)}: {len(evidence)} counts, {len(light)} where the probe's clock and the "
              f"card's disagree ({len(throttled)} taken, saturated: throttled, at the probe's clock)")
    print(f"wrote the card {card.relative_to(checkout)} from {', '.join(map(str, recorded))}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="record_card", description=__doc__.split("\n\n")[0])
    ap.add_argument("--probe-bin", help="the card's architecture's probe program (`//probes:sm90a`): a path of the program's "
                                        "runfiles (`probes/sm90a.bin`), else the invoker's")
    ap.add_argument("--out", help="a directory for the table alone (`rates.json`): the device action's")
    ap.add_argument("--commit", help="the probe's commit, a device action's (default: the checkout's, `probe_commit`); `--from` "
                                     "holds each fact to it (`by_fact`)")
    ap.add_argument("--from", dest="recorded", nargs="+", help="recordings' directories (`--out`'s), one a locked clock: "
                                                               "written into the checkout's card as its points (`merged`)")
    ap.add_argument("--report", action="store_true", help="with --from: print what the writer would refuse (invalid rows per lock, "
                                                          "clock disagreements) and write nothing")
    ap.add_argument("--legacy", action="store_true", help="the recordings are of a probe before situations (`LEGACY`): read "
                                                          "as it ran them (`legacy`), their probe commit kept")
    ap.add_argument("--clocked-only", action="store_true", help="with --probe-bin: measure only the facts whose streams the SM clock "
                                                                "moves (the schema's `situated_by` names `clock`: `clocked_facts`), "
                                                                "a recording at a lock below its highest")
    ap.add_argument("--facts", help="with --probe-bin: measure these facts alone (comma-separated, the facts list's names, "
                                     "`all_facts`): a fact recorded again at a lock, beside the lock's every-fact table")
    ap.add_argument("--deadline-s", type=float, help="with --probe-bin: the seconds the recording ends its table within (the device "
                                                     "action's timeout less its start): the probe's processes stopped past it "
                                                     "and the facts not reached written lost")
    ap.add_argument("--ncu", help="Nsight Compute's `ncu` (with --probe-bin): the probe run again under it with "
                                  "WARPLINE_PROBE_COUNTERS=1, one scattered-read launch a (read size, grain), its DRAM bytes "
                                  f"({DRAM_METRIC}) written into each `hbm.scatter` measure as `dram_bytes_per_read`")
    a = ap.parse_args(argv)
    checkout = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
    #: a path given on the command line is the invoker's (`bazel run` starts the program in its runfiles)
    here = Path(os.environ.get("BUILD_WORKING_DIRECTORY", "."))
    if a.recorded:
        if not checkout:
            raise SystemExit("record_card: --from writes the checkout's card: run it with `bazel run`")
        if a.report:
            return report([here / r for r in a.recorded], Path(checkout))
        return written_from([here / r for r in a.recorded], Path(checkout), a.legacy)
    if not a.probe_bin:
        raise SystemExit("record_card: give --from a recording, or --probe-bin the card's probe program")
    if not a.out and not checkout:
        raise SystemExit("record_card: give --out, or run it with `bazel run`")
    if a.commit == "":
        raise SystemExit("record_card: the probe's commit is given empty: a device recording takes the checkout's "
                         "(`--define=probe_commit=$(git rev-parse HEAD)`)")
    commit = a.commit or probe_commit(Path(checkout or "."))
    named = [f for f in (a.facts or "").split(",") if f]
    unknown = [f for f in named if f not in all_facts()]
    if unknown or (named and a.clocked_only):
        raise SystemExit(f"record_card: --facts names {', '.join(unknown)}, no fact of the facts list" if unknown
                         else "record_card: give --facts or --clocked-only, not both")
    with tempfile.TemporaryDirectory() as tmp:
        out = here / a.out if a.out else Path(tmp)
        out.mkdir(parents=True, exist_ok=True)
        probe = Path(a.probe_bin) if Path(a.probe_bin).exists() else here / a.probe_bin
        #: THE RECORDING JUDGES NOTHING: the probe's table as it wrote it, its lost facts named, whatever it observed
        table = probe_table(probe.resolve(), out / "rates.json", commit, named or (clocked_facts() if a.clocked_only else []),
                            a.deadline_s - DEADLINE_MARGIN_S if a.deadline_s else None)
        if a.ncu:
            try:
                run = subprocess.run([a.ncu, "--metrics", DRAM_METRIC, "--csv", "--print-units", "base", "--kernel-name",
                                      "regex:scatter_read", str(probe.resolve()), str(out / "counters.json"), commit],
                                     check=True, capture_output=True, text=True, env={**os.environ, "WARPLINE_PROBE_COUNTERS": "1"})
                table = with_counters(table, run.stdout)
            except (subprocess.CalledProcessError, OSError, SystemExit) as e:
                table["counters_lost"] = f"the profiler's run gave no counters: {e}"
                print(f"record_card: {table['counters_lost']}", file=sys.stderr)
        #: THE LOCK ITS ACTION ASKED (the worker's `FSLA_GPU_CLOCK_MHZ`, under `gpu_clock_lock`): the recording's situation
        locked = os.environ.get("FSLA_GPU_CLOCK_MHZ", "")
        if locked.isdigit():
            table["locked_mhz"] = int(locked)
        (out / "rates.json").write_text(json.dumps(table, indent=1) + "\n")
        if not a.out:
            return written_from([out], Path(checkout))
    print(f"wrote {out / 'rates.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
