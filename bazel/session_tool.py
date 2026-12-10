"""A SESSION'S TOOL (`warpline_session`, bazel/private/session.bzl): run by fsla-devtools' instrument in its tree, the entry's
runfiles laid out at their runfiles paths (the tree's root their runfiles directory). It writes the session's spec
(`warpline-session/5`), its binary the entry's own compiled module (`warpline.session.entry_binary`: the one the entry binds
its worker to load from inside its bundle, the file the kernel runs from), whose command is fsla-devtools' reps runner over the entry (`python -m fsla_devtools.timing.reps`: set
up, warmed, each rep's reset, prepare and flush, the reps inside the profiler's region, the entry's collect), runs `warpline
session` on it into `DIR` (the session's directory, the instrument's kept one), and writes the session's record as its JSON.

    session_tool.py --identity I [--place P] --name N [--plain] [--stamps] [--profile SPEC]... [--lines F [--source-root D]]
                    [--launch I] --reps R [--warmup W] [--flush] [--clock-mhz M] [--rates CARD [--unit NAME=COUNT]]
                    --entry DESCRIPTION [--cell NAME] --dir DIR --json OUT
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

#: warpline's package in the tree: this file's repository (`external/warpline/bazel/session_tool.py`)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from warpline import session  # noqa: E402


def profiler_home(tree: Path) -> str | None:
    """The directory of the pinned Nsight Compute's `ncu` in the tree (`@nsight_compute//:ncu`, under its `target/<host>/`):
    the `CUDA_HOME` warpline's runner finds the profiler in; None where the tree holds none."""
    found = sorted(p.parent for p in tree.glob("external/*/target/*/ncu") if p.is_file())
    if len(found) > 1:
        raise SystemExit(f"session: the tree holds {len(found)} pinned profilers, not one")
    return str(found[0].absolute()) if found else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--identity", required=True,
                    help="the session's identity: the caller's own name for what its sessions are of, one for every build an "
                         "overlap composes, never read as a kernel's name")
    ap.add_argument("--place", help="the kernel the run is of, where the profile holds several (`run --place`); default: what ran")
    ap.add_argument("--name", required=True)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--stamps", action="store_true")
    ap.add_argument("--profile", action="append", default=[])
    ap.add_argument("--lines")
    ap.add_argument("--source-root")
    ap.add_argument("--launch", type=int)
    ap.add_argument("--reps", type=int, required=True)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--flush", action="store_true")
    ap.add_argument("--clock-mhz", type=int)
    ap.add_argument("--rates", help="the card's facts file, at its runfiles path in the tree: the run's floor is priced at it")
    ap.add_argument("--unit", help="NAME=COUNT: the unit of work the run's instructions are counted a")
    ap.add_argument("--entry", required=True, help="the entry's description, at its runfiles path in the tree")
    ap.add_argument("--cell")
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--json", required=True, type=Path)
    a = ap.parse_args()
    tree = Path.cwd()
    try:
        binary = session.entry_binary(tree, a.entry)
    except session.SessionError as e:
        raise SystemExit(f"session {a.name}: {e}") from e
    scratch = Path(tempfile.mkdtemp(prefix="warpline-session-"))
    collected = scratch / "collected"
    collected.mkdir()
    command = [sys.executable, "-m", "fsla_devtools.timing.reps", "--runfiles", str(tree), "--entry", a.entry,
               "--reps", str(a.reps), "--warmup", str(a.warmup), "--out", str(collected.absolute())]
    command += ["--cell", a.cell] if a.cell else []
    command += ["--flush"] if a.flush else []
    #: a stamped-only run has no profile to name its kernel: the harness traces one warm-up call and writes the launched kernel to
    #: the run's conditions (tracing and Nsight Compute do not coexist, so a profiled session never asks)
    command += ["--probe-launch"] if a.stamps and not a.profile else []
    conditions = {"warmup": a.warmup, "cache": "l2 flushed before each rep" if a.flush else
                  ("the profiler's own (all caches, each pass)" if a.profile else "as the previous rep left it"),
                  "clock_mhz": a.clock_mhz}
    spec = {"format": session.FORMAT, "identity": a.identity, "binary": str(binary.absolute()), "name": a.name,
            "plain": a.plain, "stamps": a.stamps, "profile": a.profile, "command": command, "reps": a.reps, "conditions": conditions}
    if a.place:
        spec["place"] = a.place
    if a.lines:
        spec |= {"lines": a.lines} | ({"source_root": a.source_root} if a.source_root else {})
    if a.launch is not None:
        spec["launch"] = a.launch
    if a.rates:
        spec["rates"] = str((tree / a.rates).absolute())
    if a.unit:
        unit, _, count = a.unit.partition("=")
        spec["unit"] = {"name": unit, "count": float(count)}
    spec_path = scratch / "session.spec.json"
    spec_path.write_text(json.dumps(spec, indent=1) + "\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep))
    home = profiler_home(tree)
    if home:
        env["CUDA_HOME"] = home
    done = subprocess.run([sys.executable, "-m", "warpline", "session", str(spec_path), "-o", str(a.dir)], env=env, check=False)
    if done.returncode:
        return done.returncode
    a.json.write_text((a.dir / "session.json").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
