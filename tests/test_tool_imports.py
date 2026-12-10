"""A tool run as an action imports only what the action declares: each module the tool imports is imported by a Python that sees a
tree of exactly the declared inputs (`bazel/private/tool_imports.bzl`), where the action's tree is. `--module M` is a module to import;
the paths after `--` are the declared inputs, as `$(rootpaths ...)` writes them."""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

#: a generated file's path under the execution root, whose runfiles path is what follows
GENERATED = re.compile(r"^bazel-out/[^/]+/bin/")


def lay_out(paths: list[str], tree: Path) -> list[str]:
    """The inputs of this repository copied into `tree` at their paths (`warpline/checker/ncu.py`); the others (another repository's, the
    interpreter's) are not warpline's own and are left out. Returns the paths laid out."""
    laid = []
    for path in paths:
        path = GENERATED.sub("", path)
        if path.startswith(("external/", "../")):
            continue
        target = tree / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        laid.append(path)
    return laid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", action="append", required=True)
    ap.add_argument("inputs", nargs="*")
    a = ap.parse_args()
    failed = []
    with tempfile.TemporaryDirectory() as scratch:
        tree = Path(scratch)
        laid = lay_out(a.inputs, tree)
        if not laid:
            print("tool imports: the declared inputs hold no file of this repository", file=sys.stderr)
            return 1
        for module in a.module:
            # -I: nothing of the environment, the working directory or the user's site; the tree is the only import path
            code = f"import sys; sys.path.insert(0, {str(tree)!r}); import {module}"
            done = subprocess.run([sys.executable, "-I", "-c", code], cwd=tree, capture_output=True, text=True, check=False)
            if done.returncode != 0:
                failed.append((module, done.stderr.strip().splitlines()[-1] if done.stderr.strip() else f"exit {done.returncode}"))
    for module, why in failed:
        print(f"tool imports: `import {module}` in a tree of the declared inputs alone: {why}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
