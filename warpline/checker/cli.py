"""The checker's commands. Exit 0 when nothing is refused, 1 on a refusal, 2 when a tool, a text or the declaration,
ledger, notes or manifest file is not usable.

- `warpline manifest <binary> [-o FILE]`: the static MANIFEST of a binary (`manifest.py`), written as JSON: what each rule found
  and the figures of each kernel; `--text` prints every field as `path = value`.
- `warpline merge-manifests A B ... -o FILE`: the static manifests of a program's units, each made alone, as the one manifest of the program.
- `warpline check <binary> --declare FILE`: the manifest judged in one command (`--manifest FILE` also writes it), with the
  kernels' run manifests (`--run FILE`, repeated) judged with it against the one declarations file.
- `warpline regions --profile CSV --lines LISTING [--source-root DIR] [--place NAME] [--launch I]`: a profile's per-instruction
  samples grouped into the kernel's regions (`regions.py`: the `@region` markers of its sources), as text; the same figures are the
  run manifest's `regions`.
- `warpline lines --lines LISTING (--kernel REGEX | --place NAME) [--source-root DIR] [--region NAME] [--frames]`: with no profile, one
  kernel's instructions by region with their source lines, from the listing alone (`lines.sass_view`).
- `warpline lines --profile CSV --lines LISTING [--source-root DIR] [--region NAME] [--instructions] [--top N]`: inside a region
  (`lines.py`): its source lines by samples, its instructions in order with their stall reasons, its opcodes; the source page held
  to the listing's function instruction for instruction first.
- `warpline held <binary> [--kernel REGEX] [--lines FILE]`: what each loop of each kernel holds at its top, by where it was made
  (`held.py`), as text.
- `warpline census <manifest>... --card CARD --threads N`: a view of static manifests (`census.py`): each kernel by its function,
  its instantiations' registers, the CTAs an SM holds by its registers on the card at N threads, the bytes spilled and the local
  accesses in loops; exit 1 on a launch bound the assembler discarded.

Optional inputs of a binary: `--notices <build log>` (the toolkit's messages, read against the notice ledger: the module's base
ledger, with the rows of `--ledger <file>` overriding or adding; repeated for a build whose compiles each saved their own, read
as one log in the order given), `--lines <listing>` (the disassembly with source-line marks, so
a finding names source lines), `--source-root <dir>` (where the sources the listing names are read: their `@region` markers are the
kernels' regions, which the rule `region_marks` judges). Of a comparison: `--notes <file>` (the project's notes per rule, beside or instead of the
declarations file's own) and `--ledger` (to know the rules a project's own rows count under).

What the checker gives the common verbs (`warpline/cli.py`): a run manifest's rules from a profiler's exports
(`run-manifest --profile`, `RUN_GIVES`), its place, the kernel the profile is of (`RUN_PLACE`), its regions (`--lines`, `RUN_REGIONS`), what its launch executed, for its floor
(`--rates`, `RUN_USAGE`), the profiled run of a task (`run --profile`, `RUN_TAKES`: the task under the profiler,
then its exports and the profiler's version) and the rule names a declaration may name (`rule_names`)."""
from __future__ import annotations

import dataclasses
import json
import re
import sys
import subprocess
from pathlib import Path

from .. import checkers, command, declare, facts, pricing
from .. import cli as common
from .. import manifest as formats
from ..run import Collected, Started, Takes
from . import cfg as cfg_mod, census, chain as chain_mod, counters as counters_mod, graph as graph_mod, held, lines, manifest as manifest_mod, model, ncu, notices, readers, regions, runner, sass_diff, usage
from .rules import profile_registry, registry

_USER_ERRORS = (declare.DeclarationError, checkers.CheckerError, notices.LedgerError, formats.ManifestError, formats.InputError,
                runner.ToolError, readers.ReaderError, model.ModelError, OSError)


def _ledger(a) -> list[notices.Row]:
    ledger = notices.base_ledger()
    if a.ledger:
        ledger = notices.merge(ledger, notices.load_ledger(Path(a.ledger).read_text()))
    return ledger


def kernels(a) -> dict[str, model.Kernel]:
    """The kernels of the binary (or fixture) `a.record`, with source lines where `a.lines` (or a fixture's `.lines`) is given,
    and their marked regions where `a.source_root` (or a fixture's `.sources/`) is."""
    lines, sources = getattr(a, "lines", None), getattr(a, "source_root", None)
    return (runner.kernels_of_files(a.record, lines, sources) if a.fixture
            else runner.kernels_of(a.record, a.arch, a.toolkit, lines, allow_empty=getattr(a, "allow_empty", False),
                                   sources=sources))


def collect_manifest(a, ledger: list[notices.Row]) -> formats.Manifest:
    """The static manifest of the binary (or fixture) `a.record`, with its notices when given (every log of `--notices`, each
    ended by a blank line, so no message runs on into the next log's), of the binary's build (`build`, the sha256 of its bytes;
    a fixture's none)."""
    found = kernels(a)
    read = notices.read_notices("".join(Path(p).read_text() + "\n" for p in a.notices)) if a.notices else None
    made = manifest_mod.collect(list(found.values()), registry(), notices=read, ledger=ledger, arch=getattr(a, "arch", None))
    return made if a.fixture else dataclasses.replace(made, build=formats.digest_of(a.record))


def rule_names(ledger: str | None) -> list[str]:
    """The rule names a declaration may name (`manifest.rule_names`), with the rows of the project's ledger file when given."""
    try:
        rows = notices.merge(notices.base_ledger(), notices.load_ledger(Path(ledger).read_text())) if ledger else None
    except notices.LedgerError as e:
        raise formats.InputError(str(e)) from e
    return manifest_mod.rule_names(rows)


def give_rules(paths: list[str], place: str, launch: int | None = None) -> formats.RunPart:
    """`run-manifest --profile`: the profile rules on the exports, at the place (`manifest.run_rules`), and the launch's
    counters and instances, each metric the details page holds (`manifest.run_counters`); with `launch` (`--launch I`), the
    exports narrowed first to the place's I-th launch (`manifest.one_launch`)."""
    texts = [Path(p).read_text() for p in paths]
    try:
        if launch is not None:
            texts = manifest_mod.one_launch(texts, place, launch)
        profiles = ncu.profiles_of(texts)
        counters, instances, said = manifest_mod.run_counters(texts, place)
    except readers.ReaderError as e:
        raise formats.InputError(str(e)) from e
    part = manifest_mod.run_rules(profiles, place, profile_registry())
    return dataclasses.replace(part, counters=counters, instances=instances, said=(*part.said, *said))


#: what the checker gives a run manifest (`warpline/cli.py`)
RUN_GIVES = {"--profile": give_rules}


def give_place(paths: list[str], place: str | None) -> tuple[str, tuple[str, ...]]:
    """`run-manifest --profile`: THE RUN'S PLACE, what ran (`manifest.run_place`): with no place, the profile's one kernel in the
    static manifest's form, refused where it holds several; with one, the place, refused by name where the profile's one
    kernel is not it."""
    try:
        return manifest_mod.run_place([Path(p).read_text() for p in paths], place)
    except readers.ReaderError as e:
        raise formats.InputError(str(e)) from e


#: what the checker gives a run manifest's place (`warpline/cli.py`): a profile names the kernel that ran
RUN_PLACE = {"--profile": give_place}


def _demangle(names: list[str], toolkit: str | None = None) -> dict[str, str]:
    """`c++filt` over mangled names (a listing of several functions is read at the profiled kernel's), the toolkit's `cu++filt`
    where `toolkit` is given."""
    done = subprocess.run([runner.demangler(toolkit)], input="\n".join(names) + "\n", capture_output=True, text=True, check=True)
    return readers.demangled(done.stdout, names)


def give_regions(profile: list[str], listing: str, root: str | None, place: str | None, launch: int | None = None,
                 demangle=None) -> formats.RunPart:
    """`run-manifest --lines`: the profile's samples grouped into the kernel's regions (`regions.regions_part`), the listing the
    binary's line info and `root` where its sources are read for their markers (`--source-root`, the working directory by
    default); with `launch`, the exports narrowed first as `give_rules` does."""
    texts = [Path(p).read_text() for p in profile]
    try:
        if launch is not None:
            texts = manifest_mod.one_launch(texts, place, launch)
        return regions.regions_part(texts, Path(listing).read_text(), Path(root or "."), place, demangle or _demangle)
    except (readers.ReaderError, runner.ToolError) as e:
        raise formats.InputError(f"--lines: {e}") from e


#: what the checker gives a run manifest's regions (`warpline/cli.py`)
RUN_REGIONS = {"--lines": give_regions}


def give_usage(profile: list[str], place: str | None, launch: int | None = None, listing: str | None = None,
               root: str | None = None, demangle=None) -> tuple[dict, dict | None, list[str]]:
    """`run-manifest --rates`: what the launch executed (`usage.run_usage`, from the profile's source page), the kernel's and,
    with a line listing, each region's; with `launch`, the exports narrowed first as `give_rules` does."""
    texts = [Path(p).read_text() for p in profile]
    try:
        if launch is not None:
            texts = manifest_mod.one_launch(texts, place, launch)
        return usage.run_usage(texts, place, Path(listing).read_text() if listing else None, Path(root or "."),
                               demangle or _demangle)
    except (readers.ReaderError, runner.ToolError) as e:
        raise formats.InputError(f"--rates: {e}") from e


#: what the checker gives a run manifest's floor: the launch's usage, the kernel's and each region's (`warpline/cli.py` prices
#: it, `warpline.floor.run_floor`)
RUN_USAGE = {"--profile": give_usage}


def one_build(profile: list[str], listing: str) -> None:
    """A profile and a listing read together are ONE BUILD (`formats.one_build`): the build the profile's run recorded beside
    it (`formats.profile_build`) and the one the listing names (`formats.listing_build`); refused where they differ, a file
    that names none said on the standard error."""
    for line in formats.one_build([(f"the profile ({', '.join(profile)})", formats.profile_build(profile)),
                                   (f"the listing ({listing})", formats.listing_build(listing))], "the profile and the listing"):
        print(line, file=sys.stderr)


def regions_binary(a) -> int:
    """`regions`: the profile's samples grouped into the kernel's regions, as text (`regions.report`), the profile and the
    listing one build (`one_build`)."""
    try:
        one_build(a.profile, a.lines)
        part = give_regions(a.profile, a.lines, a.source_root, a.place, a.launch)
        sys.stdout.write(regions.report(part.figures["regions"]))
        for line in part.said:
            print(line)
    except _USER_ERRORS as e:
        print(f"warpline: {e}", file=sys.stderr)
        return 2
    return 0


def lines_binary(a) -> int:
    """`lines`: a region's source lines and instructions with their samples (`lines.report`), the source page and the listing
    checked to be of one build (`one_build`) and to correspond first; with no `--profile`, one kernel's instructions by region
    from the listing alone (`lines.sass_view`)."""
    try:
        root = Path(a.source_root or ".")
        if not a.profile:
            for flag, given in (("--instructions", a.instructions), ("--top", a.top), ("--launch", a.launch is not None)):
                if given:
                    raise formats.InputError(f"{flag} needs --profile (the samples it prints)")
            text, said = lines.sass_view(Path(a.lines).read_text(), root, a.place, a.kernel, a.region, a.frames,
                                         lambda names: _demangle(names, a.toolkit))
            sys.stdout.write(text)
            for line in said:
                print(line, file=sys.stderr)
            return 0
        for flag, given in (("--kernel", a.kernel), ("--frames", a.frames)):
            if given:
                raise formats.InputError(f"{flag} is for the listing alone (no --profile)")
        one_build(a.profile, a.lines)
        texts = [Path(p).read_text() for p in a.profile]
        if a.launch is not None:
            texts = manifest_mod.one_launch(texts, a.place, a.launch)
        found, marked, said = lines.placed(texts, Path(a.lines).read_text(), root, a.place, _demangle)
        sys.stdout.write(lines.report(found, marked, root, a.region, a.instructions, a.top))
        for line in said:
            print(line)
    except _USER_ERRORS as e:
        print(f"warpline: {e}", file=sys.stderr)
        return 2
    return 0


def _names_if_possible(toolkit: str | None):
    """`_demangle`, or the mangled names where no demangler is found (said once on the standard error)."""
    def known(names: list[str]) -> dict[str, str]:
        try:
            return _demangle(names, toolkit)
        except (runner.ToolError, OSError, subprocess.CalledProcessError) as e:
            print(f"warpline: note: no demangler ({e}): names stay mangled", file=sys.stderr)
            return {n: n for n in names}
    return known


def sass_diff_binary(a) -> int:
    """`sass-diff`: two listings' normalized difference (`sass_diff.diff`), as text or JSON."""
    try:
        result = sass_diff.diff(Path(a.old).read_text(), Path(a.new).read_text(), Path(a.source_root or "."),
                                _names_if_possible(a.toolkit), a.function, a.region, a.context, a.encoding,
                                counters_mod.texts_of(a.old_counters) if a.old_counters else None,
                                counters_mod.texts_of(a.new_counters) if a.new_counters else None, a.launch)
    except (*_USER_ERRORS, OSError) as e:
        print(f"warpline: {e}", file=sys.stderr)
        return 2
    sys.stdout.write(json.dumps(result, indent=1) + "\n" if a.json else sass_diff.report(result, a.max_lines))
    return 0


def _selected(a, listing: str) -> dict[str, graph_mod.Function]:
    """The listing's functions that `--function` names, with their graphs (`graph.functions`)."""
    try:
        match = re.compile(a.function) if a.function else None
    except re.error as e:
        raise readers.ReaderError(f"--function {a.function!r}: {e}") from e
    found = graph_mod.functions(listing, Path(a.source_root or "."), match, _names_if_possible(a.toolkit))
    if not found:
        raise readers.ReaderError("no function of the listing" + (f" matches --function {a.function!r}" if a.function else ""))
    return found


def _rows(a, fn: graph_mod.Function):
    """The counters of the binary (`--counters`, `counters.rows_for`) at the function's instructions, None where none were given."""
    if not a.counters:
        return None
    rows = counters_mod.rows_for(counters_mod.texts_of(a.counters), fn.demangled, fn.listed, a.launch, a.place)
    if rows is None:
        raise readers.ReaderError(f"--counters {a.counters}: no source page of {fn.demangled!r}")
    return rows


def cfg_binary(a) -> int:
    """`cfg`: each function's loops, blocks and edges from the listing (`cfg.report`), or as JSON."""
    try:
        found = _selected(a, Path(a.listing).read_text())
        data = {"functions": []}
        for fn in found.values():
            if fn.graph is None:
                print(f"warpline: note: {fn.demangled}: no graph (the listing is cut short, or holds no instruction)", file=sys.stderr)
                continue
            data["functions"].append(cfg_mod.describe(fn, a.region, _rows(a, fn)))
        if a.region and not any(f["loops"] for f in data["functions"]):
            raise formats.InputError(f"--region {a.region!r}: no loop holds an instruction of that region")
    except (*_USER_ERRORS, OSError) as e:
        print(f"warpline: {e}", file=sys.stderr)
        return 2
    sys.stdout.write(json.dumps(data, indent=1) + "\n" if a.json else cfg_mod.report(data, a.max_blocks))
    return 0


def chain_binary(a) -> int:
    """`chain`: one instruction's producers and consumers (`chain.analyze`), as text or JSON."""
    try:
        found = _selected(a, Path(a.listing).read_text())
        hits = chain_mod.find(found, a.at)
        if len(hits) > a.max_roots:
            print(f"warpline: note: {a.at} names {len(hits)} instructions; the first {a.max_roots} are followed (a PC names one)", file=sys.stderr)
        results = []
        for fn, address in hits[:a.max_roots]:
            results.append(chain_mod.analyze(fn, address, a.reg, a.depth, a.cross_loops, _rows(a, fn), a.max_steps))
    except (*_USER_ERRORS, OSError) as e:
        print(f"warpline: {e}", file=sys.stderr)
        return 2
    sys.stdout.write(json.dumps({"chains": results}, indent=1) + "\n" if a.json else chain_mod.report(results))
    return 0


def start_profile(out: Path, specs: list[str]) -> Started:
    """`run --profile`, before the task: the profiler it runs under (`runner.profile_command`)."""
    try:
        return Started(prefix=tuple(runner.profile_command(out, specs)))
    except runner.ToolError as e:
        raise formats.InputError(f"--profile: {e}") from e


def collect_profile(out: Path, specs: list[str]) -> Collected:
    """`run --profile`, after the task: the report's pages as files (`runner.export`), the sampled series' raw pages beside them
    where a sampling section was collected (`runner.export_samples`: the recorder's sampled layer reads them, `run-manifest` does
    not), and the profiler's version, said in the run manifest."""
    try:
        pages, version = runner.export(out, specs)
        samples = runner.export_samples(out, specs)
    except (runner.ToolError, readers.ReaderError) as e:
        raise formats.InputError(f"--profile: {e}") from e
    return Collected(tuple(str(p) for p in pages),
                     (str(runner.report_of(out)), str(out / runner.VERSION), *(str(p) for p in samples)),
                     (f"note: profiled with Nsight Compute {version}",))


#: what the checker does with a run (`warpline/run.py`)
RUN_TAKES = {"--profile": Takes("--profile", start_profile, collect_profile)}


def _runs(a) -> list[formats.Manifest]:
    """The run manifests of `--run`, each of the run format."""
    found = []
    for path in a.run or ():
        m = formats.loads(Path(path).read_text())
        if m.format != formats.RUN_FORMAT:
            raise formats.ManifestError(f"--run {path}: not a run manifest (format {formats.RUN_FORMAT!r}); a static manifest "
                                        f"is the binary's own")
        found.append(m)
    return found


def check_binary(a) -> int:
    """`check`: the manifest of a binary (and the run manifests of `--run`), compared with the declarations."""
    try:
        ledger = _ledger(a)
        manifest = collect_manifest(a, ledger)
        runs = _runs(a)
        if getattr(a, "manifest", None):
            Path(a.manifest).write_text(formats.dumps(manifest))
        return common.judge(a, [manifest, *runs], [a.record, *(a.run or ())])
    except _USER_ERRORS as e:
        print(f"warpline: {e}", file=sys.stderr)
        return 2


def manifest_binary(a) -> int:
    """`manifest`: write the manifest of a binary (to `-o FILE`, else to stdout), or with `--text` every field of each kernel
    (`manifest.report`) as lines."""
    try:
        manifest = collect_manifest(a, _ledger(a))
        if a.text:
            if a.kernel:
                re.compile(a.kernel)
            text = formats.report(manifest, a.kernel) or "no kernel matches\n"
        else:
            text = formats.dumps(manifest)
        if a.out:
            Path(a.out).write_text(text)
        else:
            sys.stdout.write(text)
    except (re.error, *_USER_ERRORS) as e:
        print(f"warpline: {e}", file=sys.stderr)
        return 2
    return 0


def merge_manifests(a) -> int:
    """`merge-manifests`: the static manifests of a program's units written as one (`manifest.merge`), to `-o FILE`."""
    try:
        merged = formats.merge([formats.loads(Path(p).read_text()) for p in a.manifest_file])
        Path(a.out).write_text(formats.dumps(merged))
    except _USER_ERRORS as e:
        print(f"warpline: {e}", file=sys.stderr)
        return 2
    return 0


def _card(given: str) -> facts.Card:
    """The card `--card` names: a card's facts file, or a shipped card by its name."""
    path = Path(given)
    found = facts.load(path.read_text(), given) if path.is_file() else facts.card(given)
    if not isinstance(found, facts.Card):
        raise facts.FactsError(f"{given}: an architecture's facts, not a card's")
    return found


def census_manifests(a) -> int:
    """`census`: each static manifest's kernels by function (`census.report`); exit 1 on a discarded launch bound."""
    try:
        card = _card(a.card)
        discarded = False
        for path in a.manifest_file:
            found = formats.loads(Path(path).read_text())
            if found.format != formats.FORMAT:
                raise formats.ManifestError(f"{path}: a run manifest; the census reads a static one ({formats.FORMAT!r})")
            table, bounds = census.rows(found, card, a.threads)
            sys.stdout.write(census.report(path, table, bounds, a.threads))
            discarded = discarded or bool(bounds)
    except (census.CensusError, facts.FactsError, pricing.PricingError, *_USER_ERRORS) as e:
        print(f"warpline: {e}", file=sys.stderr)
        return 2
    return 1 if discarded else 0


def held_binary(a) -> int:
    """`held`: what each loop of each kernel holds at its top (`held.report`), as text."""
    try:
        found = list(kernels(a).values())
        text = held.report(found, a.kernel)
    except (re.error, *_USER_ERRORS) as e:
        print(f"warpline: {e}", file=sys.stderr)
        return 2
    if getattr(a, "lines", None) and not any(k.lines for k in found):
        print("warpline: note: the listing with source lines names none of the kernels' functions", file=sys.stderr)
    sys.stdout.write(text or "no kernel matches\n")
    return 0


HEADING = "checker: read a compiled kernel (the vendor tools' outputs) against the rules and the project's declarations"


def execute(a) -> int:
    return a.fn(a)


def main(argv=None) -> int:
    """`python -m warpline.checker`: the checker's verbs, with the common ones."""
    return command.main(argv, [sys.modules[__name__]], prog="python -m warpline.checker")


def register(sub) -> None:
    c = sub.add_parser("check", help="a compiled kernel against the rules and the project's declarations (exit 1 on a refusal)")
    c.add_argument("record", help="a binary: executable, library, fatbin or cubin (or, with --fixture, the stem of saved outputs)")
    c.add_argument("--declare", metavar="FILE",
                   help="check the binary's kernels against the rules, with the project's declarations (JSON)")
    c.add_argument("--notices", metavar="LOG", action="append",
                   help="the build's messages (ptxas/nvcc output saved to a file), read against the notice ledger; repeat "
                        "for a log a compile")
    c.add_argument("--ledger", metavar="FILE",
                   help="the project's notice ledger (JSON): its rows override or add to the module's base ledger")
    c.add_argument("--run", metavar="FILE", action="append",
                   help="a run manifest of a kernel of the binary (`warpline run-manifest`), judged with the binary's manifest "
                        "against the one declarations file; repeat for several")
    c.add_argument("--notes", metavar="FILE", help="the project's notes per rule ({\"notes\": {rule: text}}), printed "
                   "after a refusal's fix; the declarations file may carry them too")
    c.add_argument("--manifest", metavar="FILE", help="also write the binary's manifest (docs/specs/checker/manifest.md) to FILE")
    c.add_argument("--fixture", action="store_true",
                   help="the argument is the stem of saved tool outputs (STEM.sass, .cfg.dot, .res), not a binary")
    c.add_argument("--arch", help="the binary's architecture to read (sm_90a); needed for a fat binary of several")
    c.add_argument("--toolkit", metavar="DIR", help="the CUDA toolkit's root (default: CUDA_HOME, then PATH)")
    c.add_argument("--lines", metavar="LISTING", help="the disassembly with source-line marks (`nvdisasm --print-line-info` "
                     "of a cubin built with `--generate-line-info`), so a finding names source lines; with --fixture, "
                     "`STEM.lines` is read when it exists")
    c.add_argument("--source-root", metavar="DIR", help="where the sources the listing (--lines) names are read for their "
                     "`@region` markers, so the rule `region_marks` judges the kernel's regions; with --fixture, `STEM.sources/` "
                     "is read when it exists")
    c.set_defaults(fn=check_binary)
    fa = sub.add_parser("manifest", help="the MANIFEST of a compiled kernel: what each rule found and the figures of its loops, as "
                                         "JSON (--text: every field, a line each)")
    fa.add_argument("record", help="a binary: executable, library, fatbin or cubin (or, with --fixture, the stem of saved outputs)")
    fa.add_argument("-o", "--out", metavar="FILE", help="write the manifest here (default: stdout)")
    fa.add_argument("--text", action="store_true", help="print every field as `path = value` (what a bound, a hash or coverage names)")
    fa.add_argument("--kernel", metavar="REGEX", help="with --text, only the kernels whose demangled name matches")
    fa.add_argument("--notices", metavar="LOG", action="append",
                    help="the build's messages, counted under the notice ledger's rules; repeat for a log a compile")
    fa.add_argument("--ledger", metavar="FILE", help="the project's notice ledger (JSON), over the module's base ledger")
    fa.add_argument("--allow-empty", action="store_true", help="a binary with no kernel is an empty manifest, not an error (a unit of a "
                    "program that holds none; `merge-manifests` refuses a program with none)")
    fa.add_argument("--fixture", action="store_true", help="the argument is the stem of saved tool outputs")
    fa.add_argument("--arch", help="the binary's architecture to read (sm_90a)")
    fa.add_argument("--toolkit", metavar="DIR", help="the CUDA toolkit's root (default: CUDA_HOME, then PATH)")
    fa.add_argument("--lines", metavar="LISTING", help="the disassembly with source-line marks (`nvdisasm --print-line-info` "
                     "of a cubin built with `--generate-line-info`), so a finding names source lines; with --fixture, "
                     "`STEM.lines` is read when it exists")
    fa.add_argument("--source-root", metavar="DIR", help="where the sources the listing (--lines) names are read for their "
                     "`@region` markers, so the rule `region_marks` judges the kernel's regions; with --fixture, `STEM.sources/` "
                     "is read when it exists")
    fa.set_defaults(fn=manifest_binary)
    rg = sub.add_parser("regions", help="a profile's samples grouped into the kernel's regions: each region's share of the samples, "
                                        "its reasons, executed instructions and shared wavefronts")
    rg.add_argument("--profile", metavar="CSV", action="append", required=True,
                    help="a Nsight Compute export of a profile with the section SourceCounters (`warpline run --profile` writes "
                         "`source.<I>.csv`; with --launch, also the details page)")
    rg.add_argument("--lines", metavar="LISTING", required=True,
                    help="the binary's disassembly with source-line marks and their callers (`nvdisasm --print-line-info-inline` of "
                         "a cubin built with `--generate-line-info`): the kernel's regions are the `@region` markers of the sources "
                         "it names")
    rg.add_argument("--source-root", metavar="DIR", help="where the sources the listing names are read (default: here)")
    rg.add_argument("--place", metavar="NAME", help="the kernel (its demangled name); default: the profile's lone kernel")
    rg.add_argument("--launch", metavar="I", type=int, help="the kernel's I-th launch in the profile (needs its details page)")
    rg.set_defaults(fn=regions_binary)
    ln = sub.add_parser("lines", help="a region's source lines by samples, its instructions in order and its opcodes, from a profile's "
                                      "per-instruction counters beside the binary's line listing; with no profile, one kernel's "
                                      "instructions by region with their source lines, from the listing alone")
    ln.add_argument("--profile", metavar="CSV", action="append",
                    help="a Nsight Compute export of a profile with the section SourceCounters (`source.<I>.csv`; with --launch, "
                         "also the details page); without it, the listing alone is read (--place or --kernel names the kernel)")
    ln.add_argument("--lines", metavar="LISTING", required=True,
                    help="the binary's disassembly with source-line marks and their callers (`nvdisasm --print-line-info-inline` of "
                         "a cubin built with `--generate-line-info`; `warpline_listing`'s): with a profile, its function is checked "
                         "to be the profiled one, instruction for instruction")
    ln.add_argument("--source-root", metavar="DIR", help="where the sources the listing names are read (default: here)")
    ln.add_argument("--place", metavar="NAME", help="the kernel (its demangled name); default: the profile's lone kernel, or with no "
                                                    "profile the listing's lone function")
    ln.add_argument("--kernel", metavar="REGEX", help="with no profile, the kernel as a regex searched in the listing's functions' "
                                                      "demangled and mangled names (it must name one function)")
    ln.add_argument("--launch", metavar="I", type=int, help="the kernel's I-th launch in the profile (needs its details page)")
    ln.add_argument("--region", metavar="NAME", help="the one region printed (a `@region` marker's name, or `other`); default: "
                                                     "every region (with a profile, the most sampled first)")
    ln.add_argument("--instructions", action="store_true", help="also print each region's instructions in order, with their "
                                                                "samples, executions, stall reasons, SASS and line")
    ln.add_argument("--top", metavar="N", type=int, help="print a region's N most sampled source lines (default: every line)")
    ln.add_argument("--frames", action="store_true", help="with no profile, each instruction's whole inline chain (innermost "
                                                          "first), not its innermost source line alone")
    ln.add_argument("--toolkit", metavar="DIR", help="with no profile, the CUDA toolkit whose `cu++filt` demangles the listing's "
                                                     "functions (default: CUDA_HOME, else PATH)")
    ln.set_defaults(fn=lines_binary)
    sd = sub.add_parser("sass-diff", help="the normalized difference of two listings of a kernel (registers and labels renamed by first "
                                          "use, addresses dropped): opcode deltas, totals and a bounded diff, a region at a time")
    sd.add_argument("old", metavar="OLD", help="the old listing (`nvdisasm`'s, `warpline_listing`'s output; a copy kept from before)")
    sd.add_argument("new", metavar="NEW", help="the new listing")
    sd.add_argument("--function", metavar="REGEX", help="only the functions whose mangled or demangled name matches")
    sd.add_argument("--region", metavar="NAME", help="only this region of each function (a `@region` marker's name, or `other`)")
    sd.add_argument("--source-root", metavar="DIR", help="where the sources the listings name are read for their `@region` markers "
                                                         "(default: here; the same sources for both listings)")
    sd.add_argument("--context", metavar="N", type=int, default=3, help="the lines of the diff around a change (default 3)")
    sd.add_argument("--max-lines", metavar="N", type=int, default=60, help="the diff lines printed a function (default 60)")
    sd.add_argument("--encoding", action="store_true", help="also report the instructions whose text is the same and whose encoding "
                    "words differ: the scheduling control bits (stall, yield, scoreboard barriers, wait mask, reuse)")
    sd.add_argument("--old-counters", metavar="DIR", help="the OLD binary's own counters (a directory of a profile's exports or one export); "
                    "each loop shows them beside the new binary's, never compared or carried across")
    sd.add_argument("--new-counters", metavar="DIR", help="the NEW binary's own counters")
    sd.add_argument("--launch", metavar="I", type=int, help="the kernel's I-th launch in each counters' exports")
    sd.add_argument("--json", action="store_true", help="the difference as JSON")
    sd.add_argument("--toolkit", metavar="DIR", help="the CUDA toolkit whose `cu++filt` demangles the functions (default: CUDA_HOME, "
                                                     "else PATH; none found: names stay mangled)")
    sd.set_defaults(fn=sass_diff_binary)
    cf = sub.add_parser("cfg", help="a listing's control-flow graph: per function its loops (header, instructions a trip, exits, retries, "
                                    "what a trip costs), blocks and source lines; with counters, what the profiler observed")
    cf.add_argument("listing", metavar="LISTING", help="`nvdisasm`'s listing (`warpline_listing`'s output), with line info for source lines")
    cf.add_argument("--function", metavar="REGEX", help="only the functions whose mangled or demangled name matches")
    cf.add_argument("--region", metavar="NAME", help="only the loops that hold an instruction of this region (a `@region` marker's name)")
    cf.add_argument("--source-root", metavar="DIR", help="where the sources the listing names are read for their `@region` markers (default: here)")
    cf.add_argument("--counters", metavar="DIR", help="the counters of THIS binary: a directory of a profile's exports (`source.<I>.csv`) or one "
                    "export; its source page is held to the listing instruction for instruction")
    cf.add_argument("--launch", metavar="I", type=int, help="the kernel's I-th launch in the counters")
    cf.add_argument("--place", metavar="NAME", help="the kernel the counters are of, where it is not the function's demangled name")
    cf.add_argument("--max-blocks", metavar="N", type=int, default=80, help="the blocks printed a function (default 80)")
    cf.add_argument("--json", action="store_true", help="the graph as JSON")
    cf.add_argument("--toolkit", metavar="DIR", help="the CUDA toolkit whose `cu++filt` demangles the functions (default: CUDA_HOME, else PATH)")
    cf.set_defaults(fn=cfg_binary)
    ch = sub.add_parser("chain", help="follow one dependency: an instruction's producers backwards and consumers forwards through registers, "
                                      "predicates and uniform registers, around loop back edges, each step with its line, region, loop and gap")
    ch.add_argument("listing", metavar="LISTING", help="`nvdisasm`'s listing with line info (with encoding words, `-hex`, the scoreboards show)")
    ch.add_argument("--at", metavar="PC|FILE:LINE", required=True, help="the instruction: its PC (`0x8ce0`) or a source line (`copies.cuh:26`)")
    ch.add_argument("--reg", metavar="Rn", help="follow this register (or predicate, `UR4`, `P0`) alone")
    ch.add_argument("--function", metavar="REGEX", help="only the functions whose mangled or demangled name matches")
    ch.add_argument("--depth", metavar="N", type=int, default=3, help="the steps followed each way (default 3)")
    ch.add_argument("--cross-loops", action="store_true", help="follow an edge into or out of a loop (default: stop there)")
    ch.add_argument("--max-steps", metavar="N", type=int, default=40, help="the steps printed each way (default 40)")
    ch.add_argument("--max-roots", metavar="N", type=int, default=4, help="the instructions a FILE:LINE may name that are followed (default 4)")
    ch.add_argument("--source-root", metavar="DIR", help="where the sources the listing names are read for their `@region` markers (default: here)")
    ch.add_argument("--counters", metavar="DIR", help="the counters of THIS binary (see `cfg`): each step shows what was observed beside what the "
                    "listing infers")
    ch.add_argument("--launch", metavar="I", type=int, help="the kernel's I-th launch in the counters")
    ch.add_argument("--place", metavar="NAME", help="the kernel the counters are of, where it is not the function's demangled name")
    ch.add_argument("--json", action="store_true", help="the chain as JSON")
    ch.add_argument("--toolkit", metavar="DIR", help="the CUDA toolkit whose `cu++filt` demangles the functions (default: CUDA_HOME, else PATH)")
    ch.set_defaults(fn=chain_binary)
    mg = sub.add_parser("merge-manifests", help="the static manifests of a program's units, each read alone (`manifest`), written as one")
    mg.add_argument("manifest_file", nargs="+", help="a static manifest")
    mg.add_argument("-o", "--out", metavar="FILE", required=True, help="write the merged manifest here")
    mg.set_defaults(fn=merge_manifests)
    cs = sub.add_parser("census", help="static manifests' kernels by function: registers, the CTAs an SM by registers on a card, "
                                       "spills, local accesses in loops (exit 1 on a discarded launch bound)")
    cs.add_argument("manifest_file", nargs="+", metavar="manifest", help="a static manifest (`warpline manifest`); one table each")
    cs.add_argument("--card", required=True, help="the card whose facts place the CTAs: a card's facts file or a shipped card's "
                                                  f"name ({', '.join(facts.cards()) or 'none'})")
    cs.add_argument("--threads", type=int, required=True, metavar="N", help="the threads of a CTA the CTAs an SM are counted at")
    cs.set_defaults(fn=census_manifests)
    h = sub.add_parser("held", help="what each loop of a compiled kernel holds at its top, by where it was made (live registers)")
    h.add_argument("record", help="a binary: executable, library, fatbin or cubin (or, with --fixture, the stem of saved outputs)")
    h.add_argument("--kernel", metavar="REGEX", help="only the kernels whose demangled name matches")
    h.add_argument("--lines", metavar="LISTING", help="the disassembly with source-line marks (`nvdisasm --print-line-info` "
                     "of a cubin built with `--generate-line-info`), so a finding names source lines; with --fixture, "
                     "`STEM.lines` is read when it exists")
    h.add_argument("--fixture", action="store_true", help="the argument is the stem of saved tool outputs")
    h.add_argument("--arch", help="the binary's architecture to read (sm_90a)")
    h.add_argument("--toolkit", metavar="DIR", help="the CUDA toolkit's root (default: CUDA_HOME, then PATH)")
    h.set_defaults(fn=held_binary)
