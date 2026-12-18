---
id: run/run-manifest
spec: What warpline learned from one run of a kernel is one run manifest, judged by the same checkers as the static manifest.
applies-to:
  - "warpline/manifest.py"
  - "warpline/run.py"
  - "warpline/checker/runner.py"
guide: docs/guides/run-layer.md
---
## What

### The run manifest: what warpline learned from one run of a kernel

The static [manifest](../checker/manifest.md) is a build output: what the compiled code of each kernel is and what the rules found
in it, with no GPU. Some facts exist only after the kernel has run: its timeline, read out of a record of its stamps (the
recorder), and a profiler's counters and verdicts on it (the checker's [profile rules](../checker/profile.md)). A RUN MANIFEST is
one JSON file a run of a kernel that holds them, in the same family as the static manifest and judged by the same
[checkers](../checker/manifest.md#the-checkers-in-the-declarations). It is the one form a consumer keeps of what warpline learned
from a run, whether the run was stamped, profiled or both.

    python -m warpline run --stamps --profile SourceCounters -o DIR -- ./task   # a run made and written: DIR/run.manifest.json
    python -m warpline run-manifest [--record R]... [--profile CSV]... [--place NAME] [--launch I] [--binary FILE]
        [--lines LISTING [--source-root DIR]] [--rates CARD [--clock GHZ] [--grid CTAS] [--unit NAME=COUNT]] -o run.manifest.json
    python -m warpline run-manifest ... --text                      # every field, a line each, then the lines said
    python -m warpline compare run.manifest.json --declare declarations.json
    python -m warpline check <binary> --declare declarations.json --run run.manifest.json   # the binary and its run, judged as one

`warpline run` ([the run layer](../../guides/run-layer.md)) starts the task, collects its records and the profiler's exports into one
directory and writes the run manifest there with this command's code, from those files; `run-manifest` takes files made any
other way.

- `--record R` (the recorder's): a record the stamps wrote ([the format](../record/format.md)); repeat it for several records of one run,
  a detail each, read together as `summary A B C` reads them ([summary](../../guides/commands.md)).
- `--profile CSV` (the checker's): a Nsight Compute export, the details page or the source page ([the exports](../checker/profile.md#the-exports-ncupy));
  repeat it for both.
- `--place NAME`: the kernel the run is of, the static manifest's `place`, the demangled kernel name (`sample::tile()`). A RUN'S
  PLACE IS WHAT RAN (`warpline.cli.run_place`), so the flag is needed only where what ran does not name one kernel:
  - a profile of ONE kernel and no `--place`: the place is that kernel's name in the static manifest's form
    (`warpline.checker.ncu.static_place`: `c++filt`'s, so a run manifest and the static manifest of one binary name one place),
    and a line of `said` says so (`note: place: 'void sample::tile_kernel<0>(Params)', the profile's one kernel`). The
    profiler's casts before template arguments are written as `c++filt` writes the literals (`(int)900` as `900`, `(unsigned
    int)2` as `2u`, `(bool)1` as `true`) and its `void ` is dropped from a function that is no template's instance
    (`sample::tile()`); a source page's spelling is taken where the profile has one, its casts naming each argument's type.
    Two spellings differ from `c++filt`'s, being what the profiler left out: a bool template argument on a details page alone
    (`two_roles<1, 1>`, where `c++filt` writes `two_roles<true, true>`) and the namespaces Nsight Compute 2026 leaves off on
    some pages. There the name is the profiler's, and `same_kernel` stays the join of a profile and a kernel: give `--place`
    to name the static manifest's place;
  - a profile of SEVERAL kernels and no `--place`: refused, naming them (`the profile holds 2 kernels (...): name the one the
    run is of (--place)`);
  - a `--place` given: a profile's kernel is matched to it by the name before the parameter list
    (`warpline.checker.manifest.same_kernel`, the rule a profile is matched to a binary's kernel by); a profile of ONE kernel
    is paired with the place ONLY where it is the place's kernel, and where it is not the run is refused by name, both names
    given (`the place 'sample::tile()' is not the kernel the profile holds, 'void sample::tile_kernel<0>(Params)'`): every
    reader of the profile pairs by that rule alone (the rules, the counters, a launch, the regions, the floor's usage), so a
    profile of another kernel is never labelled with the place. In a profile of several, a kernel that is not the place is a
    place of its own, said to match no place;
  - records alone (a stamped-only run): a record does not name its kernel, so the place is `--place`, else the `kernel` the
    run's conditions name (`warpline run`'s and a session's: the launched kernel's name a harness wrote into
    `WARPLINE_CONDITIONS`, [the run layer](../../guides/run-layer.md)), else a session's identity, said; `run-manifest` of
    records alone with none of them is refused.
- `--launch I`: the kernel's I-th launch in the profile, 0 the first ([one launch](#one-launch)).
- `--binary FILE`: the binary the kernel ran from (the library, program or cubin whose instructions the profile's pages list):
  the manifest's BUILD (`build`, below), the sha256 of its bytes.
- `--lines LISTING`, `--source-root DIR` (the checker's, with `--profile`): the binary's line listing and where the sources it
  names are read; the profile's samples are grouped into the kernel's regions, the `@region` markers of those sources
  (`figures/regions`, below). The listing is of the run's build (the one `--binary` gives, else the one the profile's run
  recorded beside it), or refused, both digests named; one that names none is said (`no build digest recorded`).
- `--rates CARD` (with `--profile`): THE RUN'S FLOOR (`figures/floor`, below): what the launch executed, priced at the card's
  best rates (a shipped card's name, a card's facts file or a rates table); `--clock GHZ` and `--grid CTAS`, the SM clock and
  the launch's CTAs where the profile counted none; `--unit NAME=COUNT`, the unit of work its instructions are counted a.

At least one input is given. A stamped-only run gives records alone, a profiled-only run exports alone, a run with both gives
both. `run-manifest` exits 0, and 2 when an input is not usable or not given. The command is assembled from the modules present
([the two modules](../platform/modules.md)): each module gives what it can read, and an input whose module is absent is refused by name
(`--profile needs the checker module`). A tree with only the recorder writes and judges a run manifest of its figures; one with
only the checker, of its profile rules.

### The file

    {"format": "warpline-run-manifest/2", "build": "9f2c...e1",
     "said": ["note: waits not stamped for role consumer (it arrives at req): no waits, no work"],
     "places": [
      {"place": "sample::tile()", "kernel": true,
       "figures": {
        "health": {"lanes": 2, "roles": 2, "stamps": 248, "dropped": 0, "findings": {}, "open_at_end": {"lanes": 0, "regions": 0}},
        "launch": {"cycles": 12150, "ns": 12150, "clock_ghz": 1.0, "grid_ns": 12400, "scopes": 2},
        "window": {"anchor": "tick.begin", "period": 1000.0, "period_std": 0.0, "period_se": 0.0, "windows": 10},
        "roles": {
         "producer": {"period": 1000.0, "work": 710.0, "work_share": 0.71,
                      "waits": {"count": 1.0, "cycles": 290.0, "cycles_se": 3.16, "share": 0.29,
                                "by_barrier": {"ack": {"count": 1.0, "cycles": 290.0, "share": 0.29}}},
                      "phases": {"load": {"cycles": 300.0, "cycles_se": 3.16, "share": 0.3, "jitter": 10.0, "held": 1.0}, ...}},
         "consumer": {"period": 1000.0, "phases": {...}}},
        "twin": {"plain": 12000, "recorded": 12150},
        "counters": {"dram__bytes_read.sum": 110016, "sass__inst_executed_per_opcode": 6301, "sm__inst_executed.sum": 6301, ...},
        "instances": {"sass__inst_executed_per_opcode": {"IMAD": 4096, "LDS": 2048, "EXIT": 157, ...}}},
       "rules": {
        "shared_wavefronts_excess": {"count": 98304, "bound": false, "default": 0, "declarable": true,
                                     "message": "...", "fix": "...",
                                     "sites": [{"where": "0x3b90", "count": 32768, "what": "LDS.U16 R20, [R0]: ..."}]}}}]}

The same shape as the static manifest wherever the meaning is the same: `format`, `said`, `places`; a place has `place`,
`kernel`, `figures` and `rules`. The named place is the kernel (`kernel: true`) and always has `figures` (`{}` where no record was
given); a place a profile names that is not it has `rules` and no `figures`. A run manifest has no `notices` and no mangled
`name`: those are the build's.

- `figures`: the run's figures as the recorder's `summary` computes them (`summary.digest`, `digest_many` for several records,
  with `summary`'s defaults: the first scope, its anchor, its windows skipped), read from the records by the recorder itself:
  no saved `summary --json` in between. The parts, in the file's order:
  - `health`: `lanes`, `roles` (how many), `stamps`, `dropped`, `findings` (a count by kind, the record's own checks, `verify`),
    `open_at_end` (`lanes`, `regions`: closed at a lane's last stamp).
  - `launch`: `cycles`, `ns` (the first scope's two edges with ties); `clock_ghz`, THE RUN'S EFFECTIVE SM CLOCK, its cycles
    over its nanoseconds (GHz), the clock a floor is judged at (the `floor` check, [the floor](../floor/floor.md#the-bound-and-the-idle-check);
    a manifest written before it carries none, and the check takes its cycles over its nanoseconds); `grid_ns` and `scopes`,
    THE GRID'S SPAN: the earliest
    tied `launch.begin` to the latest tied `launch.end` over every scope that stamps both, on the record's one nanosecond axis
    (the ties are joined across scopes, the cycle counters never: `warpline.recorder.launch.grid_span`), and how many scopes it is over (a line
    of `said` where some scope stamps no tied edges). A floor's bound is on `grid_ns` ([the floor](../floor/floor.md)): the work a
    project declares is the launch's, every CTA's.
  - `window`: `anchor` (the anchor's name: a note, never a field), `period` (cycles), `period_std` and `period_se` (its
    window-to-window standard deviation and its standard error), `windows` (the steady windows the period rests on).
  - `roles/<role>`: `period` (its own window's), `work` and `work_share` (the period less its stamped waits, as a share of the
    window), `waits` (`count`, `cycles` and its standard error `cycles_se`, `share`, and `by_barrier/<barrier>`: `count`,
    `cycles`, `share`), `phases/<phase>` (`cycles` and its standard error `cycles_se`, `share` of the window, `jitter`, the
    window-to-window spread, and `held`, the share of windows that hold it). A phase is named as `summary` labels it
    (`name`, or `name#occurrence` where a role's window holds it more than once).
  - <a id="the-twin"></a>`twin` (the recorder's, from the records' own `twin`, [the format](../record/format.md)): the PLAIN TWIN, the
    same kernel with its stamps compiled out, timed in the same session, beside the stamped run: `plain` and `recorded`, in
    one unit (a launch's nanoseconds, `warpline::run::twin`; a window's cycles), what the `twin` check judges
    ([the floor](../floor/floor.md#the-twin-check)). Several records are several runs, each its own twin: `twin/<i>/plain` and
    `twin/<i>/recorded`, i a record's place among them from 1. Every record's or none: where one carries no twin (or not two
    times above 0) the part is absent and a line of `said` names it (`note: no twin: record 2 of 2 carries no plain twin
    ...`), so a run is never judged on some of its records' twins. A run manifest that holds a part only a record gives
    (`health`, `launch`, `window`, `roles`: `manifest.RECORDED`) is a STAMPED run's (`manifest.stamped`); one written from a
    profile alone is not.
  - `counters` (the checker's, from a profile's details page): each raw metric the profiler collected on the kernel's
    launch, by its name (`dram__bytes_read.sum`, `sm__inst_executed.sum`; a section's figures named in words, `DRAM
    Throughput`, are not counters), what [the floor's counters](../floor/floor.md#the-counters) are judged on
    (`counters/<metric>`); an instanced metric's is its aggregate. They are one launch's: where the pages hold several launches
    of the kernel, none is written and a line of `said` says so (`warpline.checker.manifest.run_counters`), unless `--launch`
    selects one ([one launch](#one-launch)).
  - `instances` (the checker's, from the same page): each instanced raw metric's instances, by the metric and the
    profiler's key (`instances/sass__inst_executed_per_opcode/IMAD`, `instances/sass__inst_executed_per_opcode_category/Load/Store`;
    `instances/launch__registers_per_thread/0` for a launch-wide metric printed as one instance), as the details page prints
    them with `--print-metric-instances details` ([the exports](../checker/profile.md#the-exports-ncupy)): the executed
    instructions by opcode that the floor's instruction counts by class are judged on. A key is the profiler's text, kept whole (a
    `/` in it is part of the path's last name). One launch's, as the counters are.
  - `regions` (the checker's, with `--lines LISTING`, from the profile's source page, the binary's line info and its sources'
    markers): the profiler's per-instruction samples summed by the region the kernel marks each instruction in, a key a region in the
    declared order, then `other`: `samples`, `share` (of all samples), `executed`, `wavefronts` and `stalls/<reason>`
    (`regions/fold/samples`, `regions/fold/stalls/long_sb`). The breakdown of the kernel's time ([the run
    layer](../../guides/run-layer.md#the-breakdown-the-profilers-samples-in-the-kernels-regions)): it needs the section `SourceCounters` and a binary
    built with line info, and refuses, naming it, a profile or a binary without them. One launch's page.
  - `floor` (with `--rates CARD`: the checker's usage, the common part's price): THE RUN'S FLOOR ([the floor](../floor/floor.md#the-runs-floor)),
    what the launch executed by stream at the card's best rates: `clock_ghz` and `sms` (the clock and the SMs it is priced at),
    `usage` (`issue/<class>`, `tensor/<shape>.<dtype>` (a Blackwell step's with the situation it states, `@a_tmem=true`; one whose
    descriptor is a set of constants its members' joined, `tensor/m128n72k16.bf16.f32|m64n72k16.bf16.f32@a_tmem=true`; an
    unkeyed MMA's its opcode, `tensor/UTCHMMA`), `shared/read`, `shared/write`, `shared_port/<op>`, `l2/bytes`,
    `hbm/read`, `hbm/write`), `sources/<part>` (what each part of the usage was read from, a counter's metrics or `page`: a
    note, never a field), `page` (the source page's own counts: `instructions`, a wait's `retries`, the asynchronous copies'
    `copies/wavefronts` and `copies/ideal`), `streams/<row>/cycles` and `ns`, `cycles`, `ns` and `binding` (the binding
    row's label: a note, never a field), `per/<unit>` (`count`, `instructions` and each class's, with `--unit`) and, with
    `--lines`, `regions/<region>` (each its own `usage`, `page`, `streams`, `cycles`, `ns`, `binding`). The manifest holds the floor of what its run measured; a time is
    compared with it by what reads both (`floor --run`).

  Where `summary` gives a standard error it is kept beside its figure (`period_se`, `cycles_se`). Where `summary` gives null,
  the figure is ABSENT and a line of `said` says why, never 0 in place of not measured: a role whose waits the record does not
  stamp has no `waits`, `work` or `work_share`; a record with no launch edges with ties has no `launch`; one with no steady
  window has no `window` and no role's period or phases; waits taken from several records have no standard error.
- `rules`: the profile rules' findings, written exactly as the static manifest writes a rule's entry (`count`, `bound`,
  `default`, `declarable`, `message`, `fix`, `sites`). A site's `where` is the instruction's offset in the kernel (its address less
  the first row's: the same axis as a static rule's site), or the profiler's rule name (`profiler_verdicts`); a site at an offset
  has its `line` where the binary's line listing is given (`--lines`: the regions part gives each offset its source line,
  `RunPart.lines`, and every rule site of the place with no line of its own takes it).
- `said`: what was not run or not measured: `note: no record given: the run's figures are not measured`, `note: no twin: ...`,
  `note: profile rules not run (no --profile)`, `note: profile rule X not run on 'K': the profile has no details page`, `note: waits not stamped for role X
  (...)`, a record of several that disagrees with the first, the scopes not measured; and, in a manifest `warpline run` wrote,
  `note: profiled with Nsight Compute <version>` after the profile's lines.

`build`: THE BUILD the run is of, the sha256 of the binary the kernel ran from, 64 hex digits (`--binary`; a session's
`binary`, [a session](../../guides/run-layer.md#a-session)), absent where none was given and in a file written before run
manifests named theirs. Every reader of two files together holds them to ONE BUILD (`warpline.manifest.one_build`) and refuses
two of different builds, naming each file and its digest: `compare` and `check --run` (the manifests judged as one, a static
manifest's `build` the binary it was read from), `floor --run` with `--stamped`, an overlap's sessions, and a profile beside its
line listing (`lines`, `regions`, `run-manifest --lines`: the listing names its binary's build on its first line,
`// warpline-listing: sha256 <hex> <name>`). A file that names none is said, `note: <file>: no build digest recorded`, and read as
before. No command compares two builds' figures on purpose.

The file has no time, path, host or run identity (a record of several is named by its place among them), and its keys are in a
fixed order: the same input files write the same bytes. The profiler's version, which `warpline run` says, is the tool's that
made the exports, not the run's identity. Which commit, card and moment a run was is the storing project's to
record beside the file, never warpline's. THE FORMAT is `warpline-run-manifest/2`; a `warpline-run-manifest/1` file, written before
the run's floor, holds every part but `floor` and is read as its `/2` equal (one with a `floor` is refused). `warpline.manifest.loads(text)` reads and validates either format (`ManifestError`:
the format, the shape, a figure that is not a number, a structural figure that is not a count, a part no run has, a count that
is not its sites' sum, a kernel with no figures); `warpline.manifest.dumps(m)` writes it; `warpline.manifest.run_manifest(place,
parts)` assembles one from what the modules give (`manifest.RunPart`: the recorder's `summary.run_figures(digest)`, the
checker's `manifest.run_rules(profiles, place, profile_rules)`).

A FIELD is a number of the figures or a rule's count, at its path: `health/lanes`, `window/period`,
`roles/producer/phases/load/cycles`, `roles/producer/waits/by_barrier/ack/share`, `floor/streams/issue/cycles`,
`rules/shared_wavefronts_excess`. Text (the window's `anchor`, a floor's `binding` and `sources`) is a note, never a field. `--text` prints
each, `path = value`, and `warpline.manifest.fields(place)` returns them.

### <a id="one-launch"></a>One launch

A run manifest is ONE LAUNCH's. A record is one launch's by construction (a task collects a launch's rows and writes them as
a record; a task of several launches writes a record a launch, each under its own name, and the caller gives the launch's).
A profile holds every launch its regions captured: a task that warms a kernel up inside the region, repeats it, or runs two
variants that launch the same kernel profiles it several times, and its details page holds a result a launch. Then the
manifest's counters are not written (a line of `said`), and `--launch I` selects one:

- the launches of the place are the details pages' results of its kernel (`same_kernel`; with no `--place`, the profile's
  one kernel), counted from 0 in the order the pages are given and each page's own: the order the regions
  captured them. A launch the pages do not hold is refused (`--launch 2: the profile's details pages hold 2 launch(es) of
  'sample::tile()' (0 to 1)`).
- the details pages are read with that result's rows alone of the kernel's (`warpline.checker.manifest.one_launch`,
  `ncu.narrowed_details`): its counters, instances and the profiler's verdicts on it. Another kernel's results are kept: a
  place of its own, as without the flag.
- the kernel's source pages are one a launch, given in the report's order (`warpline run` exports `source.<I>.csv` a result
  I, so its directory's pages in their order are): the launch's own is read and the others are not. Source pages of the
  kernel that are neither none nor one a launch are refused: which is the launch's cannot be told.
- `--launch` is refused without `--profile`: a record is one launch's already.

So a task makes ONE run and every launch it profiled has its manifest: `run-manifest --profile DIR/details.csv --profile
DIR/source.<I>.csv... --launch I` a launch, beside the launch's record (`--record DIR/records/<name>.record.json`).
Without the flag, a profile of one launch of the kernel reads as before, and a profile of several writes its rules over all of
them and no counters.

### Judging values that vary

`warpline compare` takes a run manifest and judges it with the checkers of the static manifest, from the same declarations:

| checker | on a run manifest |
|---|---|
| `violations` | the profile rules' counts, as for any rule: `allow`, else the rule's default |
| `bound` | any run figure, with `at_most` or `at_least` (a number: `0.95` of a share, `1100` cycles) |
| `bound` `exactly` | refused at load (exit 2): a run's figure varies from run to run. The STRUCTURAL figures take it: `health/lanes`, `health/roles`, `health/dropped`, `launch/scopes` |
| `sum` | the run figures a pattern matches, added, with `at_most` or `at_least`; `exactly` as for a bound, refused at load unless every field it adds is structural |
| `idle` | the run's role phases against the phases a binding stream is busy in ([the floor](../floor/floor.md#the-bound-and-the-idle-check)) |
| `twin` | each stamped run manifest's twin, recorded/plain within `tolerance` of 1 ([the floor](../floor/floor.md#the-twin-check)) |
| `floor` | a launch figure against the floor at the run's own clock, `launch/clock_ghz` ([the floor](../floor/floor.md#the-bound-and-the-idle-check)) |
| `hash` | refused at load (exit 2): a hash holds values that do not move, and a run's do |
| coverage, `waive` | as for the static manifest: every field covered or waived |

The structural figures are integers the launch fixes, not measurements: how many lanes and roles the kernel was launched with,
how many stamps a ring dropped (a project that reads a run only when nothing was dropped holds `exactly: 0`), and how many
scopes stamped the launch's tied edges (a project that reads the grid's span only over every CTA holds its grid). Every other
run figure is a measurement of one run and moves with the clocks, what else ran and where the work was placed.

    {"declarations": [
      {"kernel": "^sample::tile\\(", "rule": "shared_wavefronts_excess", "allow": 98304, "reason": "over the profiled window"},
      {"kernel": "^sample::tile\\(", "check": "bound", "figure": "window/period", "at_most": 1100, "reason": "the window's budget"},
      {"kernel": "^sample::tile\\(", "check": "bound", "figure": "window/windows", "at_least": 10,
       "reason": "the steady windows the period rests on"},
      {"kernel": "^sample::tile\\(", "check": "bound", "figure": "health/dropped", "exactly": 0,
       "reason": "a run whose ring dropped stamps is not read"}]}

A project bounds how much evidence a figure rests on with an ordinary bound on the window count (`window/windows`, `at_least`).
A bound on a figure the run did not measure (`roles/consumer/waits/cycles` where the consumer's waits are not stamped) names
no field and is refused, as a bound on a renamed loop is. No statistics are made here: whether two runs differ is the
recorder's `diff` and its two-standard-error test ([diff](../../guides/commands.md)).

### With the static manifest: one declarations file

A project that has both keeps one declarations file and judges the binary and its kernels' runs as one: `check <binary>
--declare FILE --run run.manifest.json` (`--run` repeated, a run manifest a kernel), or `compare build.manifest.json
run.manifest.json --declare FILE`. Several manifests are judged as one: a kernel is its place name, and its fields are those of
every file that holds it, so a bound on `kernel/registers` and a bound on `window/period` of one kernel are both judged and
neither names no field. `check --run` refuses a file that is not a run manifest.

### In the build graph

`defs.bzl` judges a run manifest in a consumer's graph the way `warpline_check_test` judges a binary:

    load("@warpline//:defs.bzl", "warpline_check_test", "warpline_compare_test")
    warpline_compare_test(name = "tile_run", manifests = ["tile.run.manifest.json"], declare = ["tile.declarations.json"])
    warpline_check_test(name = "tile_check", binary = ":tile.cubin", declare = "tile.declarations.json",
                        runs = ["tile.run.manifest.json"])

The run manifest is a file the project keeps (a run on a GPU wrote it, `warpline run`); the tests read it and run no GPU. `warpline_check`'s
comparison action takes `runs` as well. `//tests:run_manifest_example` writes one in this repository's graph from a record the
recorder's test helpers make and a profile fixture, and `//tests:run_manifest_compare_test` and `//tests:run_manifest_check_test` judge it
against `tests/run_manifest.declarations.json`.

## Why

Blake (2026-12-10), on a run's kernel being declared by the caller (`--place`, a session's `place`) where the profile names
what ran: "why is that needed to be declared up front vs just reading what was done at runtime?"

Blake (2026-12-10), on a session's name being a kernel's (its `kernel`): "and why does the warpline session name to be couple dot
a kernel. why cant it just be the cell name"

Blake (2026-12-10), shown the two jobs separated -- a session's identity whatever the caller passes, a run's place read from
what ran: "ok".
