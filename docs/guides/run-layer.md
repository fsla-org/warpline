# The run layer: an instrumented run of your own task

warpline's readers run nothing: they read a record the stamps wrote and a profiler's exports. The RUN LAYER is what makes
those files from a run of YOUR task: two host pieces you put around your own launch, and a runner, `warpline run`, that starts
your command once, collects what it wrote and writes the [run manifest](../specs/run/run-manifest.md). warpline still manages nothing in
the kernel ([the guide](stamping.md)): the stamps, their switch and which variant you run are yours; the runner is handed the
command, built plain or stamped as you chose.

## How a kernel is measured: the one way

A kernel's TIME IS MEASURED ONE WAY, in two runs of the same task:

1. THE BREAKDOWN comes from the profiler's samples, grouped into the kernel's own regions. Profile the PLAIN build (no stamps in
   it) with the section `SourceCounters`: Nsight Compute samples every instruction of the kernel, whatever was compiled into
   it, and warpline sums the samples by the region the kernel declares each instruction in (roles, phases): each region's share
   of all samples, its stall reasons, its executed instructions and shared wavefronts ([the regions](#the-breakdown-the-profilers-samples-in-the-kernels-regions)).
   Nothing is stamped for this and the kernel is not changed.
2. THE TIMELINE comes from a FEW COARSE STAMPS: a window's edges and each phase's start (the launch's two edges and each phase
   boundary), nothing inside a step loop. Coarse stamps cost the lab carry 1.1-4.4% of its time; stamps inside step loops cost
   the library carry's stamped twin 57%, a different kernel and not the one measured.

DETAIL STAMPS (a wait, an arrival, a step) are taken only on demand, for ONE phase in one run, and are never left in a build: a
build with them in is a detail run, read beside the coarse ones, and is not the kernel's time.

A STAMPED BUILD MORE THAN ABOUT 5% SLOWER THAN THE PLAIN ONE IS REFUSED. The gate is warpline's `twin` check, in the checker's
declarations (`warpline/checkers.py`; `floor --bound` writes it, `--twin-tolerance`, default 0.05): `compare` judges each stamped
run manifest's recorded time against its plain twin's (`twin/recorded` over `twin/plain`, `warpline::run::twin` takes the pair)
and refuses one more than the tolerance from 1, or one with no twin ([the floor](../specs/floor/floor.md#the-twin-check)). A
kernel with no stamped run manifest is refused too: unchecked never passes. Run the profiler on the plain build and the stamps
on the stamped one: never both in one run, since the profiler replays the kernel and locks the clocks, which no timeline is read
under.

## What you write in the task

`include/warpline/run.hpp` (host C++17 over the CUDA runtime: `cuda_runtime.h`, `cuda_profiler_api.h`, linked with cudart,
as any CUDA host code; Bazel `@warpline//:run`) has three pieces, and `host.hpp`'s `Record` writes the run's record:

- `warpline::run::Rows<CAP>`, THE STAMP BUFFER: `n` rows of `kHead + CAP` entries on the device, cleared. `rows.device()` is
  what your kernel takes, and `Cursor<CAP>::bind(rows, i)` binds row `i` to a warp. `rows.collect(rec, lane_of)` copies the
  rows back and adds each to a `host::Record`, row `i` named by `lane_of(i)`, a `host::Lane{scope, lane, role, group}`.
  `rows.clear()` zeroes it again before another launch whose record you take.
- `warpline::run::Region`, THE MARKED REGION: its start synchronizes the device and calls `cudaProfilerStart`, its end (`end()`,
  or leaving its scope) synchronizes and calls `cudaProfilerStop`. Under `warpline run --profile` the profiler captures the
  kernels launched inside a region and none other; outside a profiler the two calls do nothing. Launch the PLAIN variant inside
  it: its samples are the breakdown.
- `warpline::run::twin(plain, stamped, n = 5)`, THE TWIN: your plain variant's time and your stamped one's in this session, in
  nanoseconds (`Twin{plain, recorded}`, `Record::twin`'s two): `n` rounds of one plain launch then one stamped (each a callable
  that launches the kernel alone), each timed by two events, each variant's best round. A stamped run is judged against it
  (the `twin` check, [the floor](../specs/floor/floor.md#the-twin-check)); take it outside the region and before the recorded launch's
  `rows.clear()`, since a stamped launch writes the rows.
- `Record::write_to_run(name)` (`host.hpp`): under `warpline run --stamps`, the record is written into the run as
  `<name>.record.json` and the call returns true; run any other way it writes nothing and returns false. One record a name a run:
  a name the run already has is refused.

```cpp
#include "warpline/run.hpp"

warpline::run::Rows<kCap> rows(n_warps);                    // allocated and cleared before the region
const auto t = warpline::run::twin([&] { my_kernel<false><<<grid, block>>>(rows.device(), args); },
                                   [&] { my_kernel<true><<<grid, block>>>(rows.device(), args); });
{
  warpline::run::Region region;                             // what the profiler captures: the PLAIN variant, for the breakdown
  my_kernel<false><<<grid, block>>>(rows.device(), args);
}                                                           // synchronized; the capture stops
rows.clear();
my_kernel<true><<<grid, block>>>(rows.device(), args);      // your coarse stamped variant, for the timeline
cudaDeviceSynchronize();
warpline::host::Record rec;                                 // the legend and the barriers (host.hpp)
rec.name(kFill, "fill");
rec.barrier("full", 1);
rec.twin(t.plain, t.recorded);                              // the plain twin, beside the stamped run
rows.collect(rec, [](uint32_t i) {
  return warpline::host::Lane{"cta" + std::to_string(i / 2), "warp" + std::to_string(i % 2), i % 2 ? "consumer" : "producer"};
});
rec.write_to_run("tile");                                   // DIR/records/tile.record.json under `warpline run --stamps`
```

`examples/two_roles.cu` is a whole program built so; outside the runner it writes the record to the path it is given. One such
program serves both runs: `warpline run --profile SourceCounters ...` takes the region's samples, its run manifest at the
kernel the profile holds, and writes no record (`write_to_run` does nothing without `--stamps`); `warpline run --stamps --place
<stamped variant> ...` takes the record and its twin and profiles nothing (a record does not name its kernel: the place is given,
or the run's conditions name it, below).

THE CONTRACT, for a task that is not C++: the runner gives a stamped run's task the variable `WARPLINE_RECORD_DIR`, a directory
it writes each record into as `<name>.record.json` ([the format](../specs/record/format.md), its `twin` timed by the task beside it); and a profiled run captures what the task launches
between the CUDA runtime's `cudaProfilerStart` and `cudaProfilerStop`. Any task that does those two things is run as this one
is. A task may also write the CONDITIONS it ran under to the file the runner names in `WARPLINE_CONDITIONS` (`DIR/conditions.json`,
one JSON object: a harness's reps, warm-up, flush); its `kernel`, where it writes one, is THE LAUNCHED KERNEL'S NAME as the task
learned it at run time (the static manifest's form, the demangled name), the place of a run no profile names
(`warpline.run.conditions`). warpline has no Python host piece: its Python reads records and exports.

## The runner

    warpline run [--stamps] [--profile SPEC]... [--place NAME] [--launch I] -o DIR -- <command> [<argument>...]

- `--stamps` (the recorder's): the task is told where its records go (`WARPLINE_RECORD_DIR=DIR/records`), and after it every
  `DIR/records/*.record.json` is collected, each loaded; several are read together, in the order of their names, as
  `summary A B C` reads them.
- `--profile SPEC` (the checker's): the task runs under Nsight Compute, `ncu --profile-from-start off --export DIR/profile`,
  with the sections and metrics of SPEC: a comma list, repeated to add; an item with `__` is a metric (Nsight Compute's names
  are `unit__counter...`), `clock-control=base|none` the profiler's `--clock-control` (`none` where the task's runner holds
  the clocks: a host that lets no process set them refuses the profiler's own lock), `cache-control=all|none` the profiler's
  `--cache-control` (`none` where the kernel is measured on a working set the task warmed: the default flushes every cache
  before each replay pass), any other a section identifier.
  After it the report's pages are exported with the flags the
  readers read, declared once in `warpline/checker/ncu.py` (`PAGES`): `DIR/details.csv`, and, where the section
  `SourceCounters` was collected (the source page's columns are its metrics), `DIR/source.<I>.csv` for each result I
  (`--launch-skip I --launch-count 1`). The profiler's version (`ncu --version`) is written to `DIR/ncu-version.txt` and said
  in the run manifest: `note: profiled with Nsight Compute 2025.3.0.0 (build ...)`.
- `ncu` is found from `CUDA_HOME`, then `PATH` (`runner.profile_command`; a run takes no `--toolkit`). This repository pins it
  with fsla-devtools' shared Nsight Compute pin (`pins/nsight_compute_pin.json`, a normal dependency of this module, fetched as
  `@nsight_compute` by its archive's digest: `ncu` at the root, `@nsight_compute//:ncu`), so a run names one Nsight Compute
  version; `CUDA_HOME` set to the root of that repository runs it. The repository is this module's own, so a workspace that
  depends on warpline resolves the profiler from warpline's repository and declares none.
- `--lines LISTING`, with `--source-root DIR` (the checker's, with `--profile`): the profile's samples
  grouped into the kernel's regions -- the `@region` markers of its sources -- and written into the run manifest as `figures/regions` ([below](#the-breakdown-the-profilers-samples-in-the-kernels-regions)).
- THE RUN MANIFEST is written to `DIR/run.manifest.json` from the collected files by `run-manifest`'s code (the same bytes as
  `run-manifest` on those files, with the profiler's version said after the profile's lines), of THE KERNEL THAT RAN
  ([the run manifest](../specs/run/run-manifest.md)): the profile's one kernel, else the `kernel` the run's conditions name.
  `--place NAME` (as `run-manifest` takes it) names it where the profile holds several, and is held to a profile of one kernel
  (refused by name where it is another); where nothing names one kernel (records alone and no conditions' `kernel`, or a
  profile of several and no place) the files are collected, the reason is said, and the `run-manifest` command that writes it
  is printed. `--launch I`: the manifest is of the kernel's I-th launch in the profile, as `run-manifest --launch` reads it ([one launch](../specs/run/run-manifest.md#one-launch)). A task that launches several kernels, or one
  kernel from several variants, makes one run and its manifests are `run-manifest` over its directory's files, one a launch.
- `-o DIR`: the run's directory, made; one that exists and holds anything is refused, so nothing of another run is collected.
- `--`, then the command and its arguments, given to the task untouched. The command is the task's own; it runs in the
  directory the runner was started in.

At least one of `--stamps` and `--profile` is given; both make one run, stamped and profiled. The runner exits 0, and 2 when it
is refused: no instrument, no command, a directory not empty, an instrument whose module the installation has not got (named:
`--profile needs the checker module`), a task that exited nonzero (a failed task is not a run, and nothing is collected), a
stamped run that wrote no record, a record that is not one, a profiled run that captured nothing (no kernel ran inside a
region), and an export a reader refuses (a column it reads is missing: [the exports](../specs/checker/profile.md#the-exports-ncupy)).

A stamped run that is also profiled is timed under the profiler's conditions: Nsight Compute locks the clocks to base by
default (`--clock-control base`) and replays a kernel once a pass of its metrics, so its stamps describe the kernel so run.
That is why the two are separate runs ([the one way](#how-a-kernel-is-measured-the-one-way)): take the timeline, to compare with
the plain kernel's, from a run without `--profile`, and the breakdown from the plain build's.

## A session

    warpline session SPEC -o DIR
    warpline overlap SESSION... -o DIR

A SESSION is ONE build of a kernel run under ONE setting of the instruments -- plain or stamped, profiled or not -- its call
`reps` times back to back, everything its instruments yield collected with the CONDITIONS it ran under. The spec
(`warpline-session/5`, `warpline/session.py`) names ITS IDENTITY (`identity`: the caller's own name for what its sessions are of,
any text -- a kernel's package and a cell, `csrc/fsla/src/carry@carry-alt-k4-256x256-T65536-s6276` -- one for every build an
overlap composes, whatever instruments are compiled into each, never read as a kernel's name). Its run manifest's PLACE IS WHAT
RAN (`warpline.cli.run_place`, [the run manifest](../specs/run/run-manifest.md)): the profile's one kernel, in the static
manifest's form; with no profile, the `kernel` the run's conditions name (a harness that learned the launched kernel's name
writes it to `WARPLINE_CONDITIONS`: a stamped-only session asks the harness for it, `warpline_session` passing fsla-devtools' reps runner `--probe-launch`, which traces one warm-up call and writes the launched kernel's name there; a profiled session never asks, its profile names the kernel and tracing does not coexist with Nsight Compute), else the identity, and a line of `said` says the place is the caller's identity because
nothing named the kernel. `place` (as `--place` takes it) names the kernel only where the profile holds several, and is held to
what ran. A `warpline-session/4` spec (the identity under the key `kernel`, its `place` required) is read as its `/5` equal. The
spec names THE BINARY it runs the kernel from
(`binary`: the library, program or cubin whose instructions the profiler's pages list; the session records THE BUILD, the sha256
of its bytes, in every file it writes, and refuses a `lines` listing of another build before it runs), the session's `name`, its `command`
(the user's, running the build; told its repetitions by `WARPLINE_REPS`), its instruments (`stamps`, `profile` with the specs `run
--profile` takes), `plain` where it is the build the others promise to be, with `profile` the kernel's `regions` and the binary's
`lines`, with `profile` the card it runs on (`rates`: its run manifest then holds THE RUN'S FLOOR, what the launch executed at the
card's best rates, [the floor](../specs/floor/floor.md#the-runs-floor), and its profile also collects what that floor reads,
`warpline.floor.run_metrics`) and the unit of work its instructions are counted a (`unit`, `{"name": "window", "count": 64}`), and
`conditions` (what the caller ran the reps under: an L2 flush, a clock, a warm-up; recorded, never interpreted).

    {"format": "warpline-session/5", "identity": "csrc/k@cell-64", "binary": "lib/k.so", "name": "plain_counters",
     "plain": true, "reps": 30, "command": ["./task"], "profile": ["SourceCounters,PmSampling"], "lines": "k.lines", "source_root": ".",
     "launch": 0, "conditions": {"cache": "the profiler's own"}}

The session is one run (the runner above) into `DIR`, with its run manifest (of the launch `launch` names, where the profile holds
several, and of the build: `build`, [the run manifest](../specs/run/run-manifest.md)); a profile that collected a sampling section
(`PmSampling`) also exports each launch's raw page there (`raw.<I>.csv`), and a stamped task writes a record a rep.
`DIR/session.json` (`warpline-session-dir/4`) is the session's record of itself: its identity, THE PLACE ITS RUN WAS OF (what
ran), build, name, reps, instruments, conditions (the spec's, and the run's own where its task wrote them), and its records and
raw pages by their paths. A failed run fails the session. A `warpline-session-dir/3` directory is read with its `kernel` as its
identity; a `/2` one, written before sessions named their build, also as one of none: a reader says `no build digest recorded`.

A SESSION PRINTS ITS SUMMARY when it finishes, whatever its instruments, and writes it as `DIR/summary.txt` (`session.summary`):
its identity, its binary's build on the second line (`binary: sha256 <its first 12 hex digits>`, so a copied directory says what it
is of), the place that ran (`ran: ...`), its reps and instruments and the conditions it ran under (the SM clock, locked or the card's own;
the cache; what else the caller recorded); then a section for each thing it has, each computed by the code that computes it
elsewhere, and none for what it has not got. From its stamp records (the recorder's, `SESSION_SUMMARY`): the launch's cycles,
nanoseconds and clock, the median over its records (`launch_of`), its segments, and each role's phases at their place in a
segment, the median over the records (`segments.phases`, the overlay's). From its sampled pages (the recorder's): the launch's
length (`variants.launch_us`, the variant set's). From its counters priced at its card (`rates`): the run's floor at the run's
own clock, the binding stream and each region's instructions and floor (`floor.run_report`, what `floor --run` prints with no
time). In the build graph the summary is the action's output, so a build that runs the session shows it.

An OVERLAP composes sessions of one identity -- the caller's own name, its builds at their own places -- into one view: the
recorder's variant set built from them (`DIR/set.manifest.json`, a variant a session, its `kernel` the identity; exactly one plain) and read by the recorder ([the
variant set](../specs/record/sampling.md)): each session's launch against the plain one's (the promise), the stamped sessions that
keep it merged where their records merge, and the segment overlay -- every kept session's samples folded over its own segments,
beside every record's phases (`set.txt`, `set.json`) -- with the identity and every session's conditions and place beside it
(`DIR/sessions.json`: each session's place the one its run was of, what ran). Builds of one kernel that differ in how they are
instrumented are three compiled names at one identity (a kernel whose stamp level is a template argument: `k<0>` plain, `k<1>`
coarse-stamped, `k<2>` detail), and compose: no build's name is derived from another's; sessions of more than one identity are
refused, whatever their places. An overlap's sessions are ONE BUILD: its plain and stamped sessions are ARMS of one binary (the stamp level a
template argument of one library), so one build is the binary's digest, never the arm's place, and sessions of different builds are
refused, naming each session's (`an overlap's sessions (arms of one binary) are of different builds, refused: session plain is of
build sha256 ...; session coarse is of build sha256 ...`); a session that names none is said and composed. A session outside the profiler (stamps alone) keeps no promise the recorder can check: it is shown beside the
overlay, the timeline of a real run.

In the build graph a session is a device action of its own (`warpline_session`, `bazel/private/session.bzl`): fsla-devtools'
instrument over the build's TIMING ENTRY, its reps run by fsla-devtools' harness (`fsla_devtools.timing.reps`: set up, warmed,
each rep's reset, prepare and, with `flush`, an L2 flush, the reps inside the profiler's region, the entry's collect), so an
inspected rep is run as a timed rep is. It names its identity as the spec does (`identity`: every session of a kernel whose stamp
level is a template argument one identity), and its place is what ran (`place` only where its profile holds several kernels). Its
BINARY is found, never
named: the session's tool reads the timing entry's description and takes the one compiled module among the modules the entry
binds its worker to load from inside its bundle (`binds`), at its path under the bundle's root (`warpline.session.entry_binary`):
the file the worker imports and runs the kernel from. An entry that binds none or several is refused. It is routed by its own needs
(`gpu_counters` only where it profiles, the clock lock where it states `clock_mhz`; `affinity` the key that keeps an overlap's
sessions on one box), cached on its own inputs, and its kept directory (`<name>.dir`) is the session's. A profiled session given
the built LIBRARY its entry runs (`library`, with the workspace's `toolkit` and `arch`, the image of the library to read: its own, no default) groups its samples into the kernel's regions (the
`@region` markers of its `sources`) by the library's line listing, which it makes itself (`<name>.listing`: `warpline_listing`,
`bazel/private/listing.bzl`, below). A profiled session given its card's facts file (`rates`, a label of any repository: a
shipped card's `@warpline//warpline/facts/cards:h100-80gb-hbm3.json`, a workspace's own file) and its unit (`unit =
"window=64"`) writes the run's floor into its run manifest; the session stages the file into its own package (`<name>.rates`,
`staged_file`), since the instrument's tree holds another repository's file at a path of its own and a file of the package at
the path its `$(rootpath)` names (`//tests:test_session_rates`); `warpline floor --run <name>.dir --rates ...` compares a time with it,
and `warpline_run_floor_test` judges a kernel's timing session's output against it ([a kernel's
time](../specs/floor/floor.md#a-kernels-time)).
A profiled session takes its profiler from this repository (`PROFILER`, `bazel/private/session.bzl`: `@nsight_compute//:ncu` and
`:profiler`, which resolve from warpline's repository in any workspace), so it declares none; a workspace may pass its own `ncu`
(labels) to run another. `//tests:test_session_profiler` holds a profiled session declared with no `ncu` to it. An overlap is a CPU
action (`warpline_overlap`) over the sessions' directories.
`//tests:overlap_example` is one over two sessions on the runner's stub task, one identity at two places that differ in a template
argument, checked by `//tests:test_session_graph`.

## The breakdown: the profiler's samples in the kernel's regions

    warpline run --profile SourceCounters [--place NAME] --lines kernel.lines [--source-root DIR] -o DIR -- <command>
    warpline regions --profile DIR/source.0.csv --lines kernel.lines [--source-root DIR] [--place NAME] [--launch I]
    warpline lines --profile DIR/source.0.csv --lines kernel.lines [--source-root DIR] [--place NAME] [--launch I]
        [--region NAME] [--instructions] [--top N]

THE REGIONS ARE MARKERS IN THE KERNEL'S SOURCE, and warpline finds them: there is no regions file. A comment line that is
`@region NAME` and nothing else, in any comment style, opens the region NAME at its line:

    //: @region fold          (C++)            # @region load          (a script)            /* @region store */

The region runs to the line before the file's next marker, or to the file's end; `@region end` closes one and opens none. So a
marker at a file's top is the whole file (a header a role), a marker above a function and one above the next are that function
(a phase a function), and markers inside a long function split it into its steps. One region is open at a time, so no two
overlap in a file; a name marked in several places, or in several files, is one region. A name is a letter, then letters,
digits, `_`, `.` or `-`; `other` is reserved. The names are the kernel's phases -- the same a stamped launch's phases and a floor's
work model use, so a phase's timeline, its predicted cost and its stalls are read side by side -- never its function names, which
the binary's line info does not carry.

WHERE THE SOURCES ARE READ: the binary's line info names the files a kernel's instructions come from, by the paths its build
compiled them at (a sandbox's, a remote executor's). Each is read under `--source-root` (the working directory by default) at
the longest trailing part of its path that is a file there. A file that is not there -- a toolkit's own header -- marks nothing
and is said; no file with a marker is refused, naming the marker.

THE LISTING IN THE BUILD GRAPH is `defs.bzl`'s `warpline_listing(name, library, toolkit, arch)`: a build action over a
built library, its default output `<name>.lines` (every cubin of `arch` the library embeds, extracted by `cuobjdump -xelf all` and
listed by `nvdisasm -gi -c`, concatenated in the cubins' name order, under a first line naming the library's build and name,
`// warpline-listing: sha256 <hex> <name>`, `warpline.manifest.LISTING_MARK`) and its output group `sass` `<name>.sass` (`cuobjdump -sass` of
the library, a SASS diff's text), of the architecture `arch` (mandatory: the library's own, such as `sm_100a`; a listing that names none is refused), on the workspace's toolkit (`toolkit`: its files, whose `bin/` holds `cuobjdump` and
`nvdisasm`). A workspace lists its library by it and never by a tool of its own.

THE LISTING `--lines` is `nvdisasm --print-line-info` of the binary's cubin, built with `--generate-line-info` (`nvcc -lineinfo`):
the same listing `check --lines` reads for a finding's source lines, read by the same code (`warpline/checker/readers.py`
`inline_frames`). Each instruction of the profile is joined to it by its offset in its function and takes THE REGION OF ITS
INNERMOST LINE A REGION NAMES: its own source line, then each line it was inlined at, outward (list the binary with
`nvdisasm --print-line-info-inline`, which prints the callers; `--print-line-info` gives the innermost line alone). A region of a
helper's file takes the helper wherever it is inlined; a helper no region names -- an atom every part of a kernel calls: a wait, a
copy's issue -- is counted in the region of the line that called it, so a region of a function's lines holds what the function
does. Each instruction is in EXACTLY ONE region, or in `other` (no line of its chain is named, or it has no line of its own,
said): a line two regions name is refused, never counted twice. A region that holds no instruction of the profile is said.

THE FIGURES, in the run manifest, `figures/regions/<region>/...` (each a field a `bound` may name; the declared order, then `other`):
`samples` (the warp state samples at its instructions), `share` (of all the profile's samples), `executed` (warp instructions
executed), `wavefronts` (shared-memory wavefronts) and `stalls/<reason>` (the samples by stall reason; a reason with none is
left out). `warpline regions` prints them, the most sampled first, with each region's top reasons; `run-manifest --text` prints
every field.

IT REFUSES, naming what is missing: a profile without the section `SourceCounters` (it has no source page), a binary with no line
info (`--generate-line-info`), A PROFILE AND A LISTING OF DIFFERENT BUILDS (the profile's build is the one its run recorded beside
it, the run manifest in its directory; the listing's, its first line; both digests named: `the profile and the listing are of
different builds, refused: the profile (DIR/source.0.csv) is of build sha256 ...; the listing (k.lines) is of build sha256 ...`; a
file that names none is said, `no build digest recorded`, and read as before), a listing that is not the profiled kernel's build
(no instruction of the profile is at an address of its function), a listing of several functions where none or several are the profiled kernel, a profile of several launches
without `--launch`, sources none of which carries a marker, and a marker whose name is not one.

THE REGIONS COVER THE KERNEL, statically: the checker's rule [`region_marks`](writing-a-rule.md#region_marks), given the same listing
and sources (`check --lines L --source-root DIR`, `warpline_check(lines = ..., sources = ...)`), refuses an instruction no region
holds (what a profile would sum as `other`) and a marker that holds no instruction, before anything runs.

### A region's lines and instructions: `warpline lines`

A region's total says where the time is; what in it takes the time is read a source line and an instruction at a time. `warpline
lines` (the checker's, `warpline/checker/lines.py`) reads the same source page (`ncu.source_rows`) and the same listing, places each
instruction in its region as the breakdown does (`regions.placing`), and prints, a region at a time (the most sampled first, or the
one `--region` names, `other` included):

- the region's SOURCE LINES by samples: each line's share of the region's samples, its samples, its instructions, their executions
  (warp instructions) and the line's text, read under `--source-root` (`--top N`: the N most sampled). An instruction's line is the
  one that places it in its region, so an atom inlined from a file no marker names (a wait, a copy's issue) is its caller's line;
- with `--instructions`, its INSTRUCTIONS in the listing's order: the offset, samples, executions, the stall reasons' split of its
  samples (the three largest), the SASS text and the line;
- a SUMMARY BY OPCODE (the opcode without its modifiers): samples, sites, executions and samples a thousand executions.

THE JOIN IS CHECKED, NEVER GUESSED: the source page's rows are the kernel's instructions in the listing's order, so the command
holds the page and the listing's function to the same count, the same opcode at each place and the same offset from the function's
first, and refuses at the first place they differ (`instruction 12 differs: the source page's is LDS.U16 at 0x00c0, the listing's
IMAD at 0x00c0`): the listing is then of another build. A region of the test's fixture (`tests/checker/fixtures/lines/`, a cut of a
real counters session: a lister's loop beside a copier's), `warpline lines --profile source.csv --lines kernel.lines --region
list.loop --top 3 --instructions`:

    list.loop: 557 samples, 38.7% of the kernel's; 2024448 warp instructions executed; 31 instructions
       share   samples  instr     executed  line
       41.3%       230      8       518144  copies.cuh:30  wait_suspended(list_edge(at % kDepth, 1),
       37.5%       209      8       524288  copies.cuh:26  wait_suspended(words_edge(then), round & 1);
       12.0%        67      6       393216  copies.cuh:28  const SmemAddr to = lists + (at % kDepth) * entry_bytes;
      ... 4 more line(s)
        offset   samples     executed  stalls                               sass                                             line
      0x000030        40        65536  short_sb 82% not_selected 8% wait 5% LEA R25, R5, R4, 0x18                            copies.cuh:26
      0x0000e0        85        65536  long_sb 93% selected 4% not_selected 2% @!P4 BRA 0x778d3f92fad0                          copies.cuh:26
      ...
      opcode         samples  sites     executed  samples/1k
      BRA                241      3       195584        1.23

the lister's loop waiting on its two barriers (a free list entry, line 30; its staged words, line 26) where the region's total read
as a busy loop.

### One kernel's SASS: `warpline lines` with no profile

The compiled code is read like any other code, with no run: `warpline lines --lines LISTING --kernel REGEX [--source-root DIR]
[--region NAME] [--frames]` prints ONE kernel's instructions from the line listing alone. `--kernel` is a regex searched in the
listing's functions' demangled and mangled names, `--place` the demangled name as a profile names a kernel; the listing holds many
kernels (every arm of a library), and the command refuses a name that is not exactly one, listing what the listing holds. It reads
the listing with the checker's own readers (`readers.listed_sass`, `readers.inline_frames`) and places each instruction in its region
as the breakdown does (`regions.placing`), so no second reader of SASS text stands beside them. The text, a region at a time (the
sources' `@region` markers in the order of their files and lines, then `other`; `--region` the one):

- a head: the kernel's demangled name, its instructions and how many are cold;
- a header a region (`@load: 4 instructions, 0 cold`) and a line an instruction: its offset, the SASS (predicate, opcode, operands, as
  the listing spells them), its innermost source `file:line` (`--frames`: the whole inline chain, the innermost first, `a.cuh:7 <-
  k.cu:60`) and `[cold]` where a converged warp never runs it (a `BRA.DIV` fallback: `model.cold_addresses`, the checker's own cold
  blocks, of the listing's labels and branches; a listing that names a label it does not define marks none);
- left out: the encodings, the `//##` marks, the function's padding (its self-branch and `NOP`s) and the section headers.

The `marked` kernel of `examples/checker/regions`, `warpline lines --lines kernels.marked.lines --source-root examples/checker/regions --region load`:

    // marked(const float *, float *, int): 18 instructions, 0 cold

    @load: 4 instructions, 0 cold
      0x0080  LDC.64 R2, c[0x0][0x210]    marked.cu:6
      0x0090  ULDC.64 UR4, c[0x0][0x208]  marked.cu:6
      0x00b0  IMAD.WIDE R2, R7, 0x4, R2   marked.cu:6
      0x00c0  LDG.E R2, desc[UR4][R2.64]  marked.cu:6

What is said (sources not found, a listing without line info, sources with no marker) goes to the standard error, so the text is the
standard output alone. Exit 0, and 2 where refused (no kernel, several, an unknown region).

THE SASS IN THE BUILD GRAPH is `defs.bzl`'s `warpline_sass(name, listing, kernel, region = "", frames = False, sources = [], toolkit)`:
a build action that writes the text as `<name>.sass.txt`, so a consumer declares one target an arm (or an arm and a region) and reads
the file. `listing` is `warpline_listing`'s `<name>.lines`, `kernel` the regex, `sources` the files the listing names (their markers
are the regions, read under the working directory), `toolkit` the workspace's toolkit (its `cu++filt` demangles the listing's names).
`examples/checker/regions` has the target of the `marked` kernel and of its `load` region.

## Where it lives

The runner is in the COMMON part (`warpline/run.py`, the verb in `warpline/cli.py`), by the modules' rule ([the two
modules](../specs/platform/modules.md)): it drives both modules' instruments and writes the run manifest, which is common code, and neither
module may import the other, so neither can hold a verb that uses both. Each module gives what it does with a run through its
`cli`, as it gives `run-manifest` its part: `RUN_TAKES`, a flag to a `run.Takes` (`start` before the task: a command prefix and
environment variables; `collect` after it: the files, read as the `run-manifest` input `gives`, and the lines said). The
recorder takes `--stamps` (`recorder/cli.py`), the checker `--profile` (`checker/cli.py`, which runs the profiler through
`checker/runner.py`, the checker's one module that starts a process) and gives the place, the kernel the profile holds
(`RUN_PLACE`, `checker/manifest.py`'s `run_place`), the regions' part of a run manifest
(`RUN_REGIONS`, `checker/regions.py`) and what a launch executed, which its floor prices (`RUN_USAGE`, `checker/usage.py`). A
tree with one module's directory runs `warpline run`
with that module's instrument and refuses the other's by name.

## On a card

The tests run the runner on a stub task and a stub `ncu` (`tests/test_run.py`, `tests/run_stub.py`), with no GPU, and the regions on
a small kernel's source page and line info (`tests/checker/test_regions.py`). On a machine with a GPU and Nsight Compute, the
example is the check that the pieces and the profiler agree (a check of the pieces, which stamps and profiles in one run; a
measurement is the two runs above):

    bazel build //examples:two_roles @nsight_compute//:ncu
    CUDA_HOME="$(bazel info output_base)/external/fsla_devtools++environment+nsight_compute" \
    bazel run //:cli -- run --stamps --profile SourceCounters,SpeedOfLight \
      --place 'void two_roles<true, true>(warpline::Entry*, float*)' -o /tmp/two_roles_run -- "$(bazel info bazel-bin)/examples/two_roles.bin"

It exits 0; the directory holds `records/two_roles.record.json`, `profile.ncu-repz` (the pinned Nsight Compute 2026's compressed report; `.ncu-rep` from earlier versions), `details.csv` with one result (the region's
one launch of the program's seventeen), `source.0.csv`, `ncu-version.txt` and `run.manifest.json`, whose place has `figures`
(`health/lanes` 2 and `health/roles` 2: the first scope's, `cta0`'s two warps) and `rules` (`shared_wavefronts_excess`, `profiler_verdicts`), and whose `said` holds the
profiler's version.
