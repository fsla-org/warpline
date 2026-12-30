# The three commands an agent iterates with: `summary`, `diff`, `sql`

A record of a real kernel holds 8,000 to 31,000 stamps; an agent must not read them. These three answer what an agent
asks again and again, each in one screen: what does this kernel's window look like (`summary`), what changed between two
runs (`diff`), and an ad hoc question (`sql`). Text output is at most 40 lines; where something does not fit it says what
was cut.

## `python -m warpline summary <record> [<record> ...] [--cta C] [--anchor NAME] [--skip N] [--tolerance PCT] [--json]`

One line of health (the record's `variant` when it names one, lanes, roles, stamps, dropped, ties, findings BY KIND with
counts: `verify` lists them, and the lanes OPEN AT THE END, a count, not findings: a lane that stamps no `launch.end` has
its open regions closed at its last stamp, and `verify` prints the same count), the launch
(cycles, time, cycles an us; needs `launch.begin`/`launch.end` with ties, else said), the window (anchor, period in
cycles and time, spread over the steady windows), then per ROLE: its lanes, its own period, its WORK (period less its
stamped waits, as a share of the window; none where the role's waits are not stamped), its waits (a window: count, total cycles and share, by barrier group) and its
phases in order with duration in cycles, share of the window, its own time from the ties (the cycle counter's rate changes
between phases, so a phase's time is read from its own ties, not from one rate), and the window-to-window spread; a phase
a window does not always hold shows `held N%`.

WHAT A RECORD CAN SAY ABOUT A ROLE'S WAITS, from its stamps alone, one of three (`waits_state`): `stamped` (a lane of the
role stamps a wait or a poll begin: its waits are measured); `known_unstamped` (no wait stamped, but a lane arrives at a
barrier: the role takes part in barriers whose waits this record does not stamp, named in the line); `unknown` (no barrier
stamped on it: the record cannot say). A detail run stamps one barrier's waits, so its other roles are the second or the
third. For those `summary` prints "waits: not stamped in this record" in place of 0, shows no work share (a period less
nothing is not work) and never names the role the longest chain. The format declares no role at a barrier (`facts.barriers`
holds counts), so a role that waits at a barrier and stamps no arrival there cannot be seen from the record; the smallest
addition would be a list of the waiting roles on a declared barrier.

THE LONGEST CHAIN: the role whose work is the largest share of the window, the role the window is waiting on as far as
the record can say. It is named only among roles whose waits are stamped, and only when EVERY role's are; otherwise the
line says `not named` and which roles' waits are not stamped. Even where named, a wait the record does not stamp counts
as work (a role's waits at a barrier the record does not stamp are not seen), and a role that waits on another's work is
shown by its waits, not by what it waits for. When a role has more phases than the screen holds, its smallest are left
out (`--json` has all).

SEVERAL RECORDS of one kernel (`summary A.json B.json C.json`; one detail a run): the launch, window and phases are the
first record's; each other record's period and each phase must agree with it within the larger of two combined standard
errors and `--tolerance` percent (default 3, the merge's) of the window, else the record is named, with what differs, and
its waits are not taken. Each role's waits are taken from the record(s) that stamp them, a barrier from the first that
stamps it (never twice); the output says they come from different runs, each a few percent from the plain kernel (its
stamps cost cycles), and which run gave which. The chain is named once every role's waits are stamped by some agreeing
record. Records of different kernels are refused. It reuses the merge's common anchor and tolerance; it does not use the
merge itself, which overlays stamps and drops a run on its anchors' offsets, where this asks whether the runs' numbers
agree. A detail run's own stamps stretch its window, so a coarse record and a detail run can disagree at the default:
raise `--tolerance` to take the run, knowing how much it stretches.

`--json` keys (stable; new keys are added, none renamed): `variant` (a string or null), `scope`, `scopes`, `health`
{`lanes`, `roles`, `stamps`, `dropped`, `ties`, `findings` {code: count}, `open_at_end` {`lanes`, `regions`}}, `launch` {`cycles`, `ns`, `cycles_per_us`, `setup_cycles`} or null with
`launch_note`, `window` {`anchor`, `anchor_lane`, `windows`, `period`, `period_std`, `period_se`, `period_ns`, `skip`} or
null with `window_note`, `waits_stamped` (any role), `roles` [{`role`, `lanes`, `waits_state`, `arrives_at`, `period`, `period_std`, `windows`, `own_window`,
`work`, `work_share`, `waits` {`count`, `cycles`, `share`, `std`, `se`, `by_barrier` [{`barrier`, `count`, `cycles`,
`share`}]} or null, `phases` [{`name`, `occ`, `label`, `start`, `cycles`, `ns`, `cycles_per_us`, `share`, `jitter`,
`se`, `held`, `windows`}]}], `longest_chain` {`named`, `role`, `work_share`, `unstamped_roles`, `next_role`, `next_work_share`, `note`}. `waits`, `work` and
`work_share` are null for a role whose waits are not stamped. With several records: `runs` [{`name`, `variant`, `base`,
`period`, `period_change`, `agrees`, `compared`, `disagree`, `twin_ratio`, `stamps_waits_of`, `arrives_only`}], `anchor_common`,
`tolerance`, and each role's `waits_runs` (the records its waits come from; a barrier's entry names its `run`).
Cycles are the record's clock; `ns` is null where the record has no ties; a wait's count and cycles are a window, a lane
averaged over its role's lanes.

## `python -m warpline diff <before> <after> [--cta C] [--anchor NAME] [--json]`

The same structure, a row a role and phase: before, after, the change in cycles and percent, and a mark. The launch, the
window's period and each role's waits (cycles a window) likewise, where the role's waits are stamped in BOTH records: a role
whose waits are not stamped in one or both is listed as "not stamped", not as 0, and a change from not stamped to a number
is not reported as a change; phases in only one record are listed. Two records of
different kernels (different lanes or roles) are REFUSED, naming what differs and, when either record carries one, the
two variants (exit 2).

THE TEST. Each record's own window-to-window standard deviation of a quantity, over the square root of the windows it
holds, is that quantity's standard error `se`. A change under TWO combined standard errors, `2 * sqrt(se_before^2 +
se_after^2)`, is `~` (not resolved); over it `*` (outside the spread). The launch is one value a record, with no spread:
no mark. This is the spread WITHIN each run, not between runs: two runs of one kernel can differ by more (the clocks,
what else ran, placement). To see how much, diff two runs of the same kernel first, and read a change no larger than
what they show as noise. Rows are ordered resolved first, then by size; rows past the screen are counted.

`--json` keys: `test`, `caveat`, `launch` {`before`, `after`, `change`, `percent`, `ns_before`, `ns_after`, `note`} or
null, `window` and `rows` [{`kind` (`window`, `phase`, `waits`), `role`, `name`, `before`, `after`, `change`, `percent`,
`se`, `resolved`}], `only_before`, `only_after`, `anchors`, `waits_stamped`, `waits_not_compared` [{`role`, `before`, `after` (a `waits_state`), `before_cycles`, `after_cycles`}].

## `python -m warpline sql <record> "<query>" [--csv|--json] [--limit N] [--cta C]`

The record is loaded into an in-memory SQLite database (read-only once loaded) and one query is run. Times are INTEGER
CYCLES. Output is capped at 50 rows (`--limit N`; the output says when rows were cut). `sql <record> --schema` prints the
tables and columns; `--named` lists the named queries with their SQL (they teach the schema), `--named NAME` runs one:
`phases-by-role`, `waits-by-role`, `longest-waits`, `waits-by-barrier`, `window-jitter`, `rate-by-phase`, `stamps-by-name`,
`region-spread`. `--json` prints `{columns, rows, truncated, limit, row_count}`.

| table | one row | columns |
|---|---|---|
| `lanes` | a lane | `lane`, `scope`, `role`, `grp`, `stamps`, `dropped` |
| `stamps` | a stamp | `idx`, `lane`, `t`, `name`, `kind`, `key`, `payload` |
| `regions` | a region of a lane | `lane`, `name`, `depth`, `t_begin`, `t_end`, `cycles`, `window` |
| `windows` | a steady window | `scope`, `role` (`''` the scope's; else the role's own), `idx`, `t_begin`, `t_end`, `cycles` |
| `ties` | a tie | `lane`, `cycles`, `ns` |
| `roles` | a role of the scope | `role`, `lanes`, `waits_state`, `arrives_at` |
| `waits` | a wait | `lane`, `role`, `kind`, `barrier`, `barrier_group`, `t_begin`, `t_end`, `cycles`, `window`, `released_by`, `released_at`, `release_kind` |
| `phases` | a role's phase in its average window | `role`, `name`, `occurrence`, `start`, `cycles`, `ns`, `share`, `jitter`, `held`, `lanes`, `waits_state` |
| `findings` | a check's finding | `code`, `lane`, `t`, `message` |

This format has no `site` on a stamp, so `stamps` has `kind` and `key` (the name's meaning by the naming convention)
and the payload instead. `windows` and `regions.window` count from 0 at the first steady window of the scope's anchor
lane; `phases` are in each role's own window. A role with no rows in `waits` has ZERO waits only where `roles.waits_state` is
`stamped`; otherwise the record does not stamp its waits (`waits-by-role` gives NULL, never 0, for it, and `phases` carries
the role's `waits_state`). `waits.released_by` is where the reader's join found the releasing stamp.

## Bounded output of the older commands

`verify`, `rates`, `merge` and `set` group findings by kind: the kind, its count and the worst case (or the
first), `--all` for every one. `rates` prints a line a role for the ties and omits the per-lane region lines and a lane
a line for the counter check unless `--all`. `--json` is unchanged.

## The checker's `manifest`

`python -m warpline manifest <binary | stem --fixture> [-o FILE]` writes the manifest (JSON); with `--text [--kernel REGEX]` it prints each
kernel's fields, one `path = value` a line, each loop's source line as a note above it: the names a `bound`, a `hash` or the coverage check of the declarations may use
([the manifest](../specs/checker/manifest.md)). Plain text, stable order.

## The checker's `cfg`

`python -m warpline cfg LISTING [--function REGEX] [--region NAME] [--source-root DIR] [--counters DIR [--launch I] [--place NAME]]
[--max-blocks N] [--json] [--toolkit DIR]` (and `bazel run @warpline//:cfg -- LISTING ...`, which reads files outside the graph and stores
nothing) prints a function's CONTROL-FLOW GRAPH from the `nvdisasm` listing alone (`warpline_listing`'s `.lines`; with line info, every block
and loop names its source lines): its basic blocks (an edge each, `taken`, `fall` or `converge`, the `BSYNC`'s edge to its `BSSY`'s label;
a `CALL` is noted in its block), and its natural loops as a tree. A loop is named by the source line of its header (`kern.cu:11`, or
`inlined at` its caller's line; `@0x0070` where there is no line info), and has its header block, its instructions a trip (a converged
warp's: not the cold `BRA.DIV` fallback, not code under `@!PT`; the inner loops once, and the loop's own apart) with their opcode histogram,
its regions and source lines, its back edges (the conditional ones are the retry or continue branches), its exits and where each continues,
its optional paths (blocks a trip may skip), and its blocks. Each loop is PRICED in instructions: `one more trip, one extra K step`
(the header to a back edge) and `the trip that leaves` (the header to an exit), or for a loop that holds a barrier try-wait `one retry`
and `one successful trip`; each as the cheapest and the costliest path through the loop's acyclic body, with the instructions under a
guard predicate (`@P0 FADD`: they issue whether or not the guard holds) and the conditional branches counted apart. Lanes that are
inactive have no count in a listing: the counters hold them. `--region NAME` keeps the loops that hold an instruction of that region (the
sources' `@region` markers), saying how many. `--counters DIR` (a profile's exports of THIS binary: `warpline run --profile` writes
`source.<I>.csv`; `:inspect.counters`' directory; `--launch` picks one launch of several) holds the source page to the listing, instruction for
instruction, and adds to each loop what the profiler observed, apart from what the listing says: the header's executions, the warp
instructions its instructions executed and their stall samples by reason (never turned into cycles). `--json` prints the same as data.
Exit 0, and 2 where an input is refused.

## The checker's `chain`

`python -m warpline chain LISTING --at PC|FILE:LINE [--reg Rn] [--function REGEX] [--depth N] [--cross-loops] [--max-steps N]
[--counters DIR] [--json] [--toolkit DIR]` (and `bazel run @warpline//:chain -- LISTING ...`) FOLLOWS ONE DEPENDENCY: from the instruction
(`0x8ce0`, or a source line, which may name several), its PRODUCERS backwards and its CONSUMERS forwards through registers, predicates and
uniform registers, over the function's graph. A producer is a definition that reaches the read along some path, so a value made late in a
loop and read at its top, one trip later, is found through the back edge (`carried round the back edge`), which reading in source order
misses. Each step is a line with its PC, instruction, source line, region and loop, then how it is reached: `via` the register, from its own
block or along EACH predecessor (`B3 (taken); B5 (fall)`), the `gap` in instructions to the step it feeds and how many of them are `free`
(do not read the value: work the issue slot could have been given). A pair or vector is its registers (a read of the second register of a
64-bit result is noted as part of it); what the listing cannot settle is `uncertain`, never guessed (a register no definition reaches, a function
that calls a subroutine). Under each step, kept apart: `inferred`, from the listing (the instruction's class, the scoreboard barrier it sets, the
barriers it waits on and the instruction that set them, its control stall count; the barriers need a listing with encoding words, `nvdisasm
-hex`), and `observed`, from `--counters` (the profiler's executions and stall samples at that instruction of this binary). The walk stops
at `--depth` and at a loop boundary (an edge between instructions of different innermost loops) unless `--cross-loops`; each is marked where
it stops. `--reg` follows one register or predicate. Exit 0, and 2 where an input is refused.

## The checker's `sass-diff`

`python -m warpline sass-diff OLD NEW [--function REGEX] [--region NAME] [--source-root DIR] [--context N] [--max-lines N] [--encoding]
[--old-counters DIR] [--new-counters DIR] [--launch I] [--json] [--toolkit DIR]` (and `bazel run @warpline//:sass_diff -- OLD NEW ...`, which
reads the two files outside the graph and stores nothing) prints the NORMALIZED DIFFERENCE of two `nvdisasm` listings: what a change did to a
kernel's SASS, without rereading either. The functions are paired by name; one on a single side is listed as added or removed. Instructions are
MATCHED by their dataflow, not their register numbers: an instruction's key is its opcode, its constants and, for each register it reads, the
opcode of the instruction that made the value (the graph of [`cfg`](#the-checkers-cfg)), so a renumbering, or an inserted instruction that takes
a fresh register, shows nothing; the lines shown are the new side's registers renamed by first use. THE TOOLKIT'S DUMMIES are netted out before anything is
compared or counted and reported on a line of their own, old -> new by kind, so a compiled listing compares honestly with a hand target that
never had them: `dead`, an instruction under the always-false predicate (`@!PT LDS RZ, [RZ]`, three before a block's first `LDGSTS`;
`@!UPT UIADD3 URZ, ...` after a burst of `HMMA`), and `nop`, a `NOP` that is no convergence region's landing (those around
`ARRIVES.LDGSTSBAR`, the one a `bar.warp.sync` or a tensor-memory fence leaves, the padding; the `NOP` before a `BSYNC` is the region's cost
and is counted). For each function: its opcode deltas
(`+6 LDS  -4 IMAD`, the largest first; a [transfer](writing-a-rule.md#transfers), `IMAD.MOV.U32 R1, RZ, RZ, R2`, `UMOV`, `R2UR` and the
like, counted as `transfer` and never as its opcode, so moves read apart from integer work), its totals old -> new (its transfers, its
dummies among them, its instructions without them), its dummies' line, then its LOOPS first, then the code outside every loop a region at a time (the
sources' `@region` markers), the diff `--context N` lines around a change and at most `--max-lines N` lines a function. Loops are matched across
the builds by the source line of the header and the nesting, then by line and depth, then by depth and opcode shape; a loop on one side only
is listed. For a matched loop: its instructions a trip and its own transfers (its dummies a line of their own), its opcode deltas and the changes SPLIT by what they are: extra work (instructions a
trip runs that the other build does not), relocated branches (the same branch, another number of instructions to its target), renamed registers
(the same operation on the same values, counted), changed dependencies (a read now comes from another instruction), changed operands (other
constants), and scheduling controls. Loops and regions that did not change are summarized in a line. `--encoding` reads the encoding words
(`nvdisasm -hex`; `cuobjdump -sass` prints them too but is not this listing's form): `control` where the scheduling bits (stall, yield,
scoreboard barriers, wait mask, reuse) changed, `encoding` where other bits did. `--old-counters` and `--new-counters` are each binary's OWN
profile exports: each matched loop shows the executions and stall samples of the old binary and of the new beside each other, never compared
and never carried from one to the other. `--json` prints the same as data. Exit 0, and 2 where an input is refused. (`diff` is the records'
comparison.)

## The checker's `held`

`python -m warpline held <binary | stem --fixture> [--kernel REGEX] [--lines LISTING]` belongs to the checker module (it reads a compiled
kernel, not a record) and is listed with `check` and `manifest`: for each kernel and loop, what is live at the loop's top,
by the source line that made it ([the checker](checking.md#what-a-loop-holds)). Plain text, stable order, at most a line a place.

## The common `run`, `run-manifest` and `compare`

`python -m warpline run [--stamps] [--profile SPEC]... [--place NAME] [--launch I] -o DIR -- <command> [<argument>...]` runs the user's
command once, stamped (`--stamps`: the records it writes through `Record::write_to_run` are collected from `DIR/records/`),
profiled (`--profile SPEC`: under Nsight Compute, limited to the task's marked regions, the sections and metrics of SPEC and its clock item
`clock-control=base|none`, the report's pages exported into DIR) or both, and writes `DIR/run.manifest.json` from the collected files by
`run-manifest`'s code (of the kernel's I-th launch in the profile with `--launch`), the profiler's version said in it ([the run
layer](run-layer.md)), of the kernel that ran: the profile's one kernel, else the `kernel` the run's conditions name (what the
task wrote to `WARPLINE_CONDITIONS`), else `--place`, which names one where the profile holds several and is held to a profile
of one. Where nothing names one kernel it writes none, says why and prints the `run-manifest` command. It prints what each instrument
collected and the manifest it wrote. Exit 0; 2 when refused (no instrument, no command, DIR not empty, an absent module's
instrument, a task that exited nonzero, nothing collected, an export a reader refuses).

`python -m warpline run-manifest [--record R]... [--profile CSV]... [--place NAME] [--launch I] [--binary FILE] [--lines LISTING [--source-root DIR]] [-o FILE] [--text]` writes the RUN
MANIFEST of one launch of the kernel that ran ([the run manifest](../specs/run/run-manifest.md)): its place is the profile's one
kernel in the static manifest's form, or NAME, held to a profile of one kernel (refused by name where it is another) and needed
where the profile holds several (refused without it, naming them) or where records alone are given (a record names no kernel); its `figures` are the records' `summary` (the
same code, the same defaults; several records read as `summary A B C` reads them), under paths a `bound` names, its `counters`
and `instances` the launch's metrics on a profiler's details page, and its `rules` the profile rules on a profiler's exports.
`--launch I` reads the profile as the kernel's I-th launch in it, 0 the first in the order its regions captured them
([one launch](../specs/run/run-manifest.md#one-launch)): a profile of several launches writes no counters without it. The figures are the `--json` keys above where a figure is a number: `health` (`lanes`, `roles` counted,
`stamps`, `dropped`, `findings`, `open_at_end`), `launch` (`cycles`, `ns`), `window` (`anchor`, `period`, `period_std`,
`period_se`, `windows`) and each role's `period`, `work`, `work_share`, `waits` (`count`, `cycles`, `cycles_se` from `se`,
`share`, `by_barrier`) and `phases` by label (`cycles`, `cycles_se` from `se`, `share`, `jitter`, `held`). A null of `summary` is an
absent figure and a line of the file's `said`. `--text` prints every field, `path = value`, and the lines said. `--binary FILE` (the
file the kernel ran from) gives the manifest its `build`, the sha256 of the binary's bytes.

With `--lines LISTING` (the binary's `nvdisasm --print-line-info-inline` listing; `--source-root DIR` where its sources are read; `run` takes them too, with
`--profile`) the profile's samples are grouped into the kernel's regions, the `@region` markers of its sources, and written as `figures/regions` (each region's
`samples`, `share`, `executed`, `wavefronts` and `stalls` by reason): the breakdown of the kernel's time ([the run
layer](run-layer.md#the-breakdown-the-profilers-samples-in-the-kernels-regions)). `python -m warpline regions --profile CSV --lines
LISTING [--source-root DIR] [--place NAME] [--launch I]` prints them as text, the most sampled region first; it belongs to the checker module.
Both, and `lines`, hold the profile and the listing to ONE BUILD: the build the profile's run recorded beside it (the run
manifest in its directory) against the one the listing names on its first line, refused where they differ, both digests named;
a file that names none is said on the standard error (`note: <file>: no build digest recorded`) and read as before.

## The checker's `lines`

`python -m warpline lines --profile CSV --lines LISTING [--source-root DIR] [--place NAME] [--launch I] [--region NAME]
[--instructions] [--top N]` reads inside a region: its source lines by samples (each line's share of the region, its samples,
instructions, executions and text), with `--instructions` its instructions in order (samples, executions, the stall reasons'
split, the SASS and the line), and its summary by opcode (samples, sites, executions, samples a thousand executions); every region,
the most sampled first, or the one `--region` names. It first holds the profile and the listing to one build, then the source page
to the listing's function instruction for instruction (the count, each opcode, each offset) and refuses where they differ ([the run
layer](run-layer.md#a-regions-lines-and-instructions-warpline-lines)). Plain text; exit 0, and 2 when refused.

With no `--profile`, `python -m warpline lines --lines LISTING (--place NAME | --kernel REGEX) [--source-root DIR] [--region NAME]
[--frames] [--toolkit DIR]` prints ONE KERNEL'S INSTRUCTIONS from the listing alone ([the SASS view](run-layer.md#one-kernels-sass-warpline-lines-with-no-profile)):
the kernel is the one function of the listing that the demangled name or the regex names (none or several refused, naming what the
listing holds), its instructions in address order grouped by region. `--instructions`, `--top` and `--launch` are the profile's, and
refused without one.

With `--rates CARD` (`--clock GHZ` and `--grid CTAS` where the profile counted no clock and no grid, `--unit NAME=COUNT`) the run
manifest holds THE RUN'S FLOOR, `figures/floor`: what the launch executed (its source page's instructions by class, its MMAs, its
shared wavefronts and L2 sectors, by region with `--lines`; its counters' HBM, L2 and shared bytes where the profile collected
them) priced at the card's best rates, each stream's cycles and the binding one ([the floor](../specs/floor/floor.md#the-runs-floor)).
`python -m warpline floor --run <run manifest | session directory> --rates CARD [--time NS --clock GHZ | --timing TIMING |
--stamped MANIFEST] [--factor F [--owed WHY]] [--json]` prices it again at the time's clock and prints each stream's usage, rate
and cycles, the binding row, the time over the floor (stalls and missed overlap), the warp instructions a unit of work by class and
each region's floor. Give `--timing` a single-member `independent/v1` session from fsla-devtools' `device_session`.
It supplies the median of the workers' median GPU times and the median call clock. The `--factor` check exits 1
when the time falls outside the bound ([a kernel's
time](../specs/floor/floor.md#a-kernels-time)). A `--stamped` run manifest of another build than the run's is refused, both
digests named.

`python -m warpline compare <manifest> [<manifest> ...] --declare FILE [--declare FILE ...]` judges manifests, a binary's and its
kernels' runs, against the project's declarations (exit 1 on a refusal) ([the manifest](../specs/checker/manifest.md#the-checkers-in-the-declarations)).
Manifests judged as one are ONE BUILD (each file's `build`, [the run manifest](../specs/run/run-manifest.md)): two of different
builds are refused (exit 2), each file and its digest named; a file that names none is said on the standard error.
Several declarations files are READ AS ONE (`warpline.declare.joined`): their declarations in the order given, `coverage` and
`strict` if any file asks, their notes together (a rule noted twice with two texts is refused). So a bound a tool writes (a
floor's, `floor --bound`) is judged with the project's own `"coverage": true` and its waivers, neither file edited.

## The common `card`

`python -m warpline card [--card NAME|FILE] [--format text|markdown] [--section rows|costs|measures|all] [-o FILE] [KEY ...]`
prints a card's file for a person ([the cards' page](../specs/facts/hardware-facts.md#the-cards-page)): its identity and facts,
then each priced row with its points (situation, clock, rate), each cost and each measure, under its KEY as code and docs cite it,
with its value as the file holds it, its unit and the meaning the facts' schema states (`meaning: none stated` where it states
none). Nothing is derived: a dependent latency, 1 / a rate, is the reader's to compute. `--card` is a shipped card's name or its
device's, a card's facts file or a rates table (absent: the one shipped card that holds rates; with several, refused, naming them); `--section` keeps the facts and that section's
entries; KEYs keep those entries alone, the way to check a doc's citation by hand, and a key the card does not hold is refused,
naming the nearest keys (exit 2):

    $ python -m warpline card issue.float 'shared.port cp.async.cg'
    card h100-80gb-hbm3: NVIDIA H100 80GB HBM3, architecture sm_90
      source: measured on NVIDIA H100 80GB HBM3 by the probe at 48c7c5bcca9c8dc4fe0a2bbc0e82259491efa276
      ...
    rows
    stream issue: warp instructions a cycle an SM; keyed by class
      meaning: `issue` prices every warp instruction (the MMAs too) at the FRONT END'S CAP: ...
      issue.float (132 SMs)
        at 0.8999 GHz: 3.95446
        ...
    costs
    cost shared.port: cycles a 128 bytes; keyed by op
      meaning: the shared-memory port's cycles a 128 bytes that a load hitting the L2 holds it ...
      shared.port cp.async.cg = 0.28901 cycles a 128 bytes (op cp.async.cg)

    $ python -m warpline card issue.flaot
    warpline: h100-80gb-hbm3 holds no key 'issue.flaot'; the nearest: issue.float, issue.shuffle, issue

`--format markdown` is the shipped cards' pages, `docs/cards/<slug>.md`, which the build holds to the card's file.

## All the commands (Python 3 standard library only)

    python -m warpline summary  <record> [<record> ...] [--cta C] [--tolerance PCT] [--json]   ONE SCREEN: health, launch, window, roles' phases and waits
    python -m warpline diff     <before> <after> [--json]     ONE SCREEN: what changed, outside the spread or not
    python -m warpline sql      <record> "<query>" [--csv|--json] [--limit N] | --schema | --named [NAME]
                                                         the record as SQLite tables, for an ad hoc question
    python -m warpline verify   <record> [--strict] [--all]   tier-0 logical checks of the record (findings by kind, the worst case)
    python -m warpline path     <record> [--cta C] [--lane L] [--steady REGION --skip N | --from T --to T]
                                                         critical path, the blocking waits with their releasers, slack
    python -m warpline step     <record> --at T [--cta C]  what every lane and resource is doing at time T
    python -m warpline window   <record> [--anchor NAME] [--skip N] [--cta C] [--json] [-o out]
                                                         the average window: each stamp's offset in the steady windows
    python -m warpline rates    <record> [--anchor NAME] [--skip N] [--cta C] [--tolerance PCT] [--all] [--json]
                                                         the rate between the cycle counter and time, from the ties
    python -m warpline merge    <record> <record> ... -o out [--tolerance PCT] [--anchor NAME]
                                                         several runs overlaid on their anchors
    python -m warpline perfetto <record> -o out.json     Chrome trace-event JSON for Perfetto's UI
    python -m warpline set      <manifest.json> [--cost PCT] [--merge-unchecked] [-o merged.json] [--json]
                                                         variants the user promises are one kernel: the promise (each
                                                         launch against the plain one's), the merge, the segment overlay
    python -m warpline floor    <work.json|module:function> --rates <rates.json|device> --clock GHZ|--timing TIMING
                                [--param NAME=VALUE]... [--json] [--bound out.json --factor F [--tolerance T]]
                                [--time NS --factor F] [--owed WHY]
                                                         a kernel's floor by phase, the stream that binds and the counters
                                                         it expects; the bounds; a time (measured, or timed) judged,
                                                         an owed bound passing only while the time is over it
    python -m warpline floor    --run <run.manifest.json|session dir> --rates <rates.json|device>
                                [--time NS --clock GHZ | --timing TIMING | --stamped MANIFEST] [--factor F [--owed WHY]] [--json]
                                                         THE RUN'S FLOOR: what a launch executed at the card's best
                                                         rates, the binding stream, the time over it, judged
    python -m warpline card     [--card NAME|FILE] [--format text|markdown] [--section rows|costs|measures|all] [KEY ...]
                                                         a card read for a person: each key, its value, unit and the
                                                         schema's meaning, nothing derived; a key's entry alone

`check`, `rates`, `merge` and `set` print findings grouped by kind with a count and the worst case; `--all`
prints every one (`--json` is unchanged). `rates` prints a line a role, not a line a lane, unless `--all`.

`path` prints the slack of every wait off the critical path: how much later its releaser could have arrived before
the wait's lane would have joined the path (the path's time at the lane's next dependency on the path, minus the time
the lane reached it). Where the record cannot say, the slack is "unknown", with the reason; it is never the wait's length.

### The average window

A stamp costs, so a kernel traced with every stamp runs slower than the kernel. The method: every run carries the same
few ANCHORS (a phase's start, say) and, inside a small stamp budget, one group of detail; the runs are overlaid on the
anchors. `window` is the first half. A window is the span between consecutive `begin` stamps of the anchor region on a
scope's first lane carrying it (default: the region whose begin recurs most regularly there; the command says which).
Over the steady windows (the first `--skip`, default 2, and the last partial one dropped) it gives each lane's each
stamp: its offset from the window's start (mean), its spread (min, max, standard deviation) and how many windows held
it. A lane's stamps are reported as they fall in the anchor lane's window, so a lane whose own window is shifted shows
it. THE TABLE IS BY ROLE, EACH IN ITS OWN WINDOW: a role's window is taken from the anchor event of the role's own lanes
where it has one (else the scope's, said), so a role whose window is shifted is not smeared across the scope's. Per role a
table of PHASES: the phase, its start within the role's own window, its DURATION (begin to end), the spread across lanes
and across windows, in cycles, and the role's own period; the durations of a role's phases sum to its period, and the
table says when they do not. `--json` prints an average-window record.

### The two clocks: ties and `rates`

A stamp's clock is a processor's cycle counter; a profiler's samples are on time, and the counter's rate against time
is not one number (it depends on what the kernel executes and whether the device's clock is locked). So the ANCHORS
(a window's start, a phase's start) can be taken on both clocks: a record's `ties` are `[lane, cycles, nanoseconds]`,
one moment read twice on one lane ([docs/specs/record/format.md](../specs/record/format.md)). The importer reads an event kind 6, "time", that
immediately follows a stamp of the same site, as that stamp's tie (it is no stamp).

`rates` reads, per lane, the rate between consecutive ties (cycles over microseconds); per REGION (one whose begin
stamp carries a tie and whose end, or the next tied stamp, carries one) its cycles, nanoseconds and rate, averaged over
the steady windows with the spread; by role (the spread across lanes shown) a table a region and the window's own
period in cycles, in nanoseconds and its rate. THE GRAIN, the time counter's step (the greatest common divisor of the
readings' differences; the smallest nonzero difference is stated beside it), gives every rate's uncertainty: the grain
over the interval's nanoseconds. A CHECK: the lanes of a scope share one processor's counter, so their rates over the
same window agree within `--tolerance` (default 0.5%); a lane that does not is a named finding (`lane_rate_disagrees`).

`set` compares each variant's launch with the plain one's from their samples (each launch's live span times the
interval); the ties give a record's own rate and time ([sampling](../specs/record/sampling.md#the-segment-overlay) for
how samples and stamps are laid together: by fraction of the launch, never by a ties-derived clock).

### The merge

`merge` is the second half. Each input is one run (its own binary: a stamp is switched at compile time). The ANCHORS
are the stamp names present in every run. Per anchor and role, the mean offset must agree across runs within
`--tolerance` (default 3, a percent of the window's period), and so must the periods; a run that disagrees is flagged
with the anchor and the sizes and left out of the merged timeline, its detail reported as untrusted. A run whose record
carries `twin` is flagged when recorded/plain exceeds 1 + 2 x tolerance; one without is reported as unchecked. The
merged record holds the anchors (mean over the accepted runs) and every other stamp from the run that carried it, each
tagged with its runs (`facts.runs`, `facts.window.stamps[i].runs`). The reader runs on it; a wait and its arrivals come
from one run, and the join refuses (`cross_run_join_refused`) to match a wait from one run with an arrival of another.

Perfetto output: a track a lane (regions as nested slices, waits as slices named by their barrier), a track a resource
(its operations as async slices), and flow arrows from the stamp that released a wait to the wait it ended.

`python -m warpline.recorder.importers.stamped_clocks <input.json> -o <dir> [--launch-begin NAME] [--launch-end NAME]` reads a
record of per-lane (clock, event) stamps with named kinds and writes warpline records. A phase-kind stamp whose site's
legend name is the launch's begin or end (defaults `entry` and `exit`) becomes `launch.begin` / `launch.end`, opens no phase
region, and `launch.end` closes the lane's open phase region; an input without them imports as it always did.
