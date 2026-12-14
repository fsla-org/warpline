---
id: checker/profile
spec: Profile rules read a profiler's exports and their findings are a run's, written into its run manifest and never into the static manifest.
applies-to:
  - "warpline/checker/ncu.py"
---
## What

### Rules backed by the profiler

Static rules read the compiled kernel. Some facts exist only when the kernel has run: how many wavefronts a shared access
took, what the profiler's own rules concluded. The checker reads Nsight Compute's CSV exports and runs PROFILE rules on them, and
their findings are a run's: they are written into the kernel's [run manifest](../run/run-manifest.md), never into the binary's static
manifest.

    python -m warpline run --profile SourceCounters,SpeedOfLight -o run -- ./task   # the run, profiled, at the kernel that ran
    python -m warpline run-manifest --profile details.csv --profile source.csv -o run.manifest.json
    python -m warpline compare run.manifest.json --declare declarations.json
    python -m warpline check <binary> --declare declarations.json --run run.manifest.json     # with the binary's own rules

`warpline run --profile` runs the task under Nsight Compute, limited to its marked regions, exports the pages below and writes
the run manifest ([the run layer](../../guides/run-layer.md)); `run-manifest` reads exports made by hand. `manifest` and `check` take no
profile. A run manifest made without `--profile` says `note: profile rules not run (no --profile)`.

### The exports (`ncu.py`)

Text in, data out; a reader never runs the profiler. The flags each page is printed with are declared once, `ncu.PAGES`, and
the runner exports with them:

    ncu --import report.ncu-rep --page details --csv --print-units base --print-metric-instances details > details.csv
    ncu --import report.ncu-rep --page source --print-source sass --csv --launch-skip I --launch-count 1 > source.I.csv

and pass any of them to `run-manifest`, `--profile` repeated. The two are told apart by their header (the source page starts
with a `Kernel Name` line; the details page's header has the ID, Kernel Name, Metric Name and Metric Value columns,
`METRIC_COLUMNS`). THE RULE COLUMNS ARE A SECTION'S: Nsight Compute prints Rule Name, Rule Type, Rule Description, Estimated
Speedup Type and Estimated Speedup (`RULE_COLUMNS`) only where the profile collected a section, whose rules they report. A
profile of metrics alone (`--profile` naming no section, as a counted run's) has a details page without them, seen with
Nsight Compute 2025.3 and 2026.4 alike (the fixture `tests/checker/fixtures/exports/metrics_only/`, a 2026.4 export): it is
a details page that carries no rule result (`has_rules(text)` is false), never refused, and a rule over the rule results is
not run on it and said so, never read as rules that passed. A page with some of the rule columns is refused. A SOURCE PAGE IS ONE RESULT'S: a report of several
results prints a block a result, so result I is exported alone (`--launch-skip I --launch-count 1`); Nsight Compute may print
a result's block more than once, and identical copies are read once, while blocks that differ are refused.

A COLUMN A READER READS IS REQUIRED: a page without one is refused, naming it, never read as 0 or as empty. A profiler version
that stops exporting a column is a refusal, not a silent zero.

- `details_rules(text)` returns `RuleResult(kernel, launch, section, name, type, description, speedup_type, speedup)` for
  every row that carries a rule: the built-in rules' Rule Name, Rule Type (`OPT`, `WRN`, `INF`), Rule Description and
  Estimated Speedup (percent; `None` where the rule gives none). A page with rule columns has every column it reads
  (`DETAILS_COLUMNS`: ID, Kernel Name, Section Name, Rule Name, Rule Type, Rule Description, Estimated Speedup Type,
  Estimated Speedup); a page of metrics alone has none of the rule columns and no result.
  `details_results(text)` lists its results, `(ID, kernel name)` in order. `details_metrics(text)` gives each result's
  metrics, `(ID, kernel name, {metric name: value})`: every row with a Metric Name and a numeric Metric Value (a metric
  collected with `--metrics` is named as given, under the section `Command line profiler metrics`), in base units (the page
  is printed with `--print-units base`, so a byte count is bytes, never an auto-scaled Mbyte); a value that is not a number
  is left out, never read as 0. [The floor's tests](../floor/floor.md#the-floors-tests) reads a profiled run's counters with it. An INSTANCED
  metric (`sass__inst_executed_per_opcode`: one count an opcode) is printed with `--print-metric-instances details` as its
  aggregate and then its instances, `key: value` each, in parentheses (`381784 (IMAD: 58176; LDS: 52344; ...)`, `42 (0: 42)`
  for a launch-wide one; seen with Nsight Compute 2025.3): `details_metrics` keeps the aggregate, and `details_instances(text)`
  gives `(ID, kernel name, {metric name: {key: value}})`, each instanced metric's instances by the profiler's key in the
  page's order (`ncu.metric_value` reads one cell). A page printed with `values`, which leaves the keys off, is refused; the
  default, `none`, prints no instances at all, so the flag is the page's (`PAGES`). A section's text that holds parentheses
  (`Hopper (sm_90)`) is a text, never instances. `narrowed_details(text, keep)` writes the page with only the results `keep`
  holds: the one launch `run-manifest --launch` selects ([the run manifest](../run/run-manifest.md#one-launch)).
- `source_rows(text)` returns a `SourceProfile(kernel, rows, reasons, sectors)`, a `SourceRow(address, source, executed, space,
  wavefronts, ideal, excess, stalls, samples, sectors, lanes, size)` for each instruction: Instructions Executed, its Address Space, the shared-memory
  wavefronts (L1 Wavefronts Shared, Ideal, Excessive), the stall samples by reason (`stall_long_sb` as `long_sb`, zero
  counts left out; `reasons` lists the reasons the page exports, so a reason it does not export is not read as one that
  sampled nothing), all the warp state samples taken at it (Warp Stall Sampling (All Samples)) and the L2 sectors its global
  and local accesses ask for (L2 Theoretical Sectors Global and Local, `L2_COLUMNS`: read where the page exports both, the
  profile's `sectors` true; a row's `sectors` None where it does not, never 0; the run's floor reads them,
  [the floor](../floor/floor.md#the-runs-floor)), and the threads it executed predicated on and its access's bits
  (Predicated-On Thread Instructions Executed and Access Size, `COPY_COLUMNS`, 0 where the page exports none or the
  instruction accesses no memory: what an asynchronous copy, `LDGSTS`, lands, the page refused where it holds one executed
  without them), and the L2 sectors its global accesses asked for, the profiler's ideal for them and the excess (L2
  Theoretical Sectors Global, Global Ideal and Global Excessive, `GLOBAL_COLUMNS`: `global_sectors`, `global_ideal`,
  `global_excess`, read where the page exports all three, the profile's `excess_sectors` true; None where it does not, never 0); `.opcode` is the source's opcode, its predicate left off. The source page's columns
  are the metrics of the sections collected: Address Space, the instructions' counts and the samples are required (`SOURCE_COLUMNS`; a profile without `SourceCounters` has none, and the refusal names the section), and
  the three wavefront columns where an instruction's address space is shared. Nsight Compute exports no wavefront column for a
  kernel with no shared-memory instruction (seen with 2025.3 and the full set): there each instruction's wavefronts are 0,
  since none takes one.
- `profiles_of(texts)` groups both into a `Profile(kernel, rules, source, has_details, has_source, reasons, has_rules,
  has_sector_excess)` for each kernel name (`has_rules`: its details page carries the rule columns; `has_sector_excess`: every
  source page of it exports `GLOBAL_COLUMNS`): the source pages of several results of one kernel are its rows together (a count over the profiled window).

THE RUN MANIFEST'S PLACE IS THE KERNEL THE PROFILE HOLDS (`warpline.checker.manifest.run_place`, [the run
manifest](../run/run-manifest.md)): with no `--place`, the profile's one kernel in the static manifest's form
(`ncu.kernels_of`, `ncu.static_place`: a source page's spelling where there is one, its casts written as `c++filt` writes the
literals, the profiler's `void ` dropped from a function that is no template's instance), and a profile of several kernels
refused, naming them. A profile is matched to a place given (`--place`, the binary's demangled kernel name) by the name before
the parameter list, with the profiler's `void ` prefix, its casts before template arguments (`(bool)`, `(int)`), namespace
qualifiers (Nsight Compute 2026 drops them on some pages), integer suffixes and spaces removed and a bool template argument read as `1`/`0` (`warpline.checker.ncu.kernel_key`, which also pairs a
profile's two pages: Nsight Compute 2026 prints `k<1>` on the details page and `k<(bool)1>` on the source page, `c++filt`
`k<true>`; it prints `k<Build{(int)900}>` where `c++filt` prints `k<Build{900}>`; `warpline.checker.manifest.same_kernel`;
`match_profile(profile, kernels)` is the same rule over a binary's kernels). A profile is paired with the place ONLY by that
rule, at every reader of it (the rules, `run_rules`; the counters, `run_counters`; a launch, `one_launch`; the regions' source
page, `regions._page`): a profile of one kernel that is not the place's is refused by name, both names given, and in a
profile of several a kernel that matches no place is named in a note and judged under the profiler's own kernel name, a place
of its own. A declaration's regex is searched over that place. A rule needs one of the pages (`needs`): where the profile has not
got it, the run manifest says `profile rule X not run on 'K': the profile has no source page`, never a silent zero; a rule
over the rule results (`needs = "details"`) on a details page of metrics alone says `... not run on 'K': its details page
carries no rule results`; a rule over the global sectors' ideal and excess (`needs = "sectors"`) on a source page without them
says `... not run on 'K': its source page exports no global sectors' ideal and excess`.
`warpline.checker.manifest.run_rules(profiles, place, profile_rules)` gives a run manifest its rules.

### The three rules

A profile rule is a `ProfileRule` (a `Rule` whose `check` takes a profile), in a module of `rules/` that defines
`PROFILE_RULE`; `rules.profile_registry()` lists them, and `registry()` does not: a binary's rules are the static ones, and a
profile's are a run's. Fixtures are directories under `tests/checker/fixtures/profile_rules/<rule>/<name>/`
holding `details.csv` and/or `source.csv`: small neutral cuts of a real export, with the kernels renamed.

| rule | flags | count | fixtures |
|---|---|---|---|
| `shared_wavefronts_excess` | shared-memory wavefronts in excess of the conflict-free count, by instruction; `where` is the instruction's offset in the kernel (its address less the first row's), and its `line` the instruction's source line where the run manifest is given the binary's line listing (`--lines`: the regions part gives each offset its line; so for every profile rule sited at an offset) | the excess wavefronts EXECUTED, summed: a count over the profiled window | `conflicted` 98304 (three 16-bit loads at 2 wavefronts for 1); quiet: `conflict_free` |
| `global_sectors_excess` | L2 sectors of global loads, stores, reductions and atomics in excess of what their lanes need, by instruction: the sectors asked for less the profiler's ideal (the sectors the addresses its lanes predicated on touched would take at its access size, perfectly coalesced), the profiler's own `Excessive` column: scattered or padded lanes; `where` is the instruction's offset in the kernel. Not seen, a later stage: lanes clamped onto one address (fewer sectors than lanes, serialized at the L2's atomic unit: no excess) and lines several CTAs touch at once, which need the L2's own atomic and line metrics. `needs = "sectors"` | the excess sectors EXECUTED, summed: a count over the profiled window | `scattered` 131072 (two reductions at 8 sectors a warp where 4 serve); quiet: `coalesced` |
| `profiler_verdicts` | each `OPT` or `WRN` result of the profiler's built-in rules; `where` is the profiler's rule name, the text its description and estimated speedup; `INF` results are information | 1 a verdict | `fired` 3 (the bank-conflict rule on two kernels); quiet: `informational` |

A declaration allows a count of the profiled window (`shared_wavefronts_excess`, `global_sectors_excess`; a gather scattered by
design declares its count for its window with the reason), or a number of verdicts
(`profiler_verdicts`, which does not say which). The profiled window is whatever the profiler captured: a project that
declares a count states it for its own window.

## Why

Blake (approved 2026-11-27): generic SASS and profiler reading and checking belong to warpline.

Blake (2026-12-10), on a run's kernel being declared by the caller where the profile names what ran: "why is that needed to be
declared up front vs just reading what was done at runtime?"

Blake (2026-12-10), on a session's name being a kernel's: "and why does the warpline session name to be couple dot a kernel. why
cant it just be the cell name"

Blake (2026-12-10), shown the two jobs separated -- a session's identity whatever the caller passes, a run's place read from
what ran: "ok".
