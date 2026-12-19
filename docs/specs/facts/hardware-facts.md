---
id: facts/hardware-facts
spec: The standard facts of architectures and cards and a card's measured rates are versioned files with a schema, read by any consumer through a module that imports nothing of warpline's own.
applies-to:
  - "warpline/facts/**"
  - "probes/**"
---
## What

### The hardware facts: architectures, cards and their rates, for any consumer

`warpline/facts/` is the standard facts of GPU hardware as versioned JSON files with a schema, and the Python that reads them
(`warpline.facts`). It is PUBLIC and GENERIC: it imports nothing of warpline, and warpline's own parts read it as any other
consumer does: the floor prices a kernel's work at a card's rates ([the floor](../floor/floor.md)), the checker's step rules read a
warpgroup's warps and a shared-memory wavefront's bytes (`warpline.checker.rules._steps`), and the checker's runner reads the
registers' maximum (`warpline.checker.runner.listable`). Another project's code that needs the same numbers (a hardware
descriptor that prices a design with the cost model the floor prices it with) reads them here, so both price with one set.

| target | what |
| --- | --- |
| `@warpline//:facts` | the Python module and its files (`from warpline import facts`) |
| `@warpline//:facts_files` | the files alone, for a consumer that reads the JSON itself |

### The files

```
warpline/facts/schema.json                    the schema: the facts each kind of file states, the provenances, the rates' streams and costs
warpline/facts/architectures/<sm_XY>.json     an ARCHITECTURE: a compute capability's facts, whatever card has it
warpline/facts/cards/<slug>.json              a CARD: a product's own facts, its architecture, and its measured RATES
```

Every file's `format` is `warpline-facts/1` (`warpline.facts.FORMAT`, from `warpline.facts.VERSION`), the schema's too: a
change that breaks a reader of the files is a new version, and a reader refuses a version it does not know.

A FACT is an integer with its provenance, exactly one of the schema's: `measured_by` (a measurement on the hardware: the
program and its commit), `validated_by` (a check that holds the value where it is read), `documented_by` (the vendor's
document) or `declared_by` (the author's own, with its reason):

    "smem_per_sm": {"value": 233472, "documented_by": "CUDA C++ Programming Guide, ..., column 9.0 (228 KB)"}

A file states every fact the schema requires of its kind and no fact the schema does not name; a fact marked `optional` may
be absent where the hardware has no such part (`warpgroup_warps` on an architecture with no warpgroup MMA).

#### An architecture

    {"format": "warpline-facts/1", "architecture": "sm_90", "facts": {"cc": {...}, "warp_size": {...}, ...}}

| fact | unit | |
| --- | --- | --- |
| `cc` | major x 100 + minor x 10 | the compute capability as `__CUDA_ARCH__` spells it (900) |
| `warp_size` | threads | |
| `schedulers_per_sm` | warp schedulers | each issues one warp instruction a clock |
| `regs_per_thread`, `regs_per_cta`, `regs_per_sm` | 32-bit registers | a thread's maximum, a CTA's, the register file's |
| `max_threads_per_cta`, `max_threads_per_sm` | threads | |
| `max_ctas_per_sm` | CTAs | resident at once |
| `smem_per_sm`, `smem_per_cta_optin` | bytes | an SM's shared memory, a CTA's opt-in maximum |
| `shared_banks`, `shared_bank_bytes` | banks, bytes | a wavefront moves a word from each bank |
| `warpgroup_warps` (optional) | warps | a warpgroup's, which issues one warpgroup MMA together |
| `tmem_lanes`, `tmem_columns`, `tmem_bytes_per_sm` (optional) | lanes, columns, bytes | an SM's TENSOR MEMORY, which holds a `tcgen05` MMA's accumulator: its lanes, its 32-bit columns and its bytes |

The architecture is named without a feature suffix: `sm_90a` and `sm_90` are one hardware, the suffix a build's
(`warpline.facts.architecture` drops it). Shipped: `sm_80`, `sm_86`, `sm_90`, `sm_100`, each from the CUDA C++ Programming
Guide's table of technical specifications per compute capability (and the PTX ISA for the warpgroup and tensor memory); a card's recording holds the
ones its probe reads of the card (a runtime attribute each: `cc`, `warp_size`, the registers, threads, CTAs and shared
memory) to the card's architecture's, and refuses a card that differs.

<a id="a-card"></a>

#### A card

    {"format": "warpline-facts/1", "card": "NVIDIA H100 80GB HBM3", "architecture": "sm_90",
     "facts": {"sm_count": {"value": 132, "measured_by": "..."}, "l2_bytes": {"value": 52428800, "documented_by": "..."}},
     "rates": {"format": "warpline-rates/2", "device": "NVIDIA H100 80GB HBM3", "sms": 132, ...}}

`card` is the device's name as the driver reports it; the file's name is its SLUG, the name past the vendor's word, lower
case, `-` between words (`warpline.facts.slug`: `h100-80gb-hbm3`). Its facts are the product's own (`sm_count`, and
`l2_bytes` where stated), its `architecture` names an architecture file whose facts it has as well (`card["warp_size"]`),
and its `rates`, where measured, are its RATES TABLE ([below](#the-rates)): the table's device must be the card's and its SMs
the card's `sm_count`. A card's file is written by hand first, naming the card and its architecture; its RECORDING then
writes the rest from the probe's run ([the probes](../floor/floor.md#the-probes)): the rates, and the card facts the probe measured
(`sm_count`, `l2_bytes`: a runtime attribute each, `measured_by` the probe at its commit), the architecture facts the probe
measured held to the architecture's file (a card that differs is refused), and, recorded at several locked SM clocks,
each row a list of points ([below](#the-rates)). The H100's, at 8 clocks, 900 to 1980 MHz:

    bazel build --gpu_work //probes/record:h100 --define=probe_commit=$(git rev-parse HEAD)
    bazel run //probes/record:card -- --from .bazel/bin/probes/record/h100_*

A card file with no `rates` holds no rates until its recording writes them (`b200`: `NVIDIA B200`, `sm_100`, its `sm_count` the vendor's 148); `warpline card` reads the cards that hold rates.

Shipped with rates: `h100-80gb-hbm3`, its rates measured by the probes at 48c7c5b at 8 locked SM clocks, 900 to 1980 MHz (under load
the card runs below its 1980 lock: a point's clock is the one its launch ran at), each row a list of points in each of its
situations, the measures and costs the 1980 lock's recording's; written from the stored sample
`@warpline//probes/record:h100` 20261208T061229Z-403109-1c7d62f9, which its `about` cites. Its issue rows are the cap
(`issue`: FFMA and LOP3 interleaved) and each class alone, one pipe's (`issue.float`, `issue.integer_address`,
`issue.select_compare`, `issue.shuffle`, `issue.shared_load`, `issue.shared_store`), their rates [the card's `issue`](../../cards/h100-80gb-hbm3.md#issue).
Two throttled warpgroup-MMA counts at the 1800 MHz lock are taken at the probe's clock and logged
([saturation](../probes/clocks.md#saturation)). The SM's own streams (shared memory, the tensor pipe, the issue) show equal
points a cycle at every clock; HBM rises with the SM clock to about 1.2 GHz and holds there ([the card's `hbm.read`](../../cards/h100-80gb-hbm3.md#hbmread)),
and the L2 rises with it to about 1.6-1.8 GHz ([`l2.own`](../../cards/h100-80gb-hbm3.md#l2own), [`l2.shared`](../../cards/h100-80gb-hbm3.md#l2shared)).
No floor test's run is under its floor at the clock it ran at ([the floor's tests](../floor/floor.md#the-floors-tests)).

<a id="the-cards-page"></a>

A CARD IS READ FOR A PERSON by `python -m warpline card` ([the command](../../guides/commands.md#the-common-card)), and each shipped
card's page, `docs/cards/<slug>.md` (the H100's [`h100-80gb-hbm3.md`](../../cards/h100-80gb-hbm3.md), the B200's
[`b200.md`](../../cards/b200.md)), is its markdown: the card's identity, each priced
row with its points, each cost and each measure under the KEY code and docs cite (a row's `Rate.label`, a cost's `Cost.label`, a
measure's `Measure.label`, ` on <N> SMs` where it was measured on fewer SMs than the table's), its value as the file holds it, its
unit and the meaning this schema states (none where it states none), nothing derived. A doc cites a card's number by its key and a
link to the page's section, never by copying the value: the page is a committed file the graph writes (`//docs/cards:<slug>`
fails while it is not, `bazel run //docs/cards:<slug>_update` writes it), and the docs' check pins every section a doc links, so
a changed card value fails the gate until each citing sentence is read again.

A FACT'S ONLY MEASURED SOURCE IS WARPLINE'S OWN PROBE RUN: each architecture's descriptor (`probes/sm90a.cu`) answers every
fact of the schema, measured by a primitive or not measurable there with why, and a fact it cannot measure yet is measured by
extending the probes (until then it is unmeasured, or the vendor's `documented_by`), never imported from another
repository's records.

<a id="the-rates"></a>

#### The rates

A RATES TABLE, `warpline-rates/2` (`warpline.facts.RATES_FORMAT`), is what the probes write on a card (an architecture's
descriptor's program, `probes/sm90a.cu`) and the form a card's `rates` takes, and a user's own table of their card: its
`device`, `sms`, `source` (`measured`, the card and the probe's commit; or `spec`, the sheet it was written from) and its
rows, a row a STREAM. FACTS ARE IN THEIR NATIVE UNITS, RECONCILED AT THE CLOCK: a table states no clock of its own (a
point states the clock it was measured at), and each rate is in its stream's SCOPE's unit: `sm` (shared memory, the tensor pipe, the issue: an SM's own, its work a cycle an SM) or
`device` (HBM and the L2: every SM's at once, its work a nanosecond, the row's SMs together); the floor reconciles them at the SM
clock it is asked at, a run's own. THE TENSOR ROWS' UNIT IS MMA WARP INSTRUCTIONS a cycle an SM, never a warpgroup's: a
warpgroup MMA's step is 4 of them (one of each of its warps), so the m64n64k16 row's 0.125 a cycle ([the card's `tensor`](../../cards/h100-80gb-hbm3.md#tensor)) is a step (65536 FMA) every 32
cycles, 2048 FMA a cycle an SM, the H100's dense bf16 peak (a count of warpgroup instructions, 0.03125, would be the same fact; the
row's 0.125 read as one is 4x the peak), and a usage of `s` steps is `4 s` of the unit (`tests/pricing/test_pricing.py` holds it). The streams are the schema's (the streams of `schema.json`'s rates), each with the
quantities of work it covers and its scope. A FACT THAT DEPENDS ON ITS SITUATION IS A LIST OF POINTS
([the floor's points by situation](../floor/floor.md#points-by-situation)): a row holds `points`, each a `rate` in its
SITUATION: the SM clock its launches actually ran at (`clock_ghz`, which a card under load may hold below its lock; absent
where the rate holds at every clock) and the stream's other situation keys it states (the schema's `situations`, a stream's
`situated_by`: a tensor row's `warpgroups`, the warpgroups of an SM issuing it at once, `chain`, whether each warp's
steps form a dependent chain, `a_registers`, whether its A operand comes from registers, and `a_tmem`, whether a `tcgen05` MMA's
comes from tensor memory); nothing else: no lock, count or runs. Its rate at a declared situation (read by the pricing primitive, `warpline.pricing.rate_at`; the facts hold the data and select nothing) is,
of each of its situations the declared one matches (a key a point does not state matches any value, a key not declared
any point), the faster of its two points nearest the clock (read at that clock in their native unit, the larger), and the
fastest of those, so a floor stays a lower bound; a situation no point matches is refused (a gap, never another's rate).
No model is fitted; a fact that does not move with the clock shows equal points, written as one rate of no clock. THE
SCHEMA STATES WHICH STREAMS THE SM CLOCK MOVES: a stream's `situated_by` names `clock` (the schema's `situations` declare it,
its type `clock`; a point states it as its `clock_ghz`, never by that key; `Stream.clocked`) where the clock moves its rate in
its native unit: HBM's and the L2's (their rate a nanosecond rose 35 to 94% across the H100's 900 to 1980 MHz locks), never the
SM's own (shared memory, the issue and every tensor situation stayed within 1%). A card recorded so (the B200's: [the
probes](../floor/floor.md#the-probes)) measures a clocked stream at every lock and every other row once, at its highest lock,
written as one rate of no clock. A row
states one of `rate` (one, every situation's and clock's) and `points`; a probe's table writes a row a situation (its
situation keys on the row, each with its own sweep), read as one row of their points. A `warpline-rates/1` table (every rate a cycle an SM at a `clock_ghz`) is read as its `/2`
equal. What a row means and how the floor prices with it is [the floor's](../floor/floor.md#the-rates-warpline-rates2).

A table also holds COSTS (`"costs"`, the schema's `costs`): one operation's measured cycles of the SM's clock, which a
model of a kernel prices its parts with and the floor reads as kinds of work (`reduce`, `shared_port`: [the work](../floor/floor.md#the-work-warpline-work1), [the pricing primitive](../floor/floor.md#the-pricing-primitive)). Each has its name and its key, each a text:

| cost | key | the cycles |
| --- | --- | --- |
| `shared.port` | `op` (`ld.global.cg`, `cp.async.cg`, `cp.async.ca`; the copy engine's `cp.async.bulk` and `cp.async.bulk.tensor.tile`) | the shared-memory port's a 128 bytes a load hitting the L2 takes from it: what 8 warps of `ldmatrix` beside the load's 8 lose, over the bytes it moves (the copy engine's: a lane of each of 8 warps copying batches of 4 KiB, two in flight) |
| `global.reduce` | `op` (`red.global.add.f32`, `red.global.add.v2.f32`, `red.global.add.v4.f32`: sm_100's), `rows` (`own`, `spread`) | an SM's a 128 bytes of fp32 reductions into global memory, every SM reducing, into lines of its CTA's own or lines every CTA shares |

    "costs": [{"cost": "shared.port", "op": "cp.async.cg", "cycles": 0.29}]

A cost or a measure THE SM CLOCK MOVES (its schema entry's `situated_by` names `clock`: `global.reduce`, `hbm.scatter`,
`l2.atomic`, `bulk.rows`, and `handoff` at the ops its `clocked_where` names, the L2's copies) is recorded at every lock, and a
card states it as its POINTS in place of its one value, each the SM clock its taken launch ran at and its value there
(`Cost.points`, `Measure.points`, in the order of their clocks; `Cost.cycles` the least, `Measure.rate` the most); a cost's
row (`Cost.row`) is a point a clock, priced at the clock the floor is asked at as any row of points. A card written from
recordings that kept no clock of it (the H100's) states its one value:

    "costs": [{"cost": "global.reduce", "op": "red.global.add.f32", "rows": "own", "points": [{"clock_ghz": 0.9, "cycles": 6.1}, {"clock_ghz": 1.95, "cycles": 12.4}]}]

A table also holds MEASURES (`"measures"`, the schema's `measures`): facts a floor does not price (yet), each one rate in a placement, keyed as the schema says, on the `sms` it was measured on, in its unit; a card keeps a measure's key, its `sms`, its `rate` and the optional values the schema allows beside it. They are what a decision between designs reads (a measure that decides one is priced by a stream or cost of its own once it is a ruled form); `Rates.measure(name, *key, sms=)` reads one.

| measure | key | the rate |
| --- | --- | --- |
| `hbm.scatter` | `read_bytes` (16, 32, 64), `grain` (the L2 fetch granularity, 32, 64, 128) | the read bytes a nanosecond of independent reads at random addresses of a footprint of 20 L2s at least, new each launch, every SM at once; `dram_bytes_per_read`, where the profiler's DRAM counter was read, the DRAM bytes a read moved |
| `l2.atomic` | `op` (`atom.global.add.u32`, `red.global.add.u32`), `lanes` (1, 32), `counters` | the atomic operations (a lane's) a nanosecond of the `sms` SMs contending, over `counters` counters in lines of their own |
| `issue.kind` | `op` (a SASS opcode: `IADD3`, `LOP3`, `SHF`, `IMAD`, `IMAD.WIDE`, `ISETP+SEL`, `POPC`, `FLO`, `BREV`, `SHFL`, `VOTE`, `REDUX`, `LDS`, `STS`, `IMAD+LOP3`; `I2FP.F32.S32`, `I2F.S64`, `I2F.U64`, the integer-to-float conversions, no class row; the solve's float kinds, no class row: `FMNMX`, `FMNMX3`, `FADD`, `FMUL`, `MUFU.EX2`, `MUFU.LG2`, `FMNMX+FFMA`, `MUFU.EX2+4FFMA`, `FSETP+VOTE`, `LOP3.P+VOTE`, `HFMA2`, `HMNMX2`, `HADD2+HFMA2`, `HMUL2+HFMA2` (the packed add and multiply as the assembler compiles them: every second one an HFMA2), `HFMA2+FFMA`, `2HFMA2+FFMA` (swept to their chains' limit), `F2FP.F16.F32.PACK_AB`, `HADD2.F32`; the slow class together, `2FMNMX+FSETP+VOTE+4FFMA` and `2FMNMX+FSETP+VOTE+2LOP3+6FFMA`) | one kind alone, 16 warps a CTA an SM: every warp instruction of its loop a cycle an SM (a class's `issue.<class>` row is its fastest kind's) |
| `issue.placed` | `op`, `warps`, `subcores`, `chains` | a kind on `warps` warps of a CTA on `subcores` sub-cores, `chains` independent chains a thread: its steps a cycle an SM (at one warp and one chain, 1 / rate is its dependent latency in cycles; `FFMA` and `FMNMX+FFMA` at 4, 8 and 12 warps on all four sub-cores, the float pipe's rate from one group of warps or two; the slow class's mixes at 8 warps on 4 sub-cores, 4 chains, the solver group's) |
| `issue.beside` | `beside`, `subcore` (`same`, `other`), `age` (`oldest`, `youngest`) | one warp's LOP3 a cycle beside `beside` busy warps, on its sub-core or the others, it the oldest or youngest of its sub-core's |
| `branch.taken` | `form` (`none`, `uniform`, `bssy`), `every`, `warps` | every instruction a loop of LOP3 runs a cycle an SM with a taken branch every `every` steps |
| `tmem.access` | `op` (`tcgen05.st`, `tcgen05.ld`, `tcgen05.cp`), `shape` (`32x32b`; the copy's `128x256b`), `columns`, `warps` | tensor memory's stores (8 a warp in flight, one wait) or loads (one at a time a warp, each address reading the sum of the one before: a dependent round trip, a latency's rate) alone, `columns` 32-bit columns a lane an instruction, on `warps` warps: the bytes a cycle an SM (`tcgen05.cp`: the copy of a 4 KiB shared tile into 8 columns of 128 lanes, one elected lane of one warp, 8 copies a trip and one commit waited) |
| `bulk.rows` | `op` (`gather4`, `scatter4`), `row_bytes` | the copy engine's four-row copies of a 2D tensor (`tile::gather4` into shared memory, `tile::scatter4` out of it), every SM issuing them: the rows' bytes a nanosecond |
| `handoff` | `op`, `warps`, `batch` | a hand-off kind's operations a cycle an SM (`mbarrier.arrive`, `mbarrier.test_wait`, `mbarrier.try_wait`, `fence.acq_rel.cta`, `cp.async.cg.16`, `cp.async.landed`, `cp.async.bulk.128`; `cp.async.bulk.tensor.tile.2048` and `.8192`, the tile-mode tensor-map copy of a box of 2 or 8 KiB, `batch` boxes a trip), `batch` a warp a trip |

    "measures": [{"measure": "hbm.scatter", "read_bytes": 16, "grain": 32, "sms": 132, "rate": 900.0, "dram_bytes_per_read": 32.0}]

Every row and cost of a table is its probe run's (or, for a `spec` table, the sheet's): a table holds no number another
program measured. THE CARD RECORDS FACTS ONLY: a row is its stream and key, its `sms` and its `rate` (a fact whose points
are one rate) or its `points`; a cost its name, key and `cycles`; and one provenance line, the table's `source` (the probe's
commit) and `about`. How a fact was measured stays in the probe and its recordings (`rates.json`, [the probes](../floor/floor.md#the-probes)):
each row's `runs`, its `sweep` of the work in flight, the lock asked, the probe's words and its checks' comparisons; the
card's writer judges them (the count taken, `plateau`, whether it is `valid`: every check held, no wait gave up, its sweep
reached a plateau) and refuses each invalid output, naming it, and writes the card from the rest. A reader of the rates reads none of them, and a hand-written table need not state them:

    {"stream": "tensor", "shape": "m64n8k16", "dtype": "bf16.f32", "sms": 132, "points": [
      {"warpgroups": 4, "chain": false, "clock_ghz": 1.02, "rate": 0.66}, {"warpgroups": 4, "chain": false, "clock_ghz": 1.87, "rate": 0.665}, ...,
      {"warpgroups": 1, "chain": true, "rate": 0.2222}]}
    {"stream": "hbm.read", "sms": 132, "rate": 3228.0}

The probe's own table (`warpline-observations/1`, its observations, which the card's writer judges into this form) carries,
beside its rows and costs, the facts the card states of itself (`"facts"`: a name to
`{"value", "measured_by"}`), which the recording writes into the card's facts and not into its `rates`.

### Reading them

```python
from warpline import facts

facts.architecture("sm_90a")["smem_per_sm"]        # 233472: a fact's value; a feature suffix names its architecture
facts.architecture("sm_80").get("warpgroup_warps")  # None: an optional fact not stated ([] refuses it)
h100 = facts.card("h100-80gb-hbm3")                 # by slug, or by the device's name
h100["sm_count"], h100["warp_size"]                 # the card's own fact, its architecture's
facts.rates_of("h100-80gb-hbm3")                    # a shipped card's rates; or a file: a rates table, or a card's file
facts.rates_of("h100-80gb-hbm3").row("hbm.read").rate                         # a stream's row on the table's SMs
pricing.rate_at(rates, rates.row("tensor", "m64n8k16", "bf16.f32"), 1.8, {"warpgroups": 1, "chain": True})  # at a situation (warpline.pricing, rates = facts.rates_of("h100-80gb-hbm3"))
facts.rates_of("card.rates.json").cost("shared.port", "cp.async.cg")          # a cost by its name and key, where a table states it
facts.common("regs_per_thread")                     # 255: a fact every shipped architecture states alike
```

`warpline.facts.SCHEMA` is the schema read (each kind's facts with unit and doc, the provenances, the streams, the costs); `load(text)`
reads an architecture's or a card's file, `load_rates(text)` a rates table, each validated, a refusal `FactsError` naming what
is wrong. `architectures()` and `cards()` list the shipped files by name. The floor's `--rates` is `facts.rates_of`.

### Adding hardware

An architecture is a file under `architectures/` stating every required fact with its provenance, and a descriptor under
`probes/` (`probes/<arch>.cu`) answering every fact for it; a card is a file under `cards/` naming its architecture, stating
its facts, and holding its rates once its recording has measured them (a recording target under `probes/record/`). The checker reads
the architecture's compiled code by its INSTRUCTION TABLE, one module under `warpline/checker/isa/`
([the model](../checker/model.md#the-opcode-table)). A fact the
schema lacks is added to `schema.json` first (its name, unit and doc, `optional` where some hardware has no such part), in a
change that adds it to every file that must state it, to the probes' facts list (`probes/common/facts.cuh`, which
`//tests:test_probes` holds to the schema) and to every descriptor's answers; a change that breaks a reader is `warpline-facts/2`.
`tests/test_facts.py` (`//tests:test_facts`, in the gate) reads every shipped file against the schema and holds that the module
imports nothing of warpline.

## Why

Blake (2026-11-29): "if we want warpline to expose shared, standard hardware facts other can use, thats fine, it should be done in a correct, generic way that is decoupled from its existing moduels that they, and generic consumers just use. then its fine for us to use those in our descriptor system".

Blake (2026-11-30): "i thought we would ahve like warpline expose standard ways to measure specific facts about hardware, and then warpline would record thos ein its existing hardware facts sytem".

Blake (2026-12-09), on a `warpline card` command plus a generated page replacing hand-quoted numbers: "ok".

Blake (2026-12-13), on a recording that runs the whole suite at every lock: "I thought we would only vary facts by the
environment that actually impact them" / "Yes, we should fix it before wasting money"; and on a guard re-measuring a flat row at
a second lock: "And I don't want that periodic thing".
