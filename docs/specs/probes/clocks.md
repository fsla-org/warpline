---
id: probes/clocks
spec: A probe's clock reading is held to the card's own reported SM clock, recorded beside it for each count, so a light load's clock is judged by a reading the probe did not make itself.
applies-to:
  - "probes/common/nvml.cuh"
  - "probes/common/core.cuh"
  - "probes/common/program.cuh"
  - "probes/record/record_card.py"
---
## What

### The probe's clock and the card's

A probe's launch reads its own clock: a CTA's `clock64()` over its `globaltimer` (ns) across the span, the SM's cycle counter
against wall time ([the probes](../floor/floor.md#the-probes)). The probe writes each run's (`run_clocks`), and the card's
writer settles from them each sweep count's `clock_ghz`, the clock a point is taken at (`judged`).

<a id="light-load"></a>

### The clock reading of a light load

The probe's clock is sound where the load keeps the SM busy (HBM, shared, issue, the tensor loop at 4 or more accumulators
read the lock, or the throttle under the power cap), and short by 0.55 for the `mma.sync` loop at 2 accumulators, the
H100's, whose launch read 0.84 a cycle at 0.53 to 0.56 of its lock at every one of 8 locks. Either the SM ran below its
lock (a real slowdown) or the cycle counter undercounts while its warps wait on the MMA chain; a point never takes a clock
from such a count, and the question is SETTLED ON THE H100 (Blake, 2026-12-02: "record the card's own reported SM clock
during a light probe beside the probe's reading"):

- THE RECORDING RECORDS THE CARD'S OWN REPORTED SM CLOCK beside the probe's, for every count of every sweep at every lock:
  NVML's SM clock (`nvmlDeviceGetClockInfo`, `NVML_CLOCK_SM`) sampled about every millisecond while the count's timed
  launches run (`probes/common/nvml.cuh`, opened by `dlopen`, so a program builds and runs where NVML is absent: it writes
  no reading), its mean written as the count's `nvml_sm_ghz` beside `clock_ghz`. The writer (`probes/record/record_card.py`,
  `clock_evidence`) writes each count's two clocks, their ratio, whether they agree within 5% (`CLOCK_TOLERANCE`) and whether
  a point is taken from it, to `probes/record/clocks/<card>.json`.
- AGREEMENT KEEPS THE POINTS, DISAGREEMENT FIXES THE PROBE'S CLOCK MEASUREMENT, where the count does not saturate its pipe. A
  count a point is taken from whose probe clock disagrees with the card's own, and which does not saturate, refuses the
  recording (`clock_disagreements`: a point at a clock the card did not run at); an SM's own stream's alone, a device
  stream's count taking the card's clock ([device streams](#device-streams)). A light count not taken, whose probe clock
  was 0.55 of the card's: the card ran at its lock and the counter undercounted (settled above). A SATURATED count's
  disagreement is the card's reading lagging a throttle, and is logged ([saturation](#saturation)).

SETTLED (the 2026-12-02 recordings, `record_card --report`): at every one of the 8 locks the `mma.sync` count of 2
accumulators read 0.56 to 0.58 of NVML's clock while NVML read the lock (0.9 at 900, 1.5 at 1500): THE CARD RAN AT ITS LOCK AND THE
CYCLE COUNTER UNDERCOUNTED. The counter's reading of a light load is the fault, and the card's writer settles it (`_settled`,
`probes/record/record_card.py`; the probe records both readings and judges neither): a count whose runs' counter clocks
(`run_clocks`) average below `UNDERCOUNT` (0.8) of NVML's takes NVML's clock, each run's rate a cycle the work a nanosecond
over NVML's clock (the work a nanosecond was always sound), and the counter's own reading is written beside it
(`counter_ghz`). A recording of a probe before this (the H100's) settled it in the probe, and is read as it is. A heavy launch under a power cap reads within a few percent of NVML (the 1980 MHz lock's m64n64k16 counts, 0.95
and 1.06) and keeps its own. Where NVML is absent the counter's reading stands.

<a id="device-streams"></a>

### A device stream's clock is the card's

A DEVICE STREAM (HBM's and the L2's, and the copy engine's rows from HBM, `bulk.rows`: `record_card._device`) runs the work a
nanosecond, every SM at once: no SM's cycle counter times it, and the clock is only where its point sits. Under its memory-bound
load the SM's counter reads short of the card's clock: the B200's 2026-12-14 recordings' `l2.own` and `l2.shared` counts read 0.87
to 0.99 of NVML's at every one of 8 locks, 141 of their 200 beyond 5%, while NVML read the lock (0.9 GHz at 900 MHz, 1.845 at
1950, its throttle): the counter's under-count of a light load ([above](#light-load)). So a device stream's count TAKES THE CARD'S OWN CLOCK
where its best run's counter clock disagrees with NVML's beyond `CLOCK_TOLERANCE`: the writer (`_settled`) writes NVML's as its
`clock_ghz` and the counter's mean beside it (`counter_ghz`), its rate (a nanosecond's) unchanged, and the count agrees
(`clock_evidence`). The agreement check stays for the SM's own streams, where a disagreement that does not saturate still
refuses.

<a id="saturation"></a>

### Saturation: a saturated pipe is itself a clock

A measurement that SATURATES its pipe keeps the probe's own clock, and its disagreement with the card's reported clock is
LOGGED as throttled, never a refusal; a measurement that does not saturate cannot give the clock, so there the card's
reported clock stays the cross-check and a disagreement refuses, as above (Blake, 2026-12-08). A count saturates
(`record_card.clock_evidence`'s `saturated`) where its counter did not undercount (no `counter_ghz`: the writer kept its
own reading) and its rate a cycle at the probe's clock (`per_cycle`) is within `SATURATION` (0.01, the probes' `kPlateau`) of its
row's PLATEAU (`_plateaus`: the most any count of that row and situation did a cycle, at any lock of the recording, of the counts
whose two clocks agree and that did not undercount); an SM's own stream's alone (a device stream's rate a cycle moves with the
clock, so it gives none). A taken count that saturates and disagrees is taken at the probe's clock and written into
`probes/record/clocks/<card>.json` under `throttled`, both readings and its rate against the plateau (`clock_throttled`); `--report`
says which counts the writer would refuse and which it logs.

The evidence (the H100's four stored recordings, 2026-12-02 and 2026-12-08): every disagreement a point was taken from is an
`m64n64k16 bf16.f32` warpgroup MMA with A from shared memory, the heaviest power, at the 1800 and 1980 MHz locks, where the card
throttles to 1.70-1.83 GHz under it, both ways (probe/NVML 0.93-0.95 and 1.05-1.06), a different count each time. At the probe's
clock every count of those rows reads 0.1246-0.1250 warp instructions a cycle, the pipe's step (a step of 4 warp instructions
every 32 cycles); at NVML's, the taken ones would read 0.1318-0.1327, above what the pipe can issue. NVML's reading is a mean
sampled about every millisecond over a count's launches and the gaps between them, so it lags a throttle that moves within a
launch.

## Why

Blake (2026-12-02): "record the card's own reported SM clock during a light probe beside the probe's reading".

Blake (2026-12-14), for the memory-side points: "the card's clock".

Blake (2026-12-08): "isnt it just about saturation? if you arent saturating the instruction pipe, then your instructions per second
wont actually match the clock. once you do, then it can".
