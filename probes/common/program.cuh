// probes/common/program.cuh -- THE PROBE PROGRAM an architecture's descriptor is (docs/specs/floor/floor.md#the-probes): `run<D>` checks
// the descriptor `D` answers every fact of the list (`unanswered`, at compile time: `Unanswered`), then on the card measures each fact in
// the descriptor's order by its primitives, and writes the card's table, `warpline-observations/1` (`write_table`): every row,
// cost and measure with its observations (its runs, their clocks, its checks' comparisons, the waits that gave up, what the
// probe's control did), and the facts the card states of itself (`facts`, each with what measured it). It judges nothing: the
// card's writer does (probes/record/record_card.py).
//
//   <arch>.bin rates.json COMMIT                 # every fact; exits 0 once the table is written, whatever it observed
//   <arch>.bin rates.json COMMIT --facts=A,B,...  # the facts named alone (a card's recording at a lock below its highest: the
//                                                 # facts the SM clock moves, docs/specs/floor/floor.md#the-probes)
//   <arch>.bin rates.json COMMIT --facts=A --from-measure=K   # one fact from its measure K (0 its first): the writer's run
//                                                 # past a measure a process died in (record_card.py's `probe_table`)
//
// THE TABLE IS WRITTEN AFTER EVERY MEASURE (`write_table`): the facts finished (`measured`) and, inside a fact, the measures of it
// done (`partial`: the fact and the index of the measure it is on), so a process that dies loses the measure it died in, never
// the fact's measures before it; each fact's start is a line `fact NAME` on the standard error, which the writer's run reads to
// bound a fact's time.
//
// COMMIT is the probe's: the warpline commit this program was built from (a consumer's pin of warpline), written as the
// table's `source` with the card's name (`{"kind": "measured", "card": ..., "probe": COMMIT}`, docs/specs/floor/floor.md#the-rates).
#pragma once
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

#include "atomic.cuh"
#include "attribute.cuh"
#include "bulkrows.cuh"
#include "core.cuh"
#include "descriptor.cuh"
#include "handoff.cuh"
#include "instruction.cuh"
#include "kinds.cuh"
#include "port.cuh"
#include "reduce.cuh"
#include "scatter.cuh"
#include "shared.cuh"
#include "stream.cuh"
#include "tcgen05.cuh"
#include "wgmma.cuh"

namespace probes {

//: a descriptor's program: its file, and the compute capability whose cards it runs on (`minor` -1: any of the major)
struct Program {
  std::string_view file;
  int major, minor;
};

//: THE DESCRIPTOR'S REFUSAL: instantiated at `unanswered(D)`, so the compiler's message names the fact by its index
//: (`Unanswered<16>`: kFacts[16], "hbm.read"; past kFactCount, the answer kFactCount less that names no fact of the list)
template <int Fact>
struct Unanswered {
  static_assert(Fact < 0, "the descriptor leaves a fact of the facts list (probes/common/facts.cuh) unanswered or answers it "
                          "twice, or answers a fact the list does not hold: Unanswered<I> names it");
  static constexpr bool none = true;
};

//: a list of numbers, as a JSON list's items
inline std::string runs_text(const std::vector<double>& runs) {
  std::string out;
  char b[40];
  for (double x : runs) {
    std::snprintf(b, sizeof b, "%.9g", x);
    out += (out.empty() ? "" : ", ") + std::string(b);
  }
  return out;
}

//: THE TABLE'S FORMAT: a probe's observations, which the card's writer judges (probes/record/record_card.py's `judged`)
constexpr const char* kTableFormat = "warpline-observations/1";

//: A RESULT'S OBSERVATIONS as JSON members (`Observed`): its checks' (each what it compared, how many, how many differed), the
//: waits that gave up, what the probe's own control did (`stopped`, `retried`, `extended`), the resource a sweep's largest
//: count is the limit of (`limit`), `one_count` for a result of one count by design, the sweeps measured before the last
//: (`earlier`, a retried sweep's), and every count (`sweep`: its count, every
//: run, the clock each run's cycle counter read (`run_clocks`, GHz), the SMs and NVML's SM clock while its launches ran
//: (`nvml_sm_ghz`)); a result measured outside a sweep is its one count (`in_flight` 0)
template <class R>
std::string observed_text(const R& r) {
  std::string checks;
  for (const Checked& c : r.checks)
    checks += (checks.empty() ? "" : ", ") + std::string("{\"what\": ") + json_text(c.what) + ", \"checked\": " +
              std::to_string(c.checked) + ", \"wrong\": " + std::to_string(c.wrong) + "}";
  std::vector<Point> sweep = r.sweep;
  const bool one = r.one_count || sweep.empty();
  if (sweep.empty()) sweep.push_back(Point{0, 0, 0, r.runs, r.sms, r.nvml_mhz, r.run_clocks});
  const auto points_text = [](const std::vector<Point>& sweep) {
  std::string points;
  for (const Point& p : sweep) {
    std::string point = "{\"in_flight\": " + std::to_string(p.in_flight) + ", \"runs\": [" + runs_text(p.runs) + "]";
    if (!p.run_clocks.empty() && p.run_clocks.size() == p.runs.size()) point += ", \"run_clocks\": [" + runs_text(p.run_clocks) + "]";
    if (p.sms > 0) point += ", \"sms\": " + std::to_string(p.sms);
    if (p.nvml_mhz > 0) {
      char b[60];
      std::snprintf(b, sizeof b, ", \"nvml_sm_ghz\": %.4f", p.nvml_mhz / 1000.0);
      point += b;
    }
    points += (points.empty() ? "" : ",\n    ") + point + "}";
  }
  return points;
  };
  std::string earlier;
  for (const std::vector<Point>& e : r.earlier) earlier += (earlier.empty() ? "[" : ", [") + points_text(e) + "]";
  const std::string points = points_text(sweep);
  return " \"checks\": [" + checks + "], \"waits_gave_up\": " + std::to_string(r.waits_gave_up) +
         (r.stopped ? ", \"stopped\": true" : "") + (r.retried ? ", \"retried\": " + std::to_string(r.retried) : "") +
         (r.extended ? ", \"extended\": " + std::to_string(r.extended) : "") +
         (earlier.empty() ? "" : ",\n   \"earlier\": [" + earlier + "]") +
         (r.limit.empty() ? "" : ", \"limit\": " + json_text(r.limit)) + (one ? ", \"one_count\": true" : "") +
         ",\n   \"sweep\": [" + points + "],";
}

//: THE TABLE a run writes at `path` (`kTableFormat`): every row, cost and measure with its observations (`observed_text`), and
//: the facts the card states of itself, the facts whose primitives all ran (`measured`, in their order), and where the run is
//: inside a fact the measures of it done (`partial`: `{"fact", "next"}`, its measures before `next` in the table): a run written
//: after each measure, so a process that dies leaves the table of every measure before the one it died in. Written whole beside
//: `path` and renamed over it (a death mid-write leaves the last table). 0 where it is written (whatever it observed: the writer
//: judges), 2 where it cannot be. Needs no card: a test writes a table of its own
inline int write_table(const char* path, const Device& d, const std::string& commit, const std::string& file,
                       const std::vector<std::string>& measured = {}, std::string_view partial = {}, int next = 0) {
  const std::string part = std::string(path) + ".part";
  FILE* f = std::fopen(part.c_str(), "w");
  if (!f) {
    std::fprintf(stderr, "rates: cannot write the table %s\n", path);
    return 2;
  }
  std::fprintf(f, "{\"format\": \"%s\", \"device\": %s, \"sms\": %d,\n \"source\": {\"kind\": \"measured\", \"card\": %s, \"probe\": %s},\n \"about\": %s,\n \"rows\": [",
               kTableFormat, json_text(d.name).c_str(), d.sms, json_text(d.name).c_str(), json_text(commit).c_str(),
               json_text(file + ": each result's observations: every run of every count of the work in flight it was "
                                "measured at (each run a rate in its stream's canonical unit at the cycle counter's own clock, "
                                "an SM's own a cycle an SM, the device's a nanosecond, its SMs at once; a cost's cycles), the "
                                "clock each run's counter read, NVML's SM clock while the count's launches ran, " +
                         std::to_string(kRepeats) +
                         " launches a count after a warm-up, a CTA an SM; its checks' comparisons against the host; the "
                         "waits that gave up; what the probe's own control did. The card's writer judges them").c_str());
  bool first = true;
  for (const Row& r : d.rows) {
    std::fprintf(f, "%s\n  {\"stream\": \"%s\"%s, \"sms\": %d,%s\n   \"probe\": %s}", first ? "" : ",", r.stream.c_str(),
                 r.extra.c_str(), r.sms, observed_text(r).c_str(), json_text(r.probe).c_str());
    first = false;
  }
  std::fprintf(f, "]");
  first = true;
  for (const Cost& c : d.costs) {
    std::fprintf(f, "%s\n  {\"cost\": \"%s\"%s,%s\n   \"probe\": %s}", first ? ",\n \"costs\": [" : ",", c.name.c_str(),
                 c.extra.c_str(), observed_text(c).c_str(), json_text(c.probe).c_str());
    first = false;
  }
  std::fprintf(f, "%s", first ? "" : "]");
  first = true;
  for (const Row& r : d.measures) {
    std::fprintf(f, "%s\n  {\"measure\": \"%s\"%s, \"sms\": %d,%s\n   \"probe\": %s}", first ? ",\n \"measures\": [" : ",",
                 r.stream.c_str(), r.extra.c_str(), r.sms, observed_text(r).c_str(), json_text(r.probe).c_str());
    first = false;
  }
  std::fprintf(f, "%s", first ? "" : "]");
  first = true;
  for (const Fact& x : d.facts) {
    std::fprintf(f, "%s\n  %s: {\"value\": %lld, \"measured_by\": %s}", first ? ",\n \"facts\": {" : ",",
                 json_text(x.name).c_str(), x.value, json_text(x.measured_by).c_str());
    first = false;
  }
  std::fprintf(f, "%s", first ? "" : "}");
  std::string done;
  for (const std::string& m : measured) done += (done.empty() ? "" : ", ") + json_text(m);
  std::fprintf(f, ",\n \"measured\": [%s]", done.c_str());
  if (!partial.empty())
    std::fprintf(f, ",\n \"partial\": {\"fact\": %s, \"next\": %d}", json_text(std::string(partial)).c_str(), next);
  std::fprintf(f, "}\n");
  if (std::fclose(f) != 0 || std::rename(part.c_str(), path) != 0) {
    std::fprintf(stderr, "rates: cannot write the table %s\n", path);
    return 2;
  }
  std::printf("wrote %s: %zu rows, %zu costs, %zu measures, %zu facts\n", path, d.rows.size(), d.costs.size(), d.measures.size(), d.facts.size());
  return 0;
}

template <const auto& D>
int run(int argc, char** argv, Program program) {
  static_assert(Unanswered<unanswered(D)>::none);
  std::string only;
  int from = 0;
  bool usage = argc < 3 || !argv[2][0];
  for (int i = 3; i < argc && !usage; ++i) {
    if (std::strncmp(argv[i], "--facts=", 8) == 0) only = argv[i] + 8;
    else if (std::strncmp(argv[i], "--from-measure=", 15) == 0) from = std::atoi(argv[i] + 15);
    else usage = true;
  }
  //: a run from a measure is one fact's
  usage = usage || from < 0 || (from > 0 && (only.empty() || only.find(',') != std::string::npos));
  if (usage) {
    std::fprintf(stderr, "usage: %s OUT.json COMMIT [--facts=A,B,...] [--facts=A --from-measure=K] (COMMIT the warpline commit this "
                         "probe was built from)\n", argv[0]);
    return 2;
  }
  //: whether a fact is measured: every fact, or the ones `--facts=` names
  const auto chosen = [&](std::string_view fact) {
    if (only.empty()) return true;
    const std::string list = "," + only + ",";
    return list.find("," + std::string(fact) + ",") != std::string::npos;
  };
  const std::string commit = argv[2], file(program.file);
  Device d;
  CK(cudaGetDeviceProperties(&d.prop, 0));
  if (d.prop.major != program.major || (program.minor >= 0 && d.prop.minor != program.minor)) {
    std::fprintf(stderr, "%s measures cards of compute capability %d.%s; this card is %d.%d\n", file.c_str(), program.major,
                 program.minor >= 0 ? std::to_string(program.minor).c_str() : "x", d.prop.major, d.prop.minor);
    return 2;
  }
  CK(cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, 0));
  CK(cudaDeviceGetAttribute(&d.l2, cudaDevAttrL2CacheSize, 0));
  d.name = d.prop.name;
  d.measured_by = file + " at " + commit;
  const int S = d.sms;
  CK(cudaMalloc(&d.spans, S * sizeof(Span)));
  CK(cudaMalloc(&d.src, kUnits * 16));
  CK(cudaMalloc(&d.dst, kUnits * 16));
  CK(cudaMalloc(&d.sums, S * kThreads * 4));
  CK(cudaMalloc(&d.outf, S * kThreads * kOutFloats * 4));
  CK(cudaMalloc(&d.outi, S * kThreads * 16 * 4));
  fill<<<S * 4, 256>>>(d.src, kUnits);
  CK(cudaDeviceSynchronize());

  //: THE PROFILER'S RUN (`WARPLINE_PROBE_COUNTERS=1`, scatter.cuh): only the scattered reads, one launch a (read size, grain), no table
  if (counters_mode()) {
    for (const Answer& a : D)
      if (a.fact == "hbm.scatter")
        for (int i = 0; i < a.count; ++i) a.by[i].run(d, a.fact, a.by[i]);
    return 0;
  }
  //: the table written after each measure (`measured`, the facts done; `partial`, the measures of the fact under way): a
  //: process that dies leaves every measure before the one it died in
  std::vector<std::string> measured;
  for (const Answer& a : D) {
    if (!chosen(a.fact)) continue;
    if (!a.count)
      std::printf("not measurable here: %.*s: %.*s\n", static_cast<int>(a.fact.size()), a.fact.data(),
                  static_cast<int>(a.why.size()), a.why.data());
    std::fprintf(stderr, "fact %.*s\n", static_cast<int>(a.fact.size()), a.fact.data());
    std::fflush(stderr);
    for (int i = from; i < a.count; ++i) {
      a.by[i].run(d, a.fact, a.by[i]);
      if (i + 1 < a.count)
        if (const int status = write_table(argv[1], d, commit, file, measured, a.fact, i + 1)) return status;
    }
    measured.emplace_back(a.fact);
    if (const int status = write_table(argv[1], d, commit, file, measured)) return status;
  }
  return write_table(argv[1], d, commit, file, measured);
}

}  // namespace probes
