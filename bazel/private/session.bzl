"""THE SESSION AND THE OVERLAP in the graph (docs/guides/run-layer.md#a-session).

`warpline_session`: ONE build of a kernel run under ONE setting of the instruments, its call `reps` times back to back, as a
device action of its own -- fsla-devtools' instrument over the build's timing entry (`entry`), its reps run by fsla-devtools'
harness (`fsla_devtools.timing.reps`: set up, warmed, each rep's reset, prepare and L2 flush where asked, the reps inside the
profiler's region) under `warpline session`. It is routed by its own needs (`gpu_counters` only where it profiles, the clock
lock where it states a level), cached on its own inputs, and its kept directory is the session's (`<name>.dir`: the run, its run
manifest, `session.json` with the conditions it ran under). A workspace that calls it has fsla-devtools' environment (`venv`);
the pinned profiler (`ncu`, its files) where it profiles is warpline's own (`PROFILER`, its repository's `@nsight_compute`), which
resolves from warpline's repository in any workspace, a workspace passing its own `ncu` to run another. With `rates` (a card's
facts file, of any repository: staged into the session's own package, `staged_file`) its run manifest holds THE RUN'S FLOOR
(docs/specs/floor/floor.md#the-runs-floor): what the launch executed, priced at the card's best rates, `unit` the unit of work
its instructions are counted a.

A session names THE KERNEL (`kernel`: one name for every build of it an overlap composes, whatever instruments are compiled into
each) apart from THIS BUILD (`place`: its name as the profiler prints it, its run manifest's place): builds of one kernel that
differ in how they are instrumented -- a stamp level that is a template argument -- are one `kernel` at different places. Its
BINARY, whose sha256 every file it writes records, is the entry's own compiled module (`warpline.session.entry_binary`: the one
the entry binds its worker to load from inside its bundle), found by its tool, never named by the caller.

`warpline_overlap`: sessions of one kernel (one `kernel`) and one build (one binary, its arms the sessions) composed into one
view, a CPU action (`warpline overlap`): the variant set built from them and merged by the recorder, every session's conditions
beside it.
"""

load("@fsla_devtools//bazel:defs.bzl", "instrument")
load(":listing.bzl", "warpline_listing")

#: THE PINNED PROFILER a profiled session runs, by labels of warpline's own repository (`Label`, so they resolve from it in any consumer's
#: graph): the `ncu` binary and the release whole (its sections, libraries and report tools beside it)
PROFILER = [
    Label("@nsight_compute//:ncu"),
    Label("@nsight_compute//:profiler"),
]

#: warpline's own files a session's tool imports in the instrument's tree
_WARPLINE_FILES = [
    Label("//:checker"),
    Label("//:facts"),
    Label("//:facts_files"),
    Label("//:recorder"),
    Label("//:shared"),
    Label("//:warpline/_pricing.so"),
]

def warpline_session(name, kernel, place, entry, venv, needs, reps = 1, plain = False, stamps = False, profile = [],
                     library = None, toolkit = None, sources = [], launch = None, flush = False, warmup = 3, clock_mhz = None,
                     timeout_s = 1800, affinity = None, cell = None, ncu = None, rates = None, unit = None, data = [], **kwargs):
    """A session of the build `entry` (an fsla-devtools timing entry), the kernel `kernel` at `place`, runs: `stamps` and
    `profile` (the specs `warpline run --profile` takes) its instruments, `plain` the build the overlap's others promise to be,
    `flush` an L2 flush before each rep (a session outside the profiler; the profiler flushes its own), `library` (a label: the
    built library the entry runs) the profile's samples grouped into the kernel's regions by the library's line listing, which
    the session makes (`<name>.listing`, `warpline_listing` with the workspace's `toolkit`), the regions the `@region` markers
    of its `sources` (labels: the files the listing names, read at their paths in the tree). `needs`, `clock_mhz`, `timeout_s`
    and `affinity` route it (fsla-devtools' `device_routing`); `ncu` the profiler's targets where it profiles, by default
    warpline's own pinned one (`PROFILER`). `rates` (a label of any repository: the facts file of the card the session runs on,
    `@warpline//:warpline/facts/cards/<slug>.json` for a shipped card, with `profile`; staged into this package as
    `<name>.rates`, so its argument names the file where the session's tree holds it) writes the run's floor into its run
    manifest, the profile collecting what it reads; `unit` (`"window=64"`: a name and how many the launch holds, with `rates`)
    counts its instructions a unit."""
    if not stamps and not profile:
        fail("%s: a session takes an instrument (`stamps`, `profile`)" % name)
    if (library != None and not profile) or (sources and library == None) or ((library == None) != (toolkit == None)):
        fail("%s: `library` groups a profile's samples into the kernel's regions: it is given with `profile` and `toolkit`, " % name +
             "and `sources` with it")
    lines = None
    if library != None:
        lines = ":%s.listing" % name
        warpline_listing(name = name + ".listing", library = library, toolkit = toolkit, tags = kwargs.get("tags", []))
    ncu = PROFILER if ncu == None else ncu
    if (rates != None and not profile) or (unit != None and rates == None):
        fail("%s: `rates` prices the run's floor from its profile: it is given with `profile`, and `unit` with it" % name)
    args = ["--kernel", kernel, "--place", place, "--name", name, "--reps", str(reps), "--warmup", str(warmup),
            "--entry", "$(entry)"]
    args += ["--plain"] if plain else []
    args += ["--stamps"] if stamps else []
    args += ["--flush"] if flush else []
    for spec in profile:
        args += ["--profile", spec]
    if lines != None:
        args += ["--lines", "$(rootpath %s)" % lines, "--source-root", "."]
    if launch != None:
        args += ["--launch", str(launch)]
    if clock_mhz != None:
        args += ["--clock-mhz", str(clock_mhz)]
    if cell != None:
        args += ["--cell", cell]
    if rates != None:
        #: THE CARD'S FILE STAGED HERE: the instrument lays another repository's file out at a path of its own in the tree,
        #: never the `../<repository>/...` its `$(rootpath)` names, and a file of this package at the path its `$(rootpath)` names
        staged_file(name = name + ".rates", src = rates, tags = kwargs.get("tags", []))
        rates = ":%s.rates" % name
        args += ["--rates", "$(rootpath %s)" % rates]
    if unit != None:
        args += ["--unit", unit]
    instrument(
        name = name,
        arguments = args,
        affinity = affinity,
        clock_mhz = clock_mhz,
        data = _WARPLINE_FILES + ([lines] + sources if lines != None else []) + (ncu if profile else []) +
               ([rates] if rates != None else []) + data,
        entry = entry,
        keep_dir = True,
        needs = needs,
        timeout_s = timeout_s,
        tool = Label("//bazel:session_tool.py"),
        venv = venv,
        **kwargs
    )

def _staged_impl(ctx):
    out = ctx.actions.declare_file("%s/%s" % (ctx.label.name, ctx.file.src.basename))
    ctx.actions.symlink(output = out, target_file = ctx.file.src)
    return [DefaultInfo(files = depset([out]))]

staged_file = rule(
    implementation = _staged_impl,
    doc = "a file of any repository staged into this package (`<name>/<its name>`), its `$(rootpath)` a path of this package",
    attrs = {"src": attr.label(mandatory = True, allow_single_file = True, doc = "the file")},
)

def _overlap_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    sessions = []
    for t in ctx.attr.sessions:
        kept = [f for f in t[DefaultInfo].files.to_list() if f.is_directory]
        if len(kept) != 1:
            fail("%s: %s is not a session (one kept directory, `warpline_session`)" % (ctx.label, t.label))
        sessions.append(kept[0])
    args = ctx.actions.args()
    args.add("overlap")
    args.add_all(sessions, expand_directories = False)
    args.add("-o", out.path)
    ctx.actions.run(
        executable = ctx.attr._cli[DefaultInfo].files_to_run,
        arguments = [args],
        inputs = sessions,
        outputs = [out],
        mnemonic = "WarplineOverlap",
        progress_message = "warpline overlap %{label}",
    )
    return [DefaultInfo(files = depset([out]))]

warpline_overlap = rule(
    implementation = _overlap_impl,
    doc = "sessions of one kernel (one `kernel`, its builds at their places) composed into one view (`warpline overlap`), " +
          "a CPU action",
    attrs = {
        "sessions": attr.label_list(mandatory = True, doc = "the sessions (`warpline_session`): exactly one plain"),
        "_cli": attr.label(default = Label("//:cli"), executable = True, cfg = "exec"),
    },
)
