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

A session names ITS IDENTITY (`identity`: the caller's own name for what its sessions are of -- a kernel's package and a cell,
say -- one for every build an overlap composes, whatever instruments are compiled into each, never read as a kernel's name); its
run manifest's PLACE is WHAT RAN, the kernel its profile holds (`place` names one only where the profile holds several, and is
held to what ran): builds of one kernel that differ in how they are instrumented -- a stamp level that is a template argument --
are one identity at different places. Its
BINARY, whose sha256 every file it writes records, is the entry's own compiled module (`warpline.session.entry_binary`: the one
the entry binds its worker to load from inside its bundle), found by its tool, never named by the caller.

`warpline_overlap`: sessions of one identity and one build (one binary, its arms the sessions) composed into one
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

#: warpline's own files a session's tool imports in the instrument's tree: the command (`//warpline`: the common part, both modules, the
#: facts, the pricing library) and every module and file its libraries depend on, as the files themselves (a library's own files are its
#: sources alone, which an instrument's `data` lays out and no more)
SESSION_INPUTS = [Label("//bazel:session_files")]

def _warpline_session_impl(name, visibility, arch, identity, place, entry, venv, needs, reps, plain, stamps, profile, library, toolkit, sources, launch, flush, warmup, clock_mhz, timeout_s, affinity, cell, ncu, rates, unit, data, tags):
    if not stamps and not profile:
        fail("%s: a session takes an instrument (`stamps`, `profile`)" % name)
    if (library != None and not profile) or (sources and library == None) or ((library == None) != (toolkit == None)):
        fail("%s: `library` groups a profile's samples into the kernel's regions: it is given with `profile` and `toolkit`, " % name +
             "and `sources` with it")
    if (library != None) != bool(arch):
        fail("%s: `arch` is the architecture of the library's image the line listing reads, and `library` the library it lists: " % name +
             "a session that gives one gives the other (a session names its architecture, never a default)")
    lines = None
    if library != None:
        lines = ":%s.listing" % name
        warpline_listing(name = name + ".listing", arch = arch, library = library, toolkit = toolkit, tags = tags)
    ncu = PROFILER if not ncu else ncu
    if (rates != None and not profile) or (unit and rates == None):
        fail("%s: `rates` prices the run's floor from its profile: it is given with `profile`, and `unit` with it" % name)
    args = ["--identity", identity, "--name", name, "--reps", str(reps), "--warmup", str(warmup),
            "--entry", "$(entry)"]
    args += ["--place", place] if place else []
    args += ["--plain"] if plain else []
    args += ["--stamps"] if stamps else []
    args += ["--flush"] if flush else []
    for spec in profile:
        args += ["--profile", spec]
    if lines != None:
        args += ["--lines", "$(rootpath %s)" % lines, "--source-root", "."]
    if launch >= 0:
        args += ["--launch", str(launch)]
    if clock_mhz >= 0:
        args += ["--clock-mhz", str(clock_mhz)]
    if cell:
        args += ["--cell", cell]
    if rates != None:
        #: THE CARD'S FILE STAGED HERE: the instrument lays another repository's file out at a path of its own in the tree,
        #: never the `../<repository>/...` its `$(rootpath)` names, and a file of this package at the path its `$(rootpath)` names
        staged_file(name = name + ".rates", src = rates, tags = tags)
        rates = ":%s.rates" % name
        args += ["--rates", "$(rootpath %s)" % rates]
    if unit:
        args += ["--unit", unit]
    instrument(
        name = name,
        arguments = args,
        affinity = affinity or None,
        clock_mhz = clock_mhz if clock_mhz >= 0 else None,
        data = SESSION_INPUTS + ([lines] + sources if lines != None else []) + (ncu if profile else []) +
               ([rates] if rates != None else []) + data,
        entry = entry,
        keep_dir = True,
        needs = needs,
        timeout_s = timeout_s,
        tool = Label("//bazel:session_tool.py"),
        venv = venv,
        tags = tags,
        visibility = visibility,
    )

warpline_session = macro(
    implementation = _warpline_session_impl,
    attrs = {
        "arch": attr.string(configurable = False, doc = "the architecture (`sm_100a`) of the image of `library` the line listing reads: given with `library`, the build's own and no default"),
        "identity": attr.string(mandatory = True, configurable = False, doc = "the caller's own name for what its sessions are of: one for every build an overlap composes, never read as a kernel's name"),
        "place": attr.string(configurable = False, doc = "the kernel the run is of, where its profile holds several (held to what ran); default: what ran"),
        "entry": attr.label(mandatory = True, configurable = False, doc = "an fsla-devtools timing entry"),
        "venv": attr.label(mandatory = True, configurable = False, doc = "fsla-devtools' environment"),
        "needs": attr.string_list(mandatory = True, configurable = False),
        "reps": attr.int(default = 1, configurable = False),
        "plain": attr.bool(default = False, configurable = False),
        "stamps": attr.bool(default = False, configurable = False),
        "profile": attr.string_list(configurable = False),
        "library": attr.label(configurable = False),
        "toolkit": attr.label(configurable = False),
        "sources": attr.label_list(allow_files = True, configurable = False),
        "launch": attr.int(default = -1, configurable = False),
        "flush": attr.bool(default = False, configurable = False),
        "warmup": attr.int(default = 3, configurable = False),
        "clock_mhz": attr.int(default = -1, configurable = False),
        "timeout_s": attr.int(default = 1800, configurable = False),
        "affinity": attr.string(configurable = False),
        "cell": attr.string(configurable = False),
        "ncu": attr.label_list(configurable = False),
        "rates": attr.label(allow_single_file = True, configurable = False),
        "unit": attr.string(configurable = False),
        "data": attr.label_list(allow_files = True, configurable = False),
        "tags": attr.string_list(configurable = False),
    },
    doc = "A session of the build `entry`: one build of a kernel run under one setting of the instruments (docs/guides/run-layer.md#a-session).",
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
    doc = "sessions of one identity (its builds at their places) composed into one view (`warpline overlap`), " +
          "a CPU action",
    attrs = {
        "sessions": attr.label_list(mandatory = True, doc = "the sessions (`warpline_session`): exactly one plain"),
        "_cli": attr.label(default = Label("//:cli"), executable = True, cfg = "exec"),
    },
)
