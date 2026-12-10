"""`warpline_floor_bound`: a kernel's FLOOR as a build action (docs/specs/floor/floor.md): its work (a declaration's file, or a work function
called with the descriptor and the cell) at a card's rates, written as the bound declarations its run manifests are judged by
(`warpline_compare_test`, `bazel/private/checker.bzl`): the time within the project's factor of the floor, each counter the work
expects within its band, and every stamped run within its tolerance of its plain twin. A project's gate is floor, then bound, then check, with no number copied by hand. Its default output
is the declarations file (`<name>.json`); the output group `floor` holds the floor's text (`<name>.floor.txt`).

`warpline_floor_test`: a kernel's TIME against its floor, a test over BUILD OUTPUTS alone: the timing session's output (`time`,
fsla-devtools' `device_session`'s sample directory: its one member's median GPU time and the SM clock its calls ran at,
`floor.timed`), judged by `warpline floor --timing` within the project's factor of its work function's floor at that clock, and
not under it. `warpline_run_floor_test`: the same time against THE RUN'S FLOOR of a priced session (`run`, a `warpline_session`
with `rates`: what its launch executed at the card's best rates), `warpline floor --run --timing`, which prints the time, the
floor, the ratio, the binding stream and each region's floor, pass or fail. In both an OWED bound (`owed`) is a strict expected
failure, passing while the time is over the bound and failing once it is within. A test that depends on a device action is
incompatible, so skipped, where no platform serves the device: it judges the tree where a GPU is served, and reads no store."""

load("@rules_python//python:defs.bzl", "py_binary", "py_test")
load(":test.bzl", "TIERS")

_MAIN = Label("//warpline/checker:__main__.py")

def _floor_bound_impl(ctx):
    bound = ctx.actions.declare_file(ctx.label.name + ".json")
    text = ctx.actions.declare_file(ctx.label.name + ".floor.txt")
    if (ctx.file.work == None) == (ctx.attr.work_function == ""):
        fail("%s: give the work as one of `work` (a declaration's file) or `work_function` (`module.path:function`)" % ctx.label)
    args = ctx.actions.args()
    args.add("floor")
    args.add(ctx.file.work if ctx.file.work else ctx.attr.work_function)
    args.add("--rates", ctx.file.rates)
    args.add("--clock", ctx.attr.clock_ghz)
    if ctx.file.parameters:
        args.add("--parameters", ctx.file.parameters)
    if ctx.file.descriptor:
        args.add("--descriptor", ctx.file.descriptor)
    for name, value in sorted(ctx.attr.params.items()):
        args.add("--param", "%s=%s" % (name, value))
    args.add("--bound", bound)
    args.add("--factor", ctx.attr.factor)
    args.add("--tolerance", ctx.attr.tolerance)
    args.add("--twin-tolerance", ctx.attr.twin_tolerance)
    args.add("--figure", ctx.attr.figure)
    if ctx.attr.kernel:
        args.add("--kernel", ctx.attr.kernel)
    if ctx.attr.reason:
        args.add("--reason", ctx.attr.reason)
    args.add("-o", text)
    ctx.actions.run(
        executable = ctx.attr.cli[DefaultInfo].files_to_run,
        arguments = [args],
        inputs = [f for f in (ctx.file.work, ctx.file.rates, ctx.file.parameters, ctx.file.descriptor) if f],
        outputs = [bound, text],
        mnemonic = "WarplineFloor",
        progress_message = "warpline floor %{label}",
    )
    return [DefaultInfo(files = depset([bound])), OutputGroupInfo(floor = depset([text]))]

_floor_bound = rule(
    implementation = _floor_bound_impl,
    attrs = {
        "work": attr.label(allow_single_file = [".json"], doc = "the kernel's work declaration (`warpline-work/1`)"),
        "work_function": attr.string(doc = "the kernel's work function, `module.path:function`, called with the " +
                                            "descriptor and the cell"),
        "rates": attr.label(mandatory = True, allow_single_file = [".json"],
                            doc = "the card's rates (`warpline-rates/2`: the probes' table, or a card's facts with its " +
                                  "rates, `@warpline//:warpline/facts/cards/<device>.json`)"),
        "clock_ghz": attr.string(mandatory = True, doc = "the SM clock the floor is asked at, GHz (`1.98`): the bound " +
                                                         "judges each run at its own clock, and this one prices the " +
                                                         "counters' bands"),
        "parameters": attr.label(allow_single_file = [".json"], doc = "the cell, a JSON object (`params` after it)"),
        "params": attr.string_dict(doc = "fields of the cell: a name to a number's text (or a text)"),
        "descriptor": attr.label(allow_single_file = [".json"], doc = "the kernel's descriptor, a JSON object: the work " +
                                                                      "function's first argument, beside the cell"),
        "factor": attr.string(mandatory = True, doc = "the bound's factor over the floor, the project's (`1.15`)"),
        "tolerance": attr.string(default = "0.05", doc = "the counters' band, a share of the floor at each stream's rate"),
        "twin_tolerance": attr.string(default = "0.05", doc = "the twin's band: every stamped run within this share of " +
                                                              "its plain twin's time"),
        "figure": attr.string(default = "launch/grid_ns", values = ["launch/grid_ns", "launch/ns", "launch/cycles"],
                              doc = "the run manifest's figure the time's bound is on"),
        "kernel": attr.string(doc = "the kernel's pattern (default: the work's `kernel`)"),
        "reason": attr.string(doc = "the project's words, written after the floor's in each bound's reason"),
        "cli": attr.label(default = Label("//:checker_cli"), executable = True, cfg = "exec"),
    },
)

def _warpline_floor_bound_impl(name, visibility, work, work_function, deps, rates, clock_ghz, parameters, params, descriptor, factor, tolerance, twin_tolerance, figure, kernel, reason, tags):
    cli = Label("//:checker_cli")
    if work_function:
        cli = ":" + name + ".floor_cli"
        py_binary(
            name = name + ".floor_cli",
            srcs = [_MAIN],
            main = _MAIN,
            deps = [Label("//:checker")] + deps,
            tags = tags,
        )
    _floor_bound(
        name = name,
        work = work,
        work_function = work_function or "",
        cli = cli,
        rates = rates,
        clock_ghz = clock_ghz,
        parameters = parameters,
        params = params,
        descriptor = descriptor,
        factor = factor,
        tolerance = tolerance,
        twin_tolerance = twin_tolerance,
        figure = figure,
        kernel = kernel,
        reason = reason,
        tags = tags,
        visibility = visibility,
    )

warpline_floor_bound = macro(
    implementation = _warpline_floor_bound_impl,
    attrs = {
        "work": attr.label(allow_single_file = [".json"], configurable = False, doc = "the work declaration's file (`warpline-work/1`); or `work_function`"),
        "work_function": attr.string(configurable = False, doc = "the work function, `module.path:function`, imported from `deps` and called with the kernel's descriptor and the cell"),
        "deps": attr.label_list(configurable = False, doc = "the py_library targets the work function's module is in"),
        "rates": attr.label(mandatory = True, allow_single_file = [".json"], configurable = False, doc = "the card's rates (`warpline-rates/2`: the probes' table, or a card's facts with its rates)"),
        "clock_ghz": attr.string(mandatory = True, configurable = False, doc = "the SM clock the floor is asked at, GHz (`1.98`)"),
        "parameters": attr.label(allow_single_file = [".json"], configurable = False, doc = "the cell, a JSON object (`params` after it)"),
        "params": attr.string_dict(configurable = False, doc = "fields of the cell: a name to a number's text (or a text)"),
        "descriptor": attr.label(allow_single_file = [".json"], configurable = False, doc = "the kernel's descriptor, a JSON object: the work function's first argument"),
        "factor": attr.string(mandatory = True, configurable = False, doc = "the bound's factor over the floor, the project's (`1.15`)"),
        "tolerance": attr.string(default = "0.05", configurable = False),
        "twin_tolerance": attr.string(default = "0.05", configurable = False),
        "figure": attr.string(default = "launch/grid_ns", values = ["launch/grid_ns", "launch/ns", "launch/cycles"], configurable = False),
        "kernel": attr.string(configurable = False, doc = "the kernel's pattern (default: the work's `kernel`)"),
        "reason": attr.string(configurable = False, doc = "the project's words, written after the floor's in each bound's reason"),
        "tags": attr.string_list(configurable = False),
    },
    doc = "A kernel's floor at a card's rates, written as the bound declarations its run manifests are judged by; its default output is `<name>.json`, the declarations.",
)

def _manual(tags):
    """`tags` with `manual`: a floor's output is built by its test alone, never by a pattern."""
    return tags if "manual" in tags else tags + ["manual"]

def _output_impl(ctx):
    files = ctx.attr.src[DefaultInfo].files.to_list()
    kept = files if len(files) == 1 else [f for f in files if f.is_directory]
    if len(kept) != 1:
        fail("%s: %s gives %d files and %d directories: a time or a run is one file or one directory (a timing session's " %
             (ctx.label, ctx.attr.src.label, len(files), len(kept)) + "sample directory, a session's kept directory)")
    return [DefaultInfo(files = depset(kept))]

#: THE OUTPUT A FLOOR'S TEST READS: a target's one file, or its one directory (a timing session's sample directory; a
#: `warpline_session`'s kept directory beside its JSON), so the test's argument names it
_output = rule(
    implementation = _output_impl,
    attrs = {"src": attr.label(mandatory = True, allow_files = True,
                               doc = "the target: a timing session's action, a session, a run manifest, a file")},
)

def _floor_py_test(name, args, data, deps, owed, tier, size, tags, visibility):
    args = args + (["--owed", "'%s'" % owed.replace("'", "")] if owed else [])
    py_test(
        name = name,
        srcs = [_MAIN],
        main = _MAIN,
        args = args,
        data = data,
        deps = [Label("//:checker")] + deps,
        size = size,
        tags = tags + [tier],
        visibility = visibility,
    )

def _warpline_floor_test_impl(name, visibility, work_function, time, rates, factor, parameters, descriptor, deps, owed, tier, size, tags):
    _output(name = name + ".time", src = time, tags = _manual(tags))
    args = ["floor", work_function, "--rates", "$(rootpath %s)" % rates, "--timing", "$(rootpath :%s.time)" % name,
            "--factor", factor]
    args += ["--parameters", "$(rootpath %s)" % parameters] if parameters else []
    args += ["--descriptor", "$(rootpath %s)" % descriptor] if descriptor else []
    _floor_py_test(name, args, [":%s.time" % name, rates] + [f for f in (parameters, descriptor) if f], deps, owed, tier, size, tags, visibility)

warpline_floor_test = macro(
    implementation = _warpline_floor_test_impl,
    attrs = {
        "work_function": attr.string(mandatory = True, configurable = False, doc = "the kernel's work function, `module.path:function`, imported from `deps`"),
        "time": attr.label(mandatory = True, allow_files = True, configurable = False, doc = "the kernel's timing session's output: the label of fsla-devtools' `device_session` action whose output is its sample directory (a split session's `<name>.measured`). A device action: where no platform serves it, the test is skipped"),
        "rates": attr.label(mandatory = True, allow_single_file = True, configurable = False, doc = "the card's facts and rates"),
        "factor": attr.string(mandatory = True, configurable = False, doc = "the project's factor over the floor (`1.15`)"),
        "parameters": attr.label(allow_single_file = True, configurable = False, doc = "the cell, a JSON file: the work function's second argument"),
        "descriptor": attr.label(allow_single_file = True, configurable = False, doc = "the kernel's descriptor, a JSON file: its first (none: `{}`)"),
        "deps": attr.label_list(configurable = False, doc = "the py_library targets the work function's module is in"),
        "owed": attr.string(configurable = False, doc = "why the kernel is known to be over its bound: the test then passes while it is over and fails once it is within (`--owed`)"),
        "tier": attr.string(default = "integration", values = TIERS, configurable = False),
        "size": attr.string(default = "medium", values = ["small", "medium", "large", "enormous"], configurable = False),
        "tags": attr.string_list(configurable = False),
    },
    doc = "A kernel's time against its floor: the test `<name>` judges the timing session's output `time` (`<name>.time`, its one file or directory) against the work function's floor at the clock it ran at (`warpline floor --timing`).",
)

def _warpline_run_floor_test_impl(name, visibility, time, run, rates, factor, owed, tier, size, tags):
    _output(name = name + ".time", src = time, tags = _manual(tags))
    _output(name = name + ".run", src = run, tags = _manual(tags))
    args = ["floor", "--run", "$(rootpath :%s.run)" % name, "--rates", "$(rootpath %s)" % rates,
            "--timing", "$(rootpath :%s.time)" % name, "--factor", factor]
    _floor_py_test(name, args, [":%s.time" % name, ":%s.run" % name, rates], [], owed, tier, size, tags, visibility)

warpline_run_floor_test = macro(
    implementation = _warpline_run_floor_test_impl,
    attrs = {
        "time": attr.label(mandatory = True, allow_files = True, configurable = False, doc = "the kernel's timing session's output, as `warpline_floor_test`'s (`<name>.time`)"),
        "run": attr.label(mandatory = True, allow_files = True, configurable = False, doc = "a priced session (`warpline_session` with `rates`: its kept directory, `<name>.run`), or a run manifest with a `floor`"),
        "rates": attr.label(mandatory = True, allow_single_file = True, configurable = False, doc = "the card's facts and rates, the session's own"),
        "factor": attr.string(mandatory = True, configurable = False, doc = "the project's factor over the run's floor"),
        "owed": attr.string(configurable = False, doc = "why the kernel is known to be over its bound (`--owed`): the test passes while it is over and fails once within"),
        "tier": attr.string(default = "integration", values = TIERS, configurable = False),
        "size": attr.string(default = "medium", values = ["small", "medium", "large", "enormous"], configurable = False),
        "tags": attr.string_list(configurable = False),
    },
    doc = "A kernel's time against THE RUN'S FLOOR: the test `<name>` judges the timing session's output `time` against the run's floor of the session `run`, within `factor` and not under it (`warpline floor --run --timing`), and prints the time, the floor, the ratio, the binding stream and each region's floor, pass or fail.",
)
