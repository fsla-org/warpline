"""`warpline_floor_bound`: a kernel's FLOOR as a build action (docs/specs/floor/floor.md): its work (a declaration's file, or a work function
called with the descriptor and the cell) at a card's rates, written as the bound declarations its run manifests are judged by
(`warpline_compare_test`, `bazel/private/checker.bzl`): the time within the project's factor of the floor, each counter the work
expects within its band, and every stamped run within its tolerance of its plain twin. A project's gate is floor, then bound, then check, with no number copied by hand. Its default output
is the declarations file (`<name>.json`); the output group `floor` holds the floor's text (`<name>.floor.txt`).

`warpline_floor_test`: a kernel's STORED TIME against its floor, a test: the newest sample of the kernel's `:time` record in the
workspace's pinned data (`bazel/stored_time.py`, read on the workspace's environment through fsla-devtools' store reader), its
time judged by `warpline floor --stored` within the project's factor of the floor at the clock it ran at, and not under it; an
OWED bound (`owed`) is a strict expected failure, passing while the time is over the bound and failing once it is within."""

load("@fsla_devtools//bazel:defs.bzl", "VENV_ATTR", "environment")
load("@rules_python//python:defs.bzl", "py_binary", "py_test")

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

def warpline_floor_bound(name, work = None, work_function = None, deps = [], **kwargs):
    """A kernel's floor at a card's rates, written as the bound declarations its run manifests are judged by.

    Args:
      name: the target; its default output is `<name>.json`, the declarations.
      work: the work declaration's file (`warpline-work/1`); or
      work_function: the work function, `module.path:function`, imported from `deps` and called with the kernel's
        descriptor (`descriptor`, a JSON file; none: `{}`) and the cell (`parameters` and `params`): its object is the work.
      deps: the py_library targets the work function's module is in.
      **kwargs: `rates` (mandatory), `clock_ghz` (mandatory), `parameters`, `params`, `descriptor`, `factor` (mandatory), `tolerance`,
        `twin_tolerance`, `figure`,
        `kernel`, `reason`, and the common attributes.
    """
    cli = None
    if work_function:
        cli = name + ".floor_cli"
        py_binary(
            name = cli,
            srcs = [Label("//:warpline/checker/__main__.py")],
            main = Label("//:warpline/checker/__main__.py"),
            deps = [Label("//:checker")] + deps,
            visibility = ["//visibility:private"],
            tags = kwargs.get("tags", []),
        )
    _floor_bound(
        name = name,
        work = work,
        work_function = work_function or "",
        cli = (":" + cli) if cli else Label("//:checker_cli"),
        **kwargs
    )

def _stored_time_impl(ctx):
    #: the records' files, listed: the reader finds the record of `record` among them by its label (fsla-devtools' store)
    listing = ctx.actions.args()
    listing.set_param_file_format("multiline")
    listing.add_all(ctx.files.records)
    listed = ctx.actions.declare_file(ctx.label.name + ".files")
    ctx.actions.write(listed, listing)
    out = ctx.actions.declare_file(ctx.label.name + ".json")
    env = environment(ctx)
    args = ctx.actions.args()
    args.add_all(["-I", ctx.file._tool, "--record", ctx.attr.record, "--files", listed, "--out", out])
    ctx.actions.run(
        executable = env.tool,
        arguments = [args],
        inputs = [ctx.file._tool, listed, env.key] + ctx.files.records,
        outputs = [out],
        mnemonic = "WarplineStoredTime",
        progress_message = "Reading %{label}'s newest stored time",
    )
    return [DefaultInfo(files = depset([out]))]

_stored_time = rule(
    implementation = _stored_time_impl,
    attrs = {
        "record": attr.string(mandatory = True, doc = "the record's label: the kernel's `:time`, `@<workspace>//<package>:time`"),
        "records": attr.label(mandatory = True, allow_files = True, doc = "the pinned data's records' files"),
        "venv": VENV_ATTR,
        "_tool": attr.label(default = Label("//bazel:stored_time.py"), allow_single_file = True),
    },
    doc = "A kernel's time from the newest stored sample of its `:time` record (`bazel/stored_time.py`): the session's one " +
          "member's median and the clock it ran at, `<name>.json`. A record the data does not hold is refused by name.",
)

def warpline_floor_test(name, work_function, record, records, venv, rates, factor, parameters = None, descriptor = None,
                        deps = [], owed = None, **kwargs):
    """A kernel's stored time against its floor: `<name>.time` reads the record's newest sample (`<name>.time.json`), and the
    test `<name>` judges it (`warpline floor --stored`).

    Args:
      name: the test.
      work_function: the kernel's work function, `module.path:function`, imported from `deps`.
      record: the label of the kernel's `:time` record in the store (`@<workspace>//<package>:time`).
      records: the pinned data's records' files (a workspace's `environment.data` repository's `:records`).
      venv: the workspace's environment (fsla-devtools' `VENV`), which reads the store.
      rates: the card's facts and rates (`@warpline//:warpline/facts/cards/<device>.json`).
      factor: the project's factor over the floor (`1.15`).
      parameters: the cell, a JSON file: the work function's second argument.
      descriptor: the kernel's descriptor, a JSON file: its first (none: `{}`).
      deps: the py_library targets the work function's module is in.
      owed: why the kernel is known to be over its bound: the test then passes while it is over and fails once it is within
        (`--owed`), so a kernel that meets its bound removes the mark.
      **kwargs: passed to the test (`size`, `tags`).
    """
    _stored_time(
        name = name + ".time",
        record = record,
        records = records,
        venv = venv,
        tags = kwargs.get("tags", []),
    )
    data = [":%s.time" % name, rates] + [f for f in (parameters, descriptor) if f]
    args = ["floor", work_function, "--rates", "$(rootpath %s)" % rates, "--stored", "$(rootpath :%s.time)" % name,
            "--factor", factor]
    args += ["--parameters", "$(rootpath %s)" % parameters] if parameters else []
    args += ["--descriptor", "$(rootpath %s)" % descriptor] if descriptor else []
    args += ["--owed", "'%s'" % owed.replace("'", "")] if owed else []
    py_test(
        name = name,
        srcs = [Label("//:warpline/checker/__main__.py")],
        main = Label("//:warpline/checker/__main__.py"),
        args = args,
        data = data,
        deps = [Label("//:checker")] + deps,
        **kwargs
    )
