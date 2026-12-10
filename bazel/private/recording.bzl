"""THE RECORDINGS AS DEVICE ACTIONS: a program run on the card the router places it on by its needs, its directory the
action's output, which a run target then writes into the checkout. `probe_recording` (docs/specs/floor/floor.md#the-probes): a card's
probe program, its table (`rates.json`), written into the card's facts file by `bazel run //probes/record:card -- --from <it>`.
`floor_recording` (docs/specs/floor/floor.md#the-floors-tests): the floor's test kernels' runs, judged by the floor's device test and
written into the fixtures by `bazel run //tests/floor:record -- --from <it>`. Dev only, as the packages that declare them
are (`probes/record/`, `tests/floor/`)."""

load("@fsla_devtools//bazel:defs.bzl", "DEVICE", "DEVICE_EXEC_GROUPS", "device_backend", "device_routing")

def _probe_recording_sample_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    args = ctx.actions.args()
    args.add_all(["--label", "@%s//%s:%s" % (ctx.attr.workspace, ctx.label.package, ctx.attr.recording), "--out", out.path])
    dirs = [f for t in ctx.attr.recordings for f in t[DefaultInfo].files.to_list()]
    args.add_all(dirs, expand_directories = False)
    ctx.actions.run(
        executable = ctx.executable._sample,
        arguments = [args],
        inputs = dirs,
        outputs = [out],
        mnemonic = "RecordingSample",
        progress_message = "Laying out %{label}'s recording as a results-store sample",
    )
    return [DefaultInfo(files = depset([out]))]

_probe_recording_sample = rule(
    implementation = _probe_recording_sample_impl,
    attrs = {
        "recordings": attr.label_list(mandatory = True, doc = "the recording's targets, one a locked clock (`probe_recording`'s outputs)"),
        "recording": attr.string(mandatory = True, doc = "the recording's target name in this package: the label the sample is stored at"),
        "workspace": attr.string(mandatory = True, doc = "the module's name"),
        "_sample": attr.label(default = "//probes/record:sample", executable = True, cfg = "exec"),
    },
)

def _probe_recording_sample_macro_impl(name, visibility, recording, recordings, workspace, tags):
    _probe_recording_sample(name = name, recording = recording, recordings = recordings, workspace = workspace, tags = tags, visibility = visibility)

probe_recording_sample = macro(
    implementation = _probe_recording_sample_macro_impl,
    attrs = {
        "recording": attr.string(mandatory = True, configurable = False, doc = "the recording's target name in this package: the label the sample is stored at"),
        "recordings": attr.label_list(mandatory = True, configurable = False, doc = "the recording's targets, one a locked clock"),
        "workspace": attr.string(default = "warpline", configurable = False, doc = "the module's name"),
        "tags": attr.string_list(configurable = False),
    },
    doc = "THE STORE FORM OF A CARD'S RECORDING (`<recording>.sample` by convention): the `recordings`' directories laid out as a sample directory of the results store (`probes/record/sample.py`), stored at the label of `recording`, by fsla-devtools' store step (`store_samples`).",
)

def _probe_recording_impl(ctx):
    #: the probe's commit, the checkout's (`--define=probe_commit=...`): `record_card.py` refuses one given empty, and `--from`
    #: holds it to the checkout's
    commit = ctx.var.get("probe_commit", "")
    out = ctx.actions.declare_directory(ctx.label.name)
    own = device_backend(ctx)
    args = ctx.actions.args()
    args.add("--probe-bin", ctx.executable.probe)
    args.add("--out", out.path)
    args.add("--commit", commit)
    ctx.actions.run(
        executable = ctx.executable._record,
        arguments = [args],
        inputs = depset(own.inputs),
        tools = [ctx.attr.probe[DefaultInfo].files_to_run],
        outputs = [out],
        env = own.env,
        exec_group = DEVICE,
        mnemonic = "CardRecording",
        progress_message = "Recording the card's facts by %{label}'s probe on its card",
    )
    return [DefaultInfo(files = depset([out]))]

_probe_recording = rule(
    implementation = _probe_recording_impl,
    exec_groups = DEVICE_EXEC_GROUPS,
    attrs = {
        "probe": attr.label(mandatory = True, executable = True, cfg = "target", doc = "the card's architecture's probe program"),
        "_record": attr.label(default = "//probes/record:card", executable = True, cfg = config.exec(DEVICE)),
    },
)

def _probe_recording_macro_impl(name, visibility, probe, needs, timeout_s, clock_mhz, tags):
    _probe_recording(name = name, probe = probe, tags = tags, visibility = visibility, **device_routing(name, needs, timeout_s, clock_mhz if clock_mhz > 0 else None))

probe_recording = macro(
    implementation = _probe_recording_macro_impl,
    attrs = {
        "probe": attr.label(mandatory = True, configurable = False, doc = "the card's architecture's probe program"),
        "needs": attr.string_list(mandatory = True, configurable = False),
        "timeout_s": attr.int(mandatory = True, configurable = False),
        "clock_mhz": attr.int(default = -1, configurable = False, doc = "where `gpu_clock_lock` is among the needs, the level it locks the SM clock at"),
        "tags": attr.string_list(configurable = False),
    },
    doc = "A card's facts recorded by its architecture's `probe` on a card its `needs` route it to, its stated timeout seconds.",
)

def _floor_recording_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    own = device_backend(ctx)
    args = ctx.actions.args()
    args.add("--kernels-bin", ctx.file._kernels)
    args.add("--ncu", ctx.file._ncu)
    args.add("--out", out.path)
    args.add("--clock-control", "none")
    for f in ctx.files.work:
        #: a kernel's work declaration, `<kernel>.work.json`: the recording keeps it with the kernel's run
        args.add("--work=%s=%s" % (f.basename[:-len(".work.json")], f.path))
    ctx.actions.run(
        executable = ctx.executable._record,
        arguments = [args],
        inputs = depset([ctx.file._kernels, ctx.file._ncu] + ctx.files._ncu_files + ctx.files.work + own.inputs),
        outputs = [out],
        env = own.env,
        exec_group = DEVICE,
        mnemonic = "FloorRecording",
        progress_message = "Recording the floor's test kernels' runs for %{label} on its card",
    )
    return [DefaultInfo(files = depset([out]))]

_floor_recording = rule(
    implementation = _floor_recording_impl,
    exec_groups = DEVICE_EXEC_GROUPS,
    attrs = {
        "work": attr.label_list(allow_files = [".work.json"], mandatory = True, doc = "every kernel's work declaration"),
        "_record": attr.label(default = "//tests/floor:record", executable = True, cfg = config.exec(DEVICE)),
        "_kernels": attr.label(default = "//tests/floor:floor_kernels.bin", allow_single_file = True),
        "_ncu": attr.label(default = "@nsight_compute//:ncu", allow_single_file = True, cfg = config.exec(DEVICE)),
        "_ncu_files": attr.label(default = "@nsight_compute//:profiler", cfg = config.exec(DEVICE)),
    },
)

def _floor_recording_macro_impl(name, visibility, needs, timeout_s, work, tags):
    _floor_recording(name = name, work = work, tags = tags, visibility = visibility, **device_routing(name, needs, timeout_s))

floor_recording = macro(
    implementation = _floor_recording_macro_impl,
    attrs = {
        "needs": attr.string_list(mandatory = True, configurable = False),
        "timeout_s": attr.int(mandatory = True, configurable = False),
        "work": attr.label_list(mandatory = True, allow_files = True, configurable = False, doc = "every kernel's work declaration"),
        "tags": attr.string_list(configurable = False),
    },
    doc = "The floor's test kernels' runs (stamped and profiled) on a card its `needs` route it to (the profiler's counters among them), its stated timeout seconds, and each kernel's `work` declaration.",
)

def _probe_recordings_impl(name, visibility, probe, clocks_mhz, needs, timeout_s, tags):
    names = []
    for mhz in clocks_mhz:
        each = "%s_%s%d" % (name, "0" if mhz < 1000 else "", mhz)
        _probe_recording(name = each, probe = probe, tags = tags, **device_routing(each, needs, timeout_s, mhz))
        names.append(":" + each)
    native.filegroup(name = name, srcs = names, tags = tags, visibility = visibility)

probe_recordings = macro(
    implementation = _probe_recordings_impl,
    attrs = {
        "probe": attr.label(mandatory = True, configurable = False, doc = "the card's architecture's probe program"),
        "clocks_mhz": attr.int_list(mandatory = True, configurable = False, doc = "the SM clock levels it is recorded at, one device action each (`<name>_<mhz>`, four digits)"),
        "needs": attr.string_list(mandatory = True, configurable = False),
        "timeout_s": attr.int(mandatory = True, configurable = False),
        "tags": attr.string_list(configurable = False),
    },
    doc = "A card's recording at several locked SM clocks: `<name>_<mhz>` for each of `clocks_mhz` (`probe_recording`'s), and `<name>` the set of them all.",
)
