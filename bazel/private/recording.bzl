"""THE RECORDINGS AS DEVICE ACTIONS: a program run on the card the router places it on by its needs, its directory the
action's output, which a run target then writes into the checkout. `probe_recording` (docs/specs/floor/floor.md#the-probes): a card's
probe program, its table (`rates.json`), written into the card's facts file by `bazel run //probes/record:card -- --from <it>`.
`floor_recording` (docs/specs/floor/floor.md#the-floors-tests): the floor's test kernels' runs, judged by the floor's device test and
written into the fixtures by `bazel run //tests/floor:record -- --from <it>`. `probe_diagnostics` (docs/specs/probes/diagnostics.md): a
card's diagnostic cases at one locked clock, their correctness pass or their run (`probes/record/diagnose.py`), its directory the
cases' lines and their summary. `probe_profile` (docs/specs/probes/diagnostics.md#the-profiled-pass): a named set of those cases,
each profiled in a run of the run layer of its own. Dev only, as the packages that declare them are (`probes/record/`,
`tests/floor/`)."""

load("@fsla_devtools//bazel:defs.bzl", "DEVICE", "DEVICE_EXEC_GROUPS", "device_backend", "device_routing", "store_samples")
load("@warpline_env//:flags.bzl", "VENV")

def _probe_recording_sample_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    args = ctx.actions.args()
    args.add_all(["--label", "@%s//%s:%s" % (ctx.attr.workspace, ctx.label.package, ctx.attr.recording), "--out", out.path])
    if ctx.attr.diagnostics:
        args.add("--diagnostics")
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
        "diagnostics": attr.bool(default = False, doc = "the recordings are diagnostics' directories (`probe_diagnostics`'s), not tables"),
        "_sample": attr.label(default = "//probes/record:sample", executable = True, cfg = "exec"),
    },
)

def _probe_recording_sample_macro_impl(name, visibility, recording, recordings, workspace, diagnostics, tags):
    _probe_recording_sample(name = name, recording = recording, recordings = recordings, workspace = workspace, diagnostics = diagnostics, tags = tags, visibility = visibility)

probe_recording_sample = macro(
    implementation = _probe_recording_sample_macro_impl,
    attrs = {
        "recording": attr.string(mandatory = True, configurable = False, doc = "the recording's target name in this package: the label the sample is stored at"),
        "recordings": attr.label_list(mandatory = True, configurable = False, doc = "the recording's targets, one a locked clock"),
        "workspace": attr.string(default = "warpline", configurable = False, doc = "the module's name"),
        "diagnostics": attr.bool(default = False, configurable = False, doc = "the recordings are diagnostics' directories"),
        "tags": attr.string_list(configurable = False),
    },
    doc = "THE STORE FORM OF A CARD'S RECORDING (`<recording>.sample` by convention): the `recordings`' directories laid out as a sample directory of the results store (`probes/record/sample.py`), stored at the label of `recording`, by fsla-devtools' store step (`store_samples`).",
)

def _probe_recording_impl(ctx):
    #: the probe's commit, the checkout's (`--define=probe_commit=...`): `record_card.py` refuses one given empty, and `--from`
    #: holds each fact of the table to it (the files that measure the fact unchanged since, `record_card.by_fact`)
    commit = ctx.var.get("probe_commit", "")
    out = ctx.actions.declare_directory(ctx.label.name)
    own = device_backend(ctx)
    args = ctx.actions.args()
    args.add("--probe-bin", ctx.executable.probe)
    args.add("--out", out.path)
    args.add("--commit", commit)
    if ctx.attr.clocked_only:
        args.add("--clocked-only")
    if ctx.attr.facts:
        args.add("--facts", ",".join(ctx.attr.facts))
    if ctx.attr.deadline_s > 0:
        args.add("--deadline-s", str(ctx.attr.deadline_s))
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
        "clocked_only": attr.bool(default = False, doc = "measure only the facts the SM clock moves (`record_card --clocked-only`)"),
        "facts": attr.string_list(doc = "measure these facts alone (`record_card --facts`); empty: every fact"),
        "deadline_s": attr.int(default = 0, doc = "the seconds `record_card` ends its table within (`--deadline-s`: the action's timeout less its start); 0: none"),
        "_record": attr.label(default = "//probes/record:card", executable = True, cfg = config.exec(DEVICE)),
    },
)

#: the seconds of a recording's action its start takes (the box's environment, the tables' fill) and `record_card` keeps for
#: writing: its deadline is its timeout less these, so it writes its table before the action's timeout (the action ends when
#: every process of its sandbox has: a probe process the driver holds keeps it to its timeout, a failure with no output,
#: docs/specs/probes/diagnostics.md#the-session)
_RECORDING_START_S = 120

def _probe_recording_macro_impl(name, visibility, probe, needs, timeout_s, clock_mhz, facts, affinity, stored, workspace, tags):
    _probe_recording(
        name = name,
        probe = probe,
        facts = facts,
        tags = tags,
        visibility = visibility,
        deadline_s = timeout_s - _RECORDING_START_S,
        **device_routing(name, needs, timeout_s, clock_mhz if clock_mhz > 0 else None, affinity = affinity or None)
    )
    if stored:
        _probe_recording_sample(name = name + ".sample", recording = name, recordings = [":" + name], workspace = workspace, tags = tags, visibility = visibility)
        store_samples(name = name + ".store", samples = [":%s.sample" % name], venv = VENV, tags = tags, visibility = visibility)

probe_recording = macro(
    implementation = _probe_recording_macro_impl,
    attrs = {
        "probe": attr.label(mandatory = True, configurable = False, doc = "the card's architecture's probe program"),
        "needs": attr.string_list(mandatory = True, configurable = False),
        "timeout_s": attr.int(mandatory = True, configurable = False),
        "clock_mhz": attr.int(default = -1, configurable = False, doc = "where `gpu_clock_lock` is among the needs, the level it locks the SM clock at"),
        "facts": attr.string_list(default = [], configurable = False, doc = "the facts it measures alone (`record_card --facts`); empty: every fact"),
        "affinity": attr.string(default = "", configurable = False, doc = "the box affinity key (`device_routing`'s `affinity`): the actions of one key run on one box"),
        "stored": attr.bool(default = False, configurable = False, doc = "its own sample and store (`<name>.sample`, `<name>.store`, at its label)"),
        "workspace": attr.string(default = "warpline", configurable = False, doc = "the module's name (a stored recording's label)"),
        "tags": attr.string_list(configurable = False),
    },
    doc = "A card's facts recorded by its architecture's `probe` on a card its `needs` route it to, its stated timeout seconds: every fact, or `facts` alone; where `stored`, its own sample and store.",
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

def _probe_recordings_impl(name, visibility, probe, clocks_mhz, needs, timeout_s, lower_timeout_s, once_at_highest, affinity, stored, workspace, tags):
    names = []
    highest = max(clocks_mhz)
    for mhz in clocks_mhz:
        each = "%s_%s%d" % (name, "0" if mhz < 1000 else "", mhz)
        timeout = lower_timeout_s if lower_timeout_s > 0 and mhz != highest else timeout_s
        _probe_recording(
            name = each,
            probe = probe,
            clocked_only = once_at_highest and mhz != highest,
            deadline_s = timeout - _RECORDING_START_S,
            tags = tags,
            **device_routing(each, needs, timeout, mhz, affinity = affinity or None)
        )
        names.append(":" + each)
        if stored:
            #: A STORE A LOCK: the lock's table its own sample, stored at the lock's own label, so a lock whose action fails costs
            #: only itself (Bazel runs no action whose input failed: a sample of every lock would wait on each)
            _probe_recording_sample(name = each + ".sample", recording = each, recordings = [":" + each], workspace = workspace, tags = tags, visibility = visibility)
            store_samples(name = each + ".store", samples = [":%s.sample" % each], venv = VENV, tags = tags, visibility = visibility)
    native.filegroup(name = name, srcs = names, tags = tags, visibility = visibility)

probe_recordings = macro(
    implementation = _probe_recordings_impl,
    attrs = {
        "probe": attr.label(mandatory = True, configurable = False, doc = "the card's architecture's probe program"),
        "clocks_mhz": attr.int_list(mandatory = True, configurable = False, doc = "the SM clock levels it is recorded at, one device action each (`<name>_<mhz>`, four digits)"),
        "needs": attr.string_list(mandatory = True, configurable = False),
        "timeout_s": attr.int(mandatory = True, configurable = False),
        "lower_timeout_s": attr.int(default = 0, configurable = False, doc = "the timeout of every lock below the highest (0: `timeout_s`): a lock that measures the clocked facts alone (`once_at_highest`) states its own"),
        "once_at_highest": attr.bool(default = False, configurable = False, doc = "every fact at the highest clock, and below it only the facts the SM clock moves (the schema's clock-situated streams): a clock-independent row measured once"),
        "affinity": attr.string(default = "", configurable = False, doc = "the box affinity key every lock declares (`device_routing`'s `affinity`): the actions of one key run on one box"),
        "stored": attr.bool(default = False, configurable = False, doc = "each lock its own sample and store (`<name>_<mhz>.sample`, `<name>_<mhz>.store`, at the lock's label): a lock whose action fails costs only itself"),
        "workspace": attr.string(default = "warpline", configurable = False, doc = "the module's name (a stored lock's label)"),
        "tags": attr.string_list(configurable = False),
    },
    doc = "A card's recording at several locked SM clocks: `<name>_<mhz>` for each of `clocks_mhz` (`probe_recording`'s), `<name>` the set of them all, and where `stored` each lock's sample and store.",
)

def _probe_diagnostics_impl(ctx):
    commit = ctx.var.get("probe_commit", "")
    out = ctx.actions.declare_directory(ctx.label.name)
    own = device_backend(ctx)
    args = ctx.actions.args()
    args.add("--probe-bin", ctx.executable.probe)
    args.add("--out", out.path)
    args.add("--commit", commit)
    args.add("--phase", ctx.attr.phase)
    args.add("--deadline-s", str(ctx.attr.deadline_s))
    if ctx.attr.checked:
        args.add("--checked", ctx.files.checked[0].path)
    if ctx.attr.groups:
        args.add_all("--groups", [str(g) for g in ctx.attr.groups])
    if ctx.attr.cases:
        args.add_all("--cases", ctx.attr.cases)
    ctx.actions.run(
        executable = ctx.executable._diagnose,
        arguments = [args],
        inputs = depset(own.inputs + ctx.files.checked),
        tools = [ctx.attr.probe[DefaultInfo].files_to_run],
        outputs = [out],
        env = own.env,
        exec_group = DEVICE,
        mnemonic = "CardDiagnostics",
        progress_message = "Running %{label}'s diagnostic cases on its card",
    )
    return [DefaultInfo(files = depset([out]))]

_probe_diagnostics = rule(
    implementation = _probe_diagnostics_impl,
    exec_groups = DEVICE_EXEC_GROUPS,
    attrs = {
        "probe": attr.label(mandatory = True, executable = True, cfg = "target", doc = "the card's architecture's probe program"),
        "phase": attr.string(mandatory = True, values = ["check", "full"], doc = "the correctness pass, or the core cases then the sweeps then the optional ones"),
        "deadline_s": attr.int(mandatory = True, doc = "the seconds the runner gives the cases before it records the rest as skipped (under the action's timeout)"),
        "checked": attr.label(doc = "the correctness pass's directory: a case that killed its process there is not run again"),
        "groups": attr.int_list(doc = "the manifest's groups whose cases it runs (`diagnose.py --groups`); empty: every group"),
        "cases": attr.string_list(doc = "the manifest's cases it runs alone (`diagnose.py --cases`); empty: every case of its groups"),
        "_diagnose": attr.label(default = "//probes/record:diagnose", executable = True, cfg = config.exec(DEVICE)),
    },
)

def _probe_diagnostics_macro_impl(name, visibility, probe, needs, timeout_s, clock_mhz, affinity, checked, groups, cases, run_without_pass, tags):
    #: the runner's deadline: the action's timeout less its start (the box's environment, the tables' fill) and the summary
    _probe_diagnostics(
        name = name,
        probe = probe,
        phase = "full" if checked or run_without_pass else "check",
        deadline_s = timeout_s - 300,
        checked = checked,
        groups = groups,
        cases = cases,
        tags = tags,
        visibility = visibility,
        **device_routing(name, needs, timeout_s, clock_mhz if clock_mhz > 0 else None, affinity = affinity or None)
    )

probe_diagnostics = macro(
    implementation = _probe_diagnostics_macro_impl,
    attrs = {
        "probe": attr.label(mandatory = True, configurable = False, doc = "the card's architecture's probe program"),
        "needs": attr.string_list(mandatory = True, configurable = False),
        "timeout_s": attr.int(mandatory = True, configurable = False),
        "clock_mhz": attr.int(mandatory = True, configurable = False, doc = "the one locked SM clock the cases run at; 0: UNLOCKED (the needs name no `gpu_clock_lock`, the cases run at the card's own clock, which each reports)"),
        "affinity": attr.string(default = "", configurable = False, doc = "the box affinity key (`device_routing`'s `affinity`)"),
        "checked": attr.label(configurable = False, doc = "the correctness pass's target: given, this is the full run behind it; absent, this is the pass"),
        "groups": attr.int_list(default = [], configurable = False, doc = "the manifest's groups whose cases it runs alone (a session of its own for them); empty: every group"),
        "cases": attr.string_list(default = [], configurable = False, doc = "the manifest's cases it runs alone (a lock of its own for a few cases); empty: every case of its groups"),
        "run_without_pass": attr.bool(default = False, configurable = False, doc = "the full run with no pass behind it (`cases` already passed in another session)"),
        "tags": attr.string_list(configurable = False),
    },
    doc = "A card's DIAGNOSTIC CASES (`probes/record/diagnose.py`, docs/specs/probes/diagnostics.md) on a card its `needs` route it to, at one locked clock: the correctness pass (no `checked`) or the full run behind it; every group's cases, or `groups`' alone.",
)

def _probe_profile_impl(ctx):
    commit = ctx.var.get("probe_commit", "")
    out = ctx.actions.declare_directory(ctx.label.name)
    own = device_backend(ctx)
    args = ctx.actions.args()
    args.add("--probe-bin", ctx.executable.probe)
    args.add("--out", out.path)
    args.add("--commit", commit)
    args.add("--phase", "profile")
    args.add("--deadline-s", str(ctx.attr.deadline_s))
    args.add_all("--cases", ctx.attr.cases)
    args.add("--warpline", ctx.executable._warpline)
    #: the profiler's `ncu` at its repository's root: the run's CUDA_HOME (`runner.tool` finds `ncu` there)
    args.add("--ncu-home", ctx.file._ncu.dirname)
    for spec in ctx.attr.profile:
        args.add("--profile-spec", spec)
    ctx.actions.run(
        executable = ctx.executable._diagnose,
        arguments = [args],
        inputs = depset(own.inputs + [ctx.file._ncu] + ctx.files._ncu_files),
        tools = [ctx.attr.probe[DefaultInfo].files_to_run, ctx.attr._warpline[DefaultInfo].files_to_run],
        outputs = [out],
        env = own.env,
        exec_group = DEVICE,
        mnemonic = "CardProfile",
        progress_message = "Profiling %{label}'s diagnostic cases on its card",
    )
    return [DefaultInfo(files = depset([out]))]

_probe_profile = rule(
    implementation = _probe_profile_impl,
    exec_groups = DEVICE_EXEC_GROUPS,
    attrs = {
        "probe": attr.label(mandatory = True, executable = True, cfg = "target", doc = "the card's architecture's probe program"),
        "cases": attr.string_list(mandatory = True, doc = "the cases profiled, in order, each a run of its own"),
        "profile": attr.string_list(mandatory = True, doc = "the `warpline run --profile` specs: sections, metrics, the clock and cache items"),
        "deadline_s": attr.int(mandatory = True, doc = "the seconds the runner gives the cases before it records the rest as skipped"),
        "_diagnose": attr.label(default = "//probes/record:diagnose", executable = True, cfg = config.exec(DEVICE)),
        "_warpline": attr.label(default = "//:cli", executable = True, cfg = config.exec(DEVICE)),
        "_ncu": attr.label(default = "@nsight_compute//:ncu", allow_single_file = True, cfg = config.exec(DEVICE)),
        "_ncu_files": attr.label(default = "@nsight_compute//:profiler", cfg = config.exec(DEVICE)),
    },
)

def _probe_profile_macro_impl(name, visibility, probe, cases, profile, needs, timeout_s, clock_mhz, affinity, tags):
    _probe_profile(
        name = name,
        probe = probe,
        cases = cases,
        profile = profile,
        deadline_s = timeout_s - 300,
        tags = tags,
        visibility = visibility,
        **device_routing(name, needs, timeout_s, clock_mhz, affinity = affinity or None)
    )

probe_profile = macro(
    implementation = _probe_profile_macro_impl,
    attrs = {
        "probe": attr.label(mandatory = True, configurable = False, doc = "the card's architecture's probe program"),
        "cases": attr.string_list(mandatory = True, configurable = False, doc = "the diagnostic cases profiled, in order"),
        "profile": attr.string_list(mandatory = True, configurable = False, doc = "the `warpline run --profile` specs"),
        "needs": attr.string_list(mandatory = True, configurable = False),
        "timeout_s": attr.int(mandatory = True, configurable = False),
        "clock_mhz": attr.int(mandatory = True, configurable = False, doc = "the one locked SM clock the cases run at"),
        "affinity": attr.string(default = "", configurable = False, doc = "the box affinity key (`device_routing`'s `affinity`)"),
        "tags": attr.string_list(configurable = False),
    },
    doc = "A card's PROFILED PASS (`probes/record/diagnose.py --phase profile`, docs/specs/probes/diagnostics.md#the-profiled-pass): the named diagnostic cases, each one launch inside the profiler's region in a run of the run layer of its own (`warpline run --profile`), on a card its `needs` route it to (the profiler's counters among them), at one locked clock: a session of its own, never beside the timed runs.",
)
