"""`run_manifest`: a run manifest written as a build action (`warpline run-manifest`, docs/specs/run/run-manifest.md) from the records
and the profiler's exports a project keeps, of the kernel the profile holds or a place named. Dev only: the graph's own examples of a run (`//tests`) are made so."""

def _run_manifest_impl(ctx):
    args = ctx.actions.args()
    args.add("run-manifest")
    args.add_all(ctx.files.records, before_each = "--record")
    args.add_all(ctx.files.profiles, before_each = "--profile")
    if ctx.attr.place:
        args.add("--place", ctx.attr.place)
    inputs = ctx.files.records + ctx.files.profiles
    if ctx.file.rates:
        args.add("--rates", ctx.file.rates)
        inputs = inputs + [ctx.file.rates]
    args.add("-o", ctx.outputs.out)
    ctx.actions.run(
        executable = ctx.executable._cli,
        arguments = [args],
        inputs = inputs,
        outputs = [ctx.outputs.out],
        mnemonic = "WarplineRunManifest",
        progress_message = "warpline run-manifest %{label}",
    )
    return [DefaultInfo(files = depset([ctx.outputs.out]))]

run_manifest = rule(
    implementation = _run_manifest_impl,
    attrs = {
        "records": attr.label_list(allow_files = True, doc = "the stamped records (`--record`)"),
        "profiles": attr.label_list(allow_files = True, doc = "the profiler's exports (`--profile`)"),
        "place": attr.string(doc = "the kernel the run is of (`--place`); default: the profile's one kernel (records name none)"),
        "rates": attr.label(allow_single_file = True, doc = "the card whose rates price the run's floor (`--rates`)"),
        "out": attr.output(mandatory = True, doc = "the run manifest"),
        "_cli": attr.label(default = Label("//:cli"), executable = True, cfg = "exec"),
    },
)
