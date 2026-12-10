"""`warpline_check_test`: the checker (docs/guides/checking.md) as a Bazel test on a compiled kernel; `warpline_check`: the same as two
build actions, the manifest and then the comparison, with the manifest file a side output (docs/specs/checker/manifest.md), and
`warpline_check_actions` the same two actions for a rule of the consumer's own (the rule that links the binary, so its build
fails on a refusal). Each may judge the kernels' RUN MANIFESTS with the binary's (`runs`, docs/specs/run/run-manifest.md) against the one
declarations file; `warpline_compare_test` judges manifest files alone (a run manifest the project keeps)."""

load("@rules_python//python:defs.bzl", "py_test")
load(":test.bzl", "TIERS")

#: the checker's command, a test's `main`: `warpline/checker/__main__.py`, exported by the checker's package
_MAIN = Label("//warpline/checker:__main__.py")

def _data_args(args, data, flag, label):
    args.extend([flag, "$(rootpath %s)" % label])
    if label not in data:
        data.append(label)

def _warpline_check_test_impl(name, visibility, declare, binary, fixture, data, arch, toolkit, notices, ledger, runs, notes, lines, sources, tier, size, tags):
    if (binary == None) == (fixture == None):
        fail("warpline_check_test %s: give exactly one of binary and fixture" % name)
    args = ["check"]
    files = [declare]
    if binary:
        args.append("$(rootpath %s)" % binary)
        files.append(binary)
        if arch:
            args += ["--arch", arch]
        if toolkit:
            args += ["--toolkit", toolkit]
    else:
        sass = [f for f in data if f.name == fixture + ".sass"]
        if len(sass) != 1:
            fail("warpline_check_test %s: `data` holds the fixture's saved outputs (`%s.sass`, ...)" % (name, fixture))
        args += ["$(rootpath %s)" % sass[0], "--fixture"]
        files += data
    args += ["--declare", "$(rootpath %s)" % declare]
    for flag, label in (("--ledger", ledger), ("--notes", notes), ("--lines", lines)):
        if label:
            _data_args(args, files, flag, label)
    for flag, labels in (("--notices", notices), ("--run", runs)):
        for label in labels or []:
            _data_args(args, files, flag, label)
    if sources:
        args += ["--source-root", "."]
        files += [label for label in sources if label not in files]
    py_test(
        name = name,
        srcs = [_MAIN],
        main = _MAIN,
        args = args,
        data = files,
        deps = [Label("//:checker")],
        size = size,
        tags = tags + [tier, "check"],
        visibility = visibility,
    )

warpline_check_test = macro(
    implementation = _warpline_check_test_impl,
    attrs = {
        "declare": attr.label(mandatory = True, allow_single_file = True, configurable = False, doc = "the project's declarations file (JSON): per kernel, the findings a rule may report, and why; it may also carry `notes`, the project's own text per rule, printed after a refusal's fix"),
        "binary": attr.label(allow_single_file = True, configurable = False, doc = "the compiled kernel (an executable, a library, a fatbin or a cubin); the test needs the CUDA toolkit's `cuobjdump`, `nvdisasm` and `c++filt` (see `toolkit`)"),
        "fixture": attr.string(configurable = False, doc = "instead of `binary`, the stem of saved tool outputs (`<stem>.sass`, `<stem>.cfg.dot`, `<stem>.res`, optionally `<stem>.names`): no toolkit, no GPU"),
        "data": attr.label_list(allow_files = True, configurable = False, doc = "with `fixture`, the saved outputs' files"),
        "arch": attr.string(configurable = False, doc = "the architecture to read from a fat binary (`sm_90a`)"),
        "toolkit": attr.string(configurable = False, doc = "the toolkit's root, when it is not CUDA_HOME or on PATH"),
        "notices": attr.label_list(allow_files = True, configurable = False, doc = "the build's saved messages (ptxas and nvcc output, a file a compile): each notice is read against the notice ledger"),
        "ledger": attr.label(allow_single_file = True, configurable = False, doc = "the project's ledger file (JSON), whose rows override or add to the module's base ledger"),
        "runs": attr.label_list(allow_files = True, configurable = False, doc = "run manifests of the binary's kernels, judged with the binary's manifest against `declare`"),
        "notes": attr.label(allow_single_file = True, configurable = False, doc = "a file of notes per rule, when they are not in `declare`"),
        "lines": attr.label(allow_single_file = True, configurable = False, doc = "the binary's disassembly with source-line marks, so a finding names source lines"),
        "sources": attr.label_list(allow_files = True, configurable = False, doc = "the sources `lines` names: their `@region` markers are its regions, which the rule `region_marks` judges"),
        "tier": attr.string(default = "integration", values = TIERS, configurable = False),
        "size": attr.string(default = "medium", values = ["small", "medium", "large", "enormous"], configurable = False),
        "tags": attr.string_list(configurable = False),
    },
    doc = "Runs `warpline check` on a kernel and fails on a refusal (docs/guides/checking.md).",
)

def _warpline_compare_test_impl(name, visibility, manifests, declare, notes, ledger, summary, tier, size, tags):
    args = ["compare"]
    data = list(declare)
    for label in manifests:
        args.append("$(rootpath %s)" % label)
        if label not in data:
            data.append(label)
    for label in declare:
        args += ["--declare", "$(rootpath %s)" % label]
    for flag, label in (("--notes", notes), ("--ledger", ledger)):
        if label:
            _data_args(args, data, flag, label)
    if summary:
        args.append("--summary")
    py_test(
        name = name,
        srcs = [_MAIN],
        main = _MAIN,
        args = args,
        data = data,
        deps = [Label("//:checker")],
        size = size,
        tags = tags + [tier, "check"],
        visibility = visibility,
    )

warpline_compare_test = macro(
    implementation = _warpline_compare_test_impl,
    attrs = {
        "manifests": attr.label_list(mandatory = True, allow_files = True, configurable = False, doc = "manifest files (`warpline-run-manifest/2` or `warpline-manifest/1`), judged as one"),
        "declare": attr.label_list(mandatory = True, allow_files = True, configurable = False, doc = "the project's declarations file (JSON): its `bound`s on the run's figures, its `violations` of the profile rules, `waive`s and `coverage`; several files are read as one (`declare.joined`: a floor's bound, `warpline_floor_bound`, beside the project's coverage and waivers)"),
        "notes": attr.label(allow_single_file = True, configurable = False, doc = "a file of notes per rule, when they are not in `declare`"),
        "ledger": attr.label(allow_single_file = True, configurable = False, doc = "the project's ledger file, for the rule names its rows count under"),
        "summary": attr.bool(default = False, configurable = False, doc = "the log opens with the comparison's summary (`compare --summary`: a line a kernel)"),
        "tier": attr.string(default = "integration", values = TIERS, configurable = False),
        "size": attr.string(default = "medium", values = ["small", "medium", "large", "enormous"], configurable = False),
        "tags": attr.string_list(configurable = False),
    },
    doc = "Runs `warpline compare` on manifest files and fails on a refusal: a run manifest the project keeps (a file a run of the kernel wrote, `warpline run-manifest`), alone or with others, judged against its declarations. No GPU, no toolkit.",
)

def _toolkit_root(files):
    """The root of the toolkit whose files these are: the directory above its `bin/cuobjdump`."""
    for file in files:
        if file.path.endswith("/bin/cuobjdump"):
            return file.path[:-len("/bin/cuobjdump")]
    fail("warpline_check: the toolkit has no bin/cuobjdump")

#: what a rule that calls `warpline_check_actions` adds to its attributes: the checker's command, built for the host the actions
#: run on (`ctx.attr._warpline_cli`)
WARPLINE_CHECK_ATTRS = {
    "_warpline_cli": attr.label(default = Label("//:checker_cli"), executable = True, cfg = "exec"),
}

def _manifest_each(template_ctx, *, input_directories, output_directories, tools, additional_inputs, additional_params):
    """A MANIFEST A FILE of a directory of compiled units (`binary_directories`): each unit's own action, as a listed unit's -- the
    program's saved messages, ledger and line marks, and its own saved messages, the file of the notices' directory whose name
    starts with the unit's stem."""
    saved = {f.basename.split(".", 1)[0]: f for f in input_directories["notices"].children} if "notices" in input_directories else {}
    for unit in input_directories["units"].children:
        stem = unit.basename.split(".", 1)[0]
        manifest = template_ctx.declare_file(stem + ".manifest.json", directory = output_directories["manifests"])
        run = template_ctx.args()
        run.add("manifest")
        run.add(unit)
        run.add("-o", manifest)
        run.add("--allow-empty")
        if additional_params["arch"]:
            run.add("--arch", additional_params["arch"])
        if additional_params["toolkit"]:
            run.add("--toolkit", additional_params["toolkit"])
        own = [saved[stem]] if stem in saved else []
        run.add_all(additional_inputs["notices"], before_each = "--notices")
        run.add_all(own, before_each = "--notices")
        for flag in ("ledger", "lines"):
            if flag in additional_inputs:
                run.add("--" + flag, additional_inputs[flag])
        if additional_params["sources"]:
            run.add("--source-root", ".")
        template_ctx.run(
            executable = tools["cli"],
            arguments = [run],
            inputs = depset(
                [unit] + own + [additional_inputs[flag] for flag in ("ledger", "lines") if flag in additional_inputs],
                transitive = [additional_inputs["toolkit"], additional_inputs["notices"], additional_inputs["sources"]],
            ),
            outputs = [manifest],
        )

def warpline_check_actions(ctx, name, binary = None, declarations = None, arch = None, toolkit = [], notices = [], ledger = None, notes = None, lines = None, runs = [], binaries = [], binary_directories = [], unit_notices = {}, sources = [], summary = False):
    """THE CHECKER AS TWO BUILD ACTIONS of the calling rule: the MANIFEST of `binary`, then its COMPARISON with the declarations
    (and the kernels' run manifests). The comparison's action fails on a refusal, printing it, so whatever depends on its output
    (the rule's own default outputs, say) is not built while one stands. The rule carries `WARPLINE_CHECK_ATTRS`.

    Args:
      ctx: the calling rule's context.
      name: the outputs' stem in the rule's package: `<name>.manifest.json` (the manifest, docs/specs/checker/manifest.md) and
        `<name>.check.txt` (the comparison's text).
      binary: the File of the compiled kernel (an executable, a library, a fatbin or a cubin).
      binaries: instead of `binary`, the Files of several compiled units (objects, cubins) that are one program: a MANIFEST of each, its own
        action (`<name>.<stem>.manifest.json`, a unit's stem its file's name without extension, so the stems are distinct), the units' actions
        independent of each other, and one COMPARISON of all of them judged as one (the checkers read the manifests as one). A change to
        one unit re-reads that unit's manifest alone.
      unit_notices: with `binaries`, a unit's own saved messages, `{binary File: [notice Files]}`, read in its manifest (`notices` are read by each).
      binary_directories: beside `binaries`, DIRECTORIES of compiled units whose files the build knows only when it runs (a rule's
        `declare_directory`, filled by per-file actions), each `struct(units = the directory, notices = the directory of the units'
        saved messages or None)`: a MANIFEST A FILE, each its own action declared once the directory is built
        (`ctx.actions.map_directory`), into `<name>.<directory's name>.manifests`; a unit's notices are the file of `notices`
        whose name starts with the unit's stem (its name up to the first dot).
      declarations: the File of the declarations (JSON, docs/guides/declaring.md), for the one architecture read, or a list
        of Files read as one (`compare --declare A --declare B`): the declarations every architecture shares beside one
        architecture's own.
      arch: the image to read from a fat binary (`sm_90a`).
      toolkit: the CUDA toolkit's Files, whose `bin/` holds `cuobjdump`, `nvdisasm` and `cu++filt` (none: the tools on PATH).
      notices: the Files of the build's saved messages, a file a compile.
      ledger: the File of the project's ledger.
      notes: the File of the project's notes per rule, when they are not in the declarations.
      lines: the File of the disassembly with source-line marks.
      sources: the Files of the sources `lines` names: their `@region` markers are the kernels' regions, which the rule
        `region_marks` judges (each manifest's action reads them under its working directory, `--source-root .`).
      runs: the Files of run manifests of the binary's kernels.
      summary: True for a third action, THE SUMMARY (`<name>.summary.txt`): the comparison's summary and its refusals
        (`compare --summary`), written and printed whatever it refused, failing only where a file is not usable.

    Returns:
      struct(manifest = the manifest's File (with `binaries`, the units' merged), units = the units' manifests' Files, report = the comparison's File,
      summary = the summary's File, or None without `summary`).
      A RULE THAT BUILDS ITS BINARY WHATEVER THE CHECKER FINDS leaves `report` out of its default outputs: the manifest is then the
      build's and the comparison an action nothing asks for, the project judging the manifest with a test (`warpline_compare_test`
      over the manifest and the declarations), so a refusal is a test's failure; what must not exist unchecked (a package that
      ships) asks for `report`.
    """
    cli = ctx.attr._warpline_cli[DefaultInfo].files_to_run
    declared = declarations if type(declarations) == "list" else [declarations]
    if (binary == None) == (not (binaries or binary_directories)):
        fail("warpline_check_actions %s: give exactly one of binary and binaries (with `binary_directories`, directories of units)" % name)

    # ACTION 1, THE MANIFEST of each binary: what each rule found on each kernel of it, written whole whatever it found.
    manifests = []
    for unit in ([binary] if binary else binaries):
        manifest = ctx.actions.declare_file(name + ".manifest.json" if binary else "%s.units/%s.manifest.json" % (name, unit.basename.rsplit(".", 1)[0]))
        saved = notices + unit_notices.get(unit, [])
        run = ctx.actions.args()
        run.add("manifest")
        run.add(unit)
        run.add("-o", manifest)
        if binaries:
            run.add("--allow-empty")
        if arch:
            run.add("--arch", arch)
        if toolkit:
            run.add("--toolkit", _toolkit_root(toolkit))
        run.add_all(saved, before_each = "--notices")
        for flag, file in (("--ledger", ledger), ("--lines", lines)):
            if file:
                run.add(flag, file)
        if sources:
            run.add("--source-root", ".")
        ctx.actions.run(
            executable = cli,
            arguments = [run],
            inputs = depset([unit] + saved + [f for f in (ledger, lines) if f], transitive = [depset(toolkit), depset(sources)]),
            outputs = [manifest],
            mnemonic = "WarplineManifest",
            progress_message = "warpline manifest %{label} (" + name + ")" if binary else "warpline manifest " + unit.short_path,
        )
        manifests.append(manifest)

    # A MANIFEST A FILE of each directory of units, its actions declared once the directory is built
    for held in binary_directories:
        made = ctx.actions.declare_directory("%s.units/%s.manifests" % (name, held.units.basename))
        ctx.actions.map_directory(
            input_directories = {"units": held.units} | ({"notices": held.notices} if held.notices else {}),
            output_directories = {"manifests": made},
            tools = {"cli": cli},
            additional_inputs = {"toolkit": depset(toolkit), "notices": depset(notices), "sources": depset(sources)} | {
                flag: file
                for flag, file in (("ledger", ledger), ("lines", lines))
                if file
            },
            additional_params = {"arch": arch or "", "toolkit": _toolkit_root(toolkit) if toolkit else "", "sources": bool(sources)},
            mnemonic = "WarplineManifest",
            implementation = _manifest_each,
        )
        manifests.append(made)

    # THE MERGE of the units' manifests, the program's one manifest (`<name>.manifest.json`): a cheap action over small files
    unit_manifests = manifests
    if binaries or binary_directories:
        merged = ctx.actions.declare_file(name + ".manifest.json")
        join = ctx.actions.args()
        join.add("merge-manifests")
        join.add_all(unit_manifests)
        join.add("-o", merged)
        ctx.actions.run(
            executable = cli,
            arguments = [join],
            inputs = unit_manifests,
            outputs = [merged],
            mnemonic = "WarplineMerge",
            progress_message = "warpline merge %{label} (" + name + ")",
        )
        manifests = [merged]

    # ACTION 2, THE COMPARISON: the manifest (and the kernels' run manifests) against the declarations; a refusal fails the
    # build and prints itself.
    report = ctx.actions.declare_file(name + ".check.txt")
    judge = ctx.actions.args()
    judge.add("compare")
    judge.add_all(manifests)
    judge.add_all(runs)
    judge.add_all(declared, before_each = "--declare")
    for flag, file in (("--ledger", ledger), ("--notes", notes)):
        if file:
            judge.add(flag, file)
    ctx.actions.run_shell(
        tools = [cli],
        arguments = [judge],
        inputs = manifests + declared + runs + [f for f in (ledger, notes) if f],
        outputs = [report],
        command = '"%s" "$@" > "%s"; status=$?; if [ $status -ne 0 ]; then cat "%s"; fi; exit $status' % (
            cli.executable.path,
            report.path,
            report.path,
        ),
        mnemonic = "WarplineCompare",
        progress_message = "warpline compare %{label} (" + name + ")",
    )
    # ACTION 3, THE SUMMARY: the same comparison with its summary, written and printed refused or not (a file not usable fails it)
    shown = None
    if summary:
        shown = ctx.actions.declare_file(name + ".summary.txt")
        ctx.actions.run_shell(
            tools = [cli],
            arguments = [judge, "--summary"],
            inputs = manifests + declared + runs + [f for f in (ledger, notes) if f],
            outputs = [shown],
            command = '"%s" "$@" > "%s"; status=$?; cat "%s"; [ $status -le 1 ]' % (cli.executable.path, shown.path, shown.path),
            mnemonic = "WarplineSummary",
            progress_message = "warpline summary %{label} (" + name + ")",
        )
    return struct(manifest = manifests[0], units = unit_manifests, report = report, summary = shown)

def _warpline_check_impl(ctx):
    checked = warpline_check_actions(
        ctx,
        name = ctx.label.name,
        binary = ctx.file.binary,
        binaries = ctx.files.binaries,
        binary_directories = [struct(units = held, notices = None) for held in ctx.files.binary_directories],
        declarations = ctx.files.declarations,
        arch = ctx.attr.arch,
        toolkit = ctx.files.toolkit,
        notices = ctx.files.notices,
        ledger = ctx.file.ledger,
        notes = ctx.file.notes,
        lines = ctx.file.lines,
        sources = ctx.files.sources,
        runs = ctx.files.runs,
        summary = True,
    )
    return [
        DefaultInfo(files = depset([checked.report])),
        OutputGroupInfo(manifest = depset([checked.manifest]), summary = depset([checked.summary])),
    ]

_warpline_check = rule(
    implementation = _warpline_check_impl,
    attrs = WARPLINE_CHECK_ATTRS | {
        "binary": attr.label(allow_single_file = True),
        "binaries": attr.label_list(allow_files = True),
        "binary_directories": attr.label_list(allow_files = True),
        "declarations": attr.label_list(allow_files = [".json"], mandatory = True),
        "arch": attr.string(),
        "toolkit": attr.label(allow_files = True),
        "notices": attr.label_list(allow_files = True),
        "ledger": attr.label(allow_single_file = True),
        "runs": attr.label_list(allow_files = True),
        "notes": attr.label(allow_single_file = True),
        "lines": attr.label(allow_single_file = True),
        "sources": attr.label_list(allow_files = True),
    },
)

def _warpline_check_macro_impl(name, visibility, declarations, binary, binaries, binary_directories, arch, toolkit, notices, ledger, runs, notes, lines, sources, tags):
    _warpline_check(
        name = name,
        binary = binary,
        binaries = binaries,
        binary_directories = binary_directories,
        declarations = declarations,
        arch = arch,
        toolkit = toolkit,
        notices = notices,
        ledger = ledger,
        runs = runs,
        notes = notes,
        lines = lines,
        sources = sources,
        tags = tags,
        visibility = visibility,
    )

warpline_check = macro(
    implementation = _warpline_check_macro_impl,
    attrs = {
        "declarations": attr.label_list(mandatory = True, allow_files = [".json"], doc = "the project's declarations files (JSON, docs/guides/declaring.md), read as one: for the binary's build target, which is one architecture, so a declaration carries none, the declarations every architecture shares beside one architecture's own"),
        "binary": attr.label(allow_single_file = True, doc = "the compiled kernel (an executable, a library, a fatbin or a cubin)"),
        "binaries": attr.label_list(allow_files = True, doc = "instead of `binary`, the compiled units of one program: each unit's manifest is an action of its own (`<name>.units/<unit>.manifest.json`), merged into `<name>.manifest.json` (the output group `manifest`)"),
        "binary_directories": attr.label_list(allow_files = True, doc = "beside or instead of `binaries`, labels whose file is a DIRECTORY of compiled units, for a program whose units the build learns only when it runs: a manifest a file of the directory, each its own action"),
        "arch": attr.string(doc = "the image to read from a fat binary"),
        "toolkit": attr.label(allow_files = True, doc = "the CUDA toolkit's files, whose `bin/` holds `cuobjdump`, `nvdisasm` and `cu++filt`"),
        "notices": attr.label_list(allow_files = True, doc = "the build's saved messages, a file a compile"),
        "ledger": attr.label(allow_single_file = True),
        "runs": attr.label_list(allow_files = True, doc = "run manifests of the binary's kernels (docs/specs/run/run-manifest.md)"),
        "notes": attr.label(allow_single_file = True),
        "lines": attr.label(allow_single_file = True, doc = "the disassembly with source-line marks, so a finding names source lines"),
        "sources": attr.label_list(allow_files = True, doc = "the sources it names, whose `@region` markers the rule `region_marks` judges the kernels' regions by"),
        "tags": attr.string_list(configurable = False),
    },
    doc = "The checker as two build actions on a compiled kernel: the MANIFEST of the binary, then its COMPARISON (with the kernels' run manifests, `runs`) with the declarations. A refusal fails the build, printing itself; `bazel build :name` succeeds when nothing is refused. Its default output is the comparison's text, `<name>.check.txt`; the manifest file (`<name>.manifest.json`, docs/specs/checker/manifest.md) is the output group `manifest`, and the output group `summary` is THE SUMMARY (`<name>.summary.txt`, `compare --summary`).",
)
