"""The example kernels, compiled with the pinned toolkit (`@cuda_tools`, MODULE.bazel), nvcc's host compiler the build's
C++ toolchain (warpline's own build registers the pinned one, MODULE.bazel's `host_toolchain`): no CUDA and no compiler of
the machine's."""

load("@bazel_tools//tools/build_defs/cc:action_names.bzl", "ACTION_NAMES")
load("@rules_cc//cc:find_cc_toolchain.bzl", "find_cc_toolchain", "use_cc_toolchain")
load("@rules_cc//cc/common:cc_common.bzl", "cc_common")

#: the pinned toolkit's tools and files: the compiler, the object tools and the toolkit's files
_NVCC = Label("@cuda_tools//:bin/nvcc")
_CUOBJDUMP = Label("@cuda_tools//:bin/cuobjdump")
_NVDISASM = Label("@cuda_tools//:bin/nvdisasm")
_CUFILT = Label("@cuda_tools//:bin/cu++filt")
_TOOLKIT = Label("@cuda_tools//:toolkit")

#: the build's C++ toolchain, which nvcc drives as its host compiler (`-ccbin`): a target of its own, so every compile
#: takes its files
_HOST_CC = Label("//examples:host_cc")

def _host_compiler_impl(ctx):
    cc_toolchain = find_cc_toolchain(ctx)
    features = cc_common.configure_features(
        ctx = ctx,
        cc_toolchain = cc_toolchain,
        requested_features = ctx.features,
        unsupported_features = ctx.disabled_features,
    )
    driver = cc_common.get_tool_for_action(feature_configuration = features, action_name = ACTION_NAMES.cpp_compile)
    return [
        platform_common.TemplateVariableInfo({"HOST_CC": driver}),
        DefaultInfo(files = cc_toolchain.all_files),
    ]

host_compiler = rule(
    implementation = _host_compiler_impl,
    fragments = ["cpp"],
    toolchains = use_cc_toolchain(),
    doc = "The build's C++ compiler driver as `$(HOST_CC)`, the toolchain's files the target's: a rule that runs nvcc " +
          "names it in `toolchains` and `tools`, so nvcc's `-ccbin` is the registered toolchain's, never the machine's.",
)

#: a listing's source paths cut to what follows the build's execution root, at the write: `.../execroot/<workspace>/` (a local
#: sandbox's), `/buildbuddy-execroot/` (the remote executor's) and `/work/` (the router desk worker's action root) all name the
#: same `examples/checker/k.cu`
CUT_EXECROOT = " | sed -E 's#\"([^\"]*/(execroot/[^/\"]+|buildbuddy-execroot)|/work)/#\"#g'"

_TOOL_ATTRS = {
    "_nvcc": attr.label(default = _NVCC, allow_single_file = True, cfg = "exec"),
    "_cuobjdump": attr.label(default = _CUOBJDUMP, allow_single_file = True, cfg = "exec"),
    "_nvdisasm": attr.label(default = _NVDISASM, allow_single_file = True, cfg = "exec"),
    "_cufilt": attr.label(default = _CUFILT, allow_single_file = True, cfg = "exec"),
    "_toolkit": attr.label(default = _TOOLKIT, cfg = "exec"),
    "_host_cc": attr.label(default = _HOST_CC, cfg = "exec"),
}

def _tools(ctx):
    """The tools of a compile: nvcc, the object tools, the toolkit's files and the host compiler's."""
    return depset(
        [ctx.file._nvcc, ctx.file._cuobjdump, ctx.file._nvdisasm, ctx.file._cufilt],
        transitive = [ctx.attr._toolkit[DefaultInfo].files, ctx.attr._host_cc[DefaultInfo].files],
    )

def _nvcc(ctx):
    host_cc = ctx.attr._host_cc[platform_common.TemplateVariableInfo].variables["HOST_CC"]
    return "%s -ccbin %s" % (ctx.file._nvcc.path, host_cc)

def _shell(ctx, command, inputs, outputs, tools, mnemonic):
    ctx.actions.run_shell(
        command = command,
        inputs = inputs,
        outputs = outputs,
        tools = tools,
        mnemonic = mnemonic,
        progress_message = "%s %%{label}" % mnemonic,
    )

def _kernel_outputs_impl(ctx):
    src = ctx.file.src
    inputs = [src] + ctx.files.hdrs
    tools = _tools(ctx)
    info = (" --generate-line-info" if ctx.outputs.lines else "") + "".join([" -I" + i for i in ctx.attr.includes])
    cuobjdump = ctx.file._cuobjdump.path
    nvdisasm = ctx.file._nvdisasm.path
    cubin = ctx.outputs.cubin.path
    _shell(
        ctx,
        "%s -arch=%s%s -cubin %s -o %s -Xptxas -v,--warn-on-spills,--warn-on-local-memory-usage 2> %s" % (
            _nvcc(ctx),
            ctx.attr.arch,
            info,
            src.path,
            cubin,
            ctx.outputs.ptxas.path,
        ),
        inputs,
        [ctx.outputs.cubin, ctx.outputs.ptxas],
        tools,
        "NvccCubin",
    )
    from_cubin = [ctx.outputs.cubin]
    _shell(ctx, "%s -sass %s > %s" % (cuobjdump, cubin, ctx.outputs.sass.path), from_cubin, [ctx.outputs.sass], tools, "CuobjdumpSass")
    _shell(ctx, "%s -bbcfg -poff %s > %s" % (nvdisasm, cubin, ctx.outputs.cfg.path), from_cubin, [ctx.outputs.cfg], tools, "NvdisasmCfg")
    _shell(ctx, "%s -res-usage %s > %s" % (cuobjdump, cubin, ctx.outputs.res.path), from_cubin, [ctx.outputs.res], tools, "CuobjdumpRes")
    _shell(
        ctx,
        "%s -sass %s | grep 'Function :' | sed -e 's/^.*Function : *//' -e 's/[[:space:]].*$//' | %s > %s" % (
            cuobjdump,
            cubin,
            ctx.file._cufilt.path,
            ctx.outputs.names.path,
        ),
        from_cubin,
        [ctx.outputs.names],
        tools,
        "CuobjdumpNames",
    )
    outs = [ctx.outputs.cubin, ctx.outputs.ptxas, ctx.outputs.sass, ctx.outputs.cfg, ctx.outputs.res, ctx.outputs.names]
    for out, flag, cut in [
        (ctx.outputs.lines, "--print-line-info", CUT_EXECROOT),
        (ctx.outputs.life, "--print-life-ranges", ""),
        (ctx.outputs.inline, "--print-line-info-inline", CUT_EXECROOT),
    ]:
        if out:
            _shell(ctx, "%s %s %s%s > %s" % (nvdisasm, flag, cubin, cut, out.path), from_cubin, [out], tools, "NvdisasmListing")
            outs.append(out)
    return [DefaultInfo(files = depset(outs))]

_kernel_outputs = rule(
    implementation = _kernel_outputs_impl,
    attrs = _TOOL_ATTRS | {
        "src": attr.label(mandatory = True, allow_single_file = [".cu", ".ptx"]),
        "hdrs": attr.label_list(allow_files = True),
        "arch": attr.string(mandatory = True),
        "includes": attr.string_list(),
        "cubin": attr.output(mandatory = True),
        "ptxas": attr.output(mandatory = True),
        "sass": attr.output(mandatory = True),
        "cfg": attr.output(mandatory = True),
        "res": attr.output(mandatory = True),
        "names": attr.output(mandatory = True),
        "lines": attr.output(),
        "life": attr.output(),
        "inline": attr.output(),
    },
)

def _kernel_outputs_macro_impl(name, visibility, src, arch, lines, life, inline, hdrs, includes, tags):
    _kernel_outputs(
        name = name,
        src = src,
        arch = arch,
        hdrs = hdrs,
        includes = includes,
        cubin = name + ".cubin",
        ptxas = name + ".ptxas",
        sass = name + ".sass",
        cfg = name + ".cfg.dot",
        res = name + ".res",
        names = name + ".names",
        lines = name + ".lines" if lines else None,
        life = name + ".life" if life else None,
        inline = name + ".inline" if inline else None,
        tags = tags,
        visibility = visibility,
    )

kernel_outputs = macro(
    implementation = _kernel_outputs_macro_impl,
    attrs = {
        "src": attr.label(mandatory = True, allow_single_file = [".cu", ".ptx"], configurable = False),
        "arch": attr.string(mandatory = True, configurable = False),
        "lines": attr.bool(default = False, configurable = False, doc = "compile with line information: `<name>.lines`"),
        "life": attr.bool(default = False, configurable = False, doc = "`<name>.life`: nvdisasm's life ranges"),
        "inline": attr.bool(default = False, configurable = False, doc = "`<name>.inline`: nvdisasm's line information with the inline frames"),
        "hdrs": attr.label_list(allow_files = True, configurable = False, doc = "the headers the kernel includes"),
        "includes": attr.string_list(configurable = False, doc = "the directories they are found under"),
        "tags": attr.string_list(configurable = False),
    },
    doc = "The checker's saved tool outputs of one example kernel (a `.cu`, or a `.ptx` nvcc hands the assembler as written), " +
          "regenerated: `<name>.cubin` (the binary `warpline_check` reads), " +
          "`.sass`, `.cfg.dot`, `.res`, `.names` and `.ptxas` (the same recipe docs/specs/checker/model.md gives by hand).",
)

def _host_and_device_binary_impl(ctx):
    src = ctx.file.src
    tools = _tools(ctx)
    includes = [ctx.expand_make_variables("includes", i, {}) for i in ctx.attr.includes]
    gencode = " ".join(["-gencode arch=compute_%s,code=sm_%s" % (a[3:], a[3:]) for a in ctx.attr.archs])
    nvcc = ctx.file._nvcc.path
    _shell(
        ctx,
        "%s -std=c++17 %s -L$(dirname %s)/../lib %s %s -o %s" % (
            _nvcc(ctx),
            gencode,
            nvcc,
            " ".join(["-I" + i for i in includes]),
            src.path,
            ctx.outputs.bin.path,
        ),
        [src] + ctx.files.hdrs,
        [ctx.outputs.bin],
        tools,
        "NvccBinary",
    )
    _shell(ctx, "%s -sass %s > %s" % (ctx.file._cuobjdump.path, ctx.outputs.bin.path, ctx.outputs.sass.path), [ctx.outputs.bin], [ctx.outputs.sass], tools, "CuobjdumpSass")
    return [DefaultInfo(files = depset([ctx.outputs.bin, ctx.outputs.sass]))]

_host_and_device_binary = rule(
    implementation = _host_and_device_binary_impl,
    attrs = _TOOL_ATTRS | {
        "src": attr.label(mandatory = True, allow_single_file = [".cu"]),
        "hdrs": attr.label_list(allow_files = True),
        "archs": attr.string_list(mandatory = True),
        "includes": attr.string_list(),
        "bin": attr.output(mandatory = True),
        "sass": attr.output(mandatory = True),
    },
)

def _host_and_device_binary_macro_impl(name, visibility, src, archs, includes, hdrs, tags):
    _host_and_device_binary(
        name = name,
        src = src,
        archs = archs,
        includes = includes,
        hdrs = hdrs,
        bin = name + ".bin",
        sass = name + ".sass",
        tags = tags,
        visibility = visibility,
    )

host_and_device_binary = macro(
    implementation = _host_and_device_binary_macro_impl,
    attrs = {
        "src": attr.label(mandatory = True, allow_single_file = [".cu"], configurable = False),
        "archs": attr.string_list(mandatory = True, configurable = False, doc = "one SASS image for each (`sm_80`, `sm_90a`, ...), so each of those GPUs runs it with no JIT"),
        "includes": attr.string_list(mandatory = True, configurable = False),
        "hdrs": attr.label_list(mandatory = True, allow_files = True, configurable = False),
        "tags": attr.string_list(configurable = False),
    },
    doc = "An example program (host and device code in one `.cu`), compiled by nvcc: `<name>.bin`, and `<name>.sass`, what `cuobjdump -sass` prints of it, every image.",
)

def _kernel_outputs_each_impl(name, visibility, srcs, arch, lines, hdrs, includes, tags):
    for src in srcs:
        kernel_outputs(
            name = "%s.%s" % (name, src.name.rsplit("/", 1)[-1].rsplit(".", 1)[0]),
            src = src,
            arch = arch,
            lines = lines,
            hdrs = hdrs,
            includes = includes,
            tags = tags,
            visibility = visibility,
        )

kernel_outputs_each = macro(
    implementation = _kernel_outputs_each_impl,
    attrs = {
        "srcs": attr.label_list(mandatory = True, allow_files = [".cu", ".ptx"], configurable = False, doc = "the kernels' sources (CUDA or PTX), each its own `kernel_outputs` named `<name>.<the file's stem>`"),
        "arch": attr.string(mandatory = True, configurable = False),
        "lines": attr.bool(default = False, configurable = False),
        "hdrs": attr.label_list(allow_files = True, configurable = False),
        "includes": attr.string_list(configurable = False),
        "tags": attr.string_list(configurable = False),
    },
    doc = "`kernel_outputs` of each of `srcs`, named `<name>.<stem>`.",
)
