"""`warpline_listing`: a built library's LISTINGS as a build action -- its line listing (`<name>.lines`, the default output: every
cubin of one architecture the library embeds, extracted by `cuobjdump -xelf all` and listed by `nvdisasm -gi -c`, each
instruction under its `//## File` source line and the lines it was inlined at, concatenated in the cubins' name order, under
a first line that names the library's BUILD, the sha256 of its bytes and its name: `warpline.manifest.LISTING_MARK`), what a
session groups a profile's samples by into the kernel's regions (`warpline_session(library = ...)`), and its SASS
(`<name>.sass`, the output group `sass`: `cuobjdump -sass` of the library, the toolkit's `nvdisasm` first on the search path),
a SASS diff's text, and the same line listing with each instruction's encoding words (`<name>.encoded.lines`, the output group
`encoded`: `nvdisasm -gi -c -hex`), which `sass-diff --encoding` and `chain` read the scheduling bits and scoreboards from. The library is built with `--generate-line-info` (`-lineinfo`) for its lines to name sources; the tools are
the workspace's toolkit's, never the machine's."""

_LIST = """\
set -euo pipefail
cuobjdump="$PWD/$1" nvdisasm="$PWD/$2" library="$PWD/$3" lines="$PWD/$4" sass="$PWD/$5" arch="$6" encoded="$PWD/$7"
work="$lines.cubins"
mkdir -p "$work"
(cd "$work" && "$cuobjdump" -xelf all "$library" > /dev/null)
found=$(cd "$work" && ls | grep -F ".$arch." | sort || true)
if [ -z "$found" ]; then
  echo "warpline_listing: $3 embeds no $arch cubin to list" >&2
  exit 1
fi
digest=$(sha256sum "$library")
printf '// warpline-listing: sha256 %s %s\n' "${digest%% *}" "$(basename "$library")" > "$lines"
cp "$lines" "$encoded"
for cubin in $found; do
  "$nvdisasm" -gi -c "$work/$cubin" >> "$lines"
  "$nvdisasm" -gi -c -hex "$work/$cubin" >> "$encoded"
done
rm -rf "$work"
PATH="$(dirname "$nvdisasm"):$PATH" "$cuobjdump" -sass "$library" > "$sass"
"""

def _tool(files, name):
    """The toolkit's `bin/<name>`."""
    found = [f for f in files if f.path.endswith("/bin/" + name)]
    if len(found) != 1:
        fail("warpline_listing: the toolkit holds %d `bin/%s`, not one" % (len(found), name))
    return found[0]

def _listing_impl(ctx):
    files = ctx.files.library
    shared = [f for f in files if f.extension == "so"] if len(files) > 1 else files
    if len(shared) != 1:
        fail("%s: %s is %d shared objects, not one library" % (ctx.label, ctx.attr.library.label, len(shared)))
    cuobjdump, nvdisasm = _tool(ctx.files.toolkit, "cuobjdump"), _tool(ctx.files.toolkit, "nvdisasm")
    lines = ctx.actions.declare_file(ctx.label.name + ".lines")
    sass = ctx.actions.declare_file(ctx.label.name + ".sass")
    encoded = ctx.actions.declare_file(ctx.label.name + ".encoded.lines")
    ctx.actions.run_shell(
        command = _LIST,
        arguments = [cuobjdump.path, nvdisasm.path, shared[0].path, lines.path, sass.path, ctx.attr.arch, encoded.path],
        inputs = [shared[0]],
        tools = [cuobjdump, nvdisasm],
        outputs = [lines, sass, encoded],
        mnemonic = "WarplineListing",
        progress_message = "warpline listing %{label}",
    )
    return [DefaultInfo(files = depset([lines])), OutputGroupInfo(sass = depset([sass]), encoded = depset([encoded]))]

warpline_listing = rule(
    implementation = _listing_impl,
    attrs = {
        "library": attr.label(mandatory = True, allow_files = True, doc = "the built library (its one shared object, `.so`, " +
                                                                           "where it builds several files) or program"),
        "toolkit": attr.label(mandatory = True, allow_files = True, cfg = "exec",
                              doc = "the workspace's CUDA toolkit's files, whose `bin/` holds `cuobjdump` and `nvdisasm`"),
        "arch": attr.string(mandatory = True, doc = "the architecture whose cubins the line listing lists (`sm_100a`): the library's own, never a default"),
    },
    doc = "A library's line listing (`<name>.lines`, `nvdisasm -gi -c` of its cubins of `arch`), its SASS (`<name>.sass`, " +
          "the output group `sass`) and its encoded line listing (`<name>.encoded.lines`, the output group `encoded`).",
)
