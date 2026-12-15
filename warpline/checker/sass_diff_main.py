"""python -m warpline.checker.sass_diff_main OLD NEW [options]: the `sass-diff` verb alone (`bazel run @warpline//:sass_diff`)."""
import sys

from warpline.checker import cli
from warpline.command import run

if __name__ == "__main__":
    sys.argv[1:1] = ["sass-diff"]
    run([cli], prog="sass_diff")
