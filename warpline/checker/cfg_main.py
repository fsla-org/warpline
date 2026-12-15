"""python -m warpline.checker.cfg_main LISTING [options]: the `cfg` verb alone (`bazel run @warpline//:cfg`)."""
import sys

from warpline.checker import cli
from warpline.command import run

if __name__ == "__main__":
    sys.argv[1:1] = ["cfg"]
    run([cli], prog="cfg")
