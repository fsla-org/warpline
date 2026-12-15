"""python -m warpline.checker.chain_main LISTING --at PC [options]: the `chain` verb alone (`bazel run @warpline//:chain`)."""
import sys

from warpline.checker import cli
from warpline.command import run

if __name__ == "__main__":
    sys.argv[1:1] = ["chain"]
    run([cli], prog="chain")
