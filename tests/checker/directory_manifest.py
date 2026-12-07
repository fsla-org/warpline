"""A directory of units is checked as the same units listed (`warpline_check`'s `binary_directories` and `binaries`): the two
example checks over the same two cubins write the same program manifest, byte for byte. Arguments: the two manifests."""

import sys
from pathlib import Path


def main(listed, directory):
    if Path(listed).read_bytes() != Path(directory).read_bytes():
        print(f"the directory's manifest ({directory}) is not the listed units' ({listed})", file=sys.stderr)
        return 1
    print(f"the directory's manifest is the listed units': {Path(listed).stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
