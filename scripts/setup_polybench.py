#!/usr/bin/env python3
"""Install the exact upstream PolyBench/C 3.2 used by the experiments."""

import argparse
import hashlib
import io
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
URL = "https://www.cs.colostate.edu/~pouchet/software/polybench/download/polybench-c-3.2.tar.gz"
SHA256 = "1caddda5806dbe5556e0bbb4e367846a2470e6c677e5d872bdb16ace36a571f7"
ARCHIVE_ROOT = "polybench-c-3.2"
MAX_ARCHIVE_BYTES = 1024 * 1024


def has_polybench_32(destination):
    readme = destination / "README"
    return (
        readme.is_file()
        and any("PolyBench/C 3.2" in line for line in
                readme.read_text(encoding="utf-8", errors="replace").splitlines()[:3])
        and (destination / "utilities/polybench.c").is_file()
    )


def install(destination, archive=None):
    if destination.exists():
        if has_polybench_32(destination):
            print(f"PolyBench/C 3.2 is already installed in {destination}")
            return
        raise ValueError(f"Choose a new destination or move the existing files in {destination}.")

    if archive is None:
        with urlopen(URL, timeout=30) as response:
            data = response.read(MAX_ARCHIVE_BYTES + 1)
    else:
        with archive.open("rb") as stream:
            data = stream.read(MAX_ARCHIVE_BYTES + 1)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("PolyBench archive checksum differs from the experimental archive.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        root = Path(temporary)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as bundle:
            for member in bundle:
                path = PurePosixPath(member.name)
                if not path.parts or path.parts[0] != ARCHIVE_ROOT or ".." in path.parts:
                    raise ValueError(f"Unexpected archive path: {member.name}")
                output = root.joinpath(*path.parts)
                if member.isdir():
                    output.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    output.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.extractfile(member) as source, output.open("xb") as stream:
                        stream.write(source.read())
                    output.chmod(member.mode & 0o755)
                else:
                    raise ValueError(f"Unexpected archive member: {member.name}")
        extracted = root / ARCHIVE_ROOT
        if not has_polybench_32(extracted):
            raise ValueError("The archive does not contain a complete PolyBench/C 3.2 installation.")
        extracted.rename(destination)
    print(f"Installed PolyBench/C 3.2 in {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=ROOT / "benchmarks/polybench")
    parser.add_argument("--archive", type=Path, help="Use a local copy of the verified upstream archive.")
    args = parser.parse_args()
    try:
        install(args.destination.resolve(), args.archive)
    except (OSError, ValueError, tarfile.TarError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
