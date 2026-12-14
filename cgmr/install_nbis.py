"""Build only the NBIS 5.0.0 libraries and the two recognizer executables."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

from replication.integrity import file_hash, write_json

from .common import output_root

ARCHIVE_SHA256 = "0adf8ab0f6b0e4208de50ca00ba21d3d77112ecd66288757ddfed21f6bee92c3"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, required=True)
    args = parser.parse_args()
    if file_hash(args.archive) != ARCHIVE_SHA256:
        raise ValueError("NBIS 5.0.0 source archive SHA-256 mismatch.")
    build = output_root(args.build_dir, [args.archive, args.prefix])
    prefix = output_root(args.prefix, [args.archive, build])
    if any((prefix / "bin" / name).exists() for name in ("mindtct", "bozorth3")):
        raise FileExistsError("NBIS executables already exist; use a fresh --prefix or your existing installation.")
    source = build / "Rel_5.0.0"
    if source.exists():
        raise FileExistsError("Use a new --build-dir; do not mix NBIS builds.")
    with ZipFile(args.archive) as archive:
        for member in archive.infolist():
            target = (build / member.filename).resolve()
            if not target.is_relative_to(build):
                raise ValueError(f"Unsafe NBIS archive path: {member.filename}")
        archive.extractall(build)
    if not (source / "setup.sh").is_file():
        raise FileNotFoundError("NBIS source archive lacks Rel_5.0.0/setup.sh.")
    commands = [
        ["sh", "setup.sh", str(prefix), "--without-X11", "--without-OPENJP2"],
        ["make", "config"],
        *[["make", "-C", name, "cpheaders"]
          for name in ("ijg", "png", "commonnbis", "an2k", "bozorth3", "imgtools", "mindtct",
                       "nfseg", "nfiq", "pcasys")],
        *[["make", "-C", name, "libs"]
          for name in ("ijg", "png", "commonnbis", "an2k", "bozorth3", "imgtools", "mindtct")],
        ["make", "-C", "mindtct", "bins"],
        ["make", "-C", "bozorth3", "bins"],
    ]
    environment = {**os.environ, "LC_ALL": "C"}
    with (build / "build.log").open("w") as log:
        for command in commands:
            print("NBIS:", " ".join(command), flush=True)
            try:
                subprocess.run(command, cwd=source, env=environment, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            except subprocess.CalledProcessError as error:
                raise RuntimeError(f"NBIS build failed: {command}. See {build / 'build.log'}.") from error
    (prefix / "bin").mkdir(exist_ok=True)
    for name in ("mindtct", "bozorth3"):
        shutil.copyfile(source / name / "bin" / name, prefix / "bin" / name)
        (prefix / "bin" / name).chmod(0o755)
    write_json(prefix / "build_receipt.json", {
        "version": "5.0.0", "archive_sha256": ARCHIVE_SHA256, "commands": commands,
        "compiler": subprocess.run(["gcc", "--version"], text=True, capture_output=True, check=True).stdout,
        "binaries": {name: file_hash(prefix / "bin" / name) for name in ("mindtct", "bozorth3")},
    })
    print(f"Installed mindtct and bozorth3 in {prefix / 'bin'}. Build log: {build / 'build.log'}")


if __name__ == "__main__":
    main()
