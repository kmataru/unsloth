# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Fetch a verified release into an engine's staging directory in a cancellable child."""

import hashlib
import stat
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

_TAR_MODES = {"tar": "r:", "tar.gz": "r:gz", "tar.xz": "r:xz", "tar.bz2": "r:bz2"}


def extract_release(archive: Path, destination: Path, archive_format: str) -> None:
    if archive_format != "zip":
        with tarfile.open(archive, _TAR_MODES[archive_format]) as source:
            source.extractall(destination, filter = "data")
        return
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            name = member.filename
            path = PurePosixPath(name)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in name
                or ":" in name
                or stat.S_ISLNK(member.external_attr >> 16)
            ):
                raise ValueError(f"Unsafe entry in engine release archive: {name}")
        source.extractall(destination)


def install_release(url: str, expected_digest: str, archive_format: str, destination: Path) -> None:
    if archive_format != "zip" and archive_format not in _TAR_MODES:
        raise ValueError("Unsupported engine release archive format.")
    with tempfile.TemporaryDirectory(dir = destination) as temp:
        archive = Path(temp) / f"release.{archive_format}"
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout = 120) as response, archive.open("wb") as target:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                target.write(chunk)
        if digest.hexdigest() != expected_digest:
            raise ValueError(f"Checksum mismatch for {archive.name}.")
        print(f"Extracting verified {archive.name}", flush = True)
        extract_release(archive, destination, archive_format)


if __name__ == "__main__":
    install_release(sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]))
