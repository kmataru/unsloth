# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Estimate registry downloads without running recipe commands."""

import os
import re
import subprocess
import sys
from time import monotonic

import httpx
from packaging.requirements import InvalidRequirement, Requirement

from . import wsl_host
from .engine_registry import ArchiveStep, RecipeVariant

_METADATA_HOSTS = {
    "github.com",
    "codeload.github.com",
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
    "files.pythonhosted.org",
    "download.pytorch.org",
}


def _content_length(client: httpx.Client, url: str, deadline: float) -> int | None:
    # Check every redirect. Catalog URLs may be supplied by a community registry.
    for _ in range(4):
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        try:
            target = httpx.URL(url)
            if (
                target.scheme != "https"
                or target.host not in _METADATA_HOSTS
                or target.port not in (None, 443)
                or target.userinfo
            ):
                break
            response = client.head(target, timeout = min(3, remaining))
            if response.has_redirect_location:
                url = str(target.join(response.headers["location"]))
                continue
            response.raise_for_status()
            return int(response.headers["content-length"])
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError):
            break
    return None


def _requirements(args: list[str], version: str) -> tuple[list[str], str | None]:
    requirements = []
    torch_backend = None
    args = iter(args)
    for arg in args:
        if arg in ("--python", "--link-mode"):
            next(args)
        elif arg == "--only-binary=:all:":
            continue
        elif arg.startswith("--torch-backend="):
            torch_backend = arg.removeprefix("--torch-backend=")
            if not re.fullmatch(r"cpu|cu\d+|rocm\d+(?:\.\d+)*", torch_backend):
                raise ValueError("Unsupported torch backend.")
        else:
            requirement = Requirement(arg.replace("${version}", version))
            if requirement.url or requirement.marker:
                raise ValueError("Unsupported recipe requirement.")
            requirements.append(str(requirement))
    return requirements, torch_backend


def _resolve_wheels(
    uv: str, args: list[str], version: str, python: str, wsl: bool, deadline: float,
) -> tuple[list[dict], bool]:
    try:
        import tomllib  # novermin
    except ImportError:
        try:
            import tomli as tomllib
        except ImportError:
            return [], False

    try:
        requirements, torch_backend = _requirements(args, version)
    except (InvalidRequirement, ValueError, StopIteration):
        return [], False
    if not requirements:
        return [], False

    command = [
        uv, "--no-config", "pip", "compile", "--format", "pylock.toml",
        "--no-python-downloads", "--only-binary=:all:", "--python-version", python,
    ]
    if wsl:
        # The Studio-managed distro is Ubuntu 24.04 on x86_64.
        command.extend(("--python-platform", "x86_64-manylinux_2_39"))
    if torch_backend:
        command.extend(("--torch-backend", torch_backend))
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("UV_")}
    # Reserve time for the directly requested wheels if the full solve is too slow.
    for limit, options in ((deadline - 8, []), (deadline, ["--no-deps"])):
        remaining = limit - monotonic()
        if remaining <= 0:
            continue
        try:
            result = subprocess.run(
                [*command, *options, "-"],
                input = "\n".join(requirements) + "\n",
                capture_output = True,
                encoding = "utf-8",
                timeout = remaining,
                check = True,
                env = env,
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return tomllib.loads(result.stdout)["packages"], not options
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            continue
    return [], False


def estimate_recipe(
    variant: RecipeVariant, version: str, uv: str | None, gpu: str,
) -> tuple[int | None, bool]:
    """Return bytes for known downloads and whether the recipe is fully estimated."""
    wsl = variant.target == "wsl2"
    # WSL also installs system prerequisites as needed.
    complete = not wsl
    total = 0
    if wsl:
        summary = wsl_host.summary()
        if not summary.get("distro"):
            total += wsl_host.ROOTFS["size"] + wsl_host.UV["size"]
        if gpu == "rocm" and summary.get("rocm") != wsl_host.ROCM_RELEASE:
            total += wsl_host.ROCM_APT_BYTES + sum(
                item["size"] for item in (wsl_host.ROCDXG, wsl_host.ROCDXG_SMI)
            )

    host_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    python = host_python
    deadline = monotonic() + 40
    seen = set()

    with httpx.Client(follow_redirects = False) as client:
        def add_artifact(url: str, size: int | None = None) -> None:
            nonlocal total, complete
            if url in seen:
                return
            seen.add(url)
            if size is None:
                size = _content_length(client, url, deadline)
            if not size or size < 0:
                complete = False
            else:
                total += size

        for step in variant.install:
            if isinstance(step, ArchiveStep):
                add_artifact(step.url)
                continue
            args = step.argv
            if step.env:
                complete = False
                continue
            if args[:3] == ["${uv}", "venv", "--python"] and len(args) >= 5:
                python = args[3]
                if not re.fullmatch(r"3\.\d+(?:\.\d+)?", python):
                    python = ""
                if python != host_python or "--managed-python" in args:
                    complete = False
            elif args[:3] == ["${uv}", "pip", "install"] and uv and python:
                packages, resolved = _resolve_wheels(uv, args[3:], version, python, wsl, deadline)
                if not resolved or not packages:
                    complete = False
                for package in packages:
                    wheels = package.get("wheels", ())
                    if len(wheels) == 1 and (url := wheels[0].get("url")):
                        add_artifact(url, wheels[0].get("size"))
                    else:
                        complete = False
            elif len(args) != 2 or args[1] != "--version":
                complete = False
    return total or None, complete and total > 0
