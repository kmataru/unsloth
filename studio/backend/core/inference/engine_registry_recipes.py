# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Studio-owned install and launch operations for registry recipes."""

from __future__ import annotations

import hashlib
import platform
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .engine_specs import Command, Launch, ServerEngine

if TYPE_CHECKING:
    from .engine_registry import EngineEntry, FreeTokenRecipe, SeppiaArchive, SeppiaRecipe


def _nvidia_cards(rows):
    for row in rows:
        if len(row) != 2:
            continue
        driver, capability = row
        major = driver.strip().split(".", 1)[0]
        if major.isascii() and major.isdecimal():
            yield int(major), capability.strip()


class _RegistryEngine(ServerEngine):
    single_gpu = True
    health_path = "/v1/models"

    def __init__(self, entry: EngineEntry):
        self.id = entry.id
        self.name = entry.name
        self.version = entry.version
        self._digest = hashlib.sha256(entry.model_dump_json(exclude = {"name"}).encode()).hexdigest()

    def digest(self) -> str:
        return self._digest

    def ready(self, health, get) -> bool:
        data = health.get("data") if isinstance(health, dict) else None
        return isinstance(data, list) and any(
            isinstance(model, dict) and bool(model.get("id")) for model in data
        )

    def check_config(self, config: dict) -> None:
        text = config.get("text_config")
        quant = config.get("quantization_config") or (
            text.get("quantization_config") if isinstance(text, dict) else None
        )
        if isinstance(quant, dict) and quant.get("quant_method") == "bitsandbytes":
            raise ValueError(f"{self.name} does not load BitsAndBytes checkpoints.")


class FreeToken(_RegistryEngine):
    formats = ("safetensors",)
    sets_device_mask = True

    def __init__(self, entry: EngineEntry, recipe: FreeTokenRecipe):
        super().__init__(entry)
        self._min_driver = recipe.min_driver

    def nvidia_support_reason(self, rows) -> str | None:
        if not any(driver >= self._min_driver for driver, _ in _nvidia_cards(rows)):
            return f"{self.name} requires NVIDIA driver R{self._min_driver} or newer."
        return None

    @staticmethod
    def _executable(env: Path) -> Path:
        return env / "venv" / "bin" / "ft"

    def install(self, env_path, run, progress):
        from .engine_install import _uv_executable, package_link_mode

        uv = _uv_executable()
        if uv is None:
            raise RuntimeError("uv is unavailable. Repair the Unsloth installation and retry.")
        venv = env_path / "venv"
        progress("creating", "Creating the FreeToken environment")
        run([uv, "venv", "--python", "3.12", venv])
        progress("installing", "Installing FreeToken")
        run(
            [
                uv,
                "pip",
                "install",
                "--link-mode",
                package_link_mode(env_path),
                "--python",
                venv / "bin" / "python",
                f"freetoken[accel]=={self.version}",
            ]
        )
        progress("checking", "Checking the FreeToken executable")
        run([self._executable(env_path), "--version"])

    def command(self, launch: Launch) -> Command:
        return Command(
            [
                self._executable(launch.env_path),
                "serve",
                "--model",
                launch.model_path,
                "--served-model-name",
                launch.served_name,
                "--host",
                "127.0.0.1",
                "--port",
                launch.port,
                "--gpu",
                launch.gpu_ids[0],
                "--max-seq-len-override",
                launch.context,
            ],
            env = {"FREETOKEN_API_KEY": launch.key, "FREETOKEN_HOME": str(launch.env_path)},
            cwd = str(launch.workdir),
        )


class Seppia(_RegistryEngine):
    formats = ("safetensors", "exl3", "gguf")

    def __init__(self, entry: EngineEntry, recipe: SeppiaRecipe):
        super().__init__(entry)
        archives = recipe.archives
        if len({(asset.system, asset.cuda) for asset in archives}) != len(archives):
            raise ValueError(f"Duplicate platform and CUDA archive in {self.id}.")
        if len({(asset.system, asset.min_driver) for asset in archives}) != len(archives):
            raise ValueError(f"Ambiguous NVIDIA driver requirements in {self.id}.")
        self.systems = tuple(dict.fromkeys(asset.system for asset in archives))
        self._archives = tuple(sorted(archives, key = lambda asset: asset.min_driver, reverse = True))
        self._capabilities = tuple(recipe.compute_capabilities)

    def _archive(self, rows) -> SeppiaArchive | None:
        system = platform.system()
        drivers = [driver for driver, cap in _nvidia_cards(rows) if cap in self._capabilities]
        return next(
            (
                asset
                for asset in self._archives
                if asset.system == system and any(driver >= asset.min_driver for driver in drivers)
            ),
            None,
        )

    def nvidia_support_reason(self, rows) -> str | None:
        if self._archive(rows) is not None:
            return None
        capabilities = ", ".join(self._capabilities)
        floor = min(asset.min_driver for asset in self._archives if asset.system == platform.system())
        return (
            f"{self.name} requires compute capability {capabilities} and "
            f"NVIDIA driver R{floor} or newer."
        )

    @staticmethod
    def _executable(env: Path) -> Path:
        filename = "seppia.exe" if platform.system() == "Windows" else "seppia"
        return env / "bin" / filename

    def install(self, env_path, run, progress):
        from .engine_install import _driver_rows

        rows = _driver_rows(None) or ()
        archive = self._archive(rows)
        if archive is None:
            raise RuntimeError(f"No {self.name} release archive matches this host.")
        extension = "zip" if archive.system == "Windows" else "tar.gz"
        asset = f"seppia-{archive.system.lower()}-x86_64-{archive.cuda}.{extension}"
        url = f"https://github.com/sfumato-ai/seppia/releases/download/v{self.version}/{asset}"
        progress("downloading", f"Downloading {self.name} ({archive.cuda})")
        run(
            [
                sys.executable,
                "-I",
                Path(__file__).with_name("engine_release_archive.py"),
                url,
                archive.sha256,
                env_path,
            ]
        )
        progress("checking", "Checking the Seppia executable")
        run([self._executable(env_path), "--version"])

    def command(self, launch: Launch) -> Command:
        return Command(
            [
                self._executable(launch.env_path),
                "serve",
                launch.model_path,
                "--model-id",
                launch.served_name,
                "--host",
                "127.0.0.1",
                "--port",
                launch.port,
                "--device",
                "0",
                "--ctx",
                launch.context,
                "--cors-origin",
                "off",
            ],
            env = {"SEPPIA_API_KEY": launch.key},
            cwd = str(launch.workdir),
        )
