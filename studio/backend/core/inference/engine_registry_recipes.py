# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Run declarative managed-engine recipes using Studio's process supervisor."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from string import Template

from .engine_registry import _MAX_REGISTRY_BYTES, ArchiveStep, EngineEntry, RecipeCommand, RecipeVariant
from .engine_specs import Command, Launch, ServerEngine

_VARIANT_MARKER = ".unsloth-recipe-variant"
_RECIPE_MARKER = ".unsloth-recipe.json"
_ARCHITECTURES = {"amd64": "x86_64", "arm64": "aarch64"}


def _nvidia_matches(variant: RecipeVariant, rows) -> bool:
    match = variant.match
    if not match.requires_nvidia:
        return True
    for row in rows:
        if len(row) != 2:
            continue
        driver, capability = (part.strip() for part in row)
        major = driver.split(".", 1)[0]
        if not major.isascii() or not major.isdecimal():
            continue
        if int(major) < (match.min_nvidia_driver or 0):
            continue
        if not match.nvidia_compute_capabilities or capability in match.nvidia_compute_capabilities:
            return True
    return False


def _json_field(value, path):
    for component in path:
        if isinstance(component, int) and isinstance(value, list) and component < len(value):
            value = value[component]
        elif isinstance(component, str) and isinstance(value, dict):
            value = value.get(component)
        else:
            return None
    return value


def _command(spec: RecipeCommand, values: dict[str, str], cwd: Path | str) -> Command:
    return Command(
        [Template(arg).substitute(values) for arg in spec.argv],
        env = {key: Template(value).substitute(values) for key, value in spec.env.items()},
        cwd = str(cwd),
    )


class RecipeEngine(ServerEngine):
    requires_recipe_match = True

    def __init__(self, entry: EngineEntry):
        self._entry = entry
        self._variants = {variant.id: variant for variant in entry.variants}
        self.id = entry.id
        self.name = entry.name
        self.badge = entry.badge
        self.logo = entry.logo
        self.capabilities = entry.capabilities
        self.run_options = entry.run_options
        self.version = entry.version
        self.formats = tuple(entry.formats)
        self.single_gpu = entry.single_gpu
        self.sets_device_mask = entry.gpu_selection == "physical"
        self.uses_selected_gpus = entry.gpu_selection != "automatic"
        self.picks_context = bool(entry.readiness.context_field)
        self.health_path = entry.readiness.path
        data = entry.model_dump(mode = "json", exclude = {"name", "badge"})
        if not self.run_options:
            data.pop("run_options")  # Keep receipts created before run options were introduced.
        for variant in data["variants"]:
            if variant["target"] == "native":
                del variant["target"]  # Keep the digest of existing native installations.
        payload = json.dumps(data, sort_keys = True)
        self._digest = hashlib.sha256(payload.encode()).hexdigest()

    def digest(self) -> str:
        return self._digest

    def resolve_run_options(self, overrides, legacy = None) -> dict:
        if not self.run_options:
            return {}
        declared = {option.id: option for option in self.run_options}
        if unknown := overrides.keys() - declared.keys():
            raise ValueError(f"Unknown run option for {self.name}: {', '.join(sorted(unknown))}.")
        result = {}
        for key, option in declared.items():
            if key in overrides:
                value = overrides[key] if overrides[key] is not None else option.default
            else:
                value = (legacy or {}).get(key)
                if value is not None:
                    try:
                        option.checked(value)
                    except ValueError:
                        value = None  # An old preset may contain a choice this recipe no longer offers.
                if value is None:
                    value = option.default
            if value is not None:
                result[key] = option.checked(value)
        return result

    def remember_recipe(self, directory: Path) -> None:
        from .engine_install import _atomic_json

        marker = directory / _RECIPE_MARKER
        if not marker.is_file():
            _atomic_json(marker, self.recipe_snapshot())

    def recipe_snapshot(self) -> dict:
        return self._entry.model_dump(mode = "json", exclude_unset = True)

    def installed_recipe(self, info: dict) -> RecipeEngine | None:
        digest = info.get("profile_digest")
        if digest == self.digest():
            return self
        try:
            if "recipe_snapshot" in info:
                entry = EngineEntry.model_validate(info["recipe_snapshot"])
            else:
                with (Path(info["path"]) / _RECIPE_MARKER).open("rb") as recipe:
                    # The JSON snapshot can be larger than its YAML source after escaping.
                    data = recipe.read(8 * _MAX_REGISTRY_BYTES + 1)
                if len(data) > 8 * _MAX_REGISTRY_BYTES:
                    return None
                entry = EngineEntry.model_validate_json(data)
        except (OSError, ValueError, KeyError, TypeError):
            return None
        installed = RecipeEngine(entry)
        if entry.id != self._entry.id or installed.digest() != digest:
            return None
        installed.id = self.id
        installed.registry_source = self.registry_source
        return installed

    def can_reuse_install(self, info: dict, prior: RecipeEngine, gpu: str) -> bool:
        if self.version != prior.version or info.get("version") != self.version:
            return False
        try:
            old_variant = prior.installed_variant(Path(info["path"]))
            new_variant = self._variants[old_variant.id]
        except (KeyError, ValueError, TypeError):
            return False
        if not (
            old_variant.target == new_variant.target
            and (new_variant.target == "wsl2") == (info.get("host") == "wsl")
            and old_variant.match == new_variant.match
            and old_variant.install == new_variant.install
            and new_variant in self._host_variants(gpu)
        ):
            return False
        if new_variant.match.requires_nvidia:
            from .engine_install import _PENDING, _driver_rows

            rows = _driver_rows(None, wait = False)
            return rows is not _PENDING and _nvidia_matches(new_variant, rows or ())
        return True

    def _host_variants(self, gpu_platform: str):
        system = platform.system()
        machine = platform.machine().lower()
        arch = _ARCHITECTURES.get(machine, machine)
        for variant in self._variants.values():
            match = variant.match
            if variant.target == "wsl2":
                from .wsl_host import native_machine

                if system != "Windows" or native_machine() != "x86_64":
                    continue
                # The guest path is x64 even if a different host interpreter is on PATH.
                if match.gpu_platform in (None, gpu_platform):
                    yield variant
                continue
            if (
                match.system in (None, system)
                and match.architecture in (None, arch)
                and match.gpu_platform in (None, gpu_platform)
            ):
                yield variant

    def select_variant(self, gpu_platform: str, rows = ()) -> RecipeVariant | None:
        return next((v for v in self._host_variants(gpu_platform) if _nvidia_matches(v, rows)), None)

    def offers_wsl(self) -> bool:
        return any(variant.target == "wsl2" for variant in self._variants.values())

    def support_reason(self, gpu_platform: str) -> str | None:
        if not any(self._host_variants(gpu_platform)):
            return f"{self.name} has no recipe for this operating system, architecture, and GPU platform."
        return None

    def nvidia_support_reason(self, rows: list) -> str | None:
        if self.select_variant("cuda", rows) is None:
            return f"No {self.name} recipe matches the NVIDIA driver and GPU compute capability."
        return None

    def installed_variant(self, path: Path) -> RecipeVariant:
        try:
            variant = self._variants[(path / _VARIANT_MARKER).read_text(encoding = "utf-8").strip()]
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f"Repair {self.name} in Settings to install a current recipe.") from exc
        return variant

    def check_installed(self, info: dict, gpu_platform: str, physical_gpu_ids: list[int]) -> None:
        from .engine_install import _driver_rows

        variant = self.installed_variant(Path(info["path"]))
        if variant not in self._host_variants(gpu_platform) or (
            (variant.target == "wsl2") != (info.get("host") == "wsl")
        ) or (
            variant.match.requires_nvidia
            and any(not _nvidia_matches(variant, _driver_rows(gpu) or ()) for gpu in physical_gpu_ids)
        ):
            raise ValueError(f"The installed {self.name} variant does not support this host or GPU selection.")

    def _common_values(self, env_path: Path | str, *, wsl = False) -> dict[str, str]:
        from .wsl_host import RECIPE_PYTHON

        return {
            "install_dir": str(env_path),
            "python": RECIPE_PYTHON if wsl else sys.executable,
            "version": self.version,
            "exe_suffix": ".exe" if not wsl and platform.system() == "Windows" else "",
        }

    def install(self, env_path, run, progress, *, variant = None, guest_dir = None):
        from .engine_install import _driver_rows, _uv_executable, gpu_platform, package_link_mode

        if variant is None:
            gpu = gpu_platform()
            rows = (_driver_rows(None) or ()) if self.uses_selected_gpus and gpu == "cuda" else ()
            variant = self.select_variant(gpu, rows)
        if variant is None:
            raise RuntimeError(f"No {self.name} install recipe matches this host.")

        class InstallValues(dict):
            def __missing__(self, key):
                if key == "uv":
                    if guest_dir is not None:
                        from .wsl_host import GUEST_ROOT
                        return f"{GUEST_ROOT}/bin/uv"
                    executable = _uv_executable()
                    if not executable:
                        raise RuntimeError("uv is unavailable. Repair the Unsloth installation and retry.")
                    return executable
                if key == "link_mode":
                    return "hardlink" if guest_dir is not None else package_link_mode(env_path)
                raise KeyError(key)

        archive_script = Path(__file__).with_name("engine_release_archive.py")
        install_dir = guest_dir or env_path
        if guest_dir is not None:
            from .wsl_host import to_guest_path
            archive_script = to_guest_path(archive_script)
        values = InstallValues(self._common_values(install_dir, wsl = guest_dir is not None))
        for step in variant.install:
            if isinstance(step, ArchiveStep):
                progress("downloading", f"Downloading {self.name} ({variant.id})")
                run(
                    [
                        values["python"],
                        "-I",
                        archive_script,
                        step.url,
                        step.sha256,
                        step.format,
                        install_dir,
                    ],
                    cwd = str(install_dir),
                )
            else:
                progress("installing", f"Installing {self.name} ({variant.id})")
                command = _command(step, values, install_dir)
                run(command.argv, cwd = command.cwd, env = command.env)
        # A variant can launch a different binary, so keep its ID with this staged install.
        (env_path / _VARIANT_MARKER).write_text(variant.id, encoding = "utf-8")
        self.remember_recipe(env_path)

    def command(self, launch: Launch, *, guest_dir = None, guest_work_dir = None) -> Command:
        variant = self.installed_variant(launch.env_path)
        spec = variant.launch or self._entry.launch
        run_options = self.resolve_run_options(launch.options.get("recipe_options") or {})
        values = {
            **self._common_values(guest_dir or launch.env_path, wsl = guest_dir is not None),
            "work_dir": str(guest_work_dir or launch.workdir),
            "host": "127.0.0.1",
            "port": str(launch.port),
            "model_path": launch.model_path,
            "model_id": launch.served_name,
            "context": str(launch.context),
            "gpu_ids": ",".join(map(str, launch.gpu_ids)),
            "gpu_id": str(launch.gpu_ids[0]) if launch.gpu_ids else "",
            "gguf_file": launch.options.get("gguf_file") or "",
            "mtp": launch.options.get("mtp") or "auto",
            "parallel_requests": str(launch.options.get("parallel_requests") or ""),
            "run_options": json.dumps(run_options),
        }
        command = _command(spec, values, values["work_dir"])
        for option in self.run_options:
            if option.args and (value := run_options.get(option.id)) is not None and value is not False:
                command.argv.extend(Template(arg).substitute(value = str(value)) for arg in option.args)
        if spec.auth_env:
            command.env[spec.auth_env] = launch.key
            command.auth_env = spec.auth_env
        return command

    def ready(self, health, get) -> bool:
        readiness = self._entry.readiness
        if not readiness.ready_field:
            return True
        value = _json_field(health, readiness.ready_field)
        expected = readiness.equals
        return bool(value) if expected is None else type(value) is type(expected) and value == expected

    def served_context(self, health, get) -> int:
        value = _json_field(health, self._entry.readiness.context_field)
        return value if type(value) is int and value > 0 else 0

    def check_config(self, config: dict) -> None:
        text = config.get("text_config")
        quant = config.get("quantization_config") or (
            text.get("quantization_config") if isinstance(text, dict) else None
        )
        method = quant.get("quant_method") if isinstance(quant, dict) else None
        if method in self._entry.reject_quantizations:
            raise ValueError(f"{self.name} does not load {method} checkpoints.")
