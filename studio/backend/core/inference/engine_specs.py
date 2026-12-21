# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Callable, Optional

from pydantic import AfterValidator


@dataclass
class Launch:
    env_path: Path
    model_path: str
    served_name: str
    port: int
    key: str
    context: int
    gpu_ids: list
    workdir: Path
    options: dict = field(default_factory = dict)
    hub_cache: Optional[Path] = None
    model_data_dir: Optional[Path] = None
    cancelled: Optional[Callable[[], bool]] = None


@dataclass
class Command:
    argv: list
    env: dict = field(default_factory = dict)
    cwd: Optional[str] = None
    auth_env: Optional[str] = None


# Written last, so an interrupted install never has it.
INSTALLED_MARKER = ".unsloth-engine"


@dataclass(frozen = True)
class EngineRegistrySource:
    id: str
    name: str


class ServerEngine:
    id = ""
    name = ""
    # False: the user runs this engine; Studio never installs or loads it.
    managed = True
    version = ""
    badge: str | None = None
    registry_source: EngineRegistrySource | None = None
    formats: tuple = ()
    systems: tuple = ("Linux",)
    gpu_platforms: tuple = ("cuda",)
    health_path = "/health"
    stop_timeout = 5.0
    exact_token_count = False
    fingerprint: tuple = ()
    # Request fields a strict server rejects.
    body_omit: tuple = ()
    prompt_progress = False
    # The engine sets its own CUDA/HIP_VISIBLE_DEVICES from card numbers, so Studio sets no mask.
    sets_device_mask = False
    picks_context = False
    single_gpu = False
    uses_selected_gpus = True
    requires_recipe_match = False

    def digest(self) -> str:
        return hashlib.sha256(f"{self.id}:{self.version}".encode()).hexdigest()

    def support_reason(self, gpu_platform: str) -> Optional[str]:
        if platform.system() not in self.systems or platform.machine() not in ("x86_64", "AMD64"):
            return f"{self.name} runs on {' and '.join(self.systems)} x86_64."
        if gpu_platform not in self.gpu_platforms:
            vendor = "NVIDIA" if self.gpu_platforms == ("cuda",) else "NVIDIA or AMD"
            return f"{self.name} requires a supported {vendor} GPU."
        return None

    def install_reason(self) -> Optional[str]:
        return None

    def nvidia_support_reason(self, rows: list) -> Optional[str]:
        """Report recipe-specific requirements after the NVIDIA driver probe."""
        return None

    def install(
        self, env_path: Path, run: Callable[..., str], progress: Callable[..., None]
    ) -> None:
        raise NotImplementedError

    def check_installed(self, info: dict, gpu_platform: str, physical_gpu_ids: list[int]) -> None:
        """Check the selected installation before replacing the resident model."""

    def check_model(self, model_dir: Optional[Path], config: Any) -> None:
        """Raise ValueError for a model this engine cannot load; nothing is unloaded before this."""

    def check_config(self, config: dict) -> None:
        """Raise ValueError when the installed engine cannot read this config.json; nothing is unloaded before this."""

    def command(self, launch: Launch) -> Command:
        raise NotImplementedError

    def ready(self, health: Any, get: Callable[[str], Any]) -> bool:
        return True

    def served_context(self, health: Any, get: Callable[[str], Any]) -> int:
        return 0

    def owns_listener(self, workdir: Path, port: int) -> bool:
        """True when this load's launcher recorded the process listening on port (it outlived the launcher)."""
        return False

    def count_tokens(self, post: Callable[[str, dict], Any], model: str, body: dict) -> int:
        raise RuntimeError("Exact prompt token counting is unavailable for this engine.")

    def progress(self, line: str) -> Optional[str]:
        lowered = line.lower()
        if "loading" in lowered:
            return "loading_weights"
        return None

    def download(self, line: str) -> Optional[tuple]:
        """(bytes done, bytes total) when the line reports a download the engine runs itself."""
        return None


def model_format(model_dir: Optional[Path], model_path: str = "") -> Optional[str]:
    if model_path.lower().endswith(".gguf"):
        return "gguf"
    if model_dir is None:
        return None
    if model_dir.is_file():
        return "gguf" if model_dir.suffix.lower() == ".gguf" else None
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        config = None
    if isinstance(config, dict):
        quant = config.get("quantization_config")
        if isinstance(quant, dict) and quant.get("quant_method") == "exl3":
            return "exl3"
        return "safetensors"
    if any(model_dir.glob("*.gguf")):
        return "gguf"
    return None


SERVER_ENGINES: dict[str, ServerEngine] = {}
STACK_ENGINES = ("vllm", "sglang")


def is_managed_engine(name: Any) -> bool:
    return isinstance(name, str) and (
        name in STACK_ENGINES or bool((engine := SERVER_ENGINES.get(name)) and engine.managed)
    )


def managed_server_engines() -> dict:
    return {name: engine for name, engine in SERVER_ENGINES.copy().items() if engine.managed}


def managed_engine_ids() -> tuple:
    return (*STACK_ENGINES, *managed_server_engines())


def checked_engine(name: Any, *, allow_auto: bool = True) -> str:
    if (allow_auto and name == "auto") or is_managed_engine(name):
        return name
    raise ValueError("Unknown inference engine")


EngineChoice = Annotated[str, AfterValidator(checked_engine)]
EngineName = Annotated[str, AfterValidator(lambda name: checked_engine(name, allow_auto = False))]


def register(engine: ServerEngine) -> ServerEngine:
    SERVER_ENGINES[engine.id] = engine
    return engine


# Capabilities of the built-in engines that are not loaded from a registry recipe. A
# registry-loaded engine carries its own `capabilities`; this table covers the built-in
# stack/managed engines so capability reads behave identically on both paths, and lets a new
# registry engine opt in by declaring the same flags without touching managed_engine.py.
_BUILTIN_CAPABILITIES = {
    "vllm": {"int4_pipeline_constraint": True},
    "sglang": {"lora_alias_collision": True, "max_port": True, "kv_cache_fp8_with_lora": True},
}


def engine_capability(engine_id: str, name: str, default=False):
    """Read a declared capability for an engine id.

    Prefers the registered engine's own `capabilities` (registry recipes); falls back to the
    built-in table so stack/managed engines keep today's behavior when not recipe-loaded."""
    caps = getattr(SERVER_ENGINES.get(engine_id), "capabilities", None)
    if caps is not None:
        return getattr(caps, name, default)
    return _BUILTIN_CAPABILITIES.get(engine_id, {}).get(name, default)


def server_engine(name: Any) -> Optional[ServerEngine]:
    return SERVER_ENGINES.get(name) if isinstance(name, str) else None


def engine_names() -> dict[str, str]:
    return {engine.id: engine.name for engine in SERVER_ENGINES.values()}


def identify(probe: Callable[[str], Any]) -> Optional[ServerEngine]:
    seen: dict[str, Any] = {}
    for engine in SERVER_ENGINES.copy().values():
        if not engine.fingerprint:
            continue
        path, matches = engine.fingerprint
        if path not in seen:
            seen[path] = probe(path)
        body = seen[path]
        try:
            if body is not None and matches(body):
                return engine
        except Exception:
            continue
    return None


from . import engine_maya, engine_strata, engine_tabbyapi  # noqa: E402,F401
