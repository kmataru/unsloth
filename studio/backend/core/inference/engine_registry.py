# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Load managed inference engine recipes from a configured registry."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Annotated, Literal, Protocol
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

from .engine_specs import SERVER_ENGINES, EngineRegistrySource, ServerEngine

REGISTRY_ENV = "UNSLOTH_ENGINE_REGISTRY"
_MAX_REGISTRY_BYTES = 256 * 1024
_LOG = logging.getLogger(__name__)
local_registry_status = "unconfigured"
local_registry_builtins: dict[str, str | None] = {}


class RegistrySource(Protocol):
    @property
    def info(self) -> EngineRegistrySource: ...

    def read(self) -> str: ...


@dataclass(frozen = True)
class LocalRegistrySource:
    path: Path
    id: str = "local"

    @property
    def info(self) -> EngineRegistrySource:
        directory = self.path.expanduser().parent
        name = "Local registry" if self.id == "local" else directory.name or str(directory.anchor)
        return EngineRegistrySource(self.id, name, directory)

    def read(self) -> str:
        with self.path.expanduser().open("rb") as source:
            data = source.read(_MAX_REGISTRY_BYTES + 1)
        if len(data) > _MAX_REGISTRY_BYTES:
            raise ValueError(f"Registry exceeds {_MAX_REGISTRY_BYTES} bytes.")
        return data.decode("utf-8-sig")


class _RegistryLoader(yaml.SafeLoader):
    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise ValueError("Registry YAML aliases are not supported.")
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep = False):
        mapping = super().construct_mapping(node, deep = deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate registry field on line {node.start_mark.line + 1}.")
        return mapping


class _Schema(BaseModel):
    model_config = ConfigDict(extra = "forbid", strict = True, frozen = True)


_Slug = Annotated[str, StringConstraints(pattern = r"^[a-z][a-z0-9-]{0,62}$")]
_Badge = Annotated[str, StringConstraints(
    strip_whitespace = True, min_length = 1, max_length = 24, pattern = r"^[^\x00-\x1f\x7f]+$",
)]
_Logo = Annotated[str, StringConstraints(
    strip_whitespace = True, min_length = 1, max_length = 128,
    pattern = r"^[A-Za-z0-9._-]+\.(?:svg|png|webp|jpe?g|gif)$",
)]
_Text = Annotated[str, StringConstraints(min_length = 1, pattern = r"^[^\x00]+$")]
_EnvValue = Annotated[str, StringConstraints(pattern = r"^[^\x00]*$")]
_EnvName = Annotated[str, StringConstraints(pattern = r"^[A-Za-z_][A-Za-z0-9_]*$")]
_JsonPath = list[str | Annotated[int, Field(ge = 0)]]
_COMMON_VARS = ("install_dir", "python", "version", "exe_suffix")
_INSTALL_VARS = (*_COMMON_VARS, "uv", "link_mode")
_LAUNCH_VARS = (
    *_COMMON_VARS,
    "work_dir",
    "host",
    "port",
    "model_path",
    "model_id",
    "context",
    "gpu_ids",
    "gpu_id",
    "gguf_file",
    "mtp",
    "parallel_requests",
)


class RecipeCommand(_Schema):
    argv: Annotated[list[_EnvValue], Field(min_length = 1)]
    env: dict[_EnvName, _EnvValue] = Field(default_factory = dict)

    @model_validator(mode = "after")
    def check_executable(self):
        if not self.argv[0].strip():
            raise ValueError("A recipe command must name an executable.")
        return self

    def variables(self, allowed: tuple[str, ...]) -> set[str]:
        bindings = dict.fromkeys(allowed, "")
        variables = set()
        for value in (*self.argv, *self.env.values()):
            template = Template(value)
            try:
                template.substitute(bindings)
            except KeyError as exc:
                raise ValueError(f"Unknown recipe variable ${{{exc.args[0]}}}.") from exc
            variables.update(template.get_identifiers())
        return variables


class CommandStep(RecipeCommand):
    kind: Literal["command"]

    @model_validator(mode = "after")
    def check_variables(self):
        self.variables(_INSTALL_VARS)
        return self


class LaunchCommand(RecipeCommand):
    auth_env: _EnvName | None = None

    @model_validator(mode = "after")
    def check_variables(self):
        if "port" not in self.variables(_LAUNCH_VARS):
            raise ValueError("The launch command or environment must use the ${port} variable.")
        if self.auth_env and any(k.upper() == self.auth_env.upper() for k in self.env):
            raise ValueError("The authentication variable is set by Studio.")
        return self


class ArchiveStep(_Schema):
    kind: Literal["archive"]
    url: _Text
    format: Literal["zip", "tar.gz", "tar.xz", "tar.bz2", "tar"]
    sha256: Annotated[str, StringConstraints(pattern = r"^[0-9a-f]{64}$")]

    @model_validator(mode = "after")
    def check_url(self):
        url = urlsplit(self.url)
        if url.scheme != "https" or not url.hostname or url.username is not None:
            raise ValueError("An archive requires an HTTPS URL without embedded credentials.")
        return self


class VariantMatch(_Schema):
    system: _Text | None = None
    architecture: Annotated[str, StringConstraints(pattern = r"^[a-z0-9_]+$")] | None = None
    gpu_platform: Literal["cuda", "rocm"] | None = None
    min_nvidia_driver: Annotated[int, Field(gt = 0)] | None = None
    nvidia_compute_capabilities: list[
        Annotated[str, StringConstraints(pattern = r"^[0-9]+\.[0-9]+$")]
    ] = Field(default_factory = list)

    @property
    def requires_nvidia(self) -> bool:
        return self.min_nvidia_driver is not None or bool(self.nvidia_compute_capabilities)


class RecipeVariant(_Schema):
    id: _Slug
    target: Literal["native", "wsl2"] = "native"
    match: VariantMatch = Field(default_factory = VariantMatch)
    install: list[Annotated[CommandStep | ArchiveStep, Field(discriminator = "kind")]] = Field(
        default_factory = list
    )
    launch: LaunchCommand | None = None


class Readiness(_Schema):
    path: Annotated[str, StringConstraints(pattern = r"^/[A-Za-z0-9._/-]*$")] = "/v1/models"
    ready_field: _JsonPath = Field(default_factory = lambda: ["data", 0, "id"])
    equals: str | int | bool | None = None
    context_field: _JsonPath = Field(default_factory = list)

    @model_validator(mode = "after")
    def check_condition(self):
        if self.equals is not None and not self.ready_field:
            raise ValueError("A readiness comparison needs a ready_field.")
        return self


class Capabilities(_Schema):
    """Declarative per-engine behavior flags Studio reads instead of hard-coded engine-ID checks."""

    speculative_decoding: bool = False
    tool_calling: bool = False
    int4_pipeline_constraint: bool = False
    lora_alias_collision: bool = False
    max_port: int | None = None
    kv_cache_fp8_with_lora: bool = False
    thought_closers: list[str] = Field(default_factory = list)
    mtp: bool = False
    parallel_requests: bool = False


class EngineEntry(_Schema):
    id: _Slug
    name: Annotated[str, StringConstraints(strip_whitespace = True, min_length = 1, max_length = 100)]
    badge: _Badge | None = None
    logo: _Logo | None = None
    version: Annotated[str, StringConstraints(strip_whitespace = True, min_length = 1, max_length = 100)]
    formats: Annotated[list[_Slug], Field(min_length = 1)]
    reject_quantizations: list[_Slug] = Field(default_factory = list)
    gpu_selection: Literal["studio", "physical", "automatic"] = "studio"
    single_gpu: bool = False
    capabilities: Capabilities = Field(default_factory = Capabilities)
    readiness: Readiness = Field(default_factory = Readiness)
    launch: LaunchCommand | None = None
    variants: Annotated[list[RecipeVariant], Field(min_length = 1)]

    @model_validator(mode = "after")
    def check_variants(self):
        if len({variant.id for variant in self.variants}) != len(self.variants):
            raise ValueError("Recipe variant IDs must be unique.")
        for variant in self.variants:
            launch = variant.launch or self.launch
            if launch is None:
                raise ValueError(f"Recipe variant {variant.id} needs a launch command.")
            if variant.match.requires_nvidia and variant.match.gpu_platform != "cuda":
                raise ValueError("NVIDIA requirements require gpu_platform: cuda.")
            if variant.target == "wsl2" and (
                variant.match.system not in (None, "Windows")
                or variant.match.architecture not in (None, "x86_64")
            ):
                raise ValueError("A WSL2 recipe targets a Windows x86_64 host.")
            if self.gpu_selection == "automatic" and variant.match.gpu_platform:
                raise ValueError("Automatic GPU selection does not use Studio GPU requirements.")
            if self.gpu_selection == "automatic" and (
                {"gpu_id", "gpu_ids"} & launch.variables(_LAUNCH_VARS)
            ):
                raise ValueError("Automatic GPU selection does not provide GPU IDs.")
        return self


class BuiltinEngineReference(_Schema):
    id: _Slug
    badge: _Badge | None = None


class _Registry(_Schema):
    schema_version: Annotated[int, Field(ge = 2, le = 2)]
    engines: list[EngineEntry]
    builtins: list[BuiltinEngineReference] = Field(default_factory = list)


@dataclass(frozen = True)
class RegistryContents:
    engines: dict[str, ServerEngine] = field(default_factory = dict)
    builtins: dict[str, str | None] = field(default_factory = dict)


_PREVIOUS_OFFICIAL_IDS = {
    "vllm-server": "vllm",
    "sglang-server": "sglang",
    "strata-server": "strata",
    "exllamav3": "tabbyapi",
}


def load_registry(source: RegistrySource, reserved_ids: set[str]) -> RegistryContents:
    return parse_registry(source.read(), source.info, reserved_ids)


def parse_registry(
    text: str, info: EngineRegistrySource, reserved_ids: set[str]
) -> RegistryContents:
    from .engine_registry_recipes import RecipeEngine

    data = yaml.load(text, Loader = _RegistryLoader)
    if isinstance(data, dict) and data.get("schema_version") == 1:
        raise ValueError("Registry schema 1 is obsolete. Use the schema 2 registry file.")
    registry = _Registry.model_validate(data)
    engines: dict[str, ServerEngine] = {}
    for entry in registry.engines:
        # Older cached official catalogs and local copies can still supply these recipes.
        if (info.id == "official" or info.is_local) and entry.id in _PREVIOUS_OFFICIAL_IDS:
            entry = entry.model_copy(update = {"id": _PREVIOUS_OFFICIAL_IDS[entry.id]})
        if entry.id in reserved_ids or entry.id in engines:
            raise ValueError(f"Duplicate or reserved inference engine ID: {entry.id}.")
        if entry.id in {"con", "prn", "aux", "nul"} or (
            len(entry.id) == 4 and entry.id[:3] in {"com", "lpt"} and entry.id[-1].isdigit()
        ):
            raise ValueError(f"Inference engine ID cannot be used as a directory: {entry.id}.")
        engine = RecipeEngine(entry)
        engine.registry_source = info
        engines[entry.id] = engine
    references: dict[str, str | None] = {}
    for reference in registry.builtins:
        if reference.id in references or reference.id in engines:
            raise ValueError(f"Duplicate inference engine ID: {reference.id}.")
        # A reference may name an engine that only exists in a newer Studio.
        references[reference.id] = reference.badge
    return RegistryContents(engines, references)


def load_configured_registry() -> None:
    global local_registry_status, local_registry_builtins
    source = configured_local_source()
    if source is None:
        return
    try:
        contents = load_registry(
            source,
            set(SERVER_ENGINES) | {"auto", "default"},
        )
    except (OSError, ValueError, yaml.YAMLError, RecursionError) as exc:
        detail = (
            exc.json(include_input = False, include_url = False)
            if isinstance(exc, ValidationError)
            else str(exc)
        )
        _LOG.warning("Could not load %s at %s. Check the registry file: %s", REGISTRY_ENV, source.path, detail)
        local_registry_status = "error"
        return
    SERVER_ENGINES.update(contents.engines)
    local_registry_builtins = contents.builtins
    local_registry_status = "ready"


def configured_local_source() -> LocalRegistrySource | None:
    path = os.environ.get(REGISTRY_ENV, "").strip()
    return LocalRegistrySource(Path(path)) if path else None
