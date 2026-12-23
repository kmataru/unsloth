# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Load managed inference engine recipes from a configured registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from string import Template
from typing import Annotated, Literal, Protocol
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from models.engine_options import EngineOptionId, EngineOptionValue

from .engine_specs import EngineRegistrySource, ServerEngine

_MAX_REGISTRY_BYTES = 256 * 1024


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
    "run_options",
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


class RunOptionChoice(_Schema):
    value: Annotated[str, StringConstraints(pattern = r"^[A-Za-z0-9][A-Za-z0-9._:+-]{0,62}$")]
    label: _Text


class RunOption(_Schema):
    id: EngineOptionId
    label: _Text
    description: _Text | None = None
    kind: Literal["choice", "integer", "number", "boolean"]
    default: EngineOptionValue | None = None
    minimum: float | None = None
    maximum: float | None = None
    unquantized_only: bool = False
    choices: Annotated[list[RunOptionChoice], Field(max_length = 32)] = Field(default_factory = list)
    args: Annotated[list[_EnvValue], Field(max_length = 16)] = Field(default_factory = list)

    def checked(self, value):
        if self.kind == "choice":
            valid = isinstance(value, str) and any(value == item.value for item in self.choices)
        elif self.kind == "boolean":
            valid = type(value) is bool
        else:
            valid = (
                (type(value) is int or (self.kind == "number" and type(value) is float))
                and abs(value) <= 2**53 - 1
                and isfinite(value)
                and (self.minimum is None or value >= self.minimum)
                and (self.maximum is None or value <= self.maximum)
            )
        if not valid:
            raise ValueError(f"Invalid value for {self.label}.")
        return value

    @model_validator(mode = "after")
    def check_definition(self):
        if self.kind == "choice":
            if not self.choices or len({choice.value for choice in self.choices}) != len(self.choices):
                raise ValueError("Run option choices must be nonempty and unique.")
        elif self.choices:
            raise ValueError("Only choice run options can declare choices.")
        if self.minimum is not None or self.maximum is not None:
            if self.kind not in ("integer", "number") or any(
                not isfinite(limit) for limit in (self.minimum, self.maximum) if limit is not None
            ) or (self.minimum is not None and self.maximum is not None and self.minimum > self.maximum):
                raise ValueError("Run option bounds must form a valid numeric range.")
        if self.default is not None:
            self.checked(self.default)
        for arg in self.args:
            try:
                Template(arg).substitute(value = "")
            except KeyError as exc:
                raise ValueError("An option argument can use only the value variable.") from exc
        return self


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
    run_options: Annotated[list[RunOption], Field(max_length = 32)] = Field(default_factory = list)
    readiness: Readiness = Field(default_factory = Readiness)
    launch: LaunchCommand | None = None
    variants: Annotated[list[RecipeVariant], Field(min_length = 1)]

    @model_validator(mode = "after")
    def check_variants(self):
        if len({variant.id for variant in self.variants}) != len(self.variants):
            raise ValueError("Recipe variant IDs must be unique.")
        if len({option.id for option in self.run_options}) != len(self.run_options):
            raise ValueError("Recipe run option IDs must be unique.")
        for variant in self.variants:
            launch = variant.launch or self.launch
            if launch is None:
                raise ValueError(f"Recipe variant {variant.id} needs a launch command.")
            if any(not option.args for option in self.run_options) and (
                "run_options" not in launch.variables(_LAUNCH_VARS)
            ):
                raise ValueError("Launch command must accept run options.")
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
