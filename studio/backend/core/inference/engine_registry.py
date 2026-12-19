# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Load managed inference engine recipes from a configured registry."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from .engine_specs import SERVER_ENGINES, STACK_ENGINES, ServerEngine

REGISTRY_ENV = "UNSLOTH_ENGINE_REGISTRY"
_MAX_REGISTRY_BYTES = 256 * 1024
_LOG = logging.getLogger(__name__)


class RegistrySource(Protocol):
    def read(self) -> str: ...


@dataclass(frozen = True)
class LocalRegistrySource:
    path: Path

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


class FreeTokenRecipe(_Schema):
    kind: Literal["freetoken"]
    min_driver: Annotated[int, Field(gt = 0)]


class SeppiaArchive(_Schema):
    system: Literal["Linux", "Windows"]
    cuda: Annotated[str, StringConstraints(pattern = r"^cu[0-9]{3}$")]
    min_driver: Annotated[int, Field(gt = 0)]
    sha256: Annotated[str, StringConstraints(pattern = r"^[0-9a-f]{64}$")]


class SeppiaRecipe(_Schema):
    kind: Literal["seppia"]
    compute_capabilities: Annotated[
        list[Annotated[str, StringConstraints(pattern = r"^[0-9]+\.[0-9]+$")]], Field(min_length = 1)
    ]
    archives: Annotated[list[SeppiaArchive], Field(min_length = 1)]


class EngineEntry(_Schema):
    id: Annotated[str, StringConstraints(pattern = r"^[a-z][a-z0-9-]{0,62}$")]
    name: Annotated[str, StringConstraints(strip_whitespace = True, min_length = 1, max_length = 100)]
    version: Annotated[str, StringConstraints(pattern = r"^[0-9]+\.[0-9]+\.[0-9]+$")]
    recipe: Annotated[FreeTokenRecipe | SeppiaRecipe, Field(discriminator = "kind")]


class _Registry(_Schema):
    schema_version: Annotated[int, Field(ge = 1, le = 1)]
    engines: list[EngineEntry]


def load_registry(source: RegistrySource, reserved_ids: set[str]) -> dict[str, ServerEngine]:
    from .engine_registry_recipes import FreeToken, Seppia

    registry = _Registry.model_validate(yaml.load(source.read(), Loader = _RegistryLoader))
    engines: dict[str, ServerEngine] = {}
    for entry in registry.engines:
        if entry.id in reserved_ids or entry.id in engines:
            raise ValueError(f"Duplicate or reserved inference engine ID: {entry.id}.")
        if entry.id in {"con", "prn", "aux", "nul"} or (
            len(entry.id) == 4 and entry.id[:3] in {"com", "lpt"} and entry.id[-1].isdigit()
        ):
            raise ValueError(f"Inference engine ID cannot be used as a directory: {entry.id}.")
        if isinstance(entry.recipe, FreeTokenRecipe):
            engines[entry.id] = FreeToken(entry, entry.recipe)
        else:
            engines[entry.id] = Seppia(entry, entry.recipe)
    return engines


def load_configured_registry() -> None:
    path = os.environ.get(REGISTRY_ENV, "").strip()
    if not path:
        return
    try:
        engines = load_registry(
            LocalRegistrySource(Path(path)),
            set(SERVER_ENGINES) | set(STACK_ENGINES) | {"auto", "default"},
        )
    except (OSError, ValueError, yaml.YAMLError, RecursionError) as exc:
        detail = (
            exc.json(include_input = False, include_url = False)
            if isinstance(exc, ValidationError)
            else str(exc)
        )
        _LOG.warning("Could not load %s at %s. Check the registry file: %s", REGISTRY_ENV, path, detail)
        return
    SERVER_ENGINES.update(engines)
