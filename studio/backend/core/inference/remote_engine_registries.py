# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GitHub-backed inference registries and their installation-wide settings."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
import hashlib
import logging
import re
import threading

import httpx
import yaml

from storage.studio_db import get_app_setting, upsert_app_settings
from utils.account_context import OWNER, run_as

from . import engine_install, engine_registry
from .engine_registry import RegistryContents
from .engine_specs import SERVER_ENGINES, STACK_ENGINES, EngineRegistrySource, ServerEngine

OFFICIAL_REPOSITORY = "kmataru/unsloth-registry"
_SETTING = "inference_engine_registries"
_MAX_COMMUNITY_REGISTRIES = 16
_REPOSITORY_URL = re.compile(
    r"https://github\.com/([a-z0-9][a-z0-9-]{0,38})/([a-z0-9_.-]{1,100})/?",
    re.IGNORECASE | re.ASCII,
)
_LOG = logging.getLogger(__name__)
registry_lock = threading.RLock()
_sources: dict[str, "GithubRegistry"] = {}


class RegistryConflict(RuntimeError):
    pass


class RegistryUnavailable(ValueError):
    pass


@dataclass(frozen = True)
class GithubRegistry:
    repository: str
    status: str = "loading"
    text: str | None = None
    builtins: dict[str, str | None] = field(default_factory = dict)

    @property
    def official(self) -> bool:
        return self.repository == OFFICIAL_REPOSITORY

    @property
    def id(self) -> str:
        return "official" if self.official else self.repository.replace("/", ":")

    @property
    def url(self) -> str:
        return f"https://github.com/{self.repository}"

    def describe(self) -> dict:
        return {
            "id": self.id, "name": self.repository, "url": self.url, "status": self.status,
            "builtins": self.builtins,
        }


def _repository(url: str) -> str:
    match = _REPOSITORY_URL.fullmatch(url.strip())
    if match is None:
        raise ValueError("Enter an HTTPS GitHub repository URL, such as https://github.com/owner/repo.")
    owner, name = (part.lower() for part in match.groups())
    name = name.removesuffix(".git")
    if name in {"", ".", ".."}:
        raise ValueError("Enter the URL of a GitHub repository.")
    return f"{owner}/{name}"


def _download(repository: str) -> str:
    url = f"https://raw.githubusercontent.com/{repository}/HEAD/engines.yaml"
    limit = engine_registry._MAX_REGISTRY_BYTES
    try:
        with httpx.stream(
            "GET", url, headers = {"Accept-Encoding": "identity"},
            timeout = 5, follow_redirects = False,
        ) as response:
            response.raise_for_status()
            content = bytearray()
            for chunk in response.iter_raw(chunk_size = 8192):
                content.extend(chunk)
                if len(content) > limit:
                    raise RegistryUnavailable("The repository's engines.yaml is too large.")
        return content.decode("utf-8-sig")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise RegistryUnavailable(
                "GitHub could not find engines.yaml in the root of this public repository's default branch."
            ) from exc
        raise RegistryUnavailable("GitHub could not serve this repository's engines.yaml.") from exc
    except httpx.RequestError as exc:
        raise RegistryUnavailable("Could not reach GitHub. Try again when it is available.") from exc
    except UnicodeError as exc:
        raise RegistryUnavailable("The repository's engines.yaml must use UTF-8.") from exc


def _parse(source: GithubRegistry, text: str) -> RegistryContents:
    try:
        contents = engine_registry.parse_registry(
            text,
            EngineRegistrySource(source.id, source.repository),
            set(STACK_ENGINES) | {"auto", "default"},
        )
    except (ValueError, yaml.YAMLError, RecursionError) as exc:
        raise RegistryUnavailable("The repository's engines.yaml does not match Studio's registry schema.") from exc
    engines = {}
    for recipe, engine in contents.engines.items():
        # A GitHub recipe can never take over an install from another repository or the local registry.
        key = hashlib.sha256(f"{source.repository}/{recipe}".encode()).hexdigest()[:32]
        engine.id = f"github-{key}-{recipe[:20]}"
        engines[engine.id] = engine
    return RegistryContents(engines, contents.builtins)


def _publish(engines: dict[str, ServerEngine]) -> None:
    engine_install.ENGINE_NAMES.update({key: engine.name for key, engine in engines.items()})
    SERVER_ENGINES.update(engines)


def _persist(sources: dict[str, GithubRegistry]) -> None:
    run_as(
        OWNER,
        upsert_app_settings,
        {_SETTING: {source.repository: source.text for source in sources.values()}},
        read_back = False,
    )


def _load(source: GithubRegistry) -> None:
    status = "ready"
    try:
        text = _download(source.repository)
        contents = _parse(source, text)
    except RegistryUnavailable as exc:
        _LOG.info("Could not load registry %s: %s", source.repository, exc)
        status, text, contents = "error", source.text, RegistryContents()
        if text is not None:
            try:
                contents = _parse(source, text)
                status = "cached"
            except RegistryUnavailable:
                pass
    with registry_lock:
        if _sources.get(source.id) is not source:
            return
        if SERVER_ENGINES.keys() & contents.engines.keys():
            _LOG.warning("Registry %s has a conflicting managed engine ID", source.repository)
            status, text, contents = "error", source.text, RegistryContents()
        result = GithubRegistry(source.repository, status, text, contents.builtins)
        _sources[source.id] = result
        _publish(contents.engines)
        if status == "ready" and text != source.text:
            try:
                _persist(_sources)
            except Exception:
                _LOG.warning("Could not cache registry %s", source.repository, exc_info = True)


def _load_all(sources: tuple[GithubRegistry, ...]) -> None:
    with ThreadPoolExecutor(max_workers = 4) as executor:
        for _ in executor.map(_load, sources):
            pass


def start() -> None:
    with registry_lock:
        if _sources:
            return
        stored = run_as(OWNER, get_app_setting, _SETTING, {})
        stored = stored if isinstance(stored, dict) else {}
        repositories = {OFFICIAL_REPOSITORY: stored.get(OFFICIAL_REPOSITORY)}
        for name, value in stored.items():
            if len(repositories) > _MAX_COMMUNITY_REGISTRIES:
                break
            try:
                repositories[_repository(f"https://github.com/{name}")] = value
            except ValueError:
                continue
        for repository, text in repositories.items():
            source = GithubRegistry(repository, text = text if isinstance(text, str) else None)
            _sources[source.id] = source
        threading.Thread(
            target = _load_all, args = (tuple(_sources.values()),), name = "engine-registries",
            daemon = True,
        ).start()


def catalog() -> dict:
    start()
    with registry_lock:
        return {
            "local_status": engine_registry.local_registry_status,
            "local_builtins": engine_registry.local_registry_builtins,
            "official": _sources["official"].describe(),
            "community": [source.describe() for source in _sources.values() if not source.official],
        }


def change_community(*, source_id: str | None = None, url: str | None = None) -> None:
    start()
    source = GithubRegistry(_repository(url)) if url is not None else None
    if source is not None and source.official:
        raise ValueError("This repository is already configured as the official registry.")
    with registry_lock:
        before = _sources.get(source_id)
        if source_id is not None and (before is None or before.official):
            raise KeyError(source_id)
        if source is not None:
            if source.id in _sources:
                if source.id == source_id:
                    return
                raise RegistryConflict("This community registry is already configured.")
            if source_id is None and len(_sources) > _MAX_COMMUNITY_REGISTRIES:
                raise RegistryConflict("The community registry list is full.")
    text = _download(source.repository) if source is not None else None
    contents = _parse(source, text) if source is not None else RegistryContents()
    with registry_lock, ExitStack() as leases:
        current = _sources.get(source_id)
        if before is not None and (current is None or current.repository != before.repository):
            raise RegistryConflict("This registry changed while you were editing it. Try again.")
        if source is not None:
            if source.id in _sources or SERVER_ENGINES.keys() & contents.engines.keys():
                raise RegistryConflict("This community registry or its engine IDs are already configured.")
            if source_id is None and len(_sources) > _MAX_COMMUNITY_REGISTRIES:
                raise RegistryConflict("The community registry list is full.")
        old_ids = [
            engine.id for engine in SERVER_ENGINES.values()
            if engine.registry_source is not None and engine.registry_source.id == source_id
        ]
        for engine_id in old_ids:
            try:
                leases.enter_context(engine_install.engine_lease(engine_id, exclusive = True, wait = 0))
            except RuntimeError as exc:
                raise RegistryConflict("Stop running engines and wait for installations from this registry to finish.") from exc
            if engine_install.installed(engine_id):
                raise RegistryConflict("Remove the installed engines from this registry before changing its link.")
        proposed = dict(_sources)
        if source_id is not None:
            del proposed[source_id]
        if source is not None:
            proposed[source.id] = GithubRegistry(source.repository, "ready", text, contents.builtins)
        _persist(proposed)
        for engine_id in old_ids:
            del SERVER_ENGINES[engine_id]
            engine_install.ENGINE_NAMES.pop(engine_id, None)
        _sources.clear()
        _sources.update(proposed)
        _publish(contents.engines)
