# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Inference registry catalogs and installation-wide source settings."""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
import hashlib
import logging
import os
import re
import threading
import time
from pathlib import Path

import httpx
import yaml

from storage.studio_db import get_app_setting, upsert_app_settings
from utils.account_context import OWNER, run_as

from . import engine_install, engine_registry
from .engine_registry import LocalRegistrySource, RegistryContents
from .engine_registry_recipes import RecipeEngine
from .engine_specs import REGISTRY_ENGINE_IDS, SERVER_ENGINES, EngineRegistrySource, ServerEngine

OFFICIAL_REPOSITORY = "kmataru/unsloth-registry"
_SETTING = "inference_engine_registries"
_LOCAL_SETTING = "inference_engine_local_registries"
_MAX_COMMUNITY_REGISTRIES = 16
_MAX_LOCAL_REGISTRIES = 16
_CHECK_INTERVAL = 24 * 60 * 60
_REPOSITORY_URL = re.compile(
    r"https://github\.com/([a-z0-9][a-z0-9-]{0,38})/([a-z0-9_.-]{1,100})/?",
    re.IGNORECASE | re.ASCII,
)
_LOG = logging.getLogger(__name__)
registry_lock = threading.RLock()
_sources: dict[str, "GithubRegistry"] = {}
_local_sources: dict[str, "LocalFolderRegistry"] = {}
_check: Future[None] | None = None
_checked_at = float("-inf")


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
    engine_ids: tuple[str, ...] = ()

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
            "engine_ids": list(self.engine_ids),
        }


@dataclass(frozen = True)
class LocalFolderRegistry:
    source: LocalRegistrySource
    status: str = "loading"
    text: str | None = None
    builtins: dict[str, str | None] = field(default_factory = dict)

    def describe(self, include_path: bool) -> dict:
        info = self.source.info
        return {
            "id": info.id, "name": info.name, "status": self.status, "builtins": self.builtins,
            "path": str(self.source.path.parent) if include_path else None,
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
            "GET", url, headers = {"Accept-Encoding": "identity", "Cache-Control": "no-cache"},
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
            {"auto", "default"},
        )
    except (ValueError, yaml.YAMLError, RecursionError) as exc:
        raise RegistryUnavailable("The repository's engines.yaml does not match Studio's registry schema.") from exc
    engines = {}
    for recipe, engine in contents.engines.items():
        if source.official and recipe in REGISTRY_ENGINE_IDS:
            engines[recipe] = engine
            continue
        # A GitHub recipe can never take over an install from another repository or the local registry.
        key = hashlib.sha256(f"{source.repository}/{recipe}".encode()).hexdigest()[:32]
        engine.id = f"github-{key}-{recipe[:20]}"
        engines[engine.id] = engine
    return RegistryContents(engines, contents.builtins)


def _publish(engines: dict[str, ServerEngine]) -> None:
    engine_install.ENGINE_NAMES.update({key: engine.name for key, engine in engines.items()})
    SERVER_ENGINES.update(engines)


def _source_id(engine: ServerEngine | None) -> str | None:
    return engine.registry_source.id if engine is not None and engine.registry_source is not None else None


def _prepare_replacement(
    source_id: str, engines: dict[str, ServerEngine], *, replace_source: str | None = None,
):
    """Validate IDs and save any active recipe before its metadata is replaced."""
    # A configured local recipe takes precedence over the official recipe for the
    # same former built-in ID. Both refer to the same installation directory.
    if source_id == "official":
        engines = {
            key: engine for key, engine in engines.items()
            if not (
                key in REGISTRY_ENGINE_IDS and (current := SERVER_ENGINES.get(key))
                and current.registry_source and current.registry_source.is_local
            )
        }
    existing = {
        key: engine for key, engine in SERVER_ENGINES.copy().items()
        if _source_id(engine) == source_id or (replace_source is not None and _source_id(engine) == replace_source) or (
            key in REGISTRY_ENGINE_IDS and key in engines and engines[key].registry_source.is_local
            and _source_id(engine) == "official"
        )
    }
    if (SERVER_ENGINES.keys() - existing.keys()) & engines.keys():
        raise RegistryUnavailable("The registry has a conflicting managed engine ID.")

    for key in existing.keys() & engines.keys():
        prior = existing[key]
        if not isinstance(prior, RecipeEngine) or prior.digest() == engines[key].digest():
            continue
        # A shared lease can coexist with a running model. Exclude operations
        # that could replace or delete the directory while we save its recipe.
        info = engine_install.installed(key)
        if info and info.get("profile_digest") == prior.digest():
            with engine_install.engine_lease(key, wait = 0):
                info = engine_install.installed(key)
                if info and info.get("profile_digest") == prior.digest():
                    prior.remember_recipe(Path(info["path"]))

    return existing, engines


def _replace_recipes(source_id: str, engines: dict[str, ServerEngine]) -> None:
    """Apply validated metadata under registry_lock, preserving installed recipes."""
    existing, engines = _prepare_replacement(source_id, engines)
    for key in existing.keys() - engines.keys():
        # An upstream removal must not strand an install or interrupt its job.
        try:
            with engine_install.engine_lease(key, exclusive = True, wait = 0):
                if engine_install.installed(key) is None:
                    del SERVER_ENGINES[key]
                    engine_install.ENGINE_NAMES.pop(key, None)
        except (OSError, RuntimeError):
            continue
    _publish(engines)


def _persist(sources: dict[str, GithubRegistry]) -> None:
    run_as(
        OWNER,
        upsert_app_settings,
        {_SETTING: {source.repository: source.text for source in sources.values()}},
        read_back = False,
    )


def _load(source: GithubRegistry) -> None:
    try:
        text = _download(source.repository)
        contents = _parse(source, text)
    except RegistryUnavailable as exc:
        _LOG.info("Could not load registry %s: %s", source.repository, exc)
        contents = None
    with registry_lock:
        if _sources.get(source.id) is not source:
            return
        # When starting up, the last valid manifest may be needed to recover an
        # installed recipe from before installations began recording snapshots.
        cached = source.text is not None and source.status in ("ready", "cached")
        builtins = source.builtins
        engine_ids = source.engine_ids
        if source.status == "loading" and source.text is not None:
            try:
                previous = _parse(source, source.text)
                _replace_recipes(source.id, previous.engines)
                cached, builtins = True, previous.builtins
                engine_ids = tuple(previous.engines)
            except (OSError, RuntimeError, RegistryUnavailable) as exc:
                _LOG.info("Could not load the cached registry %s: %s", source.repository, exc)
        if contents is not None:
            try:
                _replace_recipes(source.id, contents.engines)
            except (OSError, RuntimeError, RegistryUnavailable) as exc:
                _LOG.info("Could not refresh registry %s: %s", source.repository, exc)
                contents = None
        if contents is None:
            _sources[source.id] = GithubRegistry(
                source.repository, "cached" if cached else "error", source.text, builtins, engine_ids,
            )
            return
        _sources[source.id] = GithubRegistry(
            source.repository, "ready", text, contents.builtins, tuple(contents.engines),
        )
        if text != source.text:
            try:
                _persist(_sources)
            except Exception:
                _LOG.warning("Could not cache registry %s", source.repository, exc_info = True)


def _load_local() -> None:
    source = engine_registry.configured_local_source()
    if source is None:
        return
    with registry_lock:
        reserved = {"auto", "default"} | {
            key for key, engine in SERVER_ENGINES.copy().items()
            if _source_id(engine) != source.info.id
            and not (key in REGISTRY_ENGINE_IDS and _source_id(engine) == "official")
        }
    try:
        contents = engine_registry.load_registry(source, reserved)
        with registry_lock:
            _replace_recipes(source.info.id, contents.engines)
            engine_registry.local_registry_builtins = contents.builtins
            engine_registry.local_registry_status = "ready"
    except (OSError, RuntimeError, ValueError, yaml.YAMLError, RecursionError) as exc:
        _LOG.info("Could not refresh local engine registry: %s", exc)
        with registry_lock:
            last_status = engine_registry.local_registry_status
            engine_registry.local_registry_status = (
                "cached" if last_status in ("ready", "cached") else "error"
            )


def _folder_source(folder: Path) -> LocalRegistrySource:
    key = hashlib.sha256(os.path.normcase(str(folder)).encode()).hexdigest()[:32]
    return LocalRegistrySource(folder / "engines.yaml", f"local-folder-{key}")


def _parse_folder(source: LocalRegistrySource, text: str) -> RegistryContents:
    try:
        contents = engine_registry.parse_registry(text, source.info, {"auto", "default", "maya"})
    except (ValueError, yaml.YAMLError, RecursionError) as exc:
        raise RegistryUnavailable("The folder's engines.yaml does not match Studio's registry schema.") from exc
    engines = {}
    for recipe, engine in contents.engines.items():
        if recipe not in REGISTRY_ENGINE_IDS:
            key = hashlib.sha256(f"{source.id}/{recipe}".encode()).hexdigest()[:32]
            engine.id = f"local-{key}-{recipe[:20]}"
        engines[engine.id] = engine
    return RegistryContents(engines, contents.builtins)


def _persist_folders(sources: dict[str, LocalFolderRegistry]) -> None:
    run_as(
        OWNER, upsert_app_settings,
        {_LOCAL_SETTING: {str(entry.source.path.parent): entry.text for entry in sources.values()}},
        read_back = False,
    )


def _load_folder(entry: LocalFolderRegistry) -> None:
    source = entry.source
    try:
        text = source.read()
        contents = _parse_folder(source, text)
    except (OSError, ValueError) as exc:
        _LOG.info("Could not read local engine registry %s: %s", source.path, exc)
        contents = None

    with registry_lock:
        if _local_sources.get(source.id) is not entry:
            return
        last_good = entry
        if entry.status == "loading" and entry.text is not None:
            try:
                cached = _parse_folder(source, entry.text)
                _replace_recipes(source.id, cached.engines)
                last_good = replace(entry, status = "cached", builtins = cached.builtins)
            except (OSError, RuntimeError, RegistryUnavailable) as exc:
                _LOG.info("Could not restore local registry %s: %s", source.path, exc)
        if contents is not None:
            try:
                _replace_recipes(source.id, contents.engines)
            except (OSError, RuntimeError, RegistryUnavailable) as exc:
                _LOG.info("Could not refresh local registry %s: %s", source.path, exc)
            else:
                _local_sources[source.id] = LocalFolderRegistry(source, "ready", text, contents.builtins)
                if text != entry.text:
                    try:
                        _persist_folders(_local_sources)
                    except Exception:
                        _LOG.warning("Could not cache local registry %s", source.path, exc_info = True)
                return
        _local_sources[source.id] = replace(
            last_good, status = "cached" if last_good.status in ("ready", "cached") else "error",
        )


def _load_all(sources: tuple[GithubRegistry, ...], job: Future[None]) -> None:
    global _check, _checked_at
    error = None
    try:
        with ThreadPoolExecutor(max_workers = 4) as executor:
            remote_checks = executor.map(_load, sources)
            _load_local()
            with registry_lock:
                local_entries = tuple(_local_sources.values())
            for entry in local_entries:
                _load_folder(entry)
            for _ in remote_checks:
                pass
    except Exception as exc:
        _LOG.exception("Engine registry check failed")
        error = exc
    finally:
        with registry_lock:
            _checked_at = time.monotonic()
            _check = None
            if error is not None:
                job.set_exception(error)
            else:
                job.set_result(None)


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
        folders = run_as(OWNER, get_app_setting, _LOCAL_SETTING, {})
        if isinstance(folders, dict):
            for folder, text in list(folders.items())[:_MAX_LOCAL_REGISTRIES]:
                source = _folder_source(Path(folder))
                _local_sources[source.id] = LocalFolderRegistry(
                    source, text = text if isinstance(text, str) else None,
                )


def refresh(*, force: bool = False) -> None:
    """Schedule a cached check, or wait for a manual refresh of every source."""
    global _check
    start()
    with registry_lock:
        if _check is None and (force or time.monotonic() - _checked_at >= _CHECK_INTERVAL):
            _check = Future()
            threading.Thread(
                target = _load_all, args = (tuple(_sources.values()), _check),
                name = "engine-registries", daemon = True,
            ).start()
        job = _check
    if force and job is not None:
        job.result()


def catalog(*, include_local_paths: bool = False) -> dict:
    start()
    with registry_lock:
        return {
            "local_status": engine_registry.local_registry_status,
            "local_builtins": engine_registry.local_registry_builtins,
            "local_folders": [entry.describe(include_local_paths) for entry in _local_sources.values()],
            "official": _sources["official"].describe(),
            "community": [source.describe() for source in _sources.values() if not source.official],
        }


def local_folder_source(source_id: str) -> LocalRegistrySource | None:
    start()
    with registry_lock:
        entry = _local_sources.get(source_id)
        return entry.source if entry is not None else None


def change_local_folder(*, source_id: str | None = None, folder: str | None = None) -> None:
    """Validate a host folder and update its catalog without removing installations."""
    start()
    next_entry = None
    contents = RegistryContents()
    if folder is not None:
        directory = Path(folder.strip()).expanduser()
        if not directory.is_absolute():
            raise ValueError("Enter an absolute path to a folder on the Studio host.")
        try:
            source = _folder_source(directory.resolve())
            text = source.read()
        except (OSError, UnicodeError) as exc:
            raise RegistryUnavailable("Could not read engines.yaml in that host folder.") from exc
        contents = _parse_folder(source, text)
        next_entry = LocalFolderRegistry(source, "ready", text, contents.builtins)

    with registry_lock, ExitStack() as leases:
        old_entry = _local_sources.get(source_id)
        if source_id is not None and old_entry is None:
            raise KeyError(source_id)
        if next_entry is not None:
            next_id = next_entry.source.id
            if next_id == source_id:
                return
            configured = engine_registry.configured_local_source()
            if next_id in _local_sources or (
                configured is not None and configured.path.expanduser().resolve() == next_entry.source.path
            ):
                raise RegistryConflict("This local registry folder is already configured.")
            if source_id is None and len(_local_sources) >= _MAX_LOCAL_REGISTRIES:
                raise RegistryConflict("The local registry list is full.")

        old_ids = [
            key for key, engine in SERVER_ENGINES.items() if _source_id(engine) == source_id
        ] if old_entry else []
        for key in old_ids:
            try:
                leases.enter_context(engine_install.engine_lease(key, exclusive = True, wait = 0))
            except RuntimeError as exc:
                raise RegistryConflict("Stop running engines and wait for installations from this registry to finish.") from exc
            if engine_install.installed(key):
                raise RegistryConflict("Remove the installed engines from this registry before changing its folder.")

        if next_entry is not None:
            _prepare_replacement(next_entry.source.id, contents.engines, replace_source = source_id)

        # A removed Local override can reveal the already downloaded Official recipe immediately.
        official = _sources["official"]
        restore = {}
        if official.text and REGISTRY_ENGINE_IDS.intersection(old_ids):
            try:
                official_recipes = _parse(official, official.text).engines
                restore = {key: official_recipes[key] for key in old_ids if key in official_recipes}
            except RegistryUnavailable:
                pass

        proposed = dict(_local_sources)
        if old_entry is not None:
            del proposed[source_id]
        if next_entry is not None:
            proposed[next_entry.source.id] = next_entry
        _persist_folders(proposed)
        for key in old_ids:
            del SERVER_ENGINES[key]
            engine_install.ENGINE_NAMES.pop(key, None)
        _local_sources.clear()
        _local_sources.update(proposed)
        _publish({**restore, **contents.engines})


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
            proposed[source.id] = GithubRegistry(
                source.repository, "ready", text, contents.builtins, tuple(contents.engines),
            )
        _persist(proposed)
        for engine_id in old_ids:
            del SERVER_ENGINES[engine_id]
            engine_install.ENGINE_NAMES.pop(engine_id, None)
        _sources.clear()
        _sources.update(proposed)
        _publish(contents.engines)
