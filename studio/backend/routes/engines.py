# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Owner-controlled installation of optional local serving engines."""

import asyncio
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from auth import policy
from auth.authentication import get_current_subject
from core.inference import engine_install, remote_engine_registries, engine_registry
from core.inference.engine_specs import EngineName, managed_engine_ids
from utils.account_context import is_owner_context

_LOGO_MEDIA = {
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".webp": "image/webp",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".gif": "image/gif",
}

Engine = EngineName
router = APIRouter(dependencies = [Depends(get_current_subject)])


def _reap_crashed_engine() -> None:
    """A crashed engine holds its lease until reaped, blocking repair and removal."""
    from routes.inference import _peek_inference_backend, reap_dead_managed_engine

    backend = _peek_inference_backend()
    if getattr(backend, "_managed_engine", None) is not None:
        reap_dead_managed_engine(backend)


@router.get("")
async def list_engines(include_registries: bool = False, force_refresh: bool = False):
    def rows():
        _reap_crashed_engine()
        remote_engine_registries.refresh(force = force_refresh)
        with remote_engine_registries.registry_lock:
            registries = (
                remote_engine_registries.catalog(include_local_paths = is_owner_context())
                if include_registries else None
            )
            engines = [engine_install.status(name) for name in managed_engine_ids()]
            return {"engines": engines, "registries": registries} if include_registries else engines

    return await asyncio.to_thread(rows)


@router.get("/logo/{source_id}/{filename}")
async def local_registry_logo(source_id: str, filename: str):
    source = await asyncio.to_thread(remote_engine_registries.local_folder_source, source_id)
    return _registry_logo(source, filename)


def _registry_logo(source: engine_registry.LocalRegistrySource | None, filename: str):
    """Serve supported image files from a registered folder's logos/ directory."""
    if "/" in filename or "\\" in filename or filename.startswith("."):
        raise HTTPException(status_code = 400, detail = "Invalid logo name.")
    if source is None:
        raise HTTPException(status_code = 404, detail = "Local registry not configured.")
    media_type = _LOGO_MEDIA.get(Path(filename).suffix.lower())
    if media_type is None:
        raise HTTPException(status_code = 404, detail = "Logo not found.")
    directory = source.path.expanduser().parent.resolve()
    root = (directory / "logos").resolve()
    path = (root / Path(filename).name).resolve()
    if root.parent != directory or path.parent != root or not path.is_file():
        raise HTTPException(status_code = 404, detail = "Logo not found.")
    return FileResponse(path, media_type = media_type)


class CommunityRegistryLink(BaseModel):
    url: str = Field(min_length = 1, max_length = 256)


class LocalRegistryFolder(BaseModel):
    folder: str = Field(min_length = 1, max_length = 4096)


async def _change_registry(change, not_found: str, **kwargs):
    try:
        await asyncio.to_thread(change, **kwargs)
    except remote_engine_registries.RegistryConflict as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    except remote_engine_registries.RegistryUnavailable as exc:
        raise HTTPException(status_code = 422, detail = str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code = 404, detail = not_found) from exc


async def _change_community(**kwargs):
    await _change_registry(remote_engine_registries.change_community, "Community registry not found.", **kwargs)


async def _change_local(**kwargs):
    await _change_registry(remote_engine_registries.change_local_folder, "Local registry not found.", **kwargs)


@router.post("/registries/local", status_code = 204, dependencies = [Depends(policy.require_owner)])
async def add_local_registry(payload: LocalRegistryFolder):
    await _change_local(folder = payload.folder)


@router.put("/registries/local/{source_id}", status_code = 204, dependencies = [Depends(policy.require_owner)])
async def update_local_registry(source_id: str, payload: LocalRegistryFolder):
    await _change_local(source_id = source_id, folder = payload.folder)


@router.delete("/registries/local/{source_id}", status_code = 204, dependencies = [Depends(policy.require_owner)])
async def remove_local_registry(source_id: str):
    await _change_local(source_id = source_id)


@router.post("/registries/community", status_code = 204, dependencies = [Depends(policy.require_owner)])
async def add_community_registry(payload: CommunityRegistryLink):
    await _change_community(url = payload.url)


@router.put("/registries/community/{source_id}", status_code = 204, dependencies = [Depends(policy.require_owner)])
async def update_community_registry(source_id: str, payload: CommunityRegistryLink):
    await _change_community(source_id = source_id, url = payload.url)


@router.delete("/registries/community/{source_id}", status_code = 204, dependencies = [Depends(policy.require_owner)])
async def remove_community_registry(source_id: str):
    await _change_community(source_id = source_id)


@router.get("/{engine}/download-estimate", dependencies = [Depends(policy.require_owner)])
async def download_estimate(engine: Engine):
    return await asyncio.to_thread(engine_install.estimate_download, engine)


@router.post("/{engine}/install", dependencies = [Depends(policy.require_owner)])
async def install(engine: Engine, repair: bool = True):
    try:
        await asyncio.to_thread(_reap_crashed_engine)
        return await asyncio.to_thread(engine_install.start_install, engine, repair = repair)
    except RuntimeError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc


@router.post("/{engine}/cancel", dependencies = [Depends(policy.require_owner)])
async def cancel(engine: Engine):
    return await asyncio.to_thread(engine_install.cancel_install, engine)


@router.post("/{engine}/update-recipe", dependencies = [Depends(policy.require_owner)])
async def update_recipe(engine: Engine):
    try:
        await asyncio.to_thread(_reap_crashed_engine)
        return await asyncio.to_thread(engine_install.update_recipe, engine)
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc


@router.delete("/{engine}", dependencies = [Depends(policy.require_owner)])
async def remove(engine: Engine):
    try:
        await asyncio.to_thread(_reap_crashed_engine)
        return await asyncio.to_thread(engine_install.remove, engine)
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code = 409,
            detail = "Unload the engine and wait for installation to finish before removing it.",
        ) from exc


@router.post("/{engine}/rollback", dependencies = [Depends(policy.require_owner)])
async def rollback(engine: Engine):
    try:
        await asyncio.to_thread(_reap_crashed_engine)
        return await asyncio.to_thread(engine_install.rollback, engine)
    except RuntimeError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc


@router.delete("/wsl/environment", dependencies = [Depends(policy.require_owner)])
async def remove_wsl_environment():
    """Windows only: delete Unsloth's private WSL distro with every engine inside it."""
    try:
        await asyncio.to_thread(_reap_crashed_engine)
        return await asyncio.to_thread(engine_install.remove_wsl_environment)
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
