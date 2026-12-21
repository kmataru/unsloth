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
        if include_registries or force_refresh:
            remote_engine_registries.refresh(force = force_refresh)
        with remote_engine_registries.registry_lock:
            registries = remote_engine_registries.catalog() if include_registries else None
            engines = [engine_install.status(name) for name in managed_engine_ids()]
            return {"engines": engines, "registries": registries} if include_registries else engines

    return await asyncio.to_thread(rows)


@router.get("/logo/{filename}")
async def engine_logo(filename: str):
    """Serve a logo file from the configured local registry's logos/ directory."""
    if "/" in filename or "\\" in filename or filename.startswith("."):
        raise HTTPException(status_code = 400, detail = "Invalid logo name.")
    source = engine_registry.configured_local_source()
    if source is None:
        raise HTTPException(status_code = 404, detail = "Local registry not configured.")
    root = (source.path.parent / "logos").resolve()
    path = (root / Path(filename).name).resolve()
    if path.parent != root or not path.is_file():
        raise HTTPException(status_code = 404, detail = "Logo not found.")
    return FileResponse(path, media_type = _LOGO_MEDIA.get(path.suffix.lower(), "application/octet-stream"))


class CommunityRegistryLink(BaseModel):
    url: str = Field(min_length = 1, max_length = 256)


async def _change_community(*, source_id: str | None = None, url: str | None = None):
    try:
        await asyncio.to_thread(remote_engine_registries.change_community, source_id = source_id, url = url)
    except remote_engine_registries.RegistryConflict as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    except remote_engine_registries.RegistryUnavailable as exc:
        raise HTTPException(status_code = 422, detail = str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code = 404, detail = "Community registry not found.") from exc


@router.post("/registries/community", status_code = 204, dependencies = [Depends(policy.require_owner)])
async def add_community_registry(payload: CommunityRegistryLink):
    await _change_community(url = payload.url)


@router.put("/registries/community/{source_id}", status_code = 204, dependencies = [Depends(policy.require_owner)])
async def update_community_registry(source_id: str, payload: CommunityRegistryLink):
    await _change_community(source_id = source_id, url = payload.url)


@router.delete("/registries/community/{source_id}", status_code = 204, dependencies = [Depends(policy.require_owner)])
async def remove_community_registry(source_id: str):
    await _change_community(source_id = source_id)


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
