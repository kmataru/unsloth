# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import hashlib
import io
import json
import subprocess
import tarfile
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml

from core.inference import (
    engine_download_estimate,
    engine_install,
    engine_registry,
    engine_registry_recipes,
    engine_release_archive,
    managed_engine,
    remote_engine_registries as remote,
    wsl_host,
)
from core.inference.engine_specs import REGISTRY_ENGINE_IDS, Launch


@pytest.fixture
def registry_file(tmp_path):
    def write(*entries, schema_version = 2, builtins = None):
        path = tmp_path / "engines.yaml"
        data = {"schema_version": schema_version, "engines": list(entries)}
        if builtins is not None:
            data["builtins"] = builtins
        path.write_text(
            yaml.safe_dump(data),
            encoding = "utf-8",
        )
        return path

    return write


@pytest.fixture
def entry():
    return {
        "id": "test-inference-server",
        "name": "Custom Inference Server",
        "version": "2026-preview",
        "formats": ["safetensors", "gguf"],
        "gpu_selection": "physical",
        "single_gpu": True,
        "reject_quantizations": ["unsupported-format"],
        "launch": {
            "argv": [
                "${install_dir}/custom-launcher",
                "start",
                "--listen=${host}:${port}",
                "--checkpoint",
                "${model_path}",
                "--devices",
                "${gpu_ids}",
            ],
            "env": {"MODEL_ALIAS": "${model_id}"},
            "auth_env": "CUSTOM_SERVER_KEY",
        },
        "variants": [{"id": "portable"}],
    }


@pytest.mark.parametrize(
    "failure", ["missing", "malformed", "version", "duplicate-id", "reserved-id", "unknown-variable"]
)
def test_invalid_local_folder_does_not_change_the_catalog(failure, registry_file, entry, github_registries):
    if failure == "version":
        path = registry_file(entry, schema_version = 1)
    elif failure == "duplicate-id":
        path = registry_file(entry, entry)
    elif failure == "reserved-id":
        path = registry_file({**entry, "id": "maya"})
    elif failure == "unknown-variable":
        entry["launch"]["argv"].append("${argv_secret}")
        path = registry_file({**entry, "id": "other-id"}, entry)
    elif failure == "missing":
        path = registry_file(entry).parent / "missing" / "engines.yaml"
    else:
        path = registry_file(entry)
        path.write_text("schema_version: [", encoding = "utf-8")
    before = dict(remote.SERVER_ENGINES)
    with pytest.raises(remote.RegistryUnavailable):
        remote.change_local_folder(folder = str(path.parent))
    assert remote.SERVER_ENGINES == before
    assert remote.catalog()["local_folders"] == []


def test_duplicate_registry_fields_fail(registry_file, entry):
    path = registry_file(entry)
    with path.open("a", encoding = "utf-8") as file:
        file.write("schema_version: 2\n")
    with pytest.raises(ValueError, match = "Duplicate registry field"):
        engine_registry.load_registry(engine_registry.LocalRegistrySource(path), set())


@pytest.fixture
def github_registries(monkeypatch, tmp_path):
    official = remote.GithubRegistry(remote.OFFICIAL_REPOSITORY)
    monkeypatch.setattr(remote, "_sources", {official.id: official})
    monkeypatch.setattr(remote, "_local_sources", {})
    monkeypatch.setattr(remote, "_check", None)
    monkeypatch.setattr(remote, "_checked_at", float("-inf"))
    monkeypatch.setattr(remote, "SERVER_ENGINES", remote.SERVER_ENGINES.copy())
    monkeypatch.setattr(engine_install, "SERVER_ENGINES", remote.SERVER_ENGINES)
    monkeypatch.setattr(engine_install, "ENGINE_NAMES", engine_install.ENGINE_NAMES.copy())
    monkeypatch.setattr(engine_install, "engine_root", lambda: tmp_path)
    stored = {}
    monkeypatch.setattr(remote, "upsert_app_settings", lambda values, **_: stored.update(values))
    return official, stored


def test_force_refresh_checks_local_official_and_community_sources(
    monkeypatch, registry_file, entry, github_registries,
):
    official, _ = github_registries
    path = registry_file(entry)
    remote.change_local_folder(folder = str(path.parent))
    local_id = next(iter(remote._local_sources))
    documents = {official.repository: path.read_text(encoding = "utf-8")}
    documents["test/community"] = documents[official.repository]
    monkeypatch.setattr(remote, "_download", documents.__getitem__)
    remote.change_community(url = "https://github.com/test/community")
    remote.refresh(force = True)
    registered = {
        engine.registry_source.id: engine.id
        for engine in remote.SERVER_ENGINES.values() if engine.name == entry["name"]
    }
    assert registered.keys() == {local_id, "official", "test:community"}
    assert {remote.SERVER_ENGINES[key].version for key in registered.values()} == {entry["version"]}

    documents[official.repository] = yaml.safe_dump({
        "schema_version": 2, "engines": [{**entry, "version": "3"}],
    })
    documents["test/community"] = "broken: yaml"
    registry_file({**entry, "version": "2"})
    remote.refresh()
    assert remote.SERVER_ENGINES[registered[local_id]].version == entry["version"]
    remote.refresh(force = True)
    assert remote.SERVER_ENGINES[registered[local_id]].version == "2"
    assert remote.SERVER_ENGINES[registered["official"]].version == "3"
    assert remote.SERVER_ENGINES[registered["test:community"]].version == entry["version"]
    assert remote.catalog()["community"][0]["status"] == "cached"


def test_official_recipe_uses_existing_install_id_without_overriding_local(
    monkeypatch, registry_file, entry, github_registries, tmp_path,
):
    official, _ = github_registries
    active = tmp_path / "vllm" / "active.json"
    active.parent.mkdir()
    active.write_text(json.dumps({
        "directory": "env-legacy",
        "version": "0.30.0",
        "profile_digest": "old-stack-digest",
        "host": "wsl",
        "distro": "Unsloth-Engines-legacy",
    }), encoding = "utf-8")
    text = yaml.safe_dump({
        "schema_version": 2, "engines": [{**entry, "id": "vllm-server"}],
    })
    contents = remote._parse(official, text)
    assert set(contents.engines) == {"vllm"}
    community = remote._parse(remote.GithubRegistry("test/community"), text)
    assert next(iter(community.engines)).startswith("github-")

    monkeypatch.setattr(engine_install, "support_reason", lambda *_, **__: None)
    monkeypatch.setattr(engine_install, "_host_status", lambda *_, **__: {})
    remote._replace_recipes(official.id, contents.engines)
    row = engine_install.status("vllm")
    assert row["registry_source"]["id"] == "official"
    assert row["installed"] and row["installed_version"] == "0.30.0"
    assert row["update_available"]
    assert not row["installed_recipe_available"]

    path = registry_file({**entry, "id": "vllm", "name": "Local vLLM"})
    remote.change_local_folder(folder = str(path.parent))
    local_id = next(iter(remote._local_sources))
    monkeypatch.setattr(remote, "_download", lambda _: text)
    remote._load(official)
    row = engine_install.status("vllm")
    assert row["registry_source"]["id"] == local_id
    assert row["installed"] and row["name"] == "Local vLLM"
    assert remote.catalog()["official"]["engine_ids"] == ["vllm"]

    def offline(_):
        raise remote.RegistryUnavailable("Connection failed.")

    monkeypatch.setattr(remote, "_download", offline)
    remote._load(remote._sources[official.id])
    assert remote.catalog()["official"]["status"] == "cached"
    assert remote.catalog()["official"]["engine_ids"] == ["vllm"]


@pytest.mark.parametrize("engine_id", sorted(REGISTRY_ENGINE_IDS))
def test_local_recipes_discover_the_original_native_engine_directories(
    engine_id, entry, github_registries, monkeypatch, tmp_path,
):
    text = yaml.safe_dump({"schema_version": 2, "engines": [{**entry, "id": engine_id}]})
    contents = engine_registry.parse_registry(
        text, engine_registry.EngineRegistrySource("local", "Local registry"), set(),
    )
    remote._replace_recipes("local", contents.engines)
    root = tmp_path / engine_id
    directory = root / "env-original"
    marker = (
        directory / "bin" / "python" if engine_id in ("vllm", "sglang")
        else directory / engine_install.INSTALLED_MARKER
    )
    marker.parent.mkdir(parents = True)
    marker.write_text("0.1", encoding = "utf-8")
    (root / "active.json").write_text(json.dumps({
        "directory": directory.name, "version": "0.1", "profile_digest": "old-digest",
    }), encoding = "utf-8")
    monkeypatch.setattr(engine_install, "support_reason", lambda *_, **__: None)
    row = engine_install.status(engine_id)
    assert row["installed"] and row["installed_version"] == "0.1"
    assert row["registry_source"]["id"] == "local"
    assert not row["installed_recipe_available"]


def test_community_registry_lifecycle(monkeypatch, entry, registry_file, github_registries):
    official, stored = github_registries
    path = registry_file(entry, builtins = [{"id": "vllm", "badge": "BETA"}])
    text = path.read_text(encoding = "utf-8")
    # Both remote sources can publish the same recipe ID without masking either install.
    monkeypatch.setattr(remote, "_download", lambda _: text)
    local = engine_registry.load_registry(engine_registry.LocalRegistrySource(path), set())
    remote.SERVER_ENGINES.update(local.engines)
    remote._load(official)
    remote.change_community(url = "https://github.com/Test/Community.git/")
    catalog = remote.catalog()
    assert catalog["official"]["status"] == "ready"
    assert catalog["official"]["builtins"] == {"vllm": "BETA"}
    assert set(next(iter(stored.values()))) == {"test/community", remote.OFFICIAL_REPOSITORY}
    matching = [engine for engine in remote.SERVER_ENGINES.values() if engine.name == entry["name"]]
    assert len({engine.id for engine in matching}) == 3
    assert {engine.registry_source.id for engine in matching} == {"local", "official", "test:community"}
    community = next(engine for engine in matching if engine.registry_source.id == "test:community")
    assert catalog["community"] == [{
        "id": "test:community", "name": "test/community",
        "url": "https://github.com/test/community", "status": "ready", "builtins": {"vllm": "BETA"},
        "engine_ids": [community.id],
    }]
    assert engine_install.profile(community.id)["server"] is community
    assert engine_install.ENGINE_NAMES[community.id] == entry["name"]
    with engine_install.engine_lease(community.id, exclusive = True, wait = 0):
        with pytest.raises(remote.RegistryConflict, match = "wait for installations"):
            remote.change_community(source_id = "test:community")
    monkeypatch.setattr(engine_install, "installed", lambda _: {"version": "2026-preview"})
    with pytest.raises(remote.RegistryConflict, match = "Remove the installed engines"):
        remote.change_community(source_id = "test:community")
    monkeypatch.setattr(engine_install, "installed", lambda _: None)
    with pytest.raises(remote.RegistryConflict, match = "already configured"):
        remote.change_community(url = "https://github.com/test/community")
    remote.change_community(source_id = "test:community", url = "https://github.com/test/replacement")
    assert community.id not in remote.SERVER_ENGINES
    assert remote.catalog()["community"][0]["id"] == "test:replacement"
    remote.change_community(source_id = "test:replacement")
    assert remote.catalog()["community"] == []
    assert set(next(iter(stored.values()))) == {remote.OFFICIAL_REPOSITORY}


def test_registry_falls_back_to_last_valid_recipes_and_rejects_bad_edit(
    monkeypatch, registry_file, entry, github_registries,
):
    official, _ = github_registries
    text = registry_file(entry).read_text(encoding = "utf-8")
    cached = remote.GithubRegistry(official.repository, text = text)
    remote._sources[cached.id] = cached
    monkeypatch.setattr(remote, "_download", lambda _: "invalid: yaml")
    remote._load(cached)
    assert remote.catalog()["official"]["status"] == "cached"
    assert any(engine.registry_source and engine.registry_source.id == "official"
               for engine in remote.SERVER_ENGINES.values())
    with pytest.raises(remote.RegistryUnavailable, match = "registry schema"):
        remote.change_community(url = "https://github.com/test/invalid")
    assert remote.catalog()["community"] == []


@pytest.mark.parametrize("full_resolution", [True, False])
def test_download_estimate_uses_wsl_recipe_without_running_it(monkeypatch, entry, full_resolution):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from routes import engines
    from utils.account_context import AccountContext, run_as

    entry["version"] = "1.2.3"
    entry["variants"] = [{
        "id": "windows-wsl",
        "target": "wsl2",
        "match": {"system": "Windows", "architecture": "x86_64", "gpu_platform": "cuda"},
        "install": [
            {"kind": "command", "argv": ["${uv}", "venv", "--python", "3.13", "${install_dir}/venv"]},
            {
                "kind": "command",
                "argv": [
                    "${uv}", "pip", "install", "--python", "${install_dir}/venv/bin/python",
                    "--torch-backend=cu130", "sample-engine==${version}",
                ],
            },
            {"kind": "command", "argv": ["sh", "-ec", "echo 'additional setup'"]},
        ],
    }]
    recipe = engine_registry_recipes.RecipeEngine(engine_registry.EngineEntry.model_validate(entry))
    monkeypatch.setitem(engine_install.SERVER_ENGINES, recipe.id, recipe)
    monkeypatch.setattr(engine_install, "_uv_executable", lambda: "studio-uv")
    monkeypatch.setattr(engine_install, "gpu_platform", lambda: "cuda")
    monkeypatch.setattr(engine_install, "_driver_rows", lambda *_: [])
    monkeypatch.setattr(engine_registry_recipes.platform, "system", lambda: "Windows")
    monkeypatch.setattr(engine_registry_recipes.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(wsl_host, "summary", lambda: {"distro": "Unsloth"})
    calls = []

    def resolve(argv, **kwargs):
        calls.append(argv)
        assert argv[:5] == ["studio-uv", "--no-config", "pip", "compile", "--format"]
        assert argv[argv.index("--python-platform") + 1] == "x86_64-manylinux_2_39"
        assert argv[argv.index("--torch-backend") + 1] == "cu130"
        assert "--no-python-downloads" in argv and "--only-binary=:all:" in argv
        assert kwargs["input"] == "sample-engine==1.2.3\n"
        if not full_resolution and "--no-deps" not in argv:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        lock = '''
[[packages]]
wheels = [{ url = "https://files.pythonhosted.org/sample.whl", size = 1234 }]
'''
        if "--no-deps" not in argv:
            lock += '''
[[packages]]
wheels = [{ url = "https://files.pythonhosted.org/dependency.whl", size = 567 }]
'''
        return SimpleNamespace(stdout = lock)

    monkeypatch.setattr(engine_download_estimate.subprocess, "run", resolve)
    app = FastAPI()
    app.include_router(engines.router, prefix = "/api/engines")
    app.dependency_overrides[engines.get_current_subject] = lambda: "test-account"
    client = TestClient(app)
    url = f"/api/engines/{recipe.id}/download-estimate"
    assert run_as(AccountContext("viewer", "viewer"), client.get, url).status_code == 403
    assert not calls
    response = client.get(url)
    assert response.status_code == 200
    assert response.json() == {
        "download_bytes": 1801 if full_resolution else 1234, "complete": False,
    }
    assert ["--no-deps" in command for command in calls] == (
        [False] if full_resolution else [False, True]
    )


def test_download_estimate_prices_public_archive_and_skips_local_package(monkeypatch):
    variant = engine_registry.RecipeVariant.model_validate({
        "id": "native",
        "install": [
            {
                "kind": "archive",
                "url": "https://github.com/example/download/archive.tar.gz",
                "format": "tar.gz",
                "sha256": "a" * 64,
            },
            {"kind": "command", "argv": ["${uv}", "pip", "install", "${install_dir}/archive"]},
        ],
    })
    requests = []

    def send(request):
        requests.append(request)
        if request.url.host == "github.com":
            return httpx.Response(302, headers = {"Location": "https://codeload.github.com/archive.tar.gz"})
        return httpx.Response(200, headers = {"Content-Length": "8192"})

    def unexpected_subprocess(*args, **kwargs):
        pytest.fail("A local package must not be resolved before installation.")

    client = httpx.Client(transport = httpx.MockTransport(send))
    monkeypatch.setattr(engine_download_estimate.httpx, "Client", lambda **kwargs: client)
    monkeypatch.setattr(engine_download_estimate.subprocess, "run", unexpected_subprocess)
    assert engine_download_estimate.estimate_recipe(variant, "1.0", "uv", "cuda") == (8192, False)
    assert [(request.method, request.url.host) for request in requests] == [
        ("HEAD", "github.com"), ("HEAD", "codeload.github.com"),
    ]


def test_registry_management_routes_require_owner(monkeypatch, github_registries, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from routes import engines
    from utils.account_context import AccountContext, run_as

    app = FastAPI()
    app.include_router(engines.router, prefix = "/api/engines")
    app.dependency_overrides[engines.get_current_subject] = lambda: "test-account"
    monkeypatch.setattr(engines, "_reap_crashed_engine", lambda: None)
    monkeypatch.setattr(engines, "managed_engine_ids", lambda: ())
    monkeypatch.setattr(remote, "_download", lambda _: "schema_version: 2\nengines: []\n")
    client = TestClient(app)
    catalog_url = "/api/engines?include_registries=true"
    community_url = "/api/engines/registries/community"
    body = {"url": "https://github.com/test/community"}
    viewer = AccountContext("viewer", "viewer")

    assert client.get("/api/engines").json() == []
    checked = run_as(viewer, client.get, f"{catalog_url}&force_refresh=true")
    assert checked.status_code == 200 and checked.json()["registries"]["community"] == []
    assert run_as(viewer, client.post, community_url, json = body).status_code == 403
    assert client.post(community_url, json = body).status_code == 204
    assert client.get(catalog_url).json()["registries"]["community"][0]["id"] == "test:community"
    item_url = f"{community_url}/test%3Acommunity"
    replacement = {"url": "https://github.com/test/replacement"}
    assert run_as(viewer, client.put, item_url, json = replacement).status_code == 403
    assert run_as(viewer, client.delete, item_url).status_code == 403
    assert client.put(item_url, json = replacement).status_code == 204
    assert client.delete(f"{community_url}/test%3Areplacement").status_code == 204
    assert client.get(catalog_url).json()["registries"]["community"] == []

    folder = tmp_path / "host registry"
    folder.mkdir()
    (folder / "engines.yaml").write_text("schema_version: 2\nengines: []\n", encoding = "utf-8")
    (folder / "logos").mkdir()
    (folder / "logos" / "mark.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding = "utf-8")
    local_url = "/api/engines/registries/local"
    folder_body = {"folder": str(folder)}
    assert run_as(viewer, client.post, local_url, json = folder_body).status_code == 403
    assert client.post(local_url, json = folder_body).status_code == 204
    local = client.get(catalog_url).json()["registries"]["local_folders"][0]
    assert local["path"] == str(folder.resolve())
    viewer_local = run_as(viewer, client.get, catalog_url).json()["registries"]["local_folders"][0]
    assert viewer_local["path"] is None
    local_item = f"{local_url}/{local['id']}"
    assert run_as(viewer, client.put, local_item, json = folder_body).status_code == 403
    assert run_as(viewer, client.delete, local_item).status_code == 403
    logo_url = f"/api/engines/logo/{local['id']}/mark.svg"
    logo = client.get(logo_url)
    assert logo.status_code == 200 and logo.headers["content-type"] == "image/svg+xml"
    assert client.delete(local_item).status_code == 204
    assert client.get(logo_url).status_code == 404


def test_local_folders_preserve_isolation_and_cache(monkeypatch, entry, github_registries, tmp_path):
    _, stored = github_registries
    original, second = tmp_path / "one", tmp_path / "two"
    text = yaml.safe_dump({"schema_version": 2, "engines": [entry]})
    for folder in (original, second):
        folder.mkdir()
        (folder / "engines.yaml").write_bytes(text.encode())
        remote.change_local_folder(folder = str(folder))
    sources = remote.catalog(include_local_paths = True)["local_folders"]
    assert [source["path"] for source in sources] == [str(original.resolve()), str(second.resolve())]
    assert stored[remote._LOCAL_SETTING] == {str(folder.resolve()): text for folder in (original, second)}
    ids = {key for key, engine in remote.SERVER_ENGINES.items() if engine.name == entry["name"]}
    assert len(ids) == 2
    assert all(key.startswith("local-") for key in ids)

    with pytest.raises(remote.RegistryConflict, match = "already configured"):
        remote.change_local_folder(folder = str(original))
    with pytest.raises(ValueError, match = "absolute path"):
        remote.change_local_folder(folder = "relative")
    missing = tmp_path / "missing"
    with pytest.raises(remote.RegistryUnavailable, match = "Could not read"):
        remote.change_local_folder(source_id = sources[0]["id"], folder = str(missing))

    (original / "engines.yaml").write_text("bad: yaml", encoding = "utf-8")
    monkeypatch.setattr(remote, "get_app_setting", lambda name, default: stored.get(name, default))
    remote._sources.clear()
    remote._local_sources.clear()
    for key in ids:
        remote.SERVER_ENGINES.pop(key)
    remote.start()
    for source in tuple(remote._local_sources.values()):
        remote._load_folder(source)
    assert [source["status"] for source in remote.catalog()["local_folders"]] == ["cached", "ready"]
    assert ids <= remote.SERVER_ENGINES.keys()


def test_local_folder_change_protects_installs_and_restores_official(
    monkeypatch, entry, github_registries, tmp_path,
):
    official, stored = github_registries
    text = yaml.safe_dump({"schema_version": 2, "engines": [{**entry, "id": "vllm"}]})
    monkeypatch.setattr(remote, "_download", lambda _: text)
    remote._load(official)
    first, replacement = tmp_path / "first", tmp_path / "replacement"
    for folder in (first, replacement):
        folder.mkdir()
        (folder / "engines.yaml").write_text(text, encoding = "utf-8")
    remote.change_local_folder(folder = str(first))
    local_id = next(iter(remote._local_sources))
    assert remote.SERVER_ENGINES["vllm"].registry_source.id == local_id
    assert remote.catalog()["official"]["engine_ids"] == ["vllm"]
    monkeypatch.setattr(engine_install, "installed", lambda _: {"version": "2026-preview"})
    with pytest.raises(remote.RegistryConflict, match = "Remove the installed engines"):
        remote.change_local_folder(source_id = local_id, folder = str(replacement))
    with pytest.raises(remote.RegistryConflict, match = "Remove the installed engines"):
        remote.change_local_folder(source_id = local_id)
    assert remote.SERVER_ENGINES["vllm"].registry_source.id == local_id
    monkeypatch.setattr(engine_install, "installed", lambda _: None)
    remote.change_local_folder(source_id = local_id, folder = str(replacement))
    new_id = next(iter(remote._local_sources))
    assert new_id != local_id
    assert remote.SERVER_ENGINES["vllm"].registry_source.id == new_id
    remote.change_local_folder(source_id = new_id)
    assert remote.SERVER_ENGINES["vllm"].registry_source.id == official.id
    assert stored[remote._LOCAL_SETTING] == {}


@pytest.mark.parametrize("url", [
    "https://github.com.evil.example/user/repo",
    "https://github.com/user/repo/tree/main",
    "https://github.com/user/..",
    "https://user@github.com/user/repo",
    "http://github.com/user/repo",
])
def test_community_registry_rejects_non_repository_urls(url):
    with pytest.raises(ValueError):
        remote._repository(url)


@pytest.mark.parametrize("status", [200, 302, 404])
def test_github_reads_only_the_default_branch_manifest(monkeypatch, status):
    def handle(request):
        if request.url.host == "api.github.com":
            assert request.url.path == "/repos/test/community"
            return httpx.Response(200, json = {"default_branch": "registry/stable"})
        assert str(request.url) == "https://raw.githubusercontent.com/test/community/refs/heads/registry/stable/engines.yaml"
        return httpx.Response(status, stream = httpx.ByteStream(b"schema_version: 2"), headers = {
            "Location": "https://example.test/other",
        })

    with httpx.Client(transport = httpx.MockTransport(handle)) as client:
        remote._default_branch.cache_clear()
        monkeypatch.setattr(remote.httpx, "get", client.get)
        monkeypatch.setattr(remote.httpx, "stream", client.stream)
        if status == 200:
            assert remote._download("test/community") == "schema_version: 2"
        else:
            with pytest.raises(remote.RegistryUnavailable):
                remote._download("test/community")


def test_changed_recipe_requires_a_trusted_install_snapshot(registry_file, entry, monkeypatch):
    path = registry_file(entry)
    source = engine_registry.LocalRegistrySource(path)
    first = engine_registry.load_registry(source, set()).engines[entry["id"]]
    entry["badge"] = "Preview"
    registry_file(entry)
    labeled = engine_registry.load_registry(source, set()).engines[entry["id"]]
    assert labeled.badge == "Preview"
    assert labeled.digest() == first.digest()
    entry["launch"]["argv"].append("--new-option")
    registry_file(entry)
    updated = engine_registry.load_registry(source, set()).engines[entry["id"]]
    assert first.version == updated.version
    assert first.digest() != updated.digest()
    monkeypatch.setitem(engine_install.SERVER_ENGINES, updated.id, updated)
    assert engine_install.can_restore_recipe(updated.id, {"profile_digest": updated.digest()})
    assert not engine_install.can_restore_recipe(updated.id, {"profile_digest": first.digest()})


def test_recipe_only_update_keeps_environment_and_rollback(registry_file, entry, tmp_path, monkeypatch):
    source = engine_registry.LocalRegistrySource(registry_file(entry))
    engine = entry["id"]
    original = engine_registry.load_registry(source, set()).engines[engine]
    monkeypatch.setitem(engine_install.SERVER_ENGINES, engine, original)
    monkeypatch.setitem(engine_install.ENGINE_NAMES, engine, original.name)
    monkeypatch.setattr(engine_install, "engine_root", lambda: tmp_path)
    monkeypatch.setattr(engine_install, "gpu_platform", lambda: "cuda")
    monkeypatch.setattr(engine_install, "_record_manifest", lambda _: None)
    monkeypatch.setattr(engine_install, "support_reason", lambda *_, **__: None)
    monkeypatch.setattr(engine_install, "_jobs", {})
    engine_install._install_server(engine, threading.Event(), original)
    engine_install._install_server(engine, threading.Event(), original)
    before = engine_install.installed(engine)
    asset = Path(before["path"]) / "payload"
    asset.write_bytes(b"already installed")

    entry["run_options"] = [
        {"id": "batch", "label": "Batch", "kind": "integer", "minimum": 1,
         "args": ["--batch", "${value}"]},
    ]
    registry_file(entry)
    latest = engine_registry.load_registry(source, set()).engines[engine]
    monkeypatch.setitem(engine_install.SERVER_ENGINES, engine, latest)
    row = engine_install.status(engine)
    assert row["recipe_update_available"] and not row["update_available"]
    assert row["run_options"] is None

    with engine_install.engine_lease(engine):
        with pytest.raises(RuntimeError, match = "running or being changed"):
            engine_install.update_recipe(engine)
    row = engine_install.update_recipe(engine)
    assert row["current"] and not row["recipe_update_available"]
    assert row["run_options"][0]["id"] == "batch"
    after = engine_install.installed(engine)
    assert after["directory"] == before["directory"]
    assert after["previous"] == before["previous"]
    assert asset.read_bytes() == b"already installed"

    entry["variants"][0]["install"] = [
        {"kind": "archive", "url": "https://example.com/new.zip", "format": "zip", "sha256": "a" * 64},
    ]
    registry_file(entry)
    next_recipe = engine_registry.load_registry(source, set()).engines[engine]
    monkeypatch.setitem(engine_install.SERVER_ENGINES, engine, next_recipe)
    row = engine_install.status(engine)
    assert row["update_available"] and not row["recipe_update_available"]
    assert engine_install.installed_server(engine, after).digest() == latest.digest()
    with pytest.raises(RuntimeError, match = "cannot be reused"):
        engine_install.update_recipe(engine)


def test_recipe_defines_readiness_and_context_fields(registry_file, entry):
    entry["readiness"] = {
        "path": "/status",
        "ready_field": ["runtime", "state"],
        "equals": "ready",
        "context_field": ["runtime", "context_length"],
    }
    source = engine_registry.LocalRegistrySource(registry_file(entry))
    engine = engine_registry.load_registry(source, set()).engines[entry["id"]]
    ready = {"runtime": {"state": "ready", "context_length": 8192}}
    assert engine.health_path == "/status"
    assert not engine.ready({"runtime": {"state": "loading"}}, None)
    assert engine.ready(ready, None)
    assert engine.picks_context and engine.served_context(ready, None) == 8192


def test_manifest_can_supply_its_own_commands_and_flags(registry_file, entry, monkeypatch, tmp_path):
    entry["variants"][0]["install"] = [
        {
            "kind": "command",
            "argv": ["${uv}", "example-installer", "--into", "${install_dir}", "${version}"],
            "env": {"COPY_MODE": "${link_mode}"},
        },
        {"kind": "command", "argv": ["${install_dir}/custom-launcher", "check"]},
    ]
    source = engine_registry.LocalRegistrySource(registry_file(entry))
    engine = engine_registry.load_registry(source, set()).engines[entry["id"]]
    monkeypatch.setattr(engine_install, "_uv_executable", lambda: "uv")
    monkeypatch.setattr(engine_install, "package_link_mode", lambda _: "copy")
    monkeypatch.setattr(engine_install, "_driver_rows", lambda _: [("580.1", "8.6")])
    commands = []
    engine.install(tmp_path, lambda argv, **kw: commands.append((argv, kw)), lambda *_: None)
    assert commands == [
        (
            ["uv", "example-installer", "--into", str(tmp_path), "2026-preview"],
            {"cwd": str(tmp_path), "env": {"COPY_MODE": "copy"}},
        ),
        (
            [f"{tmp_path}/custom-launcher", "check"],
            {"cwd": str(tmp_path), "env": {}},
        ),
    ]
    launch = Launch(tmp_path, "/a model", "model", 1234, "test-secret", 4096, [2, 4], tmp_path)
    command = engine.command(launch)
    assert command.argv[-5:] == ["--listen=127.0.0.1:1234", "--checkpoint", "/a model", "--devices", "2,4"]
    assert command.env == {"MODEL_ALIAS": "model", "CUSTOM_SERVER_KEY": "test-secret"}
    assert "test-secret" not in command.argv
    with pytest.raises(ValueError, match = "unsupported-format"):
        engine.check_config({"text_config": {"quantization_config": {"quant_method": "unsupported-format"}}})


@pytest.mark.parametrize(("driver", "variant"), [("617.42", "fast"), ("572.10", "fallback")])
def test_selects_supported_variant_and_keeps_its_launch_after_restart(
    registry_file, entry, monkeypatch, tmp_path, driver, variant
):
    entry["variants"] = [
        {
            "id": name,
            "match": {
                "system": "Windows",
                "architecture": "x86_64",
                "gpu_platform": "cuda",
                "min_nvidia_driver": floor,
                "nvidia_compute_capabilities": ["8.6"],
            },
            "install": [
                {"kind": "archive", "url": f"https://example.test/{name}", "format": "zip", "sha256": "a" * 64}
            ],
            "launch": {"argv": [f"{name}-launcher", "${port}"]},
        }
        for name, floor in [("fast", 580), ("fallback", 570)]
    ]
    source = engine_registry.LocalRegistrySource(registry_file(entry))
    monkeypatch.setattr(engine_registry_recipes.platform, "system", lambda: "Windows")
    monkeypatch.setattr(engine_registry_recipes.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(engine_install, "gpu_platform", lambda: "cuda")
    monkeypatch.setattr(engine_install, "_driver_rows", lambda _: [[driver, "8.6"]])
    engine = engine_registry.load_registry(source, set()).engines[entry["id"]]
    commands = []
    engine.install(tmp_path, lambda argv, **_: commands.append(argv), lambda *_: None)
    assert commands[0][-4:] == [f"https://example.test/{variant}", "a" * 64, "zip", tmp_path]
    assert engine.nvidia_support_reason([["617.42", "7.5"]])

    reloaded = engine_registry.load_registry(source, set()).engines[entry["id"]]
    launch = Launch(tmp_path, "/a model", "model", 1234, "test-secret", 4096, [0], tmp_path)
    assert reloaded.command(launch).argv == [f"{variant}-launcher", "1234"]
    reloaded.check_installed({"path": tmp_path}, "cuda", [0])
    monkeypatch.setattr(engine_install, "_driver_rows", lambda _: [["617.42", "7.5"]])
    with pytest.raises(ValueError, match = "GPU selection"):
        reloaded.check_installed({"path": tmp_path}, "cuda", [0])


@pytest.mark.parametrize("match", [{"system": "Linux"}, {"architecture": "arm64"}])
def test_wsl_variant_rejects_an_incompatible_host_match(entry, match):
    entry["variants"] = [{"id": "guest", "target": "wsl2", "match": match}]
    with pytest.raises(ValueError, match = "Windows x86_64"):
        engine_registry.EngineEntry.model_validate(entry)


def test_wsl_recipe_targets_windows_x64_and_preserves_native_digests(entry, monkeypatch):
    native = engine_registry.EngineEntry.model_validate(entry)
    old_schema = native.model_dump(mode = "json", exclude = {"name", "badge"})
    del old_schema["variants"][0]["target"]
    del old_schema["run_options"]
    digest = hashlib.sha256(json.dumps(old_schema, sort_keys = True).encode()).hexdigest()
    assert engine_registry_recipes.RecipeEngine(native).digest() == digest

    entry["variants"][0]["target"] = "wsl2"
    recipe = engine_registry_recipes.RecipeEngine(engine_registry.EngineEntry.model_validate(entry))
    monkeypatch.setattr(engine_registry_recipes.platform, "system", lambda: "Linux")
    assert recipe.select_variant("cuda") is None
    monkeypatch.setattr(engine_registry_recipes.platform, "system", lambda: "Windows")
    monkeypatch.setattr(wsl_host, "native_machine", lambda: "arm64")
    assert recipe.select_variant("cuda") is None
    monkeypatch.setattr(wsl_host, "native_machine", lambda: "x86_64")
    assert recipe.select_variant("cuda").target == "wsl2"
    assert recipe.digest() != digest


def test_run_options_validate_defaults_legacy_values_and_launch_arguments(entry, tmp_path):
    entry["run_options"] = [
        {"id": "parallel_requests", "label": "Requests", "kind": "integer",
         "minimum": 1, "maximum": 16, "args": ["--parallel", "${value}"]},
        {"id": "eager", "label": "Eager", "kind": "boolean", "args": ["--eager"]},
        {"id": "mtp", "label": "Draft", "kind": "choice", "default": "on",
         "choices": [{"value": "on", "label": "On"}, {"value": "off", "label": "Off"}]},
    ]
    entry["launch"]["argv"].append("${run_options}")
    recipe = engine_registry_recipes.RecipeEngine(engine_registry.EngineEntry.model_validate(entry))
    for values in ({"parallel_requests": True}, {"parallel_requests": 17},
                   {"mtp": "--unsafe"}, {"unknown": 10}):
        with pytest.raises(ValueError, match = "Invalid value|Unknown run option"):
            recipe.resolve_run_options(values)
    assert recipe.resolve_run_options({"mtp": None}, {"mtp": "off"}) == {"mtp": "on"}
    values = recipe.resolve_run_options({"eager": True, "mtp": "off"}, {"parallel_requests": 8})
    recipe.install(tmp_path, lambda *_: None, lambda *_: None, variant = recipe.select_variant("cuda"))
    launch = Launch(tmp_path, "/a model", "model", 1234, "secret", 4096, [0], tmp_path)
    launch.options = {"recipe_options": values}
    for command in (recipe.command(launch), recipe.command(launch, guest_dir = "/guest")):
        assert json.loads(command.argv[-4]) == {"parallel_requests": 8, "eager": True, "mtp": "off"}
        assert command.argv[-3:] == ["--parallel", "8", "--eager"]

    entry["launch"]["argv"].pop()
    with pytest.raises(ValueError, match = "accept run options"):
        engine_registry.EngineEntry.model_validate(entry)


def test_wsl_recipe_install_launch_and_rollback(entry, tmp_path, monkeypatch):
    entry["variants"] = [{
        "id": "guest",
        "target": "wsl2",
        "install": [
            {"kind": "archive", "url": "https://example.test/guest", "format": "zip", "sha256": "a" * 64},
            {"kind": "command", "argv": ["${uv}", "venv", "--python", "${python}", "${install_dir}"],
             "env": {"COPY_MODE": "${link_mode}"}},
        ],
        "launch": {
            **entry["launch"],
            "argv": ["${install_dir}/custom-launcher${exe_suffix}", "${work_dir}", *entry["launch"]["argv"][1:]],
        },
    }]
    recipe = engine_registry_recipes.RecipeEngine(engine_registry.EngineEntry.model_validate(entry))
    key = recipe.id
    for module, name, value in (
        (engine_registry_recipes.platform, "system", lambda: "Windows"),
        (wsl_host, "active", lambda: True),
        (wsl_host, "native_machine", lambda: "x86_64"),
        (wsl_host, "support_reason", lambda: None),
        (wsl_host, "prepare", lambda *_: None),
        (wsl_host, "prepare_recipe_runner", lambda: None),
        (wsl_host, "ensure_build_tools", lambda *_: None),
        (wsl_host, "summary", lambda: {"state": "ready"}),
        (wsl_host, "wsl_exe", lambda: "fake-wsl.exe"),
        (wsl_host, "distro_ready", lambda: True),
        (wsl_host, "guest_gpu_indices", lambda ids: [i + 2 for i in ids]),
        (engine_install, "engine_root", lambda: tmp_path),
        (engine_install, "gpu_platform", lambda: "cuda"),
        (engine_install, "_driver_rows", lambda *_, **__: [["617.42", "8.6"]]),
        (engine_install, "_record_manifest", lambda _: None),
        (engine_install, "_jobs", {}),
    ):
        monkeypatch.setattr(module, name, value)
    monkeypatch.setitem(engine_install.SERVER_ENGINES, key, recipe)
    monkeypatch.setitem(engine_install.ENGINE_NAMES, key, recipe.name)
    monkeypatch.setenv("WSLENV", "HF_TOKEN/u")
    monkeypatch.setenv("HF_TOKEN", "host-only-token")
    monkeypatch.setattr(managed_engine, "_token_file_token", lambda _: None)

    mounted = {}
    calls = []
    commands = []

    def mount(path):
        guest_path = "/mnt/test/" + Path(path).as_posix().lstrip("/")
        mounted[guest_path] = Path(path)
        return guest_path

    def run(_engine, argv, _cancel, *, env, stdin_pipe):
        assert stdin_pipe
        assert argv[0] == "fake-wsl.exe"
        assert env["WSL_UTF8"] == "1"
        commands.append(json.loads(mounted[argv[-1]].read_text(encoding = "utf-8")))

    monkeypatch.setattr(wsl_host, "to_guest_path", mount)
    monkeypatch.setattr(wsl_host, "guest", lambda argv, **_: calls.append(argv))
    monkeypatch.setattr(engine_install, "_run", run)

    assert engine_install.support_reason(key) is None
    with monkeypatch.context() as blocked:
        blocked.setattr(wsl_host, "support_reason", lambda: "Virtualization is unavailable")
        assert engine_install.support_reason(key) == "Virtualization is unavailable"
    engine_install._install_server(key, threading.Event(), recipe)
    first = engine_install.installed(key)
    guest = first["guest_path"]
    assert first["host"] == "wsl"
    assert not (Path(first["path"]) / "recipe-install.json").exists()
    assert commands[0][0][:2] == ["/usr/bin/python3", "-I"]
    assert commands[0][0][2].endswith("/engine_release_archive.py")
    assert commands[0][0][-1] == guest == commands[0][1]
    assert commands[1][0] == ["/opt/unsloth/bin/uv", "venv", "--python", "/usr/bin/python3", guest]
    assert commands[1][2]["COPY_MODE"] == "hardlink"
    assert engine_install.status(key)["host"] == "wsl"
    recipe.check_installed(first, "cuda", [3])

    runtime = managed_engine.ManagedEngine(key)
    model = tmp_path / "model with spaces.gguf"
    argv, env = runtime._recipe_wsl_command(first, {}, [3], {}, "model", model, 8899, None)
    descriptor = mounted[argv[-1]].read_text(encoding = "utf-8")
    launch, cwd, guest_env = json.loads(descriptor)
    assert launch[:2] == [guest + "/custom-launcher", cwd]
    assert launch[-4:] == ["--checkpoint", mount(model), "--devices", "5"]
    assert "CUDA_VISIBLE_DEVICES" not in guest_env
    assert runtime.key not in descriptor and runtime.key not in argv
    assert env["CUSTOM_SERVER_KEY"] == runtime.key
    assert "CUSTOM_SERVER_KEY/u" in env["WSLENV"]
    assert "HF_TOKEN" not in env and "HF_TOKEN/u" not in env["WSLENV"]

    engine_install._install_server(key, threading.Event(), recipe)
    second = engine_install.installed(key)
    assert second["guest_path"] != guest
    assert "guest_path" not in second["previous"]
    engine_install.rollback(key)
    assert engine_install.installed(key)["guest_path"] == guest
    assert ["test", "-f", guest + "/.unsloth-engine"] in calls
    engine_install.remove(key)
    assert engine_install.installed(key) is None
    assert ["rm", "-rf", f"/opt/unsloth/engines/{key}", f"/opt/unsloth/cache/{key}"] in calls


@pytest.mark.parametrize("archive_format", ["zip", "tar.xz"])
def test_release_hash_is_verified_before_extraction(tmp_path, monkeypatch, archive_format):
    buffer = io.BytesIO()
    if archive_format == "zip":
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("bin/custom-launcher", b"fixture")
    else:
        with tarfile.open(fileobj = buffer, mode = "w:xz") as archive:
            member = tarfile.TarInfo("bin/custom-launcher")
            member.size = len(b"fixture")
            archive.addfile(member, io.BytesIO(b"fixture"))
    content = buffer.getvalue()
    monkeypatch.setattr(
        engine_release_archive.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(content)
    )
    url = "https://example.test/independent-of-file-extension"
    with pytest.raises(ValueError, match = "Checksum mismatch"):
        engine_release_archive.install_release(url, "0" * 64, archive_format, tmp_path)
    assert list(tmp_path.iterdir()) == []
    digest = hashlib.sha256(content).hexdigest()
    engine_release_archive.install_release(url, digest, archive_format, tmp_path)
    assert (tmp_path / "bin" / "custom-launcher").read_bytes() == b"fixture"
