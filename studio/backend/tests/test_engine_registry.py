# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

from core.inference import (
    engine_install,
    engine_registry,
    engine_registry_recipes,
    engine_release_archive,
)
from core.inference.engine_specs import Launch


@pytest.fixture
def registry_file(tmp_path):
    def write(*entries, schema_version = 1):
        path = tmp_path / "engine registry.yaml"
        path.write_text(
            yaml.safe_dump({"schema_version": schema_version, "engines": list(entries)}),
            encoding = "utf-8",
        )
        return path

    return write


@pytest.fixture
def free_token():
    return {
        "id": "test-freetoken",
        "name": "My FreeToken",
        "version": "0.2.5",
        "recipe": {"kind": "freetoken", "min_driver": 580},
    }


@pytest.fixture
def seppia():
    return {
        "id": "test-seppia",
        "name": "My Seppia",
        "version": "0.8.0",
        "recipe": {
            "kind": "seppia",
            "compute_capabilities": ["8.6", "8.9", "12.0"],
            "archives": [
                {"system": "Windows", "cuda": "cu128", "min_driver": 570, "sha256": "a" * 64},
                {"system": "Windows", "cuda": "cu134", "min_driver": 580, "sha256": "b" * 64},
                {"system": "Linux", "cuda": "cu134", "min_driver": 580, "sha256": "c" * 64},
            ],
        },
    }


@pytest.mark.parametrize("configured", [False, True])
def test_studio_registers_local_entries_before_listing_engines(configured, registry_file, free_token):
    path = registry_file(free_token)
    backend = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": backend}
    env.pop(engine_registry.REGISTRY_ENV, None)
    if configured:
        env[engine_registry.REGISTRY_ENV] = str(path)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import json; from core.inference import engine_install as install; "
            "from core.inference.engine_specs import managed_engine_ids; "
            "print(json.dumps({entry: install.ENGINE_NAMES[entry] for entry in managed_engine_ids()}))",
        ],
        env = env,
        capture_output = True,
        text = True,
        check = True,
        timeout = 30,
    )
    engines = json.loads(result.stdout.splitlines()[-1])
    assert {"vllm", "sglang", "strata", "tabbyapi"} <= engines.keys()
    assert engines.get(free_token["id"]) == (free_token["name"] if configured else None)


@pytest.mark.parametrize("failure", ["missing", "malformed", "version", "duplicate-id", "reserved-id"])
def test_bad_registry_keeps_built_in_engines(failure, registry_file, free_token, monkeypatch, caplog):
    if failure == "version":
        path = registry_file(free_token, schema_version = 2)
    elif failure == "duplicate-id":
        path = registry_file(free_token, free_token)
    elif failure == "reserved-id":
        path = registry_file({**free_token, "id": "vllm"})
    else:
        path = registry_file(free_token)
        if failure == "missing":
            path = path.with_name("missing.yaml")
        else:
            path.write_text("schema_version: [", encoding = "utf-8")
    monkeypatch.setenv(engine_registry.REGISTRY_ENV, str(path))
    before = dict(engine_registry.SERVER_ENGINES)
    engine_registry.load_configured_registry()
    assert engine_registry.SERVER_ENGINES == before
    assert "Could not load UNSLOTH_ENGINE_REGISTRY" in caplog.text


def test_duplicate_registry_fields_fail(registry_file, free_token):
    path = registry_file(free_token)
    with path.open("a", encoding = "utf-8") as file:
        file.write("schema_version: 1\n")
    with pytest.raises(ValueError, match = "Duplicate registry field"):
        engine_registry.load_registry(engine_registry.LocalRegistrySource(path), set())


def test_recipe_changes_affect_the_installed_profile_digest(registry_file, free_token):
    path = registry_file(free_token)
    source = engine_registry.LocalRegistrySource(path)
    first = engine_registry.load_registry(source, set())[free_token["id"]]
    registry_file({**free_token, "recipe": {"kind": "freetoken", "min_driver": 590}})
    updated = engine_registry.load_registry(source, set())[free_token["id"]]
    assert first.version == updated.version
    assert first.digest() != updated.digest()


def test_freetoken_installs_a_pinned_package_and_launches_on_the_selected_gpu(
    registry_file, free_token, monkeypatch, tmp_path
):
    source = engine_registry.LocalRegistrySource(registry_file(free_token))
    engine = engine_registry.load_registry(source, set())[free_token["id"]]
    monkeypatch.setattr(engine_install, "_uv_executable", lambda: "uv")
    monkeypatch.setattr(engine_install, "package_link_mode", lambda _: "copy")
    commands = []
    engine.install(tmp_path, commands.append, lambda *_: None)
    assert commands[0] == ["uv", "venv", "--python", "3.12", tmp_path / "venv"]
    assert commands[1][-1] == "freetoken[accel]==0.2.5"
    assert commands[-1] == [tmp_path / "venv" / "bin" / "ft", "--version"]
    assert engine.nvidia_support_reason([["579.1", "8.6"]])
    assert engine.nvidia_support_reason([["580.1", "8.6"]]) is None

    launch = Launch(tmp_path, "/a model", "model", 1234, "test-secret", 4096, [2], tmp_path)
    command = engine.command(launch)
    assert command.argv[command.argv.index("--gpu") + 1] == 2
    assert command.argv[command.argv.index("--model") + 1] == "/a model"
    assert "test-secret" not in command.argv
    assert command.env["FREETOKEN_API_KEY"] == "test-secret"


@pytest.mark.parametrize(("driver", "variant"), [("617.42", "cu134"), ("572.10", "cu128")])
def test_seppia_selects_and_verifies_a_pinned_archive(
    registry_file, seppia, monkeypatch, tmp_path, driver, variant
):
    source = engine_registry.LocalRegistrySource(registry_file(seppia))
    engine = engine_registry.load_registry(source, set())[seppia["id"]]
    monkeypatch.setattr(engine_registry_recipes.platform, "system", lambda: "Windows")
    monkeypatch.setattr(engine_install, "_driver_rows", lambda _: [[driver, "8.6"]])
    commands = []
    engine.install(tmp_path, commands.append, lambda *_: None)
    assert commands[0][-3:] == [
        f"https://github.com/sfumato-ai/seppia/releases/download/v0.8.0/seppia-windows-x86_64-{variant}.zip",
        next(
            asset["sha256"]
            for asset in seppia["recipe"]["archives"]
            if asset["system"] == "Windows" and asset["cuda"] == variant
        ),
        tmp_path,
    ]
    assert commands[1] == [tmp_path / "bin" / "seppia.exe", "--version"]
    assert engine.nvidia_support_reason([["617.42", "7.5"]])

    launch = Launch(tmp_path, "/a model", "model", 1234, "test-secret", 4096, [0], tmp_path)
    command = engine.command(launch)
    assert command.argv[:3] == [tmp_path / "bin" / "seppia.exe", "serve", "/a model"]
    assert command.argv[command.argv.index("--device") + 1] == "0"
    assert "test-secret" not in command.argv
    assert command.env["SEPPIA_API_KEY"] == "test-secret"


def test_release_hash_is_verified_before_extraction(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("bin/seppia.exe", b"fixture")
    content = buffer.getvalue()
    monkeypatch.setattr(
        engine_release_archive.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(content)
    )
    url = "https://example.test/fixture.zip"
    with pytest.raises(ValueError, match = "Checksum mismatch"):
        engine_release_archive.install_release(url, "0" * 64, tmp_path)
    assert list(tmp_path.iterdir()) == []
    engine_release_archive.install_release(url, hashlib.sha256(content).hexdigest(), tmp_path)
    assert (tmp_path / "bin" / "seppia.exe").read_bytes() == b"fixture"
