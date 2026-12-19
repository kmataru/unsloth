# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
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
    def write(*entries, schema_version = 2):
        path = tmp_path / "engine registry.yaml"
        path.write_text(
            yaml.safe_dump({"schema_version": schema_version, "engines": list(entries)}),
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


@pytest.mark.parametrize("configured", [False, True])
def test_studio_registers_an_unknown_engine_before_listing(configured, registry_file, entry):
    path = registry_file(entry)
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
    assert engines.get(entry["id"]) == (entry["name"] if configured else None)


@pytest.mark.parametrize(
    "failure", ["missing", "malformed", "version", "duplicate-id", "reserved-id", "unknown-variable"]
)
def test_bad_registry_keeps_built_in_engines(failure, registry_file, entry, monkeypatch, caplog):
    if failure == "version":
        path = registry_file(entry, schema_version = 1)
    elif failure == "duplicate-id":
        path = registry_file(entry, entry)
    elif failure == "reserved-id":
        path = registry_file({**entry, "id": "vllm"})
    elif failure == "unknown-variable":
        entry["launch"]["argv"].append("${argv_secret}")
        path = registry_file({**entry, "id": "other-id"}, entry)
    else:
        path = registry_file(entry)
        if failure == "missing":
            path = path.with_name("missing.yaml")
        else:
            path.write_text("schema_version: [", encoding = "utf-8")
    monkeypatch.setenv(engine_registry.REGISTRY_ENV, str(path))
    before = dict(engine_registry.SERVER_ENGINES)
    engine_registry.load_configured_registry()
    assert engine_registry.SERVER_ENGINES == before
    assert "Could not load UNSLOTH_ENGINE_REGISTRY" in caplog.text


def test_duplicate_registry_fields_fail(registry_file, entry):
    path = registry_file(entry)
    with path.open("a", encoding = "utf-8") as file:
        file.write("schema_version: 2\n")
    with pytest.raises(ValueError, match = "Duplicate registry field"):
        engine_registry.load_registry(engine_registry.LocalRegistrySource(path), set())


def test_recipe_changes_require_installing_the_new_recipe(registry_file, entry, monkeypatch):
    path = registry_file(entry)
    source = engine_registry.LocalRegistrySource(path)
    first = engine_registry.load_registry(source, set())[entry["id"]]
    entry["launch"]["argv"].append("--new-option")
    registry_file(entry)
    updated = engine_registry.load_registry(source, set())[entry["id"]]
    assert first.version == updated.version
    assert first.digest() != updated.digest()
    monkeypatch.setitem(engine_registry.SERVER_ENGINES, updated.id, updated)
    assert engine_install.can_restore_recipe(updated.id, {"profile_digest": updated.digest()})
    assert not engine_install.can_restore_recipe(updated.id, {"profile_digest": first.digest()})


def test_recipe_defines_readiness_and_context_fields(registry_file, entry):
    entry["readiness"] = {
        "path": "/status",
        "ready_field": ["runtime", "state"],
        "equals": "ready",
        "context_field": ["runtime", "context_length"],
    }
    source = engine_registry.LocalRegistrySource(registry_file(entry))
    engine = engine_registry.load_registry(source, set())[entry["id"]]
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
    engine = engine_registry.load_registry(source, set())[entry["id"]]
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
    engine = engine_registry.load_registry(source, set())[entry["id"]]
    commands = []
    engine.install(tmp_path, lambda argv, **_: commands.append(argv), lambda *_: None)
    assert commands[0][-4:] == [f"https://example.test/{variant}", "a" * 64, "zip", tmp_path]
    assert engine.nvidia_support_reason([["617.42", "7.5"]])

    reloaded = engine_registry.load_registry(source, set())[entry["id"]]
    launch = Launch(tmp_path, "/a model", "model", 1234, "test-secret", 4096, [0], tmp_path)
    assert reloaded.command(launch).argv == [f"{variant}-launcher", "1234"]
    reloaded.check_installed({"path": tmp_path}, "cuda", [0])
    monkeypatch.setattr(engine_install, "_driver_rows", lambda _: [["617.42", "7.5"]])
    with pytest.raises(ValueError, match = "GPU selection"):
        reloaded.check_installed({"path": tmp_path}, "cuda", [0])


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
