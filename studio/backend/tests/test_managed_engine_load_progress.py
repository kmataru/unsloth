# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import asyncio
from types import SimpleNamespace

import pytest

from core.inference.managed_engine import ManagedEngine, _read_load_counter
from core.inference.engine_specs import ServerEngine


@pytest.mark.parametrize(("line", "expected"), [
    ("Loading layer 5/40", ("layers", 5, 40)),
    ("Loading model weights: 9/40 layers", ("layers", 9, 40)),
    ("Loading safetensors checkpoint shards:  40%|####      | 2/5 [00:01<00:03]", ("shards", 2, 5)),
    ("[info] qwen4: moe-host 40/40 layers backed in pinned host RAM", ("host_layers", 40, 40)),
    ("Loading model weights: 5/40 GiB", None),
    ("moe-cache 174/256 slots x 40 layers", None),
    ("Loading layer 41/40", None),
    ("Loading layer 0/0", None),
])
def test_read_only_explicit_model_counters(line, expected):
    assert _read_load_counter(line) == expected


def test_managed_counter_reaches_the_existing_progress_route(monkeypatch):
    from routes import inference

    managed = ManagedEngine("progress-fixture")
    managed.server = ServerEngine()
    managed._drain(
        SimpleNamespace(stdout = ["Loading layer 5/40\n", "Loading layer 3/40\n"]),
        None, (),
    )
    backend = SimpleNamespace(_managed_engine = managed, loading_models = {"fixture"})
    monkeypatch.setattr(inference.model_slots, "visible_loading", lambda: (SimpleNamespace(orchestrator = backend),))

    result = asyncio.run(inference.get_load_progress("fixture"))
    assert (result.phase, result.unit, result.units_loaded, result.units_total, result.fraction) == (
        "loading_weights", "layers", 5, 40, 0.125,
    )
    managed.phase = "ready"
    result = asyncio.run(inference.get_load_progress("fixture"))
    assert result.phase == "ready" and result.unit is None
