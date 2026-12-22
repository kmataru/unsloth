# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from typing import Annotated

from pydantic import Field, StrictBool, StrictFloat, StrictInt, StringConstraints, TypeAdapter, ValidationError

EngineOptionId = Annotated[str, StringConstraints(pattern = r"^[a-z][a-z0-9_]{0,62}$")]
EngineOptionValue = StrictBool | StrictInt | StrictFloat | Annotated[
    str, StringConstraints(strict = True, max_length = 63),
]
EngineOptionValues = Annotated[
    dict[EngineOptionId, EngineOptionValue | None], Field(max_length = 32),
]

_engine_options_adapter = TypeAdapter(EngineOptionValues)


def stored_engine_options(value) -> dict:
    try:
        return _engine_options_adapter.validate_python(value)
    except ValidationError:
        return {}
