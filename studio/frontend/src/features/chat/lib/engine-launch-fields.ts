// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { LoadModelRequest } from "../types/api";
import type { InferenceParams } from "../types/runtime";
import {
  engineDeclaresRunOption,
  engineLaunchCapabilities,
  engineOptionsForEngine,
  isManagedEngineId,
  isStackEngine,
} from "../../../lib/managed-engine.ts";

export type EngineLaunchFields = Required<
  Pick<
    LoadModelRequest,
    | "engine_kv_cache_dtype"
    | "engine_seed"
    | "engine_gpu_memory_utilization"
    | "engine_mtp"
    | "engine_parallel_requests"
    | "engine_options"
  >
>;

const STACK_LAUNCH_DEFAULTS = {
  engine_kv_cache_dtype: "auto",
  engine_seed: null,
  engine_gpu_memory_utilization: null,
} as const;

export const DEFAULT_ENGINE_LAUNCH_FIELDS: EngineLaunchFields = {
  ...STACK_LAUNCH_DEFAULTS,
  engine_mtp: "auto",
  engine_parallel_requests: null,
  engine_options: {},
};

export function nonStackEngineFields(engine: unknown) {
  const capabilities = engineLaunchCapabilities(engine);
  const unsupported = {
    ...(!capabilities.mtp && { engine_mtp: "auto" as const }),
    ...(!capabilities.parallel_requests && { engine_parallel_requests: null }),
  };
  return isManagedEngineId(engine) && !isStackEngine(engine)
    ? {
        ...(!engineDeclaresRunOption(engine, "precision") && { engine_precision: "auto" as const }),
        ...(!engineDeclaresRunOption(engine, "parallelism") && { engine_parallelism: "tensor" as const }),
        ...(!engineDeclaresRunOption(engine, "kv_cache_dtype") && { engine_kv_cache_dtype: "auto" as const }),
        ...(!engineDeclaresRunOption(engine, "seed") && { engine_seed: null }),
        ...(!engineDeclaresRunOption(engine, "gpu_memory_utilization") && { engine_gpu_memory_utilization: null }),
        ...unsupported,
      }
    : unsupported;
}

export function engineLaunchFieldsFromParams(
  params: Pick<
    InferenceParams,
    | "engineKvCacheDtype"
    | "engineSeed"
    | "engineGpuMemoryUtilization"
    | "engineMtp"
    | "engineParallelRequests"
    | "engineOptions"
    | "engine"
  >,
  engine = params.engine,
): EngineLaunchFields {
  return {
    engine_kv_cache_dtype: params.engineKvCacheDtype ?? "auto",
    engine_seed: params.engineSeed ?? null,
    engine_gpu_memory_utilization: params.engineGpuMemoryUtilization ?? null,
    engine_mtp: params.engineMtp ?? "auto",
    engine_parallel_requests: params.engineParallelRequests ?? null,
    engine_options: engineOptionsForEngine(engine, params.engineOptions),
  };
}

/** What a load or status response says the resident engine was launched with. */
export function engineLaunchFieldsFrom(
  response: Partial<EngineLaunchFields>,
): EngineLaunchFields {
  return {
    engine_kv_cache_dtype: response.engine_kv_cache_dtype ?? "auto",
    engine_seed: response.engine_seed ?? null,
    engine_gpu_memory_utilization:
      response.engine_gpu_memory_utilization ?? null,
    engine_mtp: response.engine_mtp ?? "auto",
    engine_parallel_requests: response.engine_parallel_requests ?? null,
    engine_options: response.engine_options ?? {},
  };
}
