// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { EngineOptions, EngineRunOption } from "./engine-run-options.ts";

export type ManagedEngineId = string;
export type InferenceEngineId = "auto" | ManagedEngineId;

const STACK_ENGINES: readonly string[] = ["vllm", "sglang"];
const FALLBACK_NAMES: Record<string, string> = {
  vllm: "vLLM",
  sglang: "SGLang",
};

const ENGINE_STAGES: Record<string, "alpha" | "beta"> = {
  strata: "alpha",
  tabbyapi: "alpha",
  vllm: "beta",
  sglang: "beta",
};

export function engineStage(id: ManagedEngineId): "alpha" | "beta" | undefined {
  return Object.hasOwn(ENGINE_STAGES, id) ? ENGINE_STAGES[id] : undefined;
}

export function isManagedEngineId(value: unknown): value is ManagedEngineId {
  return typeof value === "string" && value.trim() !== "" && value !== "auto";
}

export function isStackEngine(
  value: unknown,
  row = knownEngines.find((engine) => engine.engine === value),
): boolean {
  return typeof value === "string" && STACK_ENGINES.includes(value) && !row?.registry_source;
}

/** Managed servers report a separate input format from Studio's built-in llama.cpp runtime. */
export function isGgufEngine(value: unknown, modelFormat?: string | null): boolean {
  if (modelFormat) return modelFormat === "gguf";
  const formats = knownEngines.find((engine) => engine.engine === value)?.formats;
  return formats?.length === 1 ? formats[0] === "gguf" : value === "strata";
}

export interface EngineCapabilities {
  speculative_decoding?: boolean;
  tool_calling?: boolean;
  int4_pipeline_constraint?: boolean;
  lora_alias_collision?: boolean;
  max_port?: number | null;
  kv_cache_fp8_with_lora?: boolean;
  thought_closers?: string[];
  mtp?: boolean;
  parallel_requests?: boolean;
}

type EngineCatalogRow = {
  engine: string;
  name?: string | null;
  capabilities?: EngineCapabilities | null;
  registry_source?: { id: string } | null;
  formats?: string[] | null;
  run_options?: EngineRunOption[] | null;
};
let knownEngines: readonly EngineCatalogRow[] = [];

export function rememberEngineCatalog(engines: readonly EngineCatalogRow[]): void {
  knownEngines = engines;
}

export function engineDeclaresRunOption(engine: unknown, id: string): boolean {
  return knownEngines.find((row) => row.engine === engine)?.run_options?.some((option) => option.id === id) ?? false;
}

export function engineOptionsForEngine(engine: unknown, values?: EngineOptions): EngineOptions {
  if (!isManagedEngineId(engine) || !values) return {};
  const definitions = knownEngines.find((row) => row.engine === engine)?.run_options;
  if (definitions === undefined) return values;
  return Object.fromEntries(
    (definitions ?? []).filter(({ id }) => Object.hasOwn(values, id)).map(({ id }) => [id, values[id]]),
  );
}

export function engineLaunchCapabilities(
  engine: unknown,
  capabilities = knownEngines.find((row) => row.engine === engine)?.capabilities,
) {
  // Built-in Strata and older backends omit these fields. Explicit false still wins.
  const legacySupport = engine === "strata";
  return {
    mtp: engineDeclaresRunOption(engine, "mtp") || (capabilities?.mtp ?? legacySupport),
    parallel_requests: engineDeclaresRunOption(engine, "parallel_requests") || (capabilities?.parallel_requests ?? legacySupport),
  };
}

export function engineDisplayName(
  id: ManagedEngineId,
  engines: readonly EngineCatalogRow[] = knownEngines,
): string {
  const name = engines.find((row) => row.engine === id)?.name?.trim();
  if (name) return name;
  return Object.hasOwn(FALLBACK_NAMES, id) ? FALLBACK_NAMES[id] : id;
}

export function engineLoadsModel(
  row: { formats?: readonly string[] | null },
  model: { isGguf: boolean },
): boolean {
  const formats = row.formats?.length ? row.formats : ["safetensors"];
  return model.isGguf
    ? formats.includes("gguf")
    : formats.includes("safetensors") || formats.includes("exl3");
}

const STRATA_CATALOG_REPO = "unsloth/qwen4-35b-a3b-gguf";

/** Strata refuses local copies of its Qwen4 catalog builds, so their cached rows load by repo id. */
export function loadPathForEngine(
  engine: unknown,
  modelId: string,
  loadPath: string,
): string {
  return engine === "strata" && modelId.toLowerCase() === STRATA_CATALOG_REPO
    ? modelId
    : loadPath;
}

/** vLLM / SGLang never load GGUF, so a stale pick falls back to Default. */
export function engineForModel(
  engine: unknown,
  isGguf: boolean,
): InferenceEngineId {
  if (!isManagedEngineId(engine)) return "auto";
  const row = knownEngines.find((item) => item.engine === engine);
  if (row?.formats?.length) return engineLoadsModel(row, { isGguf }) ? engine : "auto";
  return isGguf && STACK_ENGINES.includes(engine) ? "auto" : engine;
}

export function ggufOnManagedEngine(isGguf: boolean, engine: unknown): boolean {
  return isGguf && engineForModel(engine, true) !== "auto";
}

/** A GGUF pick is checked against llama.cpp's cards: a Vulkan build numbers them differently, and a CPU-only build pins none. */
export function engineGpusPickable(
  isGguf: boolean,
  system: {
    gpu?: { gguf_gpu_ids_supported?: boolean } | null;
    inference_gpu?: { backend?: string | null } | null;
  },
): boolean {
  return (
    !isGguf ||
    (system.inference_gpu?.backend !== "vulkan" &&
      system.gpu?.gguf_gpu_ids_supported !== false)
  );
}

export function templateOverrideForEngine(
  engine: unknown,
  override: string | null,
): string | null {
  return isManagedEngineId(engine) ? null : override;
}
