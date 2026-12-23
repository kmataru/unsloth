// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import type { EngineRunOption } from "../../../lib/engine-run-options.ts";
import {
  type EngineCapabilities,
  type InferenceEngineId,
  type ManagedEngineId,
  engineLoadsModel,
  isStackEngine,
  rememberEngineCatalog,
} from "../../../lib/managed-engine.ts";

export type { EngineCapabilities } from "../../../lib/managed-engine.ts";

export type InferenceEngine = InferenceEngineId;
type BuiltinEngineReferences = Record<string, string | null>;

export interface GitHubEngineRegistry {
  id: string;
  name: string;
  url: string;
  status: "loading" | "ready" | "cached" | "error";
  builtins?: BuiltinEngineReferences;
  /** Recipe IDs in the manifest, including IDs whose active recipe comes from Local. */
  engine_ids?: string[];
}

export interface LocalEngineRegistry {
  id: string;
  name: string;
  status: GitHubEngineRegistry["status"];
  path?: string | null;
  builtins?: BuiltinEngineReferences;
}

export interface EngineRegistries {
  local_folders?: LocalEngineRegistry[];
  official: GitHubEngineRegistry;
  community: GitHubEngineRegistry[];
}

export interface EngineStatus {
  engine: ManagedEngineId;
  name?: string;
  badge?: string | null;
  logo?: string | null;
  /** Renderable URL for the registry's logo (local file or GitHub raw); absent on older backends. */
  logo_url?: string | null;
  /** Declarative behavior flags from the registry recipe; absent on older backends/built-ins. */
  capabilities?: EngineCapabilities | null;
  run_options?: EngineRunOption[] | null;
  run_options_update_available?: boolean;
  single_gpu?: boolean;
  uses_selected_gpus?: boolean;
  registry_source?: { id: string; name: string } | null;
  formats?: string[];
  version: string;
  installed_version: string | null;
  installed: boolean;
  in_use: boolean;
  current: boolean;
  update_available?: boolean;
  recipe_update_available?: boolean;
  installed_recipe_available?: boolean;
  install_unsupported_reason?: string | null;
  restored?: boolean;
  can_rollback: boolean;
  unsupported_reason: string | null;
  requires_full_install?: boolean;
  /** Load precisions this host's build of the engine supports; absent from older backends. */
  precisions?: string[];
  /** "rocm": the engine runs on an AMD GPU. */
  platform?: "cuda" | "rocm";
  /** "wsl": on Windows the engine runs inside Studio's own WSL2 distro. */
  host?: "local" | "wsl";
  wsl?: { state: string | null; distro: string | null };
  download_bytes?: number | null;
  job: {
    state: string;
    phase: string | null;
    message: string;
    activity?: string;
    log?: string[];
    /** Epoch seconds the last attempt ended; null while one runs, absent from older backends. */
    finished_at?: number | null;
  };
}

export function groupEnginesByRegistry(
  engines: readonly EngineStatus[],
  catalog?: EngineRegistries | null,
) {
  const builtIn: EngineStatus[] = [];
  const registries = new Map<
    string,
    {
      source: NonNullable<EngineStatus["registry_source"]>;
      engines: EngineStatus[];
    }
  >();
  for (const engine of engines) {
    const source = engine.registry_source;
    if (!source) {
      builtIn.push(engine);
      continue;
    }
    const group = registries.get(source.id);
    if (group) {
      group.engines.push(engine);
    } else {
      registries.set(source.id, { source, engines: [engine] });
    }
  }
  if (catalog) {
    const builtInById = new Map(builtIn.map((engine) => [engine.engine, engine]));
    const enginesById = new Map(engines.map((engine) => [engine.engine, engine]));
    const sources = [
      ...(catalog.local_folders ?? []).map((source) => ({ ...source, engine_ids: [] })),
      catalog.official,
      ...catalog.community,
    ];
    for (const { id, name, builtins, engine_ids } of sources) {
      const source = { id, name };
      const recipeRows = registries.get(id)?.engines ?? [];
      const references: EngineStatus[] = [];
      for (const [engineId, badge] of Object.entries(builtins ?? {})) {
        const row = builtInById.get(engineId);
        if (row) references.push({ ...row, badge: badge ?? row.badge, registry_source: source });
      }
      const listed = new Set([...recipeRows, ...references].map((row) => row.engine));
      for (const engineId of engine_ids ?? []) {
        const row = enginesById.get(engineId);
        if (row && !listed.has(engineId)) {
          references.push({ ...row, registry_source: source });
          listed.add(engineId);
        }
      }
      if (references.length) {
        registries.set(id, { source, engines: [...references, ...recipeRows] });
      }
    }
  }
  return { builtIn, registries: [...registries.values()] };
}

export function isEngineReady(engine: EngineStatus | undefined): boolean {
  return (
    !!engine?.installed &&
    (engine.current || engine.restored === true || engine.installed_recipe_available === true) &&
    !engine.unsupported_reason &&
    engine.job.state !== "running"
  );
}

export function enginesForModel(
  engines: readonly EngineStatus[],
  model: { isGguf: boolean },
): EngineStatus[] {
  return engines.filter((engine) => engineLoadsModel(engine, model));
}

/** The backend says this host can run vLLM, installed or not. */
export function vllmHostSupported(engines: readonly EngineStatus[]): boolean {
  const vllm = engines.find((engine) => engine.engine === "vllm");
  return vllm !== undefined && vllm.unsupported_reason === null;
}

/** A retained precision the newly picked engine cannot load would fail only after unloading. */
export function precisionAfterEngineSwitch<P extends string>(
  precision: P,
  engine: EngineStatus | undefined,
): P | "auto" {
  return supportsPrecision(engine, precision) ? precision : "auto";
}

export function hasPrecisionChoice(engine: EngineStatus | undefined): boolean {
  if (!engine) return false;
  return isStackEngine(engine.engine, engine) || (engine.precisions?.length ?? 0) > 1;
}

export function supportsPrecision(
  engine: EngineStatus | undefined,
  precision: string,
): boolean {
  if (
    (precision === "int4" || precision === "int8") &&
    !convertsToInteger(engine)
  ) {
    return false;
  }
  return !engine?.precisions || engine.precisions.includes(precision);
}

export function wslNoticeKey(
  engine: EngineStatus,
): "managedEngines.wslSetup" | "managedEngines.wslReady" | "managedEngines.wslRestart" | null {
  if (engine.host !== "wsl") return null;
  if (engine.wsl?.state === "restart_required") return "managedEngines.wslRestart";
  if (engine.wsl?.state === "ready" && engine.wsl?.distro) return "managedEngines.wslReady";
  return "managedEngines.wslSetup";
}

/** SGLang 0.5.18 dropped --torchao-config, its only load-time INT8 / 4-bit conversion. */
export function convertsToInteger(engine: EngineStatus | undefined): boolean {
  if (engine?.engine !== "sglang") return true;
  const parts = (engine.installed_version ?? engine.version)
    .split(".")
    .map(Number);
  const [major = 0, minor = 0, patch = 0] = parts;
  return major === 0 && (minor < 5 || (minor === 5 && patch < 18));
}

export async function listEngines(): Promise<EngineStatus[]> {
  const response = await authFetch("/api/engines");
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Could not read inference engines"),
    );
  }
  const engines: EngineStatus[] = await response.json();
  rememberEngineCatalog(engines);
  return engines;
}

export async function listEngineCatalog(forceRefresh = false): Promise<{
  engines: EngineStatus[];
  registries: EngineRegistries;
}> {
  const response = await authFetch(
    `/api/engines?include_registries=true${forceRefresh ? "&force_refresh=true" : ""}`,
  );
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Could not read the engine registries"),
    );
  }
  const catalog = await response.json();
  rememberEngineCatalog(catalog.engines);
  if (forceRefresh) window.dispatchEvent(new Event("studio-engines-changed"));
  return catalog;
}

export async function changeCommunityRegistry(
  id: string | null,
  url: string | null,
): Promise<void> {
  await changeRegistrySource("community", id, url);
}

export async function changeLocalRegistry(
  id: string | null,
  folder: string | null,
): Promise<void> {
  await changeRegistrySource("local", id, folder);
}

async function changeRegistrySource(
  kind: "community" | "local",
  id: string | null,
  value: string | null,
): Promise<void> {
  const path = id === null ? "" : `/${encodeURIComponent(id)}`;
  const response = await authFetch(`/api/engines/registries/${kind}${path}`, {
    method: value === null ? "DELETE" : id === null ? "POST" : "PUT",
    ...(value === null ? {} : {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(kind === "local" ? { folder: value } : { url: value }),
    }),
  });
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, `Could not change the ${kind} registry`),
    );
  }
  window.dispatchEvent(new Event("studio-engines-changed"));
}

export interface EngineDownloadEstimate {
  download_bytes: number | null;
  complete: boolean;
}

export async function estimateEngineDownload(
  engine: string,
  signal: AbortSignal,
): Promise<EngineDownloadEstimate> {
  const response = await authFetch(
    `/api/engines/${encodeURIComponent(engine)}/download-estimate`,
    { signal, cache: "no-store" },
  );
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Could not estimate the engine download"),
    );
  }
  return response.json();
}

export async function changeEngine(
  engine: string,
  operation: "install" | "update-recipe" | "cancel" | "remove" | "rollback",
  repair = false,
): Promise<void> {
  const path = operation === "remove" ? "" : `/${operation}`;
  const response = await authFetch(
    `/api/engines/${engine}${path}${operation === "install" ? `?repair=${repair}` : ""}`,
    {
      method: operation === "remove" ? "DELETE" : "POST",
    },
  );
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Could not change inference engine"),
    );
  }
  window.dispatchEvent(new Event("studio-engines-changed"));
}
