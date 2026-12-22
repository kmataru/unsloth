// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

export type EngineOptionValue = string | number | boolean | null;
export type EngineOptions = Record<string, EngineOptionValue>;

export interface EngineRunOption {
  id: string;
  label: string;
  description?: string | null;
  kind: "choice" | "boolean" | "integer" | "number";
  default?: EngineOptionValue;
  minimum?: number | null;
  maximum?: number | null;
  choices: { value: string; label: string }[];
}

export const EMPTY_ENGINE_OPTIONS: EngineOptions = Object.freeze({});

export function normalizeEngineOptions(value: unknown): EngineOptions {
  if (!value || typeof value !== "object" || Array.isArray(value)) return EMPTY_ENGINE_OPTIONS;
  return Object.fromEntries(
    Object.entries(value).filter(([id, setting]) =>
      /^[a-z][a-z0-9_]{0,62}$/.test(id) &&
      (setting === null || typeof setting === "boolean" ||
        (typeof setting === "number" && Number.isFinite(setting)) ||
        (typeof setting === "string" && setting.length <= 63)),
    ).slice(0, 32),
  );
}

export function engineOptionsSignature(options?: EngineOptions | null): string {
  return JSON.stringify(Object.entries(options ?? EMPTY_ENGINE_OPTIONS).sort(([a], [b]) =>
    a.localeCompare(b),
  ));
}
