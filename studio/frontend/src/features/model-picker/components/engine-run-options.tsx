// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import { Button } from "@/components/ui/button";
import {
  Select, SelectContent, SelectItem, SelectTrigger, SelectValue,
} from "@/components/ui/select";
import { useT } from "@/i18n";
import type { EngineOptionValue, EngineOptions, EngineRunOption } from "@/lib/engine-run-options";
import { NumericValueInput } from "./numeric-value-input";

const DEFAULT_VALUE = "__default";

export function EngineRunOptions({
  definitions, values, legacy, onChange,
}: {
  definitions: EngineRunOption[];
  values: EngineOptions;
  legacy: EngineOptions;
  onChange: (id: string, value: EngineOptionValue) => void;
}) {
  const t = useT();
  return definitions.map((option) => {
    const stored = Object.hasOwn(values, option.id) ? values[option.id] : legacy[option.id];
    const choices = option.kind === "boolean"
      ? [
          { value: "true", label: t("managedEngines.strataOn") },
          { value: "false", label: t("managedEngines.strataOff") },
        ]
      : option.choices;
    const validChoice = choices.some((item) => item.value === String(stored));
    const numeric = option.kind === "integer" || option.kind === "number";
    const numericValue = typeof stored === "number" &&
      stored >= (option.minimum ?? -Infinity) && stored <= (option.maximum ?? Infinity)
      ? stored : null;
    const defaultLabel = option.default == null
      ? t("managedEngines.precisionAuto")
      : t("managedEngines.optionDefault", {
          value: choices.find((item) => item.value === String(option.default))?.label ??
            String(option.default),
        });
    return (
      <div key={option.id} className="space-y-1">
        <div className="flex items-center justify-between gap-3 text-ui-13">
          <span>{option.label}</span>
          {numeric ? (
            <div className="flex items-center gap-1">
              <NumericValueInput
                ariaLabel={option.label}
                value={numericValue ?? (typeof option.default === "number" ? option.default : option.minimum ?? 0)}
                displayValue={numericValue == null ? defaultLabel : undefined}
                emptyOnFocus={numericValue == null}
                min={option.minimum ?? undefined}
                max={option.maximum ?? undefined}
                step={option.kind === "integer" ? 1 : 0.001}
                onChange={(value) => onChange(option.id, value)}
              />
              {numericValue != null && (
                <Button size="sm" variant="ghost" onClick={() => onChange(option.id, null)}>
                  {t("managedEngines.resetOption")}
                </Button>
              )}
            </div>
          ) : (
            <Select
              value={validChoice ? String(stored) : DEFAULT_VALUE}
              onValueChange={(value) => onChange(
                option.id,
                value === DEFAULT_VALUE ? null : option.kind === "boolean" ? value === "true" : value,
              )}
            >
              <SelectTrigger className="w-44" aria-label={option.label}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={DEFAULT_VALUE}>{defaultLabel}</SelectItem>
                {choices.map((choice) => (
                  <SelectItem key={choice.value} value={choice.value}>{choice.label}</SelectItem>
                ))}
              </SelectContent>
            </Select>
          )}
        </div>
        {option.description && <p className="text-ui-12 text-muted-foreground">{option.description}</p>}
      </div>
    );
  });
}
