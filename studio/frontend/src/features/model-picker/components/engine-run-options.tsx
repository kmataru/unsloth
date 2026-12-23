// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import "@/i18n/en/surfaces";
import { SelectItem } from "@/components/ui/select";
import { useT } from "@/i18n";
import type { EngineOptionValue, EngineOptions, EngineRunOption } from "@/lib/engine-run-options";
import { NumericValueInput } from "./numeric-value-input";
import {
  AdvancedGroup,
  NUMBER_INPUT_CLASS,
  ROW_CLASS,
  RunSettingsLabel,
  RunSettingsReset,
  RunSettingsSelect,
} from "./run-settings-controls";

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
  if (definitions.length === 0) return null;
  return (
    <AdvancedGroup title={t("managedEngines.engineOptions")}>
      {definitions.map((option) => {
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
        const hint = numeric && option.default != null
          ? [option.description, defaultLabel].filter(Boolean).join(" ")
          : option.description;
        return (
          <div key={option.id} className={ROW_CLASS}>
            <RunSettingsLabel hint={hint}>{option.label}</RunSettingsLabel>
            {numeric ? (
              <div className="flex items-center gap-1">
                {numericValue != null && (
                  <RunSettingsReset
                    label={t("managedEngines.resetOptionAria", { option: option.label })}
                    onReset={() => onChange(option.id, null)}
                  />
                )}
                <NumericValueInput
                  className={NUMBER_INPUT_CLASS}
                  fixedWidth
                  ariaLabel={option.label}
                  value={numericValue ?? (typeof option.default === "number" ? option.default : option.minimum ?? 0)}
                  displayValue={numericValue == null ? t("modelConfigPage.common.auto") : undefined}
                  emptyOnFocus={numericValue == null}
                  min={option.minimum ?? undefined}
                  max={option.maximum ?? undefined}
                  step={option.kind === "integer" ? 1 : 0.001}
                  onChange={(value) => onChange(option.id, value)}
                />
              </div>
            ) : (
              <RunSettingsSelect
                label={option.label}
                value={validChoice ? String(stored) : DEFAULT_VALUE}
                onValueChange={(value) => onChange(
                  option.id,
                  value === DEFAULT_VALUE ? null : option.kind === "boolean" ? value === "true" : value,
                )}
              >
                <SelectItem value={DEFAULT_VALUE}>{defaultLabel}</SelectItem>
                {choices.map((choice) => (
                  <SelectItem key={choice.value} value={choice.value}>{choice.label}</SelectItem>
                ))}
              </RunSettingsSelect>
            )}
          </div>
        );
      })}
    </AdvancedGroup>
  );
}
