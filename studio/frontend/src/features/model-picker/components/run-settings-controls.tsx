// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ArrowTurnBackwardIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { InfoHint } from "@/components/ui/info-hint";
import {
  Select, SelectContent, SelectTrigger, SelectValue,
} from "@/components/ui/select";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import type { ReactNode } from "react";

export const ROW_CLASS = "config-row flex min-h-8 items-center justify-between gap-3";
export const LABEL_CLASS =
  "min-w-0 truncate text-ui-13 font-medium leading-[1.25] tracking-nav text-foreground";
export const LABEL_CLASS_WRAP =
  "min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-foreground";
// Fixed width keeps the field from shifting during editing.
const INPUT_WIDTH_CLASS = "w-[calc(84px*var(--ui-space-scale,1))] shrink-0";
const SELECT_WIDTH_CLASS = "w-auto max-w-full shrink-0";
export const SELECT_TRIGGER_CLASS = `panel-select-trigger grid h-8! min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-2 ${SELECT_WIDTH_CLASS} [&_[data-slot=select-value]]:min-w-0 [&_[data-slot=select-value]]:truncate [&>svg]:shrink-0`;
export const NUMBER_INPUT_CLASS = `panel-field h-8 ${INPUT_WIDTH_CLASS}`;
export const TEXT_INPUT_CLASS = `panel-field h-8 ${INPUT_WIDTH_CLASS} min-w-0`;

export function AdvancedGroup({
  title,
  hint,
  children,
}: {
  title: string;
  hint?: string;
  children: ReactNode;
}) {
  return (
    <section aria-label={title} className="space-y-3 pt-2">
      <h3 className="flex items-center gap-1.5 text-ui-10 font-semibold uppercase leading-none tracking-wider text-muted-foreground">
        {title}
        {hint && <InfoHint>{hint}</InfoHint>}
      </h3>
      <div className="space-y-5">{children}</div>
    </section>
  );
}

export function RunSettingsLabel({
  children,
  hint,
}: {
  children: ReactNode;
  hint?: ReactNode;
}) {
  return (
    <span className="flex min-w-0 items-center gap-1.5">
      <span className={LABEL_CLASS_WRAP}>{children}</span>
      {hint && <InfoHint>{hint}</InfoHint>}
    </span>
  );
}

export function RunSettingsSelect({
  label,
  value,
  onValueChange,
  children,
}: {
  label: string;
  value: string;
  onValueChange: (value: string) => void;
  children: ReactNode;
}) {
  return (
    <Select value={value} onValueChange={onValueChange}>
      <SelectTrigger
        animateRadius={false}
        icon={ChevronDownStandardIcon}
        iconClassName="size-3.5"
        className={SELECT_TRIGGER_CLASS}
        aria-label={label}
      >
        <SelectValue />
      </SelectTrigger>
      <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
        {children}
      </SelectContent>
    </Select>
  );
}

export function RunSettingsReset({
  label,
  title = label,
  onReset,
}: {
  label: string;
  title?: string;
  onReset: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onReset}
      className="inline-flex size-[calc(18px*var(--ui-space-scale,1))] shrink-0 items-center justify-center rounded-full text-muted-foreground/70 transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      aria-label={label}
      title={title}
    >
      <HugeiconsIcon icon={ArrowTurnBackwardIcon} className="size-4" strokeWidth={2} />
    </button>
  );
}
