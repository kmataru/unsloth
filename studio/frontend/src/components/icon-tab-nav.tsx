// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import { RAISED_SURFACE } from "@/features/library/surface";
import { cn } from "@/lib/utils";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";

type IconTab<T extends string> = {
  id: T;
  label: string;
  icon: IconSvgElement;
  settingsLabel?: string;
};

export function IconTabNav<T extends string>({
  tabs,
  active,
  onChange,
  ariaLabel,
  className,
}: {
  tabs: readonly IconTab<T>[];
  active: T;
  onChange: (id: T) => void;
  ariaLabel: string;
  className?: string;
}) {
  return (
    <nav aria-label={ariaLabel} className={cn("flex flex-wrap gap-1", className)}>
      {tabs.map((tab) => (
        <button
          key={tab.id}
          type="button"
          aria-current={tab.id === active ? "page" : undefined}
          data-settings-label={tab.settingsLabel}
          onClick={() => onChange(tab.id)}
          className={cn(
            "flex h-9 shrink-0 items-center gap-2 rounded-full px-3.5 font-heading text-ui-15 text-foreground/80 transition-colors hover:text-foreground",
            tab.id === active &&
              cn(RAISED_SURFACE, "font-medium text-foreground dark:bg-accent"),
          )}
        >
          <HugeiconsIcon
            icon={tab.icon}
            strokeWidth={1.75}
            className="size-4 shrink-0"
            aria-hidden="true"
          />
          {tab.label}
        </button>
      ))}
    </nav>
  );
}
