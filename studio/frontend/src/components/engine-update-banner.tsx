// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  STACKED_UPDATE_BANNER_WIDTH,
  UPDATE_BANNER_SURFACE,
} from "@/components/update/update-banner-surface";
import { useIsAccountOwner } from "@/features/auth";
import { useDownloadManagerEnabled } from "@/features/hub/download-manager/use-download-manager-enabled";
import { useEngines } from "@/features/model-picker/hooks/use-engines";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { Cancel01Icon, Download01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState } from "react";

export function EngineUpdateBanner({ enabled }: { enabled: boolean }) {
  const canPoll = useDownloadManagerEnabled();
  // Share the background poll that also feeds engine jobs to the download manager.
  const { engines } = useEngines(canPoll, true);
  const isOwner = useIsAccountOwner();
  const t = useT();
  const [dismissed, setDismissed] = useState<ReadonlySet<string>>(new Set());

  if (!enabled || !canPoll || !isOwner) return null;

  const offers = engines.flatMap((engine) => {
    if (
      !engine.installed ||
      engine.job.state === "running" ||
      !(engine.update_available || engine.recipe_update_available)
    ) {
      return [];
    }
    const key = JSON.stringify([
      engine.engine,
      engine.registry_source?.id,
      engine.installed_version,
      engine.version,
      engine.recipe_update_available === true,
    ]);
    return dismissed.has(key) ? [] : [{ engine, key }];
  });
  if (!offers.length) return null;

  function dismissOffers() {
    setDismissed((previous) => new Set([...previous, ...offers.map(({ key }) => key)]));
  }

  return (
    <div className={cn(STACKED_UPDATE_BANNER_WIDTH, "shrink-0")} data-testid="engine-update-banner">
      <div className={UPDATE_BANNER_SURFACE}>
        <button
          type="button"
          aria-label={t("managedEngines.dismissUpdateNotice")}
          className="absolute right-3 top-3 flex size-7 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          onClick={dismissOffers}
        >
          <HugeiconsIcon icon={Cancel01Icon} aria-hidden="true" className="size-4" strokeWidth={2} />
        </button>
        <div className="flex min-w-0 items-start gap-4 pr-6">
          <HugeiconsIcon icon={Download01Icon} aria-hidden="true" className="mt-1 size-5 shrink-0" strokeWidth={1.75} />
          <div className="min-w-0" role="status">
            <p className="font-heading text-base font-medium text-foreground">
              {t("managedEngines.updateNoticeTitle")}
            </p>
            <ul className="mt-0.5 max-h-32 space-y-0.5 overflow-y-auto break-words text-xs text-muted-foreground">
              {offers.map(({ engine, key }) => (
                <li key={key}>
                  <span className="font-medium text-foreground">{engine.name ?? engine.engine}</span>
                  {" · "}
                  {engine.recipe_update_available
                    ? t("managedEngines.recipeUpdateAvailable")
                    : engine.installed_version && engine.installed_version !== engine.version
                      ? <>{engine.installed_version} &rarr; {engine.version}</>
                      : t("managedEngines.engineUpdateAvailable")}
                </li>
              ))}
            </ul>
          </div>
        </div>
        <Button
          size="sm"
          variant="primary"
          className="mt-4 h-auto self-end rounded-full px-3 py-2 text-ui-13"
          onClick={() => {
            dismissOffers();
            useSettingsDialogStore.getState().openDialog("resources", {
              scrollTarget: "resources-engines",
            });
          }}
        >
          {t("managedEngines.reviewUpdates")}
        </Button>
      </div>
    </div>
  );
}
