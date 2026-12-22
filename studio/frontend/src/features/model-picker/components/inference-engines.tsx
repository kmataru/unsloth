// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import { CheckmarkBadge01Icon, InformationCircleIcon, UserGroupIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { IconTabNav } from "@/components/icon-tab-nav";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useIsAccountOwner } from "@/features/auth";
import { ApiProviderLogo } from "@/features/chat/api-provider-logo";
import { formatBytes } from "@/features/hub/lib/format";
import { FullInstallDialog } from "@/features/settings/components/full-install-dialog";
import { useFullInstallUpgrade } from "@/hooks/use-full-install-upgrade";
import { SettingsRow } from "@/features/settings/components/settings-row";
import { SettingsSection } from "@/features/settings/components/settings-section";
import { useLocale, useT } from "@/i18n";
import {
  type GpuIndexKind,
  isEngineGpuDevice,
  useGpuDevices,
} from "@/hooks/use-gpu-info";
import { useSystemInfo } from "@/hooks/use-system";
import { Folder01Icon } from "@/lib/folder-icons";
import { useTimeFormat, withTimeFormat } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import { type Ref, useEffect, useRef, useState } from "react";
import {
  engineDisplayName,
  engineGpusPickable,
  engineStage,
} from "@/lib/managed-engine";
import {
  type EngineDownloadEstimate,
  type EngineStatus,
  type GitHubEngineRegistry,
  type LocalEngineRegistry,
  type InferenceEngine,
  changeEngine,
  enginesForModel,
  estimateEngineDownload,
  groupEnginesByRegistry,
  isEngineReady,
  wslNoticeKey,
} from "../api/engines";
import { useEngines } from "../hooks/use-engines";
import { EngineRegistryManager } from "./engine-registry-manager";
import { RegistryEngineLogo } from "./registry-engine-logo";
import { EngineRunOptions } from "./engine-run-options";
import { EMPTY_ENGINE_OPTIONS, type EngineOptions, type EngineOptionValue } from "@/lib/engine-run-options";

const nameOf = (engine: EngineStatus) =>
  engineDisplayName(engine.engine, [engine]);

function EngineDownloadSize({ engineId }: { engineId: string }) {
  const t = useT();
  const [estimate, setEstimate] = useState<EngineDownloadEstimate | null>(null);

  useEffect(() => {
    const request = new AbortController();
    void estimateEngineDownload(engineId, request.signal).then(
      (result) => {
        if (!request.signal.aborted) setEstimate(result);
      },
      () => {
        if (!request.signal.aborted) {
          setEstimate({ download_bytes: null, complete: false });
        }
      },
    );
    return () => request.abort();
  }, [engineId]);

  let message = t("managedEngines.estimatingDownloadSize");
  if (estimate) {
    message = estimate.download_bytes
      ? t(
          estimate.complete
            ? "managedEngines.estimatedDownloadSize"
            : "managedEngines.partialDownloadSize",
          { size: formatBytes(estimate.download_bytes) },
        )
      : t("managedEngines.unknownDownloadSize");
  }
  return <p role="status">{message}</p>;
}

export function EngineInstall({
  engine,
  management = false,
  centered = false,
  onUse,
}: {
  engine: EngineStatus;
  management?: boolean;
  /** The load dialog: centred, and the install prompt (size, Install and load) shown up front. */
  centered?: boolean;
  onUse?: () => void;
}) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const isOwner = useIsAccountOwner();
  const useAfterInstall = useRef(false);
  // Off once an install starts, until it fails or stops: the next poll may not show it running yet.
  const [autoConfirm, setAutoConfirm] = useState(true);
  useEffect(() => {
    if (
      engine.job.state === "error" ||
      engine.job.state === "cancelled" ||
      engine.job.state === "waiting"
    ) {
      useAfterInstall.current = false;
      setAutoConfirm(true);
    }
    if (
      useAfterInstall.current &&
      engine.installed &&
      engine.job.state === "success"
    ) {
      useAfterInstall.current = false;
      onUse?.();
    }
  }, [engine.installed, engine.job.state, onUse]);
  const [confirm, setConfirm] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const running = engine.job.state === "running";
  // A retry clears the last failure: the same message coming back must read as a new attempt.
  const failed = engine.job.state === "error" && !confirm && !busy;
  const finishedAt = engine.job.finished_at;
  const lastAttempt =
    typeof finishedAt === "number"
      ? new Intl.DateTimeFormat(
          locale,
          withTimeFormat({ timeStyle: "medium" }, locale),
        ).format(finishedAt * 1000)
      : null;
  const installReason = engine.install_unsupported_reason === undefined
    ? engine.unsupported_reason
    : engine.install_unsupported_reason;
  const canInstall = !engine.in_use && isOwner && !installReason;
  // The dialog's user already asked to load, so skip the extra "Install engine" click there.
  const showConfirm =
    confirm ||
    (centered && autoConfirm && canInstall && !engine.installed && !running);
  const action = async (
    operation: "install" | "update-recipe" | "cancel" | "remove" | "rollback",
  ) => {
    setBusy(true);
    setError("");
    try {
      if (operation === "install") {
        useAfterInstall.current = !!onUse;
        setAutoConfirm(false);
      }
      if (operation === "cancel") {
        useAfterInstall.current = false;
      }
      await changeEngine(engine.engine, operation, engine.current);
      setConfirm(false);
    } catch (err) {
      useAfterInstall.current = false;
      setAutoConfirm(true);
      setError(err instanceof Error ? err.message : t("modelConfigPage.helpers.engineOperationFailed"));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className={cn("space-y-2 text-ui-12", centered && "text-center")}>
      {/* Settings shows these under the engine name (engineNote). */}
      {!management && !(isOwner || engine.installed) && (
        <p className="text-muted-foreground">
          {t("managedEngines.ownerRequired")}
        </p>
      )}
      {!management && installReason && (
        <p className="text-muted-foreground">{installReason}</p>
      )}
      {running ? (
        <output
          aria-live="polite"
          className={cn(
            "flex items-center gap-3",
            centered ? "justify-center" : "justify-between",
          )}
        >
          <span>{t("managedEngines.installing")}</span>
          <Button
            size="sm"
            variant="outline"
            disabled={busy || !isOwner}
            onClick={() => void action("cancel")}
          >
            {t("managedEngines.cancelInstall")}
          </Button>
        </output>
      ) : (
        <div
          className={cn(
            "flex flex-wrap items-center gap-2",
            centered && "justify-center",
            management && "justify-end",
          )}
        >
          {/* Settings shows the version under the engine name. */}
          {engine.installed && !management && (
            <span>
              {t("managedEngines.installed", {
                version: engine.installed_version ?? "",
              })}
            </span>
          )}
          {(!engine.installed || !engine.current || management) &&
            !(centered && showConfirm) && (
              <Button
                size="sm"
                variant="outline"
                disabled={busy || !canInstall}
                onClick={() => engine.recipe_update_available ? void action("update-recipe") : setConfirm(true)}
              >
                {engine.installed
                  ? t(
                      engine.recipe_update_available
                        ? "managedEngines.updateRecipe"
                        : engine.current
                        ? "managedEngines.repair"
                        : "managedEngines.update",
                    )
                  : t("managedEngines.install")}
              </Button>
            )}
          {management && isOwner && engine.installed && (
            <Button
              size="sm"
              variant="destructive"
              disabled={busy || engine.in_use}
              onClick={() => void action("remove")}
            >
              {t("managedEngines.remove")}
            </Button>
          )}
          {management && isOwner && engine.can_rollback && (
            <Button
              size="sm"
              variant="ghost"
              disabled={busy || engine.in_use}
              onClick={() => void action("rollback")}
            >
              {t("managedEngines.rollback")}
            </Button>
          )}
        </div>
      )}
      {management && engine.in_use && (
        <p className="text-muted-foreground">{t("managedEngines.inUse")}</p>
      )}
      {showConfirm && (
        <section
          aria-label={t("managedEngines.installTitle", {
            engine: nameOf(engine),
          })}
          className={cn(
            centered ? "space-y-1 text-muted-foreground" : "space-y-3 rounded-lg border p-3",
          )}
        >
          <p>
            {engine.download_bytes
              ? t("managedEngines.confirmSized", {
                  engine: nameOf(engine),
                  version: engine.version,
                  size: formatBytes(engine.download_bytes),
                })
              : t("managedEngines.confirm", {
                  engine: nameOf(engine),
                  version: engine.version,
                })}
          </p>
          {!engine.download_bytes && canInstall && !busy && !running && (
            <EngineDownloadSize
              key={`${engine.engine}:${engine.version}`}
              engineId={engine.engine}
            />
          )}
          {wslNoticeKey(engine) && (
            <p>{t(wslNoticeKey(engine)!, { engine: nameOf(engine) })}</p>
          )}
          <p>{t("managedEngines.background")}</p>
          <div className={cn("flex gap-2", centered && "justify-center pt-3")}>
            <Button
              variant="dark"
              size={centered ? "default" : "sm"}
              disabled={busy}
              onClick={() => void action("install")}
            >
              {onUse
                ? t("managedEngines.installAndLoad")
                : t("managedEngines.install")}
            </Button>
            {!centered && (
              <Button size="sm" variant="ghost" onClick={() => setConfirm(false)}>
                {t("common.cancel")}
              </Button>
            )}
          </div>
        </section>
      )}
      {(error || failed) && (
        <p role="alert" className="whitespace-pre-wrap text-destructive">
          {error || t("managedEngines.failed")}
        </p>
      )}
      {failed && !error && lastAttempt && (
        <p className="text-muted-foreground">
          {t("managedEngines.lastAttempt", { time: lastAttempt })}
        </p>
      )}
      {failed && (
        <details>
          <summary>{t("managedEngines.details")}</summary>
          <pre className="max-h-48 overflow-auto whitespace-pre-wrap text-ui-11">
            {engine.job.message}
          </pre>
        </details>
      )}
      {engine.job.state === "cancelled" && (
        <output>{t("managedEngines.cancelled")}</output>
      )}
      {engine.job.state === "waiting" && (
        <output className="whitespace-pre-wrap">{engine.job.message}</output>
      )}
    </div>
  );
}

function StrataFullInstallNotice({
  inPicker = false,
  onUseDefault,
}: {
  inPicker?: boolean;
  onUseDefault?: () => void;
}) {
  const t = useT();
  const controller = useFullInstallUpgrade();
  const isOwner = useIsAccountOwner();
  const [open, setOpen] = useState(false);
  const canUpgrade = isOwner && controller;
  return (
    <span
      className={cn(
        "flex min-w-0 items-start gap-2 text-ui-12 text-muted-foreground",
        inPicker && "rounded-lg bg-muted/60 px-3 py-2.5",
      )}
    >
      {inPicker && (
        <HugeiconsIcon
          icon={InformationCircleIcon}
          aria-hidden="true"
          className="mt-0.5 size-4 shrink-0"
        />
      )}
      <span className="flex min-w-0 flex-col items-start gap-2 leading-snug">
        <span>{t("managedEngines.strataFullInstall")}</span>
        {(canUpgrade || onUseDefault) && (
          <span className="flex max-w-full flex-wrap gap-2">
            {onUseDefault && (
              <Button size="sm" variant="dark" type="button" onClick={onUseDefault}>
                {t("managedEngines.useLlamaCpp")}
              </Button>
            )}
            {canUpgrade && (
              <Button
                size="sm"
                variant={onUseDefault ? "ghost" : "outline"}
                type="button"
                className="h-auto max-w-full whitespace-normal text-start text-foreground"
                onClick={() => setOpen(true)}
              >
                {t("settings.general.fullInstall.action")}
              </Button>
            )}
          </span>
        )}
      </span>
      {canUpgrade && (
        <FullInstallDialog
          open={open}
          onOpenChange={setOpen}
          onConfirm={() => void controller.repairInstall()}
        />
      )}
    </span>
  );
}

function EngineStageBadge({
  engine,
  label,
  className,
}: {
  engine: string;
  label?: string | null;
  className?: string;
}) {
  const t = useT();
  const stage = label ?? engineStage(engine);
  if (!stage) return null;
  const normalized = stage.toLowerCase();
  return (
    <Badge
      variant="secondary"
      className={cn("h-4 px-1.5 text-ui-10 text-muted-foreground", className)}
    >
      {normalized === "alpha" || normalized === "beta"
        ? t(normalized === "alpha" ? "shell.alpha" : "shell.beta")
        : stage}
    </Badge>
  );
}

export function InferenceEnginesSection({
  ref,
  manageRegistries = false,
}: { ref?: Ref<HTMLElement>; manageRegistries?: boolean } = {}) {
  const t = useT();
  const [registryTab, setRegistryTab] = useState<"official" | "community" | "local">("official");
  const isOwner = useIsAccountOwner();
  const { engines, error, registries } = useEngines(true, false, true);
  const { builtIn, registries: groups } = groupEnginesByRegistry(engines, registries);
  const enginesIn = (id: string) => groups.find(({ source }) => source.id === id)?.engines ?? [];
  const engineNote = (engine: EngineStatus) => {
    const installed = engine.installed
      ? t("managedEngines.installed", {
          version: engine.installed_version ?? "",
        })
      : undefined;
    const blocked =
      (engine.requires_full_install ? <StrataFullInstallNotice /> :
        engine.install_unsupported_reason || engine.unsupported_reason) ||
      (isOwner || engine.installed
        ? undefined
        : t("managedEngines.ownerRequired"));
    if (installed && blocked) {
      return (
        <>
          <span className="block">{installed}</span>
          <span className="block">{blocked}</span>
        </>
      );
    }
    return installed ?? blocked;
  };
  const renderRow = (engine: EngineStatus) => (
    <SettingsRow
      key={engine.engine}
      label={nameOf(engine)}
      icon={
        <RegistryEngineLogo
          logo={engine.logo_url}
          className="size-6"
          fallback={
            <ApiProviderLogo providerType={undefined} name={nameOf(engine)} className="size-6" />
          }
        />
      }
      badge={<EngineStageBadge engine={engine.engine} label={engine.badge} />}
      description={engineNote(engine)}
      below={engine.recipe_update_available ? (
        <span className="text-xs font-medium text-primary">{t("managedEngines.recipeUpdateAvailable")}</span>
      ) : engine.update_available ? (
        <span className="text-xs font-medium text-primary">
          {engine.installed_version === engine.version
            ? t("managedEngines.engineUpdateAvailable")
            : t("settings.about.engines.available", { version: engine.version })}
        </span>
      ) : null}
    >
      <EngineInstall engine={engine} management={true} />
    </SettingsRow>
  );
  const catalogMessage = (message: string) => (
    <p className="py-2 text-xs text-muted-foreground">{message}</p>
  );
  const renderRegistry = (registry: GitHubEngineRegistry | LocalEngineRegistry, showName = false) => {
    const rows = enginesIn(registry.id);
    const status = registry.status;
    const remote = "url" in registry;
    return (
      <div key={registry.id} className="border-border/60 py-2 not-first:border-t">
        {showName && <h3 className="text-sm font-medium">{registry.name}</h3>}
        {remote && (
          <a href={registry.url} target="_blank" rel="noreferrer"
            className="break-all text-xs text-muted-foreground hover:underline">
            {registry.url}
          </a>
        )}
        {status === "loading" && catalogMessage(t("managedEngines.registryLoading"))}
        {status === "error" && catalogMessage(t(
          remote ? "managedEngines.registryUnavailable" : "managedEngines.localRegistryUnavailable",
        ))}
        {status === "cached" && catalogMessage(t(
          remote ? "managedEngines.registryCached" : "managedEngines.localRegistryCached",
        ))}
        {status === "ready" && rows.length === 0 && catalogMessage(t("managedEngines.registryEmpty"))}
        {rows.map(renderRow)}
      </div>
    );
  };
  const localFolders = registries?.local_folders ?? [];
  return (
    <>
      <SettingsSection
        ref={ref}
        title={t("managedEngines.title")}
        description={t("managedEngines.description")}
      >
        {error && <p role="alert">{error}</p>}
        {builtIn.map(renderRow)}
        <div className="flex min-w-0 flex-col gap-4">
          <IconTabNav
            tabs={[
              { id: "official", label: t("managedEngines.officialRegistry"), icon: CheckmarkBadge01Icon },
              { id: "community", label: t("managedEngines.communityRegistry"), icon: UserGroupIcon },
              { id: "local", label: t("managedEngines.localRegistry"), icon: Folder01Icon },
            ]}
            active={registryTab}
            onChange={setRegistryTab}
            ariaLabel={t("managedEngines.title")}
            className="-ml-1"
          />
          <div className="min-w-0 text-sm">
            {registryTab === "official" && (registries
              ? renderRegistry(registries.official)
              : catalogMessage(t("managedEngines.registryLoading")))}
            {registryTab === "community" && (
              <>
                {registries?.community.map((source) => renderRegistry(source, true))}
                {!registries
                  ? catalogMessage(t("managedEngines.registryLoading"))
                  : !manageRegistries && registries.community.length === 0 &&
                      catalogMessage(t("managedEngines.noCommunityRegistries"))}
                {manageRegistries && (
                  <div className="mt-4">
                    <EngineRegistryManager kind="community" registries={registries?.community ?? null} />
                  </div>
                )}
              </>
            )}
            {registryTab === "local" && (
              <>
                {!registries
                  ? catalogMessage(t("managedEngines.registryLoading"))
                  : !manageRegistries && localFolders.length === 0 &&
                      catalogMessage(t("managedEngines.noLocalRegistries"))}
                {localFolders.map((source) => renderRegistry(source, true))}
                {manageRegistries && (
                  <div className="mt-4">
                    <EngineRegistryManager kind="local" registries={registries ? localFolders : null} />
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      </SettingsSection>
    </>
  );
}

export function InferenceEnginePicker({
  expanded,
  value,
  onChange,
  onReadyChange,
  onUse,
  gpuIds,
  onGpuChange,
  isGguf = false,
  legacyOptions = EMPTY_ENGINE_OPTIONS,
  runOptions = EMPTY_ENGINE_OPTIONS,
  onRunOptionChange,
}: {
  expanded: boolean;
  value: InferenceEngine;
  onChange: (engine: InferenceEngine) => void;
  onReadyChange: (ready: boolean) => void;
  onUse: () => void;
  gpuIds?: number[] | null;
  onGpuChange: (ids: number[], indexKind: GpuIndexKind | null) => void;
  isGguf?: boolean;
  legacyOptions?: EngineOptions;
  runOptions?: EngineOptions;
  onRunOptionChange: (id: string, value: EngineOptionValue) => void;
}) {
  const { engines: allEngines, error } = useEngines();
  const engines = enginesForModel(allEngines, { isGguf });
  const t = useT();
  const devices = useGpuDevices(true)?.filter(isEngineGpuDevice);
  const gpuPickable = engineGpusPickable(isGguf, useSystemInfo());
  // The backend's default for an unpicked GPU, so a first pick cannot keep a hidden GPU 0.
  const selectedGpuIds = gpuIds?.length
    ? gpuIds
    : devices?.length
      ? [devices[0].index]
      : [0];
  const selected = engines.find((engine) => engine.engine === value);
  const ready = value === "auto" || isEngineReady(selected);
  useEffect(() => {
    onReadyChange(ready);
  }, [ready, onReadyChange]);
  const blockedStrata = engines.find((engine) => engine.requires_full_install);
  const needsFallback = !!selected?.requires_full_install;
  const showInstallNotice = needsFallback || (value === "auto" && blockedStrata?.installed);
  const allBlocked = engines.every((engine) => engine.unsupported_reason);
  if (
    value === "auto" &&
    (!engines.some((engine) => engine.installed) || (allBlocked && !showInstallNotice))
  ) {
    return null;
  }
  return (
    <div hidden={!expanded && !needsFallback} className="space-y-2">
      <div className="config-row flex min-h-8 flex-wrap items-center justify-between gap-2 text-ui-13">
        <span>{t("managedEngines.picker")}</span>
        {showInstallNotice && allBlocked ? (
          <span className="pe-2 text-ui-13 text-muted-foreground">
            {needsFallback && selected ? nameOf(selected) : "llama.cpp"}
          </span>
        ) : (
          <Select
            value={value}
            onValueChange={(next) => onChange(next as InferenceEngine)}
          >
            <SelectTrigger
              className="w-44"
              aria-label={t("managedEngines.picker")}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="auto">{t("managedEngines.default")}</SelectItem>
              {engines.map((engine) => (
                <SelectItem
                  key={engine.engine}
                  value={engine.engine}
                  disabled={!!engine.unsupported_reason}
                >
                  {nameOf(engine)}
                  <EngineStageBadge
                    engine={engine.engine}
                    label={engine.badge}
                    className="in-data-[slot=select-trigger]:hidden"
                  />
                  {engine.installed
                    ? ""
                    : ` (${t("managedEngines.installRequired")})`}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        )}
      </div>
      {showInstallNotice && (
        <StrataFullInstallNotice
          inPicker
          onUseDefault={needsFallback && allBlocked ? () => onChange("auto") : undefined}
        />
      )}
      {error && (
        <p role="alert" className="text-ui-12">
          {error}
        </p>
      )}
      {selected && !needsFallback && (
        <>
          {gpuPickable && selected.uses_selected_gpus !== false && devices && devices.length > 0 && (
            <div
              role="group"
              aria-label={t("managedEngines.gpu")}
              className="space-y-2"
            >
              <span className="text-ui-13">{t("managedEngines.gpu")}</span>
              <p className="text-ui-12 text-muted-foreground">
                {t("managedEngines.gpuHelp")}
              </p>
              {devices.map((device) => {
                const checked = selectedGpuIds.includes(device.index);
                return (
                  <label
                    key={device.index}
                    className="flex items-center justify-between gap-3 text-ui-12"
                  >
                    <span className="min-w-0">
                      {device.index}: {device.name}
                    </span>
                    <Switch
                      className="shrink-0"
                      aria-label={`GPU ${device.index}: ${device.name}`}
                      checked={checked}
                      disabled={checked && selectedGpuIds.length === 1}
                      onCheckedChange={(next) =>
                        onGpuChange(
                          next
                            ? selected.single_gpu ? [device.index] : [...selectedGpuIds, device.index]
                            : selectedGpuIds.filter(
                                (id) => id !== device.index,
                              ),
                          device.indexKind,
                        )
                      }
                    />
                  </label>
                );
              })}
            </div>
          )}
          {selected.run_options && (
            <EngineRunOptions
              definitions={selected.run_options}
              values={runOptions}
              legacy={legacyOptions}
              onChange={onRunOptionChange}
            />
          )}
          {selected.run_options_update_available && (
            <p className="text-ui-12 text-muted-foreground">
              {t(selected.recipe_update_available ? "managedEngines.updateRecipeRunOptions" : "managedEngines.updateRunOptions")}
            </p>
          )}
          <EngineInstall
            key={selected.engine}
            engine={selected}
            onUse={onUse}
          />
        </>
      )}
    </div>
  );
}
