// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import { CheckmarkBadge01Icon, InformationCircleIcon, UserGroupIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { IconTabNav } from "@/components/icon-tab-nav";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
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
  engineLaunchCapabilities,
  engineStage,
  isStackEngine,
} from "@/lib/managed-engine";
import {
  type EngineDownloadEstimate,
  type EngineStatus,
  type GitHubEngineRegistry,
  type LocalEngineRegistry,
  hasPrecisionChoice,
  type InferenceEngine,
  changeEngine,
  enginesForModel,
  estimateEngineDownload,
  groupEnginesByRegistry,
  precisionAfterEngineSwitch,
  isEngineReady,
  supportsPrecision,
  wslNoticeKey,
} from "../api/engines";
import { useEngines } from "../hooks/use-engines";
import { EngineRegistryManager } from "./engine-registry-manager";
import { RegistryEngineLogo } from "./registry-engine-logo";

const nameOf = (engine: EngineStatus) =>
  engineDisplayName(engine.engine, [engine]);
const PRECISION_LABELS = [
  ["bf16", "BF16 (16-bit)"],
  ["fp16", "FP16 (16-bit)"],
  ["int4", "4-bit"],
  ["int8", "INT8 (8-bit)"],
  ["fp8", "FP8 (8-bit)"],
] as const;
// Ceilings below Studio's measured budget; it never raises the engine past what is free.
const GPU_MEMORY_LIMITS = [0.95, 0.9, 0.8, 0.7, 0.5, 0.3] as const;
const STRATA_PARALLEL_CHOICES = [1, 2, 4, 8, 16, 32, 64] as const;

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
    operation: "install" | "cancel" | "remove" | "rollback",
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
                onClick={() => setConfirm(true)}
              >
                {engine.installed
                  ? t(
                      engine.current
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
      below={engine.update_available ? (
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
  parallelism = "tensor",
  onParallelismChange,
  precision = "auto",
  onPrecisionChange,
  kvCacheDtype = "auto",
  onKvCacheDtypeChange,
  gpuMemoryUtilization = null,
  onGpuMemoryUtilizationChange,
  seed = null,
  onSeedChange,
  onGpuChange,
  isGguf = false,
  mtp = "auto",
  onMtpChange,
  parallelRequests = null,
  onParallelRequestsChange,
}: {
  expanded: boolean;
  value: InferenceEngine;
  onChange: (engine: InferenceEngine) => void;
  onReadyChange: (ready: boolean) => void;
  onUse: () => void;
  gpuIds?: number[] | null;
  parallelism?: "tensor" | "pipeline" | "data";
  onParallelismChange: (mode: "tensor" | "pipeline" | "data") => void;
  precision?: "auto" | "bf16" | "fp16" | "int4" | "int8" | "fp8";
  onPrecisionChange: (
    precision: "auto" | "bf16" | "fp16" | "int4" | "int8" | "fp8",
  ) => void;
  kvCacheDtype?: "auto" | "fp8";
  onKvCacheDtypeChange: (dtype: "auto" | "fp8") => void;
  gpuMemoryUtilization?: number | null;
  onGpuMemoryUtilizationChange: (fraction: number | null) => void;
  seed?: number | null;
  onSeedChange: (seed: number | null) => void;
  // Physical cards, or CUDA devices on an R570+ MIG host: the kind the listed cards carry.
  onGpuChange: (ids: number[], indexKind: GpuIndexKind | null) => void;
  isGguf?: boolean;
  mtp?: "auto" | "on" | "off";
  onMtpChange?: (mtp: "auto" | "on" | "off") => void;
  parallelRequests?: number | null;
  onParallelRequestsChange?: (count: number | null) => void;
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
  const capabilities = engineLaunchCapabilities(value, selected?.capabilities);
  const ready = value === "auto" || isEngineReady(selected);
  const stackOptions = isStackEngine(value, selected);
  useEffect(() => {
    onReadyChange(ready);
  }, [ready, onReadyChange]);
  // A precision kept from another GPU (INT4 saved on NVIDIA, opened on AMD) resets once the
  // engine's status says it is unsupported, not only on an engine switch.
  useEffect(() => {
    if (!selected) return;
    const kept = precisionAfterEngineSwitch(precision, selected);
    if (kept !== precision) onPrecisionChange(kept);
  }, [selected, precision, onPrecisionChange]);
  const blockedStrata = engines.find(
    (engine) => engine.engine === "strata" && engine.requires_full_install,
  );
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
            onValueChange={(next) => {
              const kept = precisionAfterEngineSwitch(
                precision,
                engines.find((engine) => engine.engine === next),
              );
              if (kept !== precision) onPrecisionChange(kept);
              onChange(next as InferenceEngine);
            }}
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
          {stackOptions && selected.platform !== "rocm" && (
            <p className="text-ui-12 text-muted-foreground">
              {t("managedEngines.scope")}
            </p>
          )}
          {gpuPickable && devices && devices.length > 0 && (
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
                            ? [...selectedGpuIds, device.index]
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
              {stackOptions && selectedGpuIds.length > 1 && (
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-3 text-ui-13">
                    <span>{t("managedEngines.parallelism")}</span>
                    <Select
                      value={parallelism}
                      onValueChange={(value) =>
                        onParallelismChange(value as typeof parallelism)
                      }
                    >
                      <SelectTrigger
                        className="w-52"
                        aria-label={t("managedEngines.parallelism")}
                      >
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="tensor">
                          {t("managedEngines.tensor")}
                        </SelectItem>
                        <SelectItem value="pipeline">
                          {t("managedEngines.pipeline")}
                        </SelectItem>
                        <SelectItem value="data">
                          {t("managedEngines.data")}
                        </SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <p className="text-ui-12 text-muted-foreground">
                    {parallelism === "tensor"
                      ? t("managedEngines.tensorParallel", {
                          count: selectedGpuIds.length,
                        })
                      : parallelism === "pipeline"
                        ? t("managedEngines.pipelineHelp")
                        : t("managedEngines.dataHelp")}
                  </p>
                </div>
              )}
            </div>
          )}
          {hasPrecisionChoice(selected) && (
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-3 text-ui-13">
                <span>{t("managedEngines.precision")}</span>
                <Select
                  value={precision}
                  onValueChange={(value) =>
                    onPrecisionChange(value as typeof precision)
                  }
                >
                  <SelectTrigger
                    className="w-44"
                    aria-label={t("managedEngines.precision")}
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="auto">
                      {t("managedEngines.precisionAuto")}
                    </SelectItem>
                    {PRECISION_LABELS.map(([value, label]) => (
                      <SelectItem
                        key={value}
                        value={value}
                        disabled={!supportsPrecision(selected, value)}
                      >
                        {label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <p className="text-ui-12 text-muted-foreground">
                {t("managedEngines.precisionHelp")}
              </p>
            </div>
          )}
          {stackOptions && (
            <>
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-3 text-ui-13">
                  <span>{t("managedEngines.kvCache")}</span>
                  <Select
                    value={kvCacheDtype}
                    onValueChange={(value) =>
                      onKvCacheDtypeChange(value as typeof kvCacheDtype)
                    }
                  >
                    <SelectTrigger
                      className="w-44"
                      aria-label={t("managedEngines.kvCache")}
                    >
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="auto">
                        {t("managedEngines.precisionAuto")}
                      </SelectItem>
                      <SelectItem value="fp8">
                        {t("managedEngines.kvCacheFp8")}
                      </SelectItem>
                    </SelectContent>
                  </Select>
                </div>
                <p className="text-ui-12 text-muted-foreground">
                  {t("managedEngines.kvCacheHelp")}
                </p>
              </div>
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-3 text-ui-13">
                  <span>{t("managedEngines.gpuMemory")}</span>
                  <Select
                    value={
                      gpuMemoryUtilization == null
                        ? "auto"
                        : String(gpuMemoryUtilization)
                    }
                    onValueChange={(value) =>
                      onGpuMemoryUtilizationChange(
                        value === "auto" ? null : Number(value),
                      )
                    }
                  >
                    <SelectTrigger
                      className="w-44"
                      aria-label={t("managedEngines.gpuMemory")}
                    >
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="auto">
                        {t("managedEngines.gpuMemoryAuto")}
                      </SelectItem>
                      {/* A stored value off the preset list stays selectable. */}
                      {[
                        ...new Set([
                          ...GPU_MEMORY_LIMITS,
                          ...(gpuMemoryUtilization == null
                            ? []
                            : [gpuMemoryUtilization]),
                        ]),
                      ]
                        .sort((a, b) => b - a)
                        .map((fraction) => (
                          <SelectItem key={fraction} value={String(fraction)}>
                            {`${Math.round(fraction * 100)}%`}
                          </SelectItem>
                        ))}
                    </SelectContent>
                  </Select>
                </div>
                <p className="text-ui-12 text-muted-foreground">
                  {t("managedEngines.gpuMemoryHelp")}
                </p>
              </div>
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-3 text-ui-13">
                  <span>{t("managedEngines.seed")}</span>
                  <Input
                    className="w-44"
                    type="number"
                    inputMode="numeric"
                    min={0}
                    max={2 ** 31 - 1}
                    step={1}
                    aria-label={t("managedEngines.seed")}
                    placeholder={t("managedEngines.seedPlaceholder")}
                    value={seed ?? ""}
                    onChange={(event) => {
                      const raw = event.target.value.trim();
                      const next = Number(raw);
                      onSeedChange(
                        raw !== "" &&
                          Number.isInteger(next) &&
                          next >= 0 &&
                          next <= 2 ** 31 - 1
                          ? next
                          : null,
                      );
                    }}
                  />
                </div>
                <p className="text-ui-12 text-muted-foreground">
                  {t("managedEngines.seedHelp")}
                </p>
              </div>
            </>
          )}
          {capabilities.mtp && (
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-3 text-ui-13">
                <span>{t("managedEngines.strataMtp")}</span>
                <Select
                  value={mtp}
                  onValueChange={(value) => onMtpChange?.(value as typeof mtp)}
                >
                  <SelectTrigger
                    className="w-44"
                    aria-label={t("managedEngines.strataMtp")}
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="auto">
                      {t("managedEngines.strataAuto")}
                    </SelectItem>
                    <SelectItem value="on">
                      {t("managedEngines.strataOn")}
                    </SelectItem>
                    <SelectItem value="off">
                      {t("managedEngines.strataOff")}
                    </SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <p className="text-ui-12 text-muted-foreground">
                {t("managedEngines.strataMtpHelp")}
              </p>
            </div>
          )}
          {capabilities.parallel_requests && (
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-3 text-ui-13">
                <span>{t("managedEngines.strataParallel")}</span>
                <Select
                  value={parallelRequests == null ? "auto" : String(parallelRequests)}
                  onValueChange={(value) =>
                    onParallelRequestsChange?.(
                      value === "auto" ? null : Number(value),
                    )
                  }
                >
                  <SelectTrigger
                    className="w-44"
                    aria-label={t("managedEngines.strataParallel")}
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="auto">
                      {t("managedEngines.strataAuto")}
                    </SelectItem>
                    {[
                      ...new Set([
                        ...STRATA_PARALLEL_CHOICES,
                        ...(parallelRequests == null ? [] : [parallelRequests]),
                      ]),
                    ]
                      .sort((a, b) => a - b)
                      .map((count) => (
                        <SelectItem key={count} value={String(count)}>
                          {count}
                        </SelectItem>
                      ))}
                  </SelectContent>
                </Select>
              </div>
              <p className="text-ui-12 text-muted-foreground">
                {t("managedEngines.strataParallelHelp")}
              </p>
            </div>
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
