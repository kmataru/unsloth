// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import { Suspense, lazy, useId, useState } from "react";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { useIsAccountOwner } from "@/features/auth";
import { SettingsSection } from "@/features/settings/components/settings-section";
import {
  SettingsCard,
  SettingsCardRow,
} from "@/features/settings/components/storage-overview";
import { useT } from "@/i18n";

import {
  changeCommunityRegistry,
  changeLocalRegistry,
  type GitHubEngineRegistry,
  type LocalEngineRegistry,
} from "../api/engines";

const FolderBrowser = lazy(() =>
  import("./model-selector/folder-browser").then(({ FolderBrowser }) => ({ default: FolderBrowser })),
);

type Registry = GitHubEngineRegistry | LocalEngineRegistry;

type RegistryEdit =
  | { action: "add" }
  | { action: "update" | "remove"; registry: Registry };

export function EngineRegistryManager({
  kind,
  registries,
}: {
  kind: "community" | "local";
  registries: Registry[] | null;
}) {
  const t = useT();
  const isOwner = useIsAccountOwner();
  const inputId = useId();
  const [edit, setEdit] = useState<RegistryEdit | null>(null);
  const local = kind === "local";
  const [location, setLocation] = useState("");
  const [browsing, setBrowsing] = useState(false);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  function openEditor(next: RegistryEdit) {
    setLocation(
      next.action === "add" ? "" : "url" in next.registry ? next.registry.url : next.registry.path ?? "",
    );
    setError("");
    setEdit(next);
  }

  async function save() {
    if (!edit || saving) return;
    setError("");
    setSaving(true);
    try {
      await (local ? changeLocalRegistry : changeCommunityRegistry)(
        edit.action === "add" ? null : edit.registry.id,
        edit.action === "remove" ? null : location.trim(),
      );
      setEdit(null);
    } catch (failure) {
      setError(
        failure instanceof Error
          ? failure.message
          : t(local ? "managedEngines.localRegistrySaveFailed" : "managedEngines.registrySaveFailed"),
      );
    } finally {
      setSaving(false);
    }
  }

  const editingTitle =
    edit?.action === "remove"
      ? t("managedEngines.removeRegistry")
      : edit?.action === "update"
        ? t("managedEngines.updateRegistry")
        : t("managedEngines.addRegistry");

  return (
    <SettingsSection title={t(local ? "managedEngines.localRegistries" : "managedEngines.communityRegistries")}>
      <SettingsCard>
        <SettingsCardRow
          label={t(local ? "managedEngines.localRegistryFolders" : "managedEngines.githubRepositories")}
          description={
            registries?.length === 0
              ? t(local ? "managedEngines.noLocalRegistries" : "managedEngines.noCommunityRegistries")
              : t(local ? "managedEngines.localRegistryManifestHelp" : "managedEngines.registryManifestHelp")
          }
        >
          {isOwner && (
            <Button
              size="sm"
              variant="outline"
              disabled={!registries}
              onClick={() => openEditor({ action: "add" })}
            >
              {t("managedEngines.addRegistry")}
            </Button>
          )}
        </SettingsCardRow>
        {registries?.map((registry) => (
          <SettingsCardRow
            key={registry.id}
            label={registry.name}
            description={
              <>
                {"url" in registry ? (
                  <a
                    className="break-all font-mono hover:underline"
                    href={registry.url}
                    target="_blank"
                    rel="noreferrer"
                  >
                    {registry.url}
                  </a>
                ) : registry.path ? (
                  <span className="break-all font-mono">{registry.path}</span>
                ) : null}
                {(registry.status === "error" ||
                  registry.status === "cached") && (
                  <p>
                    {t(
                      registry.status === "error"
                        ? (local ? "managedEngines.localRegistryUnavailable" : "managedEngines.registryUnavailable")
                        : (local ? "managedEngines.localRegistryCached" : "managedEngines.registryCached"),
                    )}
                  </p>
                )}
              </>
            }
          >
            {isOwner && (
              <>
                <Button
                  size="sm"
                  variant="outline"
                  aria-label={`${t("managedEngines.updateRegistry")} ${registry.name}`}
                  onClick={() => openEditor({ action: "update", registry })}
                >
                  {t("managedEngines.changeRegistryLink")}
                </Button>
                <Button
                  size="sm"
                  variant="destructive"
                  aria-label={`${t("managedEngines.removeRegistry")} ${registry.name}`}
                  onClick={() => openEditor({ action: "remove", registry })}
                >
                  {t("managedEngines.removeRegistry")}
                </Button>
              </>
            )}
          </SettingsCardRow>
        ))}
      </SettingsCard>
      {isOwner && (
        <Dialog
          open={edit !== null}
          onOpenChange={(open) => {
            if (!open && !saving) setEdit(null);
          }}
        >
          <DialogContent>
            <DialogHeader>
              <DialogTitle>{editingTitle}</DialogTitle>
              <DialogDescription>
                {edit?.action === "remove"
                  ? t(local ? "managedEngines.removeLocalRegistryConfirm" : "managedEngines.removeRegistryConfirm", {
                      repository: edit.registry.name,
                    })
                  : t(local ? "managedEngines.localRegistryTrust" : "managedEngines.registryTrust")}
              </DialogDescription>
            </DialogHeader>
            <form
              className="space-y-4"
              onSubmit={(event) => {
                event.preventDefault();
                void save();
              }}
            >
              {edit?.action !== "remove" && (
                <div className="space-y-1.5">
                  <label htmlFor={inputId}>
                    {t(local ? "managedEngines.localRegistryFolder" : "managedEngines.registryUrl")}
                  </label>
                  <div className="flex items-center gap-2">
                    <Input
                      id={inputId}
                      type={local ? "text" : "url"}
                      required
                      maxLength={local ? 4096 : 256}
                      value={location}
                      onChange={(event) => setLocation(event.target.value)}
                      disabled={saving}
                      placeholder={local ? undefined : "https://github.com/owner/repo"}
                    />
                    {local && (
                      <Button type="button" variant="outline" disabled={saving} onClick={() => setBrowsing(true)}>
                        {t("managedEngines.browseRegistryFolder")}
                      </Button>
                    )}
                  </div>
                </div>
              )}
              {error && (
                <p role="alert" className="text-destructive">
                  {error}
                </p>
              )}
              <DialogFooter>
                <Button
                  type="button"
                  variant="outline"
                  disabled={saving}
                  onClick={() => setEdit(null)}
                >
                  {t("common.cancel")}
                </Button>
                <Button
                  type="submit"
                  disabled={saving}
                  variant={edit?.action === "remove" ? "destructive" : "dark"}
                >
                  {edit?.action === "remove"
                    ? t("managedEngines.removeRegistry")
                    : t("common.save")}
                </Button>
              </DialogFooter>
            </form>
          </DialogContent>
        </Dialog>
      )}
      {isOwner && local && browsing && (
        <Suspense fallback={null}>
          <FolderBrowser
            open={browsing}
            onOpenChange={setBrowsing}
            onSelect={setLocation}
            initialPath={location || undefined}
            title={t("managedEngines.localRegistryFolder")}
            showModelHints={false}
          />
        </Suspense>
      )}
    </SettingsSection>
  );
}
