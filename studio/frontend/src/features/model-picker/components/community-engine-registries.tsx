// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import { useId, useState } from "react";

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
  type GitHubEngineRegistry,
} from "../api/engines";

type RegistryEdit =
  | { action: "add" }
  | { action: "update" | "remove"; registry: GitHubEngineRegistry };

export function CommunityEngineRegistries({
  registries,
}: {
  registries: GitHubEngineRegistry[] | null;
}) {
  const t = useT();
  const isOwner = useIsAccountOwner();
  const inputId = useId();
  const [edit, setEdit] = useState<RegistryEdit | null>(null);
  const [url, setUrl] = useState("");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  function openEditor(next: RegistryEdit) {
    setUrl(next.action === "add" ? "" : next.registry.url);
    setError("");
    setEdit(next);
  }

  async function save() {
    if (!edit || saving) return;
    setError("");
    setSaving(true);
    try {
      await changeCommunityRegistry(
        edit.action === "add" ? null : edit.registry.id,
        edit.action === "remove" ? null : url.trim(),
      );
      setEdit(null);
    } catch (failure) {
      setError(
        failure instanceof Error
          ? failure.message
          : t("managedEngines.registrySaveFailed"),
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
    <SettingsSection title={t("managedEngines.communityRegistries")}>
      <SettingsCard>
        <SettingsCardRow
          label={t("managedEngines.githubRepositories")}
          description={
            registries?.length === 0
              ? t("managedEngines.noCommunityRegistries")
              : t("managedEngines.registryManifestHelp")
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
                <a
                  className="break-all font-mono hover:underline"
                  href={registry.url}
                  target="_blank"
                  rel="noreferrer"
                >
                  {registry.url}
                </a>
                {(registry.status === "error" ||
                  registry.status === "cached") && (
                  <p>
                    {t(
                      registry.status === "error"
                        ? "managedEngines.registryUnavailable"
                        : "managedEngines.registryCached",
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
                  ? t("managedEngines.removeRegistryConfirm", {
                      repository: edit.registry.name,
                    })
                  : t("managedEngines.registryTrust")}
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
                    {t("managedEngines.registryUrl")}
                  </label>
                  <Input
                    id={inputId}
                    type="url"
                    required
                    maxLength={256}
                    value={url}
                    onChange={(event) => setUrl(event.target.value)}
                    disabled={saving}
                    placeholder="https://github.com/owner/repo"
                  />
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
    </SettingsSection>
  );
}
