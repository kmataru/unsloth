// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import { authFetch } from "@/features/auth";
import { cn } from "@/lib/utils";
import { type ReactNode, useEffect, useState } from "react";

export function RegistryEngineLogo({
  logo,
  name,
  className,
  fallback = null,
}: {
  logo: string | null | undefined;
  name?: string;
  className: string;
  fallback?: ReactNode;
}) {
  const localLogo = logo?.startsWith("/api/engines/logo/") ? logo : undefined;
  const [loaded, setLoaded] = useState<{ path: string; url: string }>();
  const [failedSrc, setFailedSrc] = useState<string>();

  useEffect(() => {
    if (!localLogo) return;
    let activeRequest: AbortController | undefined;
    let objectUrl: string | undefined;

    const refresh = async () => {
      activeRequest?.abort();
      const request = new AbortController();
      activeRequest = request;
      let blob: Blob | undefined;
      try {
        const response = await authFetch(localLogo, {
          signal: request.signal,
          cache: "no-store",
        });
        if (response.ok) blob = await response.blob();
      } catch {
        // Keep the row usable while the logo is missing or the server is offline.
      }
      if (request.signal.aborted) return;

      if (objectUrl) URL.revokeObjectURL(objectUrl);
      objectUrl = blob ? URL.createObjectURL(blob) : undefined;
      setLoaded(objectUrl ? { path: localLogo, url: objectUrl } : undefined);
    };

    // A branch switch can replace a local file without changing its logo URL.
    const changed = () => void refresh();
    window.addEventListener("studio-engines-changed", changed);
    void refresh();
    return () => {
      window.removeEventListener("studio-engines-changed", changed);
      activeRequest?.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [localLogo]);

  const src = localLogo
    ? (loaded?.path === localLogo ? loaded.url : undefined)
    : logo;
  return src && src !== failedSrc ? (
    <img
      src={src}
      alt=""
      title={name}
      className={cn(className, "object-contain")}
      onError={() => setFailedSrc(src)}
    />
  ) : fallback;
}
