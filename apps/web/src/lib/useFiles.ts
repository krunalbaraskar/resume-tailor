"use client";

import { useCallback, useEffect, useState } from "react";

import type { FileRec } from "./api";
import { useApi } from "./useAuth";

const POLL_MS = 2000;

/** The session's files, kept fresh: while any file is still being read and indexed
 *  ("pending"), the list is re-fetched every couple of seconds. */
export function useFiles(sessionId: string, ready: boolean) {
  const { listFiles } = useApi();
  const [files, setFiles] = useState<FileRec[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    if (!ready) return;
    try {
      setFiles(await listFiles(sessionId));
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load files.");
    }
  }, [listFiles, ready, sessionId]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const anyPending = files?.some((f) => f.status === "pending") ?? false;
  useEffect(() => {
    if (!anyPending) return;
    const timer = setInterval(() => void refresh(), POLL_MS);
    return () => clearInterval(timer);
  }, [anyPending, refresh]);

  return { files: files ?? [], loaded: files !== null, error, refresh };
}
