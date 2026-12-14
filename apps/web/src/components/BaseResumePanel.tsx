"use client";

import { DragEvent, useRef, useState } from "react";

import type { FileRec } from "@/lib/api";
import { useApi } from "@/lib/useAuth";
import { formatSize } from "@/lib/format";

import { IconDoc, IconTrash, IconUpload } from "./icons";
import { useToast } from "./Toast";

const STATUS_LABEL = { ready: "Ready", pending: "Processing", failed: "Failed" } as const;

/** The person's own resume (PDF or LaTeX). The new resume is built on top of it, and it is
 *  also searchable context. A session has one; uploading another replaces it. */
export default function BaseResumePanel({
  sessionId,
  files,
  onChanged,
}: {
  sessionId: string;
  files: FileRec[];
  onChanged: () => Promise<void>;
}) {
  const { deleteFile, uploadFile } = useApi();
  const toast = useToast();
  const base = files.find((f) => f.kind === "base") ?? null;
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  async function upload(file: File | undefined) {
    if (!file) return;
    setError(null);
    setBusy(true);
    try {
      await uploadFile(sessionId, file, "base");
      toast.show(base ? "Base resume replaced" : "Base resume uploaded");
      await onChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setBusy(false);
      if (input.current) input.current.value = "";
    }
  }

  async function remove() {
    if (!base) return;
    try {
      await deleteFile(base.id);
      await onChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not remove the file.");
    }
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDragging(false);
    void upload(e.dataTransfer.files[0]);
  }

  return (
    <div className="stack">
      <input
        ref={input}
        type="file"
        accept=".pdf,.tex"
        hidden
        onChange={(e) => void upload(e.target.files?.[0])}
      />

      {base ? (
        <ul className="rows">
          <li className="item">
            <div className="logo-sq sm"><IconDoc size={18} /></div>
            <div className="item-main">
              <span className="item-title" title={base.filename}>{base.filename}</span>
              <span className="item-sub">
                {formatSize(base.size_bytes)} · {base.file_type === "tex" ? "LaTeX: its style is reused" : "PDF"}
              </span>
              {base.status === "failed" && base.error && <span className="error small">{base.error}</span>}
            </div>
            <span className={`pill ${base.status}`}>{STATUS_LABEL[base.status]}</span>
            <button className="btn" onClick={() => input.current?.click()} disabled={busy}>
              Replace
            </button>
            <button className="icon-btn" onClick={remove} aria-label="Remove base resume" title="Remove">
              <IconTrash size={17} />
            </button>
          </li>
        </ul>
      ) : (
        <div
          className={`drop ${dragging ? "over" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
        >
          <IconUpload size={22} />
          <p><strong>Upload your current resume</strong></p>
          <p className="hint">PDF or LaTeX (.tex) · up to 10 MB</p>
          <button className="btn" onClick={() => input.current?.click()} disabled={busy}>
            {busy ? "Uploading…" : "Choose file"}
          </button>
        </div>
      )}
      <p className="hint">
        The new resume is built on top of this one. A LaTeX file also gives your resume its exact style;
        without one, a clean default style is used. It is searchable like your other files.
      </p>
      {error && <p className="error" role="alert">{error}</p>}
    </div>
  );
}
