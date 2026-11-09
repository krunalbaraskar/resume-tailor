"use client";

import { DragEvent, useCallback, useEffect, useRef, useState } from "react";

import { deleteFile, listFiles, uploadFile, type FileRec } from "@/lib/api";
import { formatSize } from "@/lib/format";

import { IconFile, IconTrash, IconUpload } from "./icons";
import { useToast } from "./Toast";

const ACCEPT = ".tex,.pdf,.md,.txt,.docx";
const POLL_MS = 2000;

const STATUS_LABEL = { ready: "Ready", pending: "Processing", failed: "Failed" } as const;

export default function FilesPanel({
  sessionId,
  onFiles,
}: {
  sessionId: string;
  onFiles: (files: FileRec[]) => void;
}) {
  const toast = useToast();
  const [files, setFiles] = useState<FileRec[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    try {
      const list = await listFiles(sessionId);
      setFiles(list);
      onFiles(list);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load files.");
    }
  }, [sessionId, onFiles]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // While any file is still being parsed and embedded, check again every couple of seconds.
  const anyPending = files.some((f) => f.status === "pending");
  useEffect(() => {
    if (!anyPending) return;
    const timer = setInterval(() => void refresh(), POLL_MS);
    return () => clearInterval(timer);
  }, [anyPending, refresh]);

  async function upload(selected: FileList | File[]) {
    setError(null);
    setUploading(true);
    let added = 0;
    for (const file of Array.from(selected)) {
      try {
        await uploadFile(sessionId, file);
        added += 1;
      } catch (err) {
        setError(`${file.name}: ${err instanceof Error ? err.message : "upload failed"}`);
      }
    }
    setUploading(false);
    if (input.current) input.current.value = "";
    if (added > 0) toast.show(added === 1 ? "File uploaded" : `${added} files uploaded`);
    await refresh();
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files.length) void upload(e.dataTransfer.files);
  }

  async function remove(file: FileRec) {
    try {
      await deleteFile(file.id);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete the file.");
    }
  }

  return (
    <div className="stack">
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
        <p><strong>Drop your resume, project notes or cover letters here</strong></p>
        <p className="hint">.tex, .pdf, .md, .txt, .docx · up to 10 MB each · 50 MB per session</p>
        <button className="btn" onClick={() => input.current?.click()} disabled={uploading}>
          {uploading ? "Uploading…" : "Choose files"}
        </button>
        <input
          ref={input}
          type="file"
          multiple
          accept={ACCEPT}
          hidden
          onChange={(e) => e.target.files && void upload(e.target.files)}
        />
      </div>
      <p className="hint">Your first .tex file becomes the style template for the tailored resume.</p>
      {error && <p className="error" role="alert">{error}</p>}

      {files.length > 0 && (
        <ul className="rows">
          {files.map((f) => (
            <li key={f.id} className="item">
              <div className="logo-sq sm"><IconFile size={18} /></div>
              <div className="item-main">
                <span className="item-title" title={f.filename}>{f.filename}</span>
                <span className="item-sub">{formatSize(f.size_bytes)} · {f.file_type}</span>
                {f.status === "failed" && f.error && <span className="error small">{f.error}</span>}
              </div>
              <span className={`pill ${f.status}`}>{STATUS_LABEL[f.status]}</span>
              <button
                className="icon-btn"
                onClick={() => remove(f)}
                aria-label={`Remove ${f.filename}`}
                title="Remove"
              >
                <IconTrash size={17} />
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
