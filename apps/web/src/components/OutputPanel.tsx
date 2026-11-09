"use client";

import { useEffect, useState } from "react";

import { fetchOutputFile, type OutputRec } from "@/lib/api";
import { formatDate } from "@/lib/format";

import { IconDownload } from "./icons";

export default function OutputPanel({
  outputs,
  focusId,
}: {
  outputs: OutputRec[]; // newest first
  focusId: string | null; // set when a new version was just created
}) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [pdfUrl, setPdfUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Show the version that was just made, otherwise keep the selection, otherwise the newest.
  useEffect(() => {
    setSelectedId((cur) =>
      focusId && outputs.some((o) => o.id === focusId)
        ? focusId
        : cur && outputs.some((o) => o.id === cur)
          ? cur
          : (outputs[0]?.id ?? null),
    );
  }, [outputs, focusId]);

  const selected = outputs.find((o) => o.id === selectedId) ?? null;

  // The PDF endpoint needs the login token, so fetch it and show it from a temporary blob URL.
  useEffect(() => {
    setPdfUrl(null);
    if (!selected?.has_pdf) return;
    let url: string | null = null;
    let cancelled = false;
    fetchOutputFile(selected.id, "pdf")
      .then((blob) => {
        if (cancelled) return;
        url = URL.createObjectURL(blob);
        setPdfUrl(url);
      })
      .catch((e: Error) => setError(e.message));
    return () => {
      cancelled = true;
      if (url) URL.revokeObjectURL(url);
    };
  }, [selected?.id, selected?.has_pdf]);

  async function downloadTex() {
    if (!selected) return;
    try {
      const url = URL.createObjectURL(await fetchOutputFile(selected.id, "tex"));
      const a = document.createElement("a");
      a.href = url;
      a.download = `resume-v${selected.version}.tex`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not download the .tex file.");
    }
  }

  if (outputs.length === 0) {
    return (
      <p className="empty">
        Nothing yet. Add your files and the job description, then choose “Tailor my resume”.
      </p>
    );
  }

  return (
    <div className="stack">
      {error && <p className="error" role="alert">{error}</p>}
      <div className="chips" role="tablist" aria-label="Versions">
        {outputs.map((o) => (
          <button
            key={o.id}
            role="tab"
            aria-selected={o.id === selectedId}
            className={`chip ${o.id === selectedId ? "active" : ""}`}
            onClick={() => setSelectedId(o.id)}
          >
            Version {o.version}
          </button>
        ))}
      </div>

      {selected && (
        <>
          <p className="item-sub">Created {formatDate(selected.created_at)}</p>
          <div className="row">
            {pdfUrl && (
              <a className="btn primary" href={pdfUrl} download={`resume-v${selected.version}.pdf`}>
                <IconDownload size={16} /> Download PDF
              </a>
            )}
            <button className="btn" onClick={downloadTex}>
              <IconDownload size={16} /> Download .tex
            </button>
          </div>

          {selected.warnings.length > 0 && (
            <div className="warnings">
              <strong>Please review</strong>
              <ul>
                {selected.warnings.map((w) => (
                  <li key={w}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          {selected.has_pdf ? (
            pdfUrl ? (
              <iframe className="pdf" src={pdfUrl} title={`Resume version ${selected.version}`} />
            ) : (
              <p className="muted">Loading preview…</p>
            )
          ) : (
            <p className="muted">
              No PDF for this version (the server could not build one). The .tex source is saved.
            </p>
          )}
        </>
      )}
    </div>
  );
}
