"use client";

import { useEffect, useState } from "react";

import type { OutputRec } from "@/lib/api";
import { useApi } from "@/lib/useAuth";
import { formatDate } from "@/lib/format";
import { resolveResumeSelection } from "@/lib/resumeSelection";

import { IconDownload } from "./icons";
import ReviewBar from "./ReviewBar";

export type Progress = { task: string | null; label: string };

// Open Parameters understood by the built-in PDF viewers (Chrome, Edge, Firefox, Acrobat).
const PDF_VIEWER_OPTIONS = "#navpanes=0&pagemode=none&view=FitH";

/** The right-hand side of the tailor workspace: the PDF as it is built, version tabs,
 *  downloads and the compact review bar. */
export default function ResumePanel({
  outputs,
  focusId,
  progress,
  onSelectionChange,
  onRestore,
  hasUploadedResume = false,
}: {
  outputs: OutputRec[]; // newest first
  focusId: string | null; // set when a new version was just created
  onSelectionChange?: (id: string | null) => void;
  onRestore?: () => void;
  hasUploadedResume?: boolean;
  progress: Progress | null; // what the server is doing right now, if a resume is being built
}) {
  const { fetchOutputFile } = useApi();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [pdfUrl, setPdfUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const building = progress?.task === "tailor";

  // Show the version that was just made, otherwise keep the selection, otherwise the newest.
  useEffect(() => {
    setSelectedId((cur) => resolveResumeSelection(outputs, focusId, cur));
  }, [outputs, focusId]);

  useEffect(() => {
    onSelectionChange?.(selectedId);
  }, [selectedId, onSelectionChange]);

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
  }, [selected?.id, selected?.has_pdf, fetchOutputFile]);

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

  return (
    <section className="resume-panel" aria-label="Tailored resume">
      <div className="rp-head">
        <h2>Resume</h2>
        {outputs.length > 0 && (
          <div className="chips" role="tablist" aria-label="Versions">
            {outputs.map((o) => (
              <button
                key={o.id}
                role="tab"
                aria-selected={o.id === selectedId}
                className={`chip ${o.id === selectedId ? "active" : ""}`}
                onClick={() => setSelectedId(o.id)}
              >
                v{o.version}
              </button>
            ))}
          </div>
        )}
        {selected && (
          <div className="rp-actions">
            {pdfUrl && (
              <a className="btn primary" href={pdfUrl} download={`resume-v${selected.version}.pdf`}>
                <IconDownload size={16} /> PDF
              </a>
            )}
            <button className="btn" onClick={downloadTex}>
              <IconDownload size={16} /> .tex
            </button>
          </div>
        )}
      </div>

      {error && <p className="error rp-pad" role="alert">{error}</p>}
      {selected && <ReviewBar warnings={selected.warnings} />}
      {selected?.usable === false && (
        <div className="rp-pad" role="alert">
          <p>This saved draft is incomplete. {hasUploadedResume ? "Build again from your uploaded resume, or restore the original." : "Restore a complete saved resume before editing it."}</p>
          {(hasUploadedResume || outputs.some((output) => output.usable !== false)) && onRestore && (
            <button className="btn primary" onClick={onRestore} disabled={!!progress}>Restore complete resume</button>
          )}
        </div>
      )}

      <div className="rp-preview">
        {building ? (
          <div className="rp-state" role="status">
            <span className="spinner" aria-hidden="true" />
            <strong>Building your resume</strong>
            <span>{progress?.label}</span>
          </div>
        ) : !selected ? (
          <div className="rp-state">
            <strong>Your resume will appear here</strong>
            <span>Ask for it in the chat on the left. Each version stays available as a tab.</span>
          </div>
        ) : selected.has_pdf ? (
          pdfUrl ? (
            // The #fragment asks the browser's PDF viewer to hide its Pages/thumbnail side panel
            // and fit the page to the width, so the resume is what you see first.
            <iframe
              className="pdf"
              src={`${pdfUrl}${PDF_VIEWER_OPTIONS}`}
              title={`Resume version ${selected.version}`}
            />
          ) : (
            <div className="rp-state" role="status">
              <span className="spinner" aria-hidden="true" />
              <span>Loading preview…</span>
            </div>
          )
        ) : (
          <div className="rp-state">
            <strong>No PDF for this version</strong>
            <span>The server could not build one. The .tex source is saved: use the .tex button.</span>
          </div>
        )}
      </div>
      {selected && (
        <p className="rp-foot">Version {selected.version} · {formatDate(selected.created_at)}</p>
      )}
    </section>
  );
}
