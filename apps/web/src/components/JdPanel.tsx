"use client";

import { useState } from "react";

import type { Session } from "@/lib/api";
import { useApi } from "@/lib/useAuth";

import { useToast } from "./Toast";

const MAX_JD_CHARS = 20_000; // same limit as the API

export default function JdPanel({
  session,
  onSaved,
}: {
  session: Session;
  onSaved: (s: Session) => void;
}) {
  const { updateSession } = useApi();
  const toast = useToast();
  const [text, setText] = useState(session.jd_text ?? "");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const dirty = text !== (session.jd_text ?? "");

  async function save() {
    setSaving(true);
    setError(null);
    try {
      onSaved(await updateSession(session.id, { jd_text: text.trim() ? text : null }));
      toast.show("Job description saved");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="stack">
      <label htmlFor="jd-text" className="sr-only">Job description</label>
      <textarea
        id="jd-text"
        rows={9}
        maxLength={MAX_JD_CHARS}
        placeholder="Paste the full job description here, then save."
        value={text}
        onChange={(e) => setText(e.target.value)}
      />
      <div className="row space">
        <span className="hint">
          {text.length.toLocaleString()} / {MAX_JD_CHARS.toLocaleString()} characters
        </span>
        <button className="btn primary" onClick={save} disabled={!dirty || saving}>
          {saving ? "Saving…" : "Save"}
        </button>
      </div>
      {error && <p className="error" role="alert">{error}</p>}
    </div>
  );
}
