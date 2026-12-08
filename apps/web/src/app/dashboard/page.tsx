"use client";

import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";

import AppShell from "@/components/AppShell";
import { IconTrash } from "@/components/icons";
import { useToast } from "@/components/Toast";
import type { Session } from "@/lib/api";
import { formatDate, initials } from "@/lib/format";
import { useApi, useRequireAuth } from "@/lib/useAuth";

export default function DashboardPage() {
  const ready = useRequireAuth();
  const { createSession, deleteSession, listSessions } = useApi();
  const toast = useToast();
  const [sessions, setSessions] = useState<Session[] | null>(null);
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!ready) return;
    listSessions()
      .then(setSessions)
      .catch((e: Error) => setError(e.message));
  }, [ready, listSessions]);

  async function create(e: FormEvent) {
    e.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const created = await createSession(name.trim());
      setSessions((prev) => [created, ...(prev ?? [])]);
      setName("");
      toast.show("Session created");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not create the session.");
    } finally {
      setBusy(false);
    }
  }

  async function remove(session: Session) {
    if (!window.confirm(`Delete "${session.name}" and everything in it?`)) return;
    try {
      await deleteSession(session.id);
      setSessions((prev) => (prev ?? []).filter((s) => s.id !== session.id));
      toast.show("Session deleted");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete the session.");
    }
  }

  return (
    <AppShell>
      <header>
        <h1>Your sessions</h1>
        <p className="meta">
          One session per job application: add your files, paste the job description, then tailor.
        </p>
      </header>

      <section className="block first">
        <h2>Start a new session</h2>
        <form onSubmit={create} className="inline-form">
          <label htmlFor="new-session" className="sr-only">Session name</label>
          <input
            id="new-session"
            placeholder="e.g. Backend Engineer at Acme"
            maxLength={200}
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
          <button className="btn primary" type="submit" disabled={busy || !name.trim()}>
            Create
          </button>
        </form>
        {error && <p className="error" role="alert">{error}</p>}
      </section>

      <section className="block">
        <h2>All sessions</h2>
        {sessions === null ? (
          <p className="muted">Loading sessions…</p>
        ) : sessions.length === 0 ? (
          <p className="empty">No sessions yet. Name your first application above to begin.</p>
        ) : (
          <ul className="rows">
            {sessions.map((s) => (
              <li key={s.id} className="item hoverable">
                <Link href={`/sessions/${s.id}`} className="item-link">
                  <div className="logo-sq sm">{initials(s.name)}</div>
                  <div className="item-main">
                    <span className="item-co">Resume session</span>
                    <span className="item-title">{s.name}</span>
                    <span className="item-sub">{s.jd_title ?? "No job description yet"}</span>
                    <span className="item-meta">Created {formatDate(s.created_at)}</span>
                  </div>
                </Link>
                <button
                  className="icon-btn"
                  onClick={() => remove(s)}
                  aria-label={`Delete ${s.name}`}
                  title="Delete"
                >
                  <IconTrash size={17} />
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </AppShell>
  );
}
