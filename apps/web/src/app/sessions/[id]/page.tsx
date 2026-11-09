"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useState } from "react";

import AppShell, { type SectionLink } from "@/components/AppShell";
import ChatPanel, { type ChatCommand } from "@/components/ChatPanel";
import FilesPanel from "@/components/FilesPanel";
import {
  IconChat,
  IconCheckCircle,
  IconDoc,
  IconFile,
  IconInfo,
  IconLayers,
  IconShield,
} from "@/components/icons";
import JdPanel from "@/components/JdPanel";
import OutputPanel from "@/components/OutputPanel";
import { useToast } from "@/components/Toast";
import { getSession, listOutputs, type FileRec, type OutputRec, type Session } from "@/lib/api";
import { formatDate, initials, timeAgo } from "@/lib/format";
import { useRequireAuth } from "@/lib/useAuth";

const SECTIONS: SectionLink[] = [
  { id: "glance", label: "Overview", icon: <IconInfo /> },
  { id: "jd", label: "Job description", icon: <IconDoc /> },
  { id: "files", label: "Files", icon: <IconFile /> },
  { id: "chat", label: "Chat", icon: <IconChat /> },
  { id: "resume", label: "Resume", icon: <IconLayers /> },
];

const ACTIONS = [
  { label: "Tailor my resume", prompt: "Tailor my resume for this JD" },
  { label: "Find skill gaps", prompt: "What skills am I missing for this role?" },
  { label: "Interview prep", prompt: "What topics should I prepare for the interview?" },
];

export default function SessionPage() {
  const ready = useRequireAuth();
  const toast = useToast();
  const { id } = useParams<{ id: string }>();

  const [session, setSession] = useState<Session | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [files, setFiles] = useState<FileRec[]>([]);
  const [outputs, setOutputs] = useState<OutputRec[]>([]);
  const [focusId, setFocusId] = useState<string | null>(null);
  const [command, setCommand] = useState<ChatCommand | null>(null);
  const [busy, setBusy] = useState(false);
  const [active, setActive] = useState("glance");

  useEffect(() => {
    if (!ready) return;
    getSession(id)
      .then(setSession)
      .catch((e: Error) => setError(e.message));
    listOutputs(id)
      .then(setOutputs)
      .catch(() => setOutputs([]));
  }, [ready, id]);

  // Highlight the sidebar entry for the section currently in view.
  useEffect(() => {
    if (!session) return;
    const elements = SECTIONS.map((s) => document.getElementById(s.id)).filter(
      (el): el is HTMLElement => el !== null,
    );
    const observer = new IntersectionObserver(
      (entries) => {
        const top = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];
        if (top) setActive(top.target.id);
      },
      { rootMargin: "-15% 0px -65% 0px" },
    );
    elements.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, [session]);

  const onFiles = useCallback((list: FileRec[]) => setFiles(list), []);

  const onOutput = useCallback(
    (outputId: string) => {
      setFocusId(outputId);
      listOutputs(id)
        .then((list) => {
          setOutputs(list);
          const version = list.find((o) => o.id === outputId)?.version;
          toast.show(version ? `Resume version ${version} is ready` : "Resume is ready");
        })
        .catch(() => {});
    },
    [id, toast],
  );

  const run = useCallback((text: string) => {
    setCommand({ id: Date.now(), text });
    document.getElementById("chat")?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, []);

  if (!ready) return <p className="center-note">Loading…</p>;
  if (error) {
    return (
      <AppShell>
        <p className="error" role="alert">{error}</p>
        <p><Link href="/dashboard">Back to your sessions</Link></p>
      </AppShell>
    );
  }
  if (!session) return <p className="center-note">Loading…</p>;

  const hasJd = !!session.jd_text?.trim();
  const readyFiles = files.filter((f) => f.status === "ready").length;
  const reason = readyFiles === 0
    ? "Upload a file and wait until it is Ready."
    : !hasJd
      ? "Save the job description first."
      : null;
  const latest = outputs[0];

  return (
    <AppShell sections={SECTIONS} activeSection={active}>
      <header>
        <div className="head-row">
          <div className="logo-sq">{initials(session.name)}</div>
          <div>
            <div className="head-name">Resume session</div>
            <div className="head-sub">Tailored to one job</div>
          </div>
        </div>
        <h1>{session.name}</h1>
        <p className="meta">
          Created {timeAgo(session.created_at)} · {files.length} {files.length === 1 ? "file" : "files"} ·{" "}
          {hasJd ? "Job description saved" : "No job description yet"}
        </p>

        {latest ? (
          <div className="banner ok">
            <IconCheckCircle size={20} />
            <span>
              Tailored on {formatDate(latest.created_at)} · version {latest.version}
            </span>
            <a className="btn white" href="#resume">View resume</a>
          </div>
        ) : (
          <div className="banner">
            <IconInfo size={20} />
            <span>
              {reason ?? "Everything is ready. Tailor your resume to this job."}
            </span>
            {!reason && (
              <button className="btn white" onClick={() => run(ACTIONS[0].prompt)} disabled={busy}>
                Tailor my resume
              </button>
            )}
          </div>
        )}

        <div className="actions">
          {ACTIONS.map((a) => (
            <button
              key={a.label}
              className="btn"
              disabled={busy || !!reason}
              title={reason ?? undefined}
              onClick={() => run(a.prompt)}
            >
              {a.label}
            </button>
          ))}
        </div>
      </header>

      <section id="glance" className="block">
        <h2>At a glance</h2>
        <ul className="glance">
          <li>
            <IconFile size={20} />
            <div>
              <strong>{readyFiles} of {files.length} {files.length === 1 ? "file" : "files"} ready</strong>
              <span>Add your resume, project notes or write-ups. The first .tex file is your template.</span>
            </div>
          </li>
          <li>
            <IconDoc size={20} />
            <div>
              <strong>{hasJd ? "Job description saved" : "No job description yet"}</strong>
              <span>{session.jd_title ?? "Paste it in the section below."}</span>
            </div>
          </li>
          <li>
            <IconLayers size={20} />
            <div>
              <strong>
                {outputs.length} tailored {outputs.length === 1 ? "version" : "versions"}
              </strong>
              <span>
                {latest ? `Latest created ${timeAgo(latest.created_at)}` : "Your first one will appear here."}
              </span>
            </div>
          </li>
          <li>
            <IconShield size={20} />
            <div>
              <strong>Every fact is checked against your files</strong>
              <span>
                Skills, tools, links and numbers that aren&apos;t in your files are removed or flagged for review.
              </span>
            </div>
          </li>
        </ul>
      </section>

      <section id="jd" className="block">
        <h2>Job description</h2>
        <JdPanel session={session} onSaved={setSession} />
      </section>

      <section id="files" className="block">
        <h2>Your files</h2>
        <FilesPanel sessionId={session.id} onFiles={onFiles} />
      </section>

      <section id="chat" className="block">
        <h2>Ask about your experience</h2>
        <p className="lead">
          Questions are answered only from your uploaded files, and every answer lists the sources it used.
        </p>
        <ChatPanel sessionId={session.id} command={command} onOutput={onOutput} onBusyChange={setBusy} />
      </section>

      <section id="resume" className="block">
        <h2>Tailored resume</h2>
        <OutputPanel outputs={outputs} focusId={focusId} />
      </section>
    </AppShell>
  );
}
