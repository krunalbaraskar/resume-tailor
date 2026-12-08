"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useState } from "react";

import AppShell, { type SectionLink } from "@/components/AppShell";
import BaseResumePanel from "@/components/BaseResumePanel";
import ChatPanel, { type ChatCommand } from "@/components/ChatPanel";
import FilesPanel from "@/components/FilesPanel";
import {
  IconArrowLeft,
  IconArrowRight,
  IconChat,
  IconCheckCircle,
  IconFile,
} from "@/components/icons";
import JdPanel from "@/components/JdPanel";
import ModelPicker from "@/components/ModelPicker";
import ResumePanel, { type Progress } from "@/components/ResumePanel";
import { useToast } from "@/components/Toast";
import {
  type LlmChoice,
  type LlmOptions,
  type OutputRec,
  type Session,
} from "@/lib/api";
import { initials, timeAgo } from "@/lib/format";
import { loadChoice, resolveChoice, saveChoice } from "@/lib/llmChoice";
import { useApi, useRequireAuth } from "@/lib/useAuth";
import { useFiles } from "@/lib/useFiles";

type Stage = "setup" | "tailor";
type Pane = "chat" | "resume"; // which half is shown on a narrow screen

const SECTIONS: SectionLink[] = [
  { id: "setup", label: "Setup", icon: <IconFile /> },
  { id: "tailor", label: "Tailor", icon: <IconChat /> },
];

const BUILD_PROMPT = "Build my resume for this job";
const ACTIONS = [
  { label: "Build resume", prompt: BUILD_PROMPT },
  { label: "Skill gaps", prompt: "What skills am I missing for this role?" },
  { label: "Interview prep", prompt: "What topics should I prepare for the interview?" },
];

export default function SessionPage() {
  const ready = useRequireAuth();
  const { getLlmOptions, getSession, listOutputs } = useApi();
  const toast = useToast();
  const { id } = useParams<{ id: string }>();

  const [session, setSession] = useState<Session | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { files, loaded: filesLoaded, refresh: refreshFiles } = useFiles(id, ready);
  const [outputs, setOutputs] = useState<OutputRec[]>([]);
  const [baseOutputId, setBaseOutputId] = useState<string | null>(null);
  const [focusId, setFocusId] = useState<string | null>(null);
  const [command, setCommand] = useState<ChatCommand | null>(null);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [stage, setStage] = useState<Stage>("setup");
  const [pane, setPane] = useState<Pane>("chat");
  const [llmOptions, setLlmOptions] = useState<LlmOptions | null>(null);
  const [llm, setLlm] = useState<LlmChoice>("api");

  // Which models can answer (the picker only appears when a local model is set up). Asked again
  // whenever the picker is used, so starting Ollama later is noticed without a reload.
  const refreshLlmOptions = useCallback(() => {
    getLlmOptions()
      .then((options) => {
        setLlmOptions(options);
        setLlm(resolveChoice(loadChoice(), options));
      })
      .catch(() => setLlmOptions(null));
  }, [getLlmOptions]);
  useEffect(() => {
    if (ready && stage === "tailor") refreshLlmOptions();
  }, [ready, stage, refreshLlmOptions]);

  useEffect(() => {
    if (!ready) return;
    getSession(id)
      .then(setSession)
      .catch((e: Error) => setError(e.message));
    listOutputs(id)
      .then(setOutputs)
      .catch(() => setOutputs([]));
  }, [ready, id, getSession, listOutputs]);

  // The stage lives in the address (#tailor), so the browser's back button and the sidebar work.
  // Opening a session from the list has no hash, so it always starts on the setup stage.
  useEffect(() => {
    const apply = () => {
      setStage(window.location.hash === "#tailor" ? "tailor" : "setup");
      window.scrollTo(0, 0);
    };
    apply();
    window.addEventListener("hashchange", apply);
    return () => window.removeEventListener("hashchange", apply);
  }, []);

  const go = (next: Stage) => {
    window.location.hash = next;
  };

  const onOutput = useCallback(
    (outputId: string) => {
      setFocusId(outputId);
      setPane("resume");
      listOutputs(id)
        .then((list) => {
          setOutputs(list);
          const version = list.find((o) => o.id === outputId)?.version;
          toast.show(version ? `Resume version ${version} is ready` : "Resume is ready");
        })
        .catch(() => {});
    },
    [id, toast, listOutputs],
  );

  const run = useCallback((text: string) => {
    setPane("chat");
    setCommand({ id: Date.now(), text });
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
  const hasBase = files.some((f) => f.kind === "base" && f.status === "ready");
  const processing = files.some((f) => f.status === "pending");
  const reason = !hasJd
    ? "Save the job description first."
    : readyFiles === 0
      ? "Upload your resume or some project files and wait until they show Ready."
      : processing
        ? "Your files are still being read. This takes a moment."
        : null;
  const canStart = reason === null;

  function start() {
    if (!canStart) return;
    // A first visit starts the conversation by asking for the resume; later visits just open it.
    if (outputs.length === 0) setCommand({ id: Date.now(), text: BUILD_PROMPT });
    go("tailor");
  }

  return (
    <AppShell sections={SECTIONS} activeSection={stage} wide={stage === "tailor"}>
      {stage === "setup" ? (
        <>
          <header>
            <div className="head-row">
              <div className="logo-sq">{initials(session.name)}</div>
              <div>
                <div className="head-name">Resume session</div>
                <div className="head-sub">Set up, then tailor</div>
              </div>
            </div>
            <h1>{session.name}</h1>
            <p className="meta">
              Created {timeAgo(session.created_at)} · add the job description, your current resume and
              your project files.
            </p>
          </header>

          <section className="block first">
            <h2>Job description</h2>
            <JdPanel session={session} onSaved={setSession} />
          </section>

          <section className="block">
            <h2>Your current resume</h2>
            <BaseResumePanel sessionId={session.id} files={files} onChanged={refreshFiles} />
          </section>

          <section className="block">
            <h2>Project files and context</h2>
            <FilesPanel sessionId={session.id} files={files} onChanged={refreshFiles} />
          </section>

          <section className="block start-block">
            <ul className="ready-list" aria-label="What is ready">
              <li className={hasJd ? "done" : ""}>
                {hasJd ? <IconCheckCircle size={16} /> : <span className="dot" />} Job description
              </li>
              <li className={hasBase ? "done" : ""}>
                {hasBase ? <IconCheckCircle size={16} /> : <span className="dot" />} Current resume
                {!hasBase && <span className="opt"> (recommended)</span>}
              </li>
              <li className={readyFiles > 0 ? "done" : ""}>
                {readyFiles > 0 ? <IconCheckCircle size={16} /> : <span className="dot" />}{" "}
                {readyFiles} {readyFiles === 1 ? "file" : "files"} ready
              </li>
            </ul>
            <button className="btn primary big" onClick={start} disabled={!canStart || !filesLoaded}>
              {outputs.length > 0 ? "Open tailor workspace" : "Start tailoring"}
              <IconArrowRight size={18} />
            </button>
            {reason && <p className="hint">{reason}</p>}
            {canStart && !hasBase && (
              <p className="hint">
                No current resume uploaded: the new one will be built from your project files in the
                default style.
              </p>
            )}
          </section>
        </>
      ) : (
        <>
          <div className="pane-tabs" role="tablist" aria-label="Workspace">
            {(["chat", "resume"] as Pane[]).map((p) => (
              <button
                key={p}
                role="tab"
                aria-selected={pane === p}
                className={`tab ${pane === p ? "active" : ""}`}
                onClick={() => setPane(p)}
              >
                {p === "chat" ? "Chat" : "Resume"}
              </button>
            ))}
          </div>
          <div className="tailor-grid">
            <div className={`tailor-left ${pane === "resume" ? "pane-hidden" : ""}`}>
              <div className="tl-head">
                <button className="back-link" onClick={() => go("setup")} disabled={busy}>
                  <IconArrowLeft size={16} /> Edit files and job description
                </button>
                <h1 className="tl-title">{session.name}</h1>
                <div className="actions">
                  {ACTIONS.map((a) => (
                    <button key={a.label} className="btn" disabled={busy} onClick={() => run(a.prompt)}>
                      {a.label}
                    </button>
                  ))}
                  {llmOptions && (
                    <ModelPicker
                      options={llmOptions.options}
                      value={llm}
                      disabled={busy}
                      onOpen={refreshLlmOptions}
                      onChange={(choice) => {
                        setLlm(choice);
                        saveChoice(choice);
                      }}
                    />
                  )}
                </div>
              </div>
              <ChatPanel
                sessionId={session.id}
                baseOutputId={baseOutputId ?? outputs[0]?.id}
                command={command}
                onOutput={onOutput}
                onBusyChange={setBusy}
                onProgress={setProgress}
                llm={llmOptions ? llm : undefined}
              />
            </div>
            <aside className={`tailor-right ${pane === "chat" ? "pane-hidden" : ""}`}>
              <ResumePanel outputs={outputs} focusId={focusId} progress={progress} hasUploadedResume={hasBase} onSelectionChange={setBaseOutputId} onRestore={() => run("Restore my complete resume for this job, using my uploaded original if there is no complete saved version.")} />
            </aside>
          </div>
        </>
      )}
    </AppShell>
  );
}
