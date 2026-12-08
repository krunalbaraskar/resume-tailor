"use client";

import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";

import type { ChatEvent, LlmChoice, Source } from "@/lib/api";
import { useApi } from "@/lib/useAuth";
import { mergeHistory } from "@/lib/chatHistory";

import { IconArrowUp } from "./icons";
import Markdown from "./Markdown";
import type { Progress } from "./ResumePanel";

type ChatMsg = {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  model?: string; // which model answered, e.g. "Local · qwen2.5:7b-instruct"
  stage?: string; // what the server is doing right now (while pending)
  pending?: boolean;
  failed?: boolean;
};

/** A message the page asks the chat to send (from the action buttons). `id` makes repeats distinct. */
export type ChatCommand = { id: number; text: string };

const STAGES: Record<string, string> = {
  guard: "Checking your request…",
  route: "Choosing the task…",
  retrieve: "Searching your files…",
  read_sources: "Reading your project notes…",
  edit: "Applying your edit to this version…",
  generate: "Writing…",
  rewrite: "Rewording bullets for this job (each one is checked)…",
  verify: "Checking every fact against your files…",
  compile: "Building the PDF…",
  fit: "Fitting it to the page limit…",
};

let localId = 0;
const nextId = () => `local-${++localId}`;

export default function ChatPanel({
  sessionId,
  command,
  onOutput,
  onBusyChange,
  onProgress,
  llm,
  baseOutputId,
}: {
  sessionId: string;
  command: ChatCommand | null;
  onOutput: (outputId: string) => void;
  onBusyChange?: (busy: boolean) => void;
  onProgress?: (progress: Progress | null) => void;
  baseOutputId?: string;
  llm?: LlmChoice; // the model the person picked (auto, api or local)
}) {
  const { listMessages, streamChat } = useApi();
  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [historyLoaded, setHistoryLoaded] = useState(false);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const messagesBox = useRef<HTMLDivElement>(null);
  const abort = useRef<AbortController | null>(null);
  const handledCommand = useRef<number | null>(null);

  useEffect(() => {
    let stale = false; // set when this effect run is thrown away (dev double-run, new session)
    listMessages(sessionId)
      .then((rows) => {
        if (stale) return;
        // History goes before anything already on screen, and a message is never added twice.
        setMessages((prev) =>
          mergeHistory(
            prev,
            rows.map((m): ChatMsg => ({ id: m.id, role: m.role, content: m.content })),
          ),
        );
      })
      .catch(() => {})
      .finally(() => {
        if (!stale) setHistoryLoaded(true);
      });
    return () => {
      stale = true;
      abort.current?.abort(); // leaving the page cancels any answer in flight
    };
  }, [sessionId, listMessages]);

  useEffect(() => {
    // Scroll inside the message box only (not the whole page).
    const box = messagesBox.current;
    if (box) box.scrollTop = box.scrollHeight;
  }, [messages]);

  useEffect(() => {
    onBusyChange?.(busy);
  }, [busy, onBusyChange]);

  function patch(id: string, change: (m: ChatMsg) => ChatMsg) {
    setMessages((prev) => prev.map((m) => (m.id === id ? change(m) : m)));
  }

  async function send(content: string) {
    const question = content.trim();
    if (!question || busy) return;
    const replyId = nextId();
    setMessages((prev) => [
      ...prev,
      { id: nextId(), role: "user", content: question },
      { id: replyId, role: "assistant", content: "", pending: true },
    ]);
    setText("");
    setBusy(true);
    abort.current = new AbortController();
    let task: string | null = null;

    const onEvent = (e: ChatEvent) => {
      if (e.event === "status") {
        if (e.data.task_type) task = e.data.task_type;
        const label = STAGES[e.data.stage];
        if (label) {
          patch(replyId, (m) => ({ ...m, stage: label }));
          onProgress?.({ task, label });
        }
      } else if (e.event === "model") {
        patch(replyId, (m) => ({ ...m, model: e.data.label }));
      } else if (e.event === "sources") {
        patch(replyId, (m) => ({ ...m, sources: e.data.sources }));
      } else if (e.event === "token") {
        patch(replyId, (m) => ({ ...m, content: m.content + e.data.text }));
      } else if (e.event === "output") {
        onOutput(e.data.output_id);
      } else if (e.event === "error") {
        patch(replyId, (m) => ({ ...m, content: e.data.message, failed: true, pending: false }));
      } else if (e.event === "done") {
        patch(replyId, (m) => ({ ...m, pending: false }));
      }
    };

    try {
      await streamChat(sessionId, question, onEvent, abort.current.signal, llm, baseOutputId);
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        patch(replyId, (m) => ({
          ...m,
          content: err instanceof Error ? err.message : "Something went wrong.",
          failed: true,
        }));
      }
    } finally {
      patch(replyId, (m) => ({ ...m, pending: false }));
      onProgress?.(null);
      setBusy(false);
    }
  }

  // The page's action buttons ("Build resume", ...) arrive as commands. They wait for the
  // history to load, so the earlier messages and the new ones can never overwrite each other.
  useEffect(() => {
    if (command && historyLoaded && handledCommand.current !== command.id) {
      handledCommand.current = command.id;
      void send(command.text);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [command, historyLoaded]);

  /** Send the same question again. The failed reply and the message it answered were never saved,
   *  so both are removed from the screen first and the question goes out fresh. */
  function retry(replyId: string) {
    if (busy) return;
    const at = messages.findIndex((m) => m.id === replyId);
    const asked = at > 0 ? messages[at - 1] : null;
    if (!asked || asked.role !== "user") return;
    setMessages((prev) => prev.filter((m) => m.id !== replyId && m.id !== asked.id));
    void send(asked.content);
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void send(text);
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void send(text);
    }
  }

  return (
    <div className="chat">
      <div className="messages" ref={messagesBox} aria-live="polite">
        {messages.length === 0 && historyLoaded && (
          <p className="empty">
            Ask for your resume, your skill gaps or interview prep, or ask about your own experience,
            for example “Which of my projects used FastAPI?”.
          </p>
        )}
        {messages.map((m) => (
          <div key={m.id} className={`bubble ${m.role} ${m.failed ? "failed" : ""}`}>
            {m.pending && !m.content && <span className="stage">{m.stage ?? "Thinking…"}</span>}
            {m.content &&
              (m.role === "assistant" && !m.failed ? (
                <Markdown text={m.content} />
              ) : (
                <div className="text">{m.content}</div>
              ))}
            {m.pending && m.content && <span className="cursor" aria-hidden="true" />}
            {m.model && !m.pending && !m.failed && <div className="model-tag">{m.model}</div>}
            {m.failed && !m.pending && (
              <button className="btn retry" onClick={() => retry(m.id)} disabled={busy}>
                Try again
              </button>
            )}
            {m.sources && m.sources.length > 0 && !m.pending && !m.failed && (
              <details className="sources">
                <summary>{m.sources.length} sources used</summary>
                <ul>
                  {m.sources.map((s) => (
                    <li key={s.label}>
                      <b>{s.label}</b> {s.filename}
                      {s.section ? ` · ${s.section}` : ""}
                      {s.page ? ` · p.${s.page}` : ""}
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        ))}
      </div>

      <form onSubmit={onSubmit} className="composer">
        <label htmlFor="message" className="sr-only">Message</label>
        <textarea
          id="message"
          rows={2}
          placeholder="Ask about your experience…  (Enter to send, Shift+Enter for a new line)"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKeyDown}
          disabled={busy}
        />
        <button className="send" type="submit" disabled={busy || !text.trim()} aria-label="Send">
          <IconArrowUp size={18} />
        </button>
      </form>
    </div>
  );
}
