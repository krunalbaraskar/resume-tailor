/** Everything the browser needs to talk to the Resume Tailor API. */

import { parseSse } from "./sse";

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

// --- types (mirror the API's response shapes) ------------------------------------------

export type Session = {
  id: string;
  name: string;
  jd_text: string | null;
  jd_title: string | null;
  created_at: string;
};

export type FileRec = {
  id: string;
  session_id: string;
  filename: string;
  file_type: string;
  kind: "context" | "base"; // base = the person's own resume (PDF or .tex) to build on
  status: "pending" | "ready" | "failed";
  size_bytes: number;
  error: string | null;
  created_at: string;
};

export type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  task_type: string | null;
  created_at: string;
};

export type OutputRec = {
  usable?: boolean;
  quality_issue?: string | null;
  id: string;
  session_id: string;
  version: number;
  has_pdf: boolean;
  warnings: string[];
  created_at: string;
};

export type Source = { label: string; filename: string; section: string | null; page: number | null };

/** Which model answers: auto = the API first, the local model if the API is out of quota. */
export type LlmChoice = "auto" | "api" | "local";
export type LlmOption = { id: LlmChoice; label: string; detail: string; available: boolean };
export type LlmOptions = { default: LlmChoice; options: LlmOption[] };

export type ChatEvent =
  | { event: "status"; data: { stage: string; task_type?: string } }
  | { event: "model"; data: { label: string } }
  | { event: "sources"; data: { sources: Source[] } }
  | { event: "token"; data: { text: string } }
  | { event: "output"; data: { output_id: string; version: number; has_pdf: boolean; warnings: string[] } }
  | { event: "done"; data: { message_id: string; task_type: string } }
  | { event: "error"; data: { message: string } };

// --- token storage -----------------------------------------------------------------------
// The JWT lives in localStorage: simple, survives refreshes. (Trade-off: any script running
// on this origin could read it, so this app must never render untrusted HTML.)

const TOKEN_KEY = "resumepilot_token";

export function getToken(): string | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setToken(token: string): void {
  try {
    window.localStorage.setItem(TOKEN_KEY, token);
  } catch {
    /* storage unavailable: the user will simply have to log in again */
  }
}

export function clearToken(): void {
  try {
    window.localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* nothing to clear */
  }
}

// --- requests ------------------------------------------------------------------------------

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

/** FastAPI errors are {detail: "text"} or, for validation, {detail: [{msg: "..."}]}. */
async function errorMessage(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail) && body.detail[0]?.msg) return String(body.detail[0].msg);
  } catch {
    /* not JSON */
  }
  return `Request failed (${res.status})`;
}

function authHeaders(): Record<string, string> {
  const token = getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function ensureOk(res: Response): Promise<Response> {
  if (res.ok) return res;
  if (res.status === 401 && getToken()) {
    // The token expired or was revoked: drop it and send the user to the login page.
    clearToken();
    if (typeof window !== "undefined") window.location.href = "/login";
  }
  throw new ApiError(res.status, await errorMessage(res));
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { ...authHeaders(), ...(init.headers as Record<string, string>) };
  const res = await ensureOk(await fetch(`${API_URL}${path}`, { ...init, headers }));
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}

const json = (body: unknown): RequestInit => ({
  body: JSON.stringify(body),
  headers: { "Content-Type": "application/json" },
});

// --- auth ------------------------------------------------------------------------------------

export async function register(email: string, password: string): Promise<void> {
  await request("/auth/register", { method: "POST", ...json({ email, password }) });
}

export async function login(email: string, password: string): Promise<void> {
  // The login route uses the OAuth2 form format: "username" carries the email.
  const body = new URLSearchParams({ username: email, password });
  const data = await request<{ access_token: string }>("/auth/login", { method: "POST", body });
  setToken(data.access_token);
}

export const me = () => request<{ id: string; email: string }>("/auth/me");

/** Permanently deletes the account, every session and every uploaded file (password re-checked). */
export async function deleteAccount(password: string): Promise<void> {
  await request<void>("/auth/me", { method: "DELETE", ...json({ password }) });
  clearToken();
}

// --- sessions ----------------------------------------------------------------------------------

export const listSessions = () => request<Session[]>("/sessions");
export const getSession = (id: string) => request<Session>(`/sessions/${id}`);
export const createSession = (name: string) =>
  request<Session>("/sessions", { method: "POST", ...json({ name }) });
export const updateSession = (id: string, patch: { name?: string; jd_text?: string | null }) =>
  request<Session>(`/sessions/${id}`, { method: "PATCH", ...json(patch) });
export const deleteSession = (id: string) => request<void>(`/sessions/${id}`, { method: "DELETE" });

// --- files ---------------------------------------------------------------------------------------

export const listFiles = (sessionId: string) => request<FileRec[]>(`/files?session_id=${sessionId}`);
export const deleteFile = (id: string) => request<void>(`/files/${id}`, { method: "DELETE" });
export function uploadFile(sessionId: string, file: File, kind: "context" | "base" = "context") {
  const form = new FormData(); // the browser sets the multipart Content-Type itself
  form.append("session_id", sessionId);
  form.append("kind", kind);
  form.append("file", file);
  return request<FileRec>("/files", { method: "POST", body: form });
}

// --- chat ------------------------------------------------------------------------------------------

export const listMessages = (sessionId: string) =>
  request<Message[]>(`/messages?session_id=${sessionId}`);

/** Sends a message and calls `onEvent` for every server-sent event as it arrives.
 *  (EventSource can't POST or send an Authorization header, so we read the stream by hand.) */
export async function streamChat(
  sessionId: string,
  content: string,
  onEvent: (event: ChatEvent) => void,
  signal?: AbortSignal,
  llm?: LlmChoice,
  baseOutputId?: string,
): Promise<void> {
  const res = await ensureOk(
    await fetch(`${API_URL}/messages`, {
      method: "POST",
      ...json({ session_id: sessionId, content, ...(llm ? { llm } : {}), ...(baseOutputId ? { base_output_id: baseOutputId } : {}) }),
      headers: { "Content-Type": "application/json", ...authHeaders() },
      signal,
    }),
  );
  if (!res.body) throw new Error("The server sent no stream.");
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    const parsed = parseSse(buffer + decoder.decode(value, { stream: true }));
    buffer = parsed.rest;
    for (const raw of parsed.events) onEvent(raw as unknown as ChatEvent);
  }
}

export const getLlmOptions = () => request<LlmOptions>("/llm/options");

// --- outputs -----------------------------------------------------------------------------------------

export const listOutputs = (sessionId: string) =>
  request<OutputRec[]>(`/outputs?session_id=${sessionId}`);

/** Downloads a generated file with the login token (a plain link can't send it). */
export async function fetchOutputFile(id: string, kind: "pdf" | "tex"): Promise<Blob> {
  const res = await ensureOk(await fetch(`${API_URL}/outputs/${id}/${kind}`, { headers: authHeaders() }));
  return res.blob();
}
