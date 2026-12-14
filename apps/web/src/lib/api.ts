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

/** One school on the profile. Only the institution is required. */
export type ProfileEducation = {
  institution: string;
  location: string;
  degree: string;
  grade: string; // "CPI: 8.53", "85.8%"
  dates: string; // "Aug 2023 – May 2027"
};

/** Filled in once after sign-up; every resume's header and Education section come from it. */
export type Profile = {
  name: string;
  email: string;
  phone: string;
  linkedin: string;
  github: string;
  education: ProfileEducation[];
};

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
    if (Array.isArray(body.detail) && body.detail[0]?.msg) {
      // Pydantic prefixes custom messages: "Value error, Enter your name" -> "Enter your name".
      return String(body.detail[0].msg).replace(/^Value error, /, "");
    }
  } catch {
    /* not JSON */
  }
  return `Request failed (${res.status})`;
}

const json = (body: unknown): RequestInit => ({
  body: JSON.stringify(body),
  headers: { "Content-Type": "application/json" },
});

export function createApi(getToken: () => Promise<string | null>) {
  async function send(path: string, init: RequestInit = {}): Promise<Response> {
    const token = await getToken();
    if (!token) throw new ApiError(401, "Sign in to continue.");
    const headers = new Headers(init.headers);
    headers.set("Authorization", `Bearer ${token}`);
    const res = await fetch(`${API_URL}${path}`, { ...init, headers });
    if (!res.ok) throw new ApiError(res.status, await errorMessage(res));
    return res;
  }

  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const res = await send(path, init);
    return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
  }

  return {
    /** null until the user has filled in their profile. */
    async getProfile(): Promise<Profile | null> {
      try {
        return await request<Profile>("/profile");
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) return null;
        throw e;
      }
    },
    saveProfile: (profile: Profile) => request<Profile>("/profile", { method: "PUT", ...json(profile) }),
    listSessions: () => request<Session[]>("/sessions"),
    getSession: (id: string) => request<Session>(`/sessions/${id}`),
    createSession: (name: string) => request<Session>("/sessions", { method: "POST", ...json({ name }) }),
    updateSession: (id: string, patch: { name?: string; jd_text?: string | null }) =>
      request<Session>(`/sessions/${id}`, { method: "PATCH", ...json(patch) }),
    deleteSession: (id: string) => request<void>(`/sessions/${id}`, { method: "DELETE" }),
    listFiles: (sessionId: string) => request<FileRec[]>(`/files?session_id=${sessionId}`),
    deleteFile: (id: string) => request<void>(`/files/${id}`, { method: "DELETE" }),
    uploadFile(sessionId: string, file: File, kind: "context" | "base" = "context") {
      const form = new FormData();
      form.append("session_id", sessionId);
      form.append("kind", kind);
      form.append("file", file);
      return request<FileRec>("/files", { method: "POST", body: form });
    },
    listMessages: (sessionId: string) => request<Message[]>(`/messages?session_id=${sessionId}`),
    async streamChat(
      sessionId: string,
      content: string,
      onEvent: (event: ChatEvent) => void,
      signal?: AbortSignal,
      llm?: LlmChoice,
      baseOutputId?: string,
    ): Promise<void> {
      const res = await send("/messages", {
        method: "POST",
        ...json({ session_id: sessionId, content, llm, base_output_id: baseOutputId }),
        signal,
      });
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
    },
    getLlmOptions: () => request<LlmOptions>("/llm/options"),
    listOutputs: (sessionId: string) => request<OutputRec[]>(`/outputs?session_id=${sessionId}`),
    async fetchOutputFile(id: string, kind: "pdf" | "tex"): Promise<Blob> {
      return (await send(`/outputs/${id}/${kind}`)).blob();
    },
  };
}
