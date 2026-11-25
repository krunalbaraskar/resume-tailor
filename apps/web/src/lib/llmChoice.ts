/** Which model the person has chosen, checked against what is actually available. */

import type { LlmChoice, LlmOptions } from "./api";

const STORAGE_KEY = "resumepilot_llm_choice";

/** The remembered choice if it can still be used; otherwise the server's default; otherwise the
 *  first usable option. (A remembered "Local" is dropped if Ollama is no longer running.) */
export function resolveChoice(saved: string | null, options: LlmOptions): LlmChoice {
  const usable = options.options.filter((o) => o.available);
  const remembered = usable.find((o) => o.id === saved);
  if (remembered) return remembered.id;
  const server = usable.find((o) => o.id === options.default);
  if (server) return server.id;
  return (usable[0] ?? options.options[0])?.id ?? "api";
}

export function loadChoice(): string | null {
  try {
    return window.localStorage.getItem(STORAGE_KEY);
  } catch {
    return null; // storage unavailable: the default is used
  }
}

export function saveChoice(choice: LlmChoice): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, choice);
  } catch {
    /* not remembered, which is fine */
  }
}
