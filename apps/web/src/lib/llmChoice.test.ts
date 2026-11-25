import assert from "node:assert/strict";
import { test } from "node:test";

import type { LlmOptions } from "./api.ts";
import { resolveChoice } from "./llmChoice.ts";

const three = (local: boolean, def: "auto" | "api" | "local" = "auto"): LlmOptions => ({
  default: def,
  options: [
    { id: "auto", label: "Auto", detail: "", available: true },
    { id: "api", label: "API", detail: "", available: true },
    { id: "local", label: "Local", detail: "", available: local },
  ],
});

test("a remembered choice is kept when it can still be used", () => {
  assert.equal(resolveChoice("local", three(true)), "local");
  assert.equal(resolveChoice("api", three(true)), "api");
});

test("a remembered choice that is no longer available falls back to the default", () => {
  assert.equal(resolveChoice("local", three(false)), "auto"); // Ollama was stopped
});

test("an unknown or missing choice uses the server's default", () => {
  assert.equal(resolveChoice(null, three(true, "api")), "api");
  assert.equal(resolveChoice("something-old", three(true)), "auto");
});

test("with only the API available, that is the choice", () => {
  const only: LlmOptions = { default: "api", options: [{ id: "api", label: "API", detail: "", available: true }] };
  assert.equal(resolveChoice("local", only), "api");
});

test("nothing usable at all still returns something sensible", () => {
  const none: LlmOptions = { default: "local", options: [{ id: "local", label: "Local", detail: "", available: false }] };
  assert.equal(resolveChoice(null, none), "local");
});
