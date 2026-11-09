import assert from "node:assert/strict";
import { test } from "node:test";

import { parseSse } from "./sse.ts";

test("parses complete events and keeps the unfinished tail", () => {
  const { events, rest } = parseSse(
    'event: status\ndata: {"stage":"guard"}\n\nevent: token\ndata: {"text":"Hel"}\n\nevent: tok',
  );
  assert.deepEqual(events, [
    { event: "status", data: { stage: "guard" } },
    { event: "token", data: { text: "Hel" } },
  ]);
  assert.equal(rest, "event: tok");
});

test("an event split across two network chunks is completed by the second", () => {
  const first = parseSse('event: token\ndata: {"te');
  assert.deepEqual(first.events, []);
  const second = parseSse(first.rest + 'xt":"lo"}\n\n');
  assert.deepEqual(second.events, [{ event: "token", data: { text: "lo" } }]);
  assert.equal(second.rest, "");
});

test("handles CRLF line endings and skips malformed data", () => {
  const { events } = parseSse(
    'event: token\r\ndata: {"text":"a"}\r\n\r\nevent: token\r\ndata: not json\r\n\r\n',
  );
  assert.deepEqual(events, [{ event: "token", data: { text: "a" } }]);
});
