import assert from "node:assert/strict";
import { test } from "node:test";

import { mergeHistory } from "./chatHistory.ts";

const m = (id: string) => ({ id, text: id });

test("history goes before what is already on screen", () => {
  assert.deepEqual(
    mergeHistory([m("local-1")], [m("a"), m("b")]).map((x) => x.id),
    ["a", "b", "local-1"],
  );
});

test("applying the same history twice (React development mode) adds nothing the second time", () => {
  const history = [m("a"), m("b"), m("c")];
  const once = mergeHistory([], history);
  const twice = mergeHistory(once, history);
  assert.deepEqual(twice.map((x) => x.id), ["a", "b", "c"]);
});

test("a message already shown is not added again, and ids stay unique", () => {
  const result = mergeHistory([m("b")], [m("a"), m("b"), m("a")]);
  assert.deepEqual(result.map((x) => x.id), ["a", "b"]);
  assert.equal(new Set(result.map((x) => x.id)).size, result.length);
});

test("an empty history leaves the screen unchanged", () => {
  const onScreen = [m("x")];
  assert.deepEqual(mergeHistory(onScreen, []), onScreen);
});
