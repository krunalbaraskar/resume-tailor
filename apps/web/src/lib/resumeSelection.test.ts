import assert from "node:assert/strict";
import test from "node:test";

import { resolveResumeSelection } from "./resumeSelection.ts";

const versions = [{ id: "v12", usable: false }, { id: "v11", usable: false }, { id: "v10", usable: true }, { id: "v6", usable: true }];

test("a newer incomplete version cannot replace the last complete editing base", () => {
  assert.equal(resolveResumeSelection(versions, null, null), "v10");
  assert.equal(resolveResumeSelection(versions, "v12", "v11"), "v10");
});

test("a deliberately selected older complete version is retained", () => {
  assert.equal(resolveResumeSelection(versions, null, "v6"), "v6");
});

test("a restored complete version takes focus", () => {
  assert.equal(resolveResumeSelection([{ id: "v13", usable: true }, ...versions], "v13", "v12"), "v13");
});

test("empty and exclusively incomplete histories remain viewable", () => {
  assert.equal(resolveResumeSelection([], null, null), null);
  assert.equal(resolveResumeSelection([{ id: "v1", usable: false }], null, null), "v1");
});
