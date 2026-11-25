import assert from "node:assert/strict";
import { test } from "node:test";

import { parseInline, parseMarkdown } from "./markdown.ts";

test("inline: bold, italic, code and citations", () => {
  assert.deepEqual(parseInline("Used **FastAPI** and `pgvector` [E1] *twice*"), [
    { t: "text", text: "Used " },
    { t: "bold", text: "FastAPI" },
    { t: "text", text: " and " },
    { t: "code", text: "pgvector" },
    { t: "text", text: " " },
    { t: "cite", text: "E1" },
    { t: "text", text: " " },
    { t: "italic", text: "twice" },
  ]);
  assert.deepEqual(parseInline("see [E1, E3]"), [
    { t: "text", text: "see " },
    { t: "cite", text: "E1,E3" },
  ]);
});

test("unfinished markers (mid-stream) stay as plain text", () => {
  assert.deepEqual(parseInline("Matched **skil"), [{ t: "text", text: "Matched **skil" }]);
  assert.deepEqual(parseInline("snake_case_name and 2 * 3"), [
    { t: "text", text: "snake_case_name and 2 * 3" },
  ]);
});

test("a gap analysis: bold labels become section titles with bullet lists", () => {
  const blocks = parseMarkdown(
    "**Matched skills**\n- Python [E1]\n- Docker\n\n**Hard gaps**\n- Kubernetes\n\n**How to frame it**\nLead with DocPilot.",
  );
  assert.deepEqual(
    blocks.map((b) => b.t),
    ["label", "ul", "label", "ul", "label", "p"],
  );
  const first = blocks[1];
  assert.ok(first.t === "ul" && first.items.length === 2);
});

test("headings, numbered lists, rules and bullet characters", () => {
  const blocks = parseMarkdown("### Topics\n1. Python\n2. SQL\n---\n• one\n• two");
  assert.deepEqual(
    blocks.map((b) => b.t),
    ["label", "ol", "ul"],
  );
  assert.deepEqual(blocks[0], { t: "label", inline: [{ t: "bold", text: "Topics" }] });
});

test("a wrapped list item continues the previous one", () => {
  const [list] = parseMarkdown("- a long item that\n  wraps here\n- next");
  assert.ok(list.t === "ul");
  assert.equal(list.items.length, 2);
  assert.equal(list.items[0].map((i) => i.text).join(""), "a long item that wraps here");
});

test("model text can never become HTML: tags stay literal text", () => {
  const [p] = parseMarkdown("<script>alert(1)</script> and <b>bold?</b>");
  assert.ok(p.t === "p");
  assert.equal(p.inline.map((i) => i.text).join(""), "<script>alert(1)</script> and <b>bold?</b>");
  assert.ok(p.inline.every((i) => i.t === "text"));
});

test("fenced code is kept verbatim", () => {
  assert.deepEqual(parseMarkdown("```\nint x = 1;\n```"), [{ t: "code", text: "int x = 1;" }]);
});
