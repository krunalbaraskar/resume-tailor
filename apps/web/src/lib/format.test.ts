import assert from "node:assert/strict";
import { test } from "node:test";

import { formatSize, initials, timeAgo } from "./format.ts";

const NOW = new Date("2026-11-09T12:00:00Z").getTime();
const ago = (seconds: number) => new Date(NOW - seconds * 1000).toISOString();

test("timeAgo picks a sensible unit and pluralises", () => {
  assert.equal(timeAgo(ago(20), NOW), "just now");
  assert.equal(timeAgo(ago(60), NOW), "1 minute ago");
  assert.equal(timeAgo(ago(5 * 60), NOW), "5 minutes ago");
  assert.equal(timeAgo(ago(3 * 3600), NOW), "3 hours ago");
  assert.equal(timeAgo(ago(26 * 3600), NOW), "1 day ago");
  assert.equal(timeAgo(ago(14 * 86400), NOW), "2 weeks ago");
  assert.equal(timeAgo(ago(60 * 86400), NOW), "2 months ago");
  assert.equal(timeAgo(ago(800 * 86400), NOW), "2 years ago");
});

test("formatSize and initials", () => {
  assert.equal(formatSize(500), "500 B");
  assert.equal(formatSize(6049), "6 KB");
  assert.equal(formatSize(5 * 1024 * 1024), "5.0 MB");
  assert.equal(initials("Backend Engineer at Acme"), "BE");
  assert.equal(initials("  "), "?");
});
