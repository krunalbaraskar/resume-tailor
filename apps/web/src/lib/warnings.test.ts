import assert from "node:assert/strict";
import { test } from "node:test";

import { parseWarnings } from "./warnings.ts";

test("removed skills and technologies become chips, once each", () => {
  const { removed, notes } = parseWarnings([
    "Removed skill 'Java': not found in your files.",
    "Removed skill 'C++': not found in your files.",
    "Removed technology 'Kubernetes' from 'DocPilot': not in your files.",
    "Removed skill 'Java': not found in your files.",
  ]);
  assert.deepEqual(removed, ["Java", "C++", "Kubernetes"]);
  assert.deepEqual(notes, []);
});

test("everything else stays a note", () => {
  const input = [
    "Removed skill 'React JS': not found in your files.",
    "Check '10,000' in a bullet under 'DocPilot': not found in your files.",
    "Removed link 'https://x.example/a' for 'DocPilot': not found in your files.",
    "Removed phone '+1 000': not found in your files.",
    "No PDF: this API copy has no LaTeX engine installed, so only the .tex was saved.",
  ];
  const { removed, notes } = parseWarnings(input);
  assert.deepEqual(removed, ["React JS"]);
  assert.deepEqual(notes, input.slice(1));
});

test("no warnings gives empty groups", () => {
  assert.deepEqual(parseWarnings([]), { removed: [], notes: [] });
});

test("skill names with quotes or punctuation are kept whole", () => {
  const { removed } = parseWarnings(["Removed skill 'Data Structures & Algorithms': not found in your files."]);
  assert.deepEqual(removed, ["Data Structures & Algorithms"]);
});
