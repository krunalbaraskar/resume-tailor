import assert from "node:assert/strict";
import test from "node:test";

import type { Profile } from "./api.ts";
import { blankSchool, missingRequired, tidyProfile } from "./profile.ts";

const base: Profile = { name: "Ada", email: "ada@example.com", phone: "", linkedin: "", github: "", education: [] };

test("empty school rows are dropped and values are trimmed", () => {
  const tidy = tidyProfile({
    ...base,
    name: "  Ada   Example ",
    education: [blankSchool(), { ...blankSchool(), institution: " IIT  Patna ", grade: " CPI: 8.53 " }],
  });
  assert.equal(tidy.name, "Ada Example");
  assert.deepEqual(tidy.education, [{ ...blankSchool(), institution: "IIT Patna", grade: "CPI: 8.53" }]);
});

test("only name, email and each school's name are required", () => {
  assert.equal(missingRequired(base), null);
  assert.equal(missingRequired({ ...base, name: "" }), "Enter your name.");
  assert.equal(missingRequired({ ...base, email: "nope" }), "Enter a valid email address.");
  assert.match(missingRequired({ ...base, education: [{ ...blankSchool(), degree: "BSc" }] }) ?? "", /school 1/);
});
