import assert from "node:assert/strict";
import { test } from "node:test";

import { clerkProxyUrl } from "./clerkProxy.ts";

test("Clerk is proxied only when its issuer is this site's own /__clerk path", () => {
  assert.equal(clerkProxyUrl("https://resume.example.com/__clerk"), "https://resume.example.com/__clerk");
  for (const issuer of [undefined, "", "https://your-instance.clerk.accounts.dev", "http://localhost:3000/__clerk"]) {
    assert.equal(clerkProxyUrl(issuer), undefined);
  }
});
