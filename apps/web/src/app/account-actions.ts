"use server";

import { auth, reverificationError } from "@clerk/nextjs/server";

export async function deleteAccount() {
  const session = await auth();
  if (!session.isAuthenticated) return { error: "Sign in to continue." };
  if (!session.has({ reverification: "strict" })) return reverificationError("strict");

  try {
    const token = await session.getToken();
    if (!token) return { error: "Sign in to continue." };
    const api = process.env.API_INTERNAL_URL ?? "http://localhost:8000";
    const response = await fetch(`${api}/auth/me`, {
      method: "DELETE",
      headers: { Authorization: `Bearer ${token}` },
    });
    if (response.ok) return { deleted: true };
    if (response.status === 403) return reverificationError("strict");
  } catch {
    return { error: "Could not reach Resume Tailor. Try again." };
  }
  return { error: "Could not delete your account. Try again." };
}
