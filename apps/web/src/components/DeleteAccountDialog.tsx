"use client";

import { useRouter } from "next/navigation";
import { FormEvent, useEffect, useRef, useState } from "react";

import { ApiError, deleteAccount } from "@/lib/api";

/** Confirms account deletion with the password (a borrowed open laptop can't do it in one click).
 *  The server deletes every session, version and uploaded file, then the token stops working. */
export default function DeleteAccountDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const router = useRouter();
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const element = dialog.current;
    if (!element) return;
    if (open && !element.open) element.showModal();
    if (!open && element.open) element.close();
  }, [open]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await deleteAccount(password);
      router.replace("/login");
    } catch (err) {
      setError(
        err instanceof ApiError && err.status === 403
          ? "That password is incorrect."
          : err instanceof Error
            ? err.message
            : "Couldn't delete the account. Please try again.",
      );
      setBusy(false);
    }
  }

  return (
    <dialog
      ref={dialog}
      className="dialog"
      aria-labelledby="delete-account-title"
      onClose={() => {
        setPassword("");
        setError(null);
        onClose();
      }}
    >
      <form onSubmit={submit} className="stack">
        <h2 id="delete-account-title">Delete your account?</h2>
        <p className="meta">
          This permanently deletes all your sessions, resume versions and uploaded files. It can&apos;t be undone.
        </p>
        <label htmlFor="delete-account-password">Enter your password to confirm</label>
        <input
          id="delete-account-password"
          type="password"
          autoComplete="current-password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          required
          autoFocus
        />
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <div className="dialog-actions">
          <button type="button" className="btn" onClick={() => dialog.current?.close()} disabled={busy}>
            Cancel
          </button>
          <button type="submit" className="btn danger" disabled={busy || !password}>
            {busy ? "Deleting…" : "Delete account"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
