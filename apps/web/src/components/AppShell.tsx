"use client";

import { SignOutButton, useClerk, UserButton, useReverification } from "@clerk/nextjs";
import { isReverificationCancelledError } from "@clerk/nextjs/errors";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { ReactNode, useEffect, useState } from "react";

import { deleteAccount } from "@/app/account-actions";
import { useApi, useRequireAuth } from "@/lib/useAuth";

import { IconLogout, IconSessions, IconTrash, IconUser } from "./icons";
import { useToast } from "./Toast";

export type SectionLink = { id: string; label: string; icon: ReactNode };

/** The frame around every signed-in screen: left sidebar, thin top bar, centred content.
 *  `sections` adds a second sidebar group that jumps to parts of the current page. */
export default function AppShell({
  children,
  sections = [],
  activeSection,
  wide = false,
}: {
  children: ReactNode;
  sections?: SectionLink[];
  activeSection?: string;
  wide?: boolean; // true: use the whole content area (the tailor workspace) instead of one column
}) {
  const ready = useRequireAuth();
  const { signOut } = useClerk();
  const verifyAndDelete = useReverification(deleteAccount);
  const pathname = usePathname();
  const router = useRouter();
  const { getProfile } = useApi();
  const toast = useToast();
  const [deleting, setDeleting] = useState(false);

  // Someone who signed up without finishing their profile (or before profiles existed) is sent
  // to it first: every resume's header and education come from there.
  useEffect(() => {
    if (!ready || pathname === "/profile") return;
    let cancelled = false;
    getProfile()
      .then((profile) => {
        if (!cancelled && profile === null) router.replace("/profile?welcome=1");
      })
      .catch(() => {
        /* the page itself reports API problems */
      });
    return () => {
      cancelled = true;
    };
  }, [ready, pathname, getProfile, router]);

  async function removeAccount() {
    if (deleting || !window.confirm("Delete your account and all your sessions, resume versions, and uploads?")) return;
    setDeleting(true);
    try {
      const result = await verifyAndDelete();
      if (result && "deleted" in result) {
        await signOut({ redirectUrl: "/sign-in" });
      } else if (result && "error" in result && typeof result.error === "string") {
        toast.show(result.error);
      }
    } catch (error) {
      if (!isReverificationCancelledError(error)) toast.show("Could not complete account deletion.");
    } finally {
      setDeleting(false);
    }
  }

  if (!ready) return <p className="center-note">Loading…</p>;

  return (
    <div className="shell">
      <aside className="sidebar">
        <Link href="/dashboard" className="logo-mark" aria-label="Resume Tailor home">
          R
        </Link>
        <nav className="nav" aria-label="Main">
          <Link
            href="/dashboard"
            className={`nav-item ${pathname === "/dashboard" ? "active" : ""}`}
            aria-current={pathname === "/dashboard" ? "page" : undefined}
          >
            <IconSessions />
            Sessions
          </Link>
          <Link
            href="/profile"
            className={`nav-item ${pathname === "/profile" ? "active" : ""}`}
            aria-current={pathname === "/profile" ? "page" : undefined}
          >
            <IconUser />
            Profile
          </Link>
        </nav>

        {sections.length > 0 && (
          <>
            <hr className="nav-divider" />
            <nav className="nav" aria-label="On this page">
              {sections.map((s) => (
                <a
                  key={s.id}
                  href={`#${s.id}`}
                  className={`nav-item ${activeSection === s.id ? "active" : ""}`}
                  aria-current={activeSection === s.id ? "location" : undefined}
                >
                  {s.icon}
                  {s.label}
                </a>
              ))}
            </nav>
          </>
        )}

        <div className="sidebar-foot">
          <SignOutButton>
            <button className="btn outline-wide" type="button">
              <IconLogout size={16} />
              Log out
            </button>
          </SignOutButton>
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <UserButton>
            <UserButton.MenuItems>
              <UserButton.Action label="manageAccount" />
              <UserButton.Action label="Delete account" labelIcon={<IconTrash />} onClick={removeAccount} />
              <UserButton.Action label="signOut" />
            </UserButton.MenuItems>
          </UserButton>
        </header>
        <div className={wide ? "page-wide" : "page-col"}>{children}</div>
      </div>
    </div>
  );
}
