"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { ReactNode, useEffect, useRef, useState } from "react";

import { me } from "@/lib/api";
import { useLogout, useRequireAuth } from "@/lib/useAuth";

import DeleteAccountDialog from "./DeleteAccountDialog";
import { IconLogout, IconSessions } from "./icons";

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
  const logout = useLogout();
  const pathname = usePathname();
  const [email, setEmail] = useState<string | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const menu = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!ready) return;
    me()
      .then((u) => setEmail(u.email))
      .catch(() => setEmail(null));
  }, [ready]);

  useEffect(() => {
    if (!menuOpen) return;
    const close = (e: MouseEvent) => {
      if (menu.current && !menu.current.contains(e.target as Node)) setMenuOpen(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [menuOpen]);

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
          <button className="btn outline-wide" onClick={logout}>
            <IconLogout size={16} />
            Log out
          </button>
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <div className="avatar-wrap" ref={menu}>
            <button
              className="avatar"
              onClick={() => setMenuOpen((o) => !o)}
              aria-label="Account menu"
              aria-expanded={menuOpen}
            >
              {(email ?? "?")[0].toUpperCase()}
            </button>
            {menuOpen && (
              <div className="menu" role="menu">
                <p className="menu-email">{email ?? "Signed in"}</p>
                <button className="menu-item" role="menuitem" onClick={logout}>
                  Log out
                </button>
                <button
                  className="menu-item danger"
                  role="menuitem"
                  onClick={() => {
                    setMenuOpen(false);
                    setDeleting(true);
                  }}
                >
                  Delete account
                </button>
              </div>
            )}
          </div>
          <DeleteAccountDialog open={deleting} onClose={() => setDeleting(false)} />
        </header>
        <div className={wide ? "page-wide" : "page-col"}>{children}</div>
      </div>
    </div>
  );
}
