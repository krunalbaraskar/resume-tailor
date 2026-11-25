"use client";

import { useState } from "react";

import { parseWarnings } from "@/lib/warnings";

import { IconAlert, IconChevronDown, IconChevronUp } from "./icons";

/** One slim horizontal bar for everything the fact check removed or wants double-checked.
 *  Skills that aren't in the user's files are chips you can scroll sideways; any other notes
 *  open from a small button. Nothing here takes more than one line until you ask for it. */
export default function ReviewBar({ warnings }: { warnings: string[] }) {
  const { removed, notes } = parseWarnings(warnings);
  const [open, setOpen] = useState(false);
  if (removed.length === 0 && notes.length === 0) return null;

  return (
    <div className="review">
      <div className="review-bar">
        <IconAlert size={16} />
        <span className="review-label">
          {removed.length > 0 ? `${removed.length} removed · not in your files` : "Review notes"}
        </span>
        {removed.length > 0 && (
          <div
            className="review-chips"
            role="list"
            tabIndex={0}
            aria-label="Skills removed because they are not in your files"
          >
            {removed.map((skill) => (
              <span key={skill} role="listitem" className="rchip">
                {skill}
              </span>
            ))}
          </div>
        )}
        {notes.length > 0 && (
          <button
            className="review-more"
            aria-expanded={open}
            onClick={() => setOpen((o) => !o)}
          >
            {notes.length} {notes.length === 1 ? "note" : "notes"}
            {open ? <IconChevronUp size={14} /> : <IconChevronDown size={14} />}
          </button>
        )}
      </div>
      {open && (
        <ul className="review-notes">
          {notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
