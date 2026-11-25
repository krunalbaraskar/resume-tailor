/** Turns the server's "please review" notes into two groups for the compact review bar:
 *  - `removed`: skills and technologies dropped because they aren't in the user's files
 *  - `notes`: everything else (numbers to double-check, removed links, a missing PDF, ...)
 */

export type ReviewItems = { removed: string[]; notes: string[] };

const REMOVED_SKILL = /^Removed (?:skill|technology) '(.+?)'(?: from '.*?')?: not (?:found )?in your files\.?$/;

export function parseWarnings(warnings: string[]): ReviewItems {
  const removed: string[] = [];
  const notes: string[] = [];
  for (const warning of warnings) {
    const match = REMOVED_SKILL.exec(warning.trim());
    if (match) {
      if (!removed.includes(match[1])) removed.push(match[1]); // the same skill may appear twice
    } else {
      notes.push(warning);
    }
  }
  return { removed, notes };
}
