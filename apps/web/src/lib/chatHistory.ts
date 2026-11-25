/** Putting saved chat history on screen without ever showing a message twice.
 *
 * In development React runs effects twice on purpose, so the history can arrive twice; a
 * message may also already be on screen. A message's `id` decides: one is never added again. */

export function mergeHistory<T extends { id: string }>(onScreen: T[], saved: T[]): T[] {
  const known = new Set(onScreen.map((m) => m.id));
  const fresh: T[] = [];
  for (const message of saved) {
    if (known.has(message.id)) continue;
    known.add(message.id); // also guards against a duplicate inside `saved` itself
    fresh.push(message);
  }
  return [...fresh, ...onScreen]; // history goes before anything already shown
}
