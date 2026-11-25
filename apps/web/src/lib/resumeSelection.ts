type Version = { id: string; usable?: boolean };

/** Incomplete saved versions remain viewable, but never become the automatic editing base. */
export function resolveResumeSelection(
  outputs: Version[],
  focusId: string | null,
  currentId: string | null,
): string | null {
  const usable = (id: string | null) => outputs.some((output) => output.id === id && output.usable !== false);
  if (focusId && usable(focusId)) return focusId;
  if (currentId && usable(currentId)) return currentId;
  return outputs.find((output) => output.usable !== false)?.id ?? outputs[0]?.id ?? null;
}
