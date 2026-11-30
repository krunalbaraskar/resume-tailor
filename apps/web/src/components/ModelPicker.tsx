"use client";

import type { LlmChoice, LlmOption } from "@/lib/api";

/** "Model: Auto / API / Local". Shown only when there is a real choice (a local model is set up).
 *  It sits in the action row beside the buttons, so it stays as compact as a button: an
 *  option's explanation (and why it is unavailable) is a tooltip, not visible text that
 *  would widen the select and push it onto its own line. */
export default function ModelPicker({
  options,
  value,
  onChange,
  onOpen,
  disabled,
}: {
  options: LlmOption[];
  value: LlmChoice;
  onChange: (choice: LlmChoice) => void;
  onOpen?: () => void; // re-check what is available when the picker is used
  disabled?: boolean;
}) {
  if (options.length < 2) return null;
  const current = options.find((o) => o.id === value);
  return (
    <div className="model-picker" title={current?.detail}>
      <label htmlFor="llm-choice">Model</label>
      <select
        id="llm-choice"
        value={value}
        disabled={disabled}
        onFocus={onOpen}
        onChange={(e) => onChange(e.target.value as LlmChoice)}
        aria-describedby={current ? "llm-choice-detail" : undefined}
      >
        {options.map((o) => (
          <option key={o.id} value={o.id} disabled={!o.available} title={o.detail}>
            {o.label}
            {o.available ? "" : " (unavailable)"}
          </option>
        ))}
      </select>
      {current && <span id="llm-choice-detail" className="sr-only">{current.detail}</span>}
    </div>
  );
}
