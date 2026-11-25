"use client";

import type { LlmChoice, LlmOption } from "@/lib/api";

/** "Model: Auto / API / Local". Shown only when there is a real choice (a local model is set up).
 *  An option that can't be used right now is greyed out and says why. */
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
    <div className="model-picker">
      <label htmlFor="llm-choice">Model</label>
      <select
        id="llm-choice"
        value={value}
        disabled={disabled}
        onFocus={onOpen}
        onChange={(e) => onChange(e.target.value as LlmChoice)}
      >
        {options.map((o) => (
          <option key={o.id} value={o.id} disabled={!o.available} title={o.detail}>
            {o.label}
            {o.available ? "" : ` (unavailable: ${o.detail})`}
          </option>
        ))}
      </select>
      {current && <span className="model-hint" title={current.detail}>{current.detail}</span>}
    </div>
  );
}
