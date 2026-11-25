import { Fragment } from "react";

import { parseMarkdown, type Inline } from "@/lib/markdown";

function renderInline(parts: Inline[]) {
  return parts.map((part, i) => {
    switch (part.t) {
      case "bold":
        return <strong key={i}>{part.text}</strong>;
      case "italic":
        return <em key={i}>{part.text}</em>;
      case "code":
        return <code key={i}>{part.text}</code>;
      case "cite":
        return (
          <span key={i} className="cite" title="Source from your files">
            {part.text}
          </span>
        );
      default:
        return <Fragment key={i}>{part.text}</Fragment>;
    }
  });
}

/** Shows an assistant reply as clean paragraphs, lists and bold labels. Built from React
 *  elements only (never raw HTML), so whatever the model writes is displayed as text. */
export default function Markdown({ text }: { text: string }) {
  return (
    <div className="md">
      {parseMarkdown(text).map((block, i) => {
        switch (block.t) {
          case "label":
            return <p key={i} className="md-label">{renderInline(block.inline)}</p>;
          case "ul":
            return (
              <ul key={i}>
                {block.items.map((item, j) => (
                  <li key={j}>{renderInline(item)}</li>
                ))}
              </ul>
            );
          case "ol":
            return (
              <ol key={i}>
                {block.items.map((item, j) => (
                  <li key={j}>{renderInline(item)}</li>
                ))}
              </ol>
            );
          case "code":
            return <pre key={i}>{block.text}</pre>;
          default:
            return <p key={i}>{renderInline(block.inline)}</p>;
        }
      })}
    </div>
  );
}
