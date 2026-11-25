/** A tiny, safe formatter for the assistant's replies.
 *
 * It understands only what the prompts ask for: paragraphs, "- " or "1." lists, **bold** labels,
 * *italic*, `code` and [E1] citations. It returns plain data (no HTML), and the component turns
 * that into React elements, so text from the model can never inject markup.
 */

export type Inline = { t: "text" | "bold" | "italic" | "code" | "cite"; text: string };

export type Block =
  | { t: "p"; inline: Inline[] }
  | { t: "label"; inline: Inline[] } // a line that is only a bold title or a # heading
  | { t: "ul" | "ol"; items: Inline[][] }
  | { t: "code"; text: string };

const INLINE = /(\*\*[^*\n]+\*\*|__[^_\n]+__|`[^`\n]+`|\*[^\s*][^*\n]*\*|\[E\d+(?:\s*,\s*E\d+)*\])/g;

export function parseInline(source: string): Inline[] {
  const out: Inline[] = [];
  let last = 0;
  for (const match of source.matchAll(INLINE)) {
    const token = match[0];
    const at = match.index ?? 0;
    if (at > last) out.push({ t: "text", text: source.slice(last, at) });
    if (token.startsWith("**") || token.startsWith("__")) out.push({ t: "bold", text: token.slice(2, -2) });
    else if (token.startsWith("`")) out.push({ t: "code", text: token.slice(1, -1) });
    else if (token.startsWith("[")) out.push({ t: "cite", text: token.slice(1, -1).replace(/\s+/g, "") });
    else out.push({ t: "italic", text: token.slice(1, -1) });
    last = at + token.length;
  }
  if (last < source.length) out.push({ t: "text", text: source.slice(last) });
  return out;
}

const BULLET = /^\s*(?:[-*•–]|\d+[.)])\s+(.*)$/;
const NUMBERED = /^\s*\d+[.)]\s+/;
const HEADING = /^\s{0,3}#{1,6}\s+(.*)$/;
const RULE = /^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/;
const ONLY_BOLD = /^\s*(?:\*\*([^*]+)\*\*|__([^_]+)__)\s*:?\s*$/;

export function parseMarkdown(source: string): Block[] {
  const blocks: Block[] = [];
  const lines = source.replace(/\r\n/g, "\n").split("\n");
  let paragraph: string[] = [];
  let list: { t: "ul" | "ol"; items: string[] } | null = null;

  const flushParagraph = () => {
    if (paragraph.length) blocks.push({ t: "p", inline: parseInline(paragraph.join(" ").trim()) });
    paragraph = [];
  };
  const flushList = () => {
    if (list) blocks.push({ t: list.t, items: list.items.map(parseInline) });
    list = null;
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];

    if (line.trim().startsWith("```")) {
      flushParagraph();
      flushList();
      const body: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) body.push(lines[i++]);
      blocks.push({ t: "code", text: body.join("\n") });
      continue;
    }
    if (!line.trim() || RULE.test(line)) {
      flushParagraph();
      flushList();
      continue;
    }
    const heading = HEADING.exec(line);
    if (heading) {
      flushParagraph();
      flushList();
      blocks.push({ t: "label", inline: [{ t: "bold", text: heading[1].replace(/\*\*/g, "").trim() }] });
      continue;
    }
    const bold = ONLY_BOLD.exec(line);
    if (bold) {
      flushParagraph();
      flushList();
      blocks.push({ t: "label", inline: [{ t: "bold", text: (bold[1] ?? bold[2]).trim() }] });
      continue;
    }
    const item = BULLET.exec(line);
    if (item) {
      flushParagraph();
      const kind = NUMBERED.test(line) ? "ol" : "ul";
      if (!list || list.t !== kind) {
        flushList();
        list = { t: kind, items: [] };
      }
      list.items.push(item[1].trim());
      continue;
    }
    if (list && /^\s{2,}\S/.test(line)) {
      list.items[list.items.length - 1] += " " + line.trim(); // a wrapped list item
      continue;
    }
    flushList();
    paragraph.push(line.trim());
  }
  flushParagraph();
  flushList();
  return blocks;
}
