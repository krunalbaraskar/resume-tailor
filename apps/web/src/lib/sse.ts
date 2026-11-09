/** Parsing for Server-Sent Events sent by POST /messages.
 *
 * One event on the wire:   event: token\ndata: {"text":"Hi"}\n\n
 * Chunks from the network can end anywhere, so `parseSse` returns what it could finish
 * plus the unfinished tail to prepend to the next chunk.
 */

export type RawEvent = { event: string; data: unknown };

export function parseSse(buffer: string): { events: RawEvent[]; rest: string } {
  const text = buffer.replace(/\r\n/g, "\n");
  const blocks = text.split("\n\n");
  const rest = blocks.pop() ?? ""; // the last piece has no blank line after it yet
  const events: RawEvent[] = [];
  for (const block of blocks) {
    let event = "message";
    const dataLines: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    }
    if (dataLines.length === 0) continue;
    try {
      events.push({ event, data: JSON.parse(dataLines.join("\n")) });
    } catch {
      // A malformed event is skipped rather than breaking the whole stream.
    }
  }
  return { events, rest };
}
