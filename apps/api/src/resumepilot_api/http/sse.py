"""Server-Sent Events: a long-lived HTTP response that the server writes to piece by piece.

Wire format of one event (note the blank line that ends it):

    event: token
    data: {"text": "Hello"}

"""

import json
from collections.abc import AsyncIterator

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",  # stop nginx-style proxies from buffering the stream
}


def format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def to_sse(events: AsyncIterator[tuple[str, dict]]) -> AsyncIterator[str]:
    async for event, data in events:
        yield format_sse(event, data)
