"""Event loop factory for uvicorn.

psycopg (async) can't run on Windows' default ProactorEventLoop, and uvicorn picks
that loop on Windows. We hand uvicorn a SelectorEventLoop instead. On Linux/Mac
(and in Docker) this is already the default, so it's harmless there.
"""

import asyncio


def selector_loop_factory() -> asyncio.AbstractEventLoop:
    return asyncio.SelectorEventLoop()
