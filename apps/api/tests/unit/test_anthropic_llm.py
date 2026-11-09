"""Checks the exact HTTP requests our Claude adapter sends, using a fake server.
No network, no API key, no cost."""

import json

import anthropic
import httpx2
import pytest

from resumepilot_api.adapters.anthropic_llm import AnthropicLLM
from resumepilot_api.ports.llm import LLMError, LLMRefusedError

MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-5-5",
    "stop_sequence": None,
    "usage": {"input_tokens": 3, "output_tokens": 2},
}


def make_llm(handler, use_fallbacks=True) -> AnthropicLLM:
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    client = anthropic.AsyncAnthropic(api_key="test-key", http_client=http, max_retries=0)
    return AnthropicLLM("test-key", "claude-sonnet-5-5", use_fallbacks=use_fallbacks, client=client)


def json_reply(text: str, stop_reason: str = "end_turn") -> httpx2.Response:
    body = {**MESSAGE, "content": [{"type": "text", "text": text}], "stop_reason": stop_reason}
    return httpx2.Response(200, json=body)


def sse_reply(pieces: list[str], stop_reason: str = "end_turn") -> httpx2.Response:
    def event(name: str, data: dict) -> str:
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"

    out = event("message_start", {"type": "message_start", "message": {**MESSAGE, "content": [], "stop_reason": None}})
    out += event("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    for p in pieces:
        out += event("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": p}})
    out += event("content_block_stop", {"type": "content_block_stop", "index": 0})
    out += event("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"output_tokens": 2}})
    out += event("message_stop", {"type": "message_stop"})
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=out.encode())


async def test_complete_sends_expected_request_with_fallbacks():
    seen = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["path"] = request.url.path
        seen["beta"] = request.headers.get("anthropic-beta", "")
        seen["body"] = json.loads(request.content)
        return json_reply("ON_TOPIC")

    llm = make_llm(handler)
    text = await llm.complete(
        system="SYS", messages=[{"role": "user", "content": "hi"}], max_tokens=64, effort="low"
    )

    assert text == "ON_TOPIC"
    body = seen["body"]
    assert seen["path"] == "/v1/messages"
    assert "server-side-fallback-2026-07-01" in seen["beta"]
    assert body["model"] == "claude-sonnet-5-5"
    assert body["system"] == "SYS" and body["max_tokens"] == 64
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["thinking"] == {"type": "between_tools"}
    assert body["output_config"] == {"effort": "low"}
    assert body["fallbacks"] == "default"
    # Sampling parameters are rejected by this model family, so they must never be sent.
    assert not {"temperature", "top_p", "top_k"} & body.keys()


async def test_fallbacks_can_be_turned_off():
    seen = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["beta"] = request.headers.get("anthropic-beta", "")
        seen["body"] = json.loads(request.content)
        return json_reply("ok")

    llm = make_llm(handler, use_fallbacks=False)
    await llm.complete(system="S", messages=[{"role": "user", "content": "x"}], max_tokens=10)
    assert "fallback" not in seen["beta"]
    assert "fallbacks" not in seen["body"]


async def test_stream_yields_text_pieces_in_order():
    def handler(request: httpx2.Request) -> httpx2.Response:
        assert json.loads(request.content)["stream"] is True
        return sse_reply(["Hel", "lo ", "world"])

    llm = make_llm(handler)
    pieces = [
        p
        async for p in llm.stream(
            system="S", messages=[{"role": "user", "content": "x"}], max_tokens=100
        )
    ]
    assert pieces == ["Hel", "lo ", "world"]


async def test_refusals_are_reported():
    llm = make_llm(lambda r: json_reply("", stop_reason="refusal"))
    with pytest.raises(LLMRefusedError):
        await llm.complete(system="S", messages=[{"role": "user", "content": "x"}], max_tokens=10)

    llm = make_llm(lambda r: sse_reply(["partial"], stop_reason="refusal"))
    with pytest.raises(LLMRefusedError):
        _ = [
            p
            async for p in llm.stream(
                system="S", messages=[{"role": "user", "content": "x"}], max_tokens=10
            )
        ]


async def test_api_errors_become_llm_errors():
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    llm = make_llm(lambda r: httpx2.Response(529, json=error))
    with pytest.raises(LLMError):
        await llm.complete(system="S", messages=[{"role": "user", "content": "x"}], max_tokens=10)
