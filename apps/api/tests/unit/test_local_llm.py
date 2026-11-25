"""The local-model adapter, tested against fake servers (no Ollama needed)."""

import json

import httpx
import pytest

from resumepilot_api.adapters.local_llm import LocalLLM, _ThinkFilter, resolve_base_url
from resumepilot_api.ports.llm import LLMBusyError, LLMError, used_model

MSGS = [{"role": "user", "content": "hi"}]


def make(handler, **kwargs) -> LocalLLM:
    kwargs.setdefault("api", "ollama")
    return LocalLLM(
        "http://localhost:11434", "qwen2.5:7b-instruct", transport=httpx.MockTransport(handler), **kwargs
    )


def ndjson(*pieces: str) -> bytes:
    lines = [json.dumps({"message": {"content": p}, "done": False}) for p in pieces]
    lines.append(json.dumps({"message": {"content": ""}, "done": True}))
    return ("\n".join(lines) + "\n").encode()


def sse(*pieces: str) -> bytes:
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': p}, 'finish_reason': None}]})}" for p in pieces]
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode()


# --- Ollama --------------------------------------------------------------------------------


async def test_ollama_complete_sends_the_right_request_and_reads_the_answer():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": " hello "}, "done": True})

    llm = make(handler, num_ctx=8192)
    used_model.set(None)
    assert await llm.complete(system="SYS", messages=MSGS, max_tokens=300, json_mode=True) == "hello"

    body = seen["body"]
    assert seen["url"] == "http://localhost:11434/api/chat"
    assert body["model"] == "qwen2.5:7b-instruct" and body["stream"] is False
    assert body["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "hi"}]
    assert body["options"]["num_ctx"] == 8192 and body["options"]["num_predict"] == 300
    assert body["format"] == "json"  # JSON mode
    assert used_model.get() == "Local · qwen2.5:7b-instruct"  # so the chat can say who answered


async def test_ollama_plain_request_has_no_json_format():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": "x"}})

    await make(handler).complete(system="S", messages=MSGS, max_tokens=10)
    assert "format" not in seen["body"]


@pytest.mark.parametrize("json_mode", [False, True])
@pytest.mark.parametrize("effort", ["low", "high"])
async def test_ollama_json_schema_is_sent_exactly_and_uses_deterministic_sampling(json_mode, effort):
    schema = {
        "type": "object", "additionalProperties": False,
        "properties": {"allowed": {"type": "boolean"}, "ids": {"type": "array", "items": {"type": "string"}}},
        "required": ["allowed", "ids"],
    }
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": '{"allowed":true,"ids":["P1"]}'}})

    llm = make(handler)
    result = await llm.complete(system="S", messages=MSGS, max_tokens=200,
                                json_mode=json_mode, json_schema=schema, effort=effort)
    assert llm.supports_json_schema is True
    assert json.loads(result) == {"allowed": True, "ids": ["P1"]}
    assert seen["body"]["format"] == schema  # schema takes priority over plain JSON mode
    assert seen["body"]["options"]["temperature"] == 0.0
    assert seen["body"]["options"]["num_predict"] == 200


async def test_openai_compatible_server_does_not_advertise_or_silently_ignore_json_schema():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    llm = make(handler, api="openai")
    assert llm.supports_json_schema is False
    with pytest.raises(LLMError, match="JSON Schema"):
        await llm.complete(system="S", messages=MSGS, max_tokens=20, json_schema={"type": "object"})
    assert seen == []  # callers must use the advertised capability before forwarding a schema


async def test_ollama_stream_yields_pieces_in_order():
    llm = make(lambda r: httpx.Response(200, content=ndjson("Hel", "lo ", "world")))
    assert [p async for p in llm.stream(system="S", messages=MSGS, max_tokens=50)] == ["Hel", "lo ", "world"]


# --- OpenAI-compatible servers (LM Studio, llama.cpp, vLLM) --------------------------------


async def test_openai_style_complete_and_stream():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen["url"], seen["body"] = str(request.url), body
        if body["stream"]:
            return httpx.Response(200, content=sse("Hi ", "there"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "done"}}]})

    llm = LocalLLM("http://localhost:1234/v1", "m", api="openai", transport=httpx.MockTransport(handler))
    assert await llm.complete(system="S", messages=MSGS, max_tokens=9, json_mode=True) == "done"
    assert seen["url"] == "http://localhost:1234/v1/chat/completions"
    assert seen["body"]["response_format"] == {"type": "json_object"} and seen["body"]["max_tokens"] == 9
    assert [p async for p in llm.stream(system="S", messages=MSGS, max_tokens=9)] == ["Hi ", "there"]


# --- reasoning models' <think> blocks are not part of the answer ---------------------------


def test_think_blocks_are_removed_even_when_a_tag_is_split_across_chunks():
    f = _ThinkFilter()
    out = "".join(f.feed(p) for p in ["Hello <th", "ink>secret reason", "ing</thi", "nk> world"]) + f.flush()
    assert out == "Hello  world"
    plain = _ThinkFilter()
    assert plain.feed("no tags here, 3 < 4") + plain.flush() == "no tags here, 3 < 4"


async def test_think_blocks_are_removed_from_complete_and_stream():
    reply = "<think>let me think</think>The answer."
    llm = make(lambda r: httpx.Response(200, json={"message": {"content": reply}}))
    assert await llm.complete(system="S", messages=MSGS, max_tokens=9) == "The answer."
    llm = make(lambda r: httpx.Response(200, content=ndjson("<think>hmm", "</think>", "Fine", ".")))
    assert "".join([p async for p in llm.stream(system="S", messages=MSGS, max_tokens=9)]) == "Fine."


# --- failures, in words the person can act on ----------------------------------------------


async def test_a_server_that_is_not_running_says_so():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMBusyError) as info:
        await make(handler).complete(system="S", messages=MSGS, max_tokens=9)
    assert "isn't running" in info.value.user_message and "Start Ollama" in info.value.user_message
    with pytest.raises(LLMBusyError):
        _ = [p async for p in make(handler).stream(system="S", messages=MSGS, max_tokens=9)]


async def test_a_model_that_is_not_downloaded_says_how_to_get_it():
    llm = make(lambda r: httpx.Response(404, json={"error": "model 'qwen2.5:7b-instruct' not found"}))
    with pytest.raises(LLMBusyError) as info:
        await llm.complete(system="S", messages=MSGS, max_tokens=9)
    assert "ollama pull qwen2.5:7b-instruct" in info.value.user_message


async def test_a_timeout_is_explained_and_a_server_error_is_a_plain_error():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(LLMBusyError) as info:
        await make(slow, timeout=5).complete(system="S", messages=MSGS, max_tokens=9)
    assert "too long" in info.value.user_message

    with pytest.raises(LLMError) as err:
        await make(lambda r: httpx.Response(500, text="boom")).complete(system="S", messages=MSGS, max_tokens=9)
    assert not isinstance(err.value, LLMBusyError)  # not something another model would fix


# --- is it usable? (the model picker) ---------------------------------------------------------


async def test_probe_tells_apart_not_running_not_downloaded_and_ready():
    ready = make(lambda r: httpx.Response(200, json={"models": [{"name": "qwen2.5:7b-instruct"}]}))
    status = await ready.probe()
    assert status.reachable and status.model_ready

    missing = make(lambda r: httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]}))
    status = await missing.probe()
    assert status.reachable and not status.model_ready and "ollama pull" in status.detail

    def down(request):
        raise httpx.ConnectError("refused", request=request)

    status = await make(down).probe()
    assert not status.reachable and "Start Ollama" in status.detail

    openai = LocalLLM("http://localhost:1234/v1", "m1", api="openai",
                      transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"data": [{"id": "m1"}]})))
    assert (await openai.probe()).model_ready


# --- small things -------------------------------------------------------------------------------


def test_the_context_window_sets_how_much_prompt_fits():
    assert LocalLLM("http://x", "m", num_ctx=8192).input_char_budget == (8192 - 1500) * 3
    assert LocalLLM("http://x", "m", num_ctx=1000).input_char_budget == 4000  # never below a floor
    assert LocalLLM("http://x", "m").supports_json is True


def test_localhost_means_the_host_computer_inside_docker(monkeypatch):
    assert resolve_base_url("http://localhost:11434/") == "http://localhost:11434"  # outside Docker
    monkeypatch.setattr("os.path.exists", lambda p: p == "/.dockerenv")
    assert resolve_base_url("http://localhost:11434") == "http://host.docker.internal:11434"
    assert resolve_base_url("http://127.0.0.1:1234/v1") == "http://host.docker.internal:1234/v1"
    assert resolve_base_url("http://192.168.1.20:11434") == "http://192.168.1.20:11434"  # a real address stays
