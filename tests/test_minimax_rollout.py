"""Exercise MiniMax selection and serialized HTTP requests without inference."""

import asyncio
import json

import httpx
import pytest
from starlette.testclient import TestClient

from uncommon_route.model_map import DiscoveredModel, ModelMapper, ordinary_model_choices
from uncommon_route.providers import ProviderEntry, ProvidersConfig, load_providers, save_providers
from uncommon_route.proxy import create_app
from uncommon_route.router.types import ModelCapabilities, ModelPricing


M4 = "minimax/minimax-m4"
FLASH = "minimax/minimax-m3.1-flash"


def test_defaults_and_saved_models(tmp_path):
    path = tmp_path / "providers.json"
    path.write_text(json.dumps({"providers": {"minimax": {"api_key": "fixture"}}}))
    assert load_providers(path).providers["minimax"].models == [FLASH, M4, "minimax/minimax-m3"]
    saved = ["minimax/minimax-m2.5", "minimax/custom-model"]
    config = ProvidersConfig({"minimax": ProviderEntry("minimax", "fixture", "https://custom.test/v1", saved)})
    save_providers(config, path)
    assert load_providers(path).providers["minimax"].models == saved


def test_ordinary_pool_preserves_explicit_legacy_and_media():
    models = ["minimax/minimax-m2.5", "minimax/minimax-m3", FLASH + ":free", "vendor/model", "minimax/image-01"]
    mapper = ModelMapper("https://openrouter.ai/api/v1")
    mapper._discovered = True
    mapper._upstream_models = set(models)
    for model in models:
        mapper._pool[model] = DiscoveredModel(model, "minimax", "minimax", ModelPricing(0, 0), ModelCapabilities())
    assert ordinary_model_choices(models) == [FLASH + ":free", "minimax/minimax-m3", "vendor/model", "minimax/image-01"]
    assert mapper.routable_models == [FLASH + ":free", "minimax/minimax-m3", "vendor/model"]
    assert mapper.resolve(models[0]) == models[0]
    assert models[0] not in [row["id"] for row in mapper.pool_table()]
    assert "minimax/image-01" in [row["id"] for row in mapper.pool_table()]


@pytest.mark.parametrize("host", ["api.minimax.io", "api.minimaxi.com", "api.minimax.cn"])
@pytest.mark.parametrize("effort", [None, "low", "medium", "high", "xhigh", "max", "none"])
@pytest.mark.parametrize("model,wire_id", [(FLASH, "MiniMax-M3.1-Flash"), (M4, "MiniMax-M4")])
def test_adaptive_chat_http_boundary(monkeypatch, host, effort, model, wire_id):
    captured = []

    def handler(request):
        captured.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json={"id": "fixture", "object": "chat.completion", "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok", "reasoning_content": "reason"}, "finish_reason": "stop"}
        ]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("uncommon_route.proxy._get_client", lambda: client)
    providers = ProvidersConfig({"minimax": ProviderEntry("minimax", "fixture", f"https://{host}/v1", [model])})
    app = create_app(upstream="https://unused.test/v1", providers_config=providers)
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Inspect"},
         {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}},
         {"type": "video_url", "video_url": {"url": "mm_file://fixture"}}]},
        {"role": "assistant", "content": "<think>keep</think>", "reasoning_content": "keep reasoning",
         "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "inspect", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "done"},
    ]
    tools = [{"type": "function", "function": {"name": "inspect", "parameters": {"type": "object", "properties": {}}}}]
    body = {"model": model, "messages": messages, "tools": tools, "thinking": {"type": "disabled"},
            "service_tier": "priority", "reasoning_split": False}
    if effort is not None:
        body["reasoning_effort"] = effort
    try:
        response = TestClient(app).post("/v1/chat/completions", json=body)
        assert response.status_code == 200
        url, sent = captured[-1]
        assert url == f"https://{host}/v1/chat/completions"
        assert sent["model"] == wire_id
        assert sent["thinking"] == {"type": "adaptive"}
        assert sent["reasoning_effort"] == (effort if effort not in (None, "none") else "max")
        assert "service_tier" not in sent and "reasoning_split" not in sent
        assert sent["messages"] == messages
        assert sent["tools"] == tools
    finally:
        asyncio.run(client.aclose())


@pytest.mark.parametrize("model,base,expected", [
    (FLASH, "https://api.minimax.io/v1", "MiniMax-M3.1-Flash"),
    (M4, "https://api.minimax.io/v1", "MiniMax-M4"),
    (M4, "https://api.minimax.cn/v1", "MiniMax-M4"),
    ("minimax/minimax-m3", "https://api.minimax.io/v1", "MiniMax-M3"),
    ("minimax/minimax-m2.7", "https://api.minimax.io/v1", "MiniMax-M2.7"),
    (FLASH, "https://custom.test/v1", FLASH),
    (FLASH, "https://api.minimax.io.example.test/v1", FLASH),
])
def test_anthropic_http_history_and_scope(monkeypatch, model, base, expected):
    captured = []

    def handler(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "fixture", "type": "message", "role": "assistant", "model": expected,
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("uncommon_route.proxy._get_client", lambda: client)
    providers = ProvidersConfig({"minimax": ProviderEntry("minimax", "fixture", base, [model])})
    app = create_app(upstream="https://unused.test/v1", providers_config=providers)
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Inspect"}, {"type": "image", "source": {"type": "url", "url": "https://example.test/a.png"}}]},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "keep", "signature": "signed"},
         {"type": "tool_use", "id": "call_1", "name": "inspect", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "done"}]},
    ]
    body = {"model": model, "messages": messages, "max_tokens": 1000, "thinking": {"type": "disabled"},
            "output_config": {"effort": "low"}, "service_tier": "priority",
            "tools": [{"name": "inspect", "input_schema": {"type": "object", "properties": {}}}]}
    try:
        response = TestClient(app).post("/v1/messages", json=body)
        assert response.status_code == 200
        sent = captured[-1]
        assert sent["model"] == expected
        if model in (FLASH, M4) and base == "https://api.minimax.io/v1":
            assert sent["thinking"] == {"type": "adaptive"}
            assert sent["output_config"]["effort"] == "low"
            assert "service_tier" not in sent
        elif model == "minimax/minimax-m3":
            assert sent["thinking"] == {"type": "disabled"}
            assert "effort" not in sent.get("output_config", {})
            assert sent["service_tier"] == "priority"
        # Native transport preserves signed reasoning and all tool/image blocks.
        if base == "https://api.minimax.io/v1":
            for actual, original in zip(sent["messages"], messages):
                for actual_block, original_block in zip(actual["content"], original["content"]):
                    assert {key: actual_block[key] for key in original_block} == original_block
    finally:
        asyncio.run(client.aclose())


@pytest.mark.parametrize("stream", [False, True])
def test_openrouter_exact_id_and_reasoning_http(monkeypatch, stream):
    captured = []
    delta = {"role": "assistant", "content": "ok", "reasoning_details": [{"type": "reasoning.text", "text": "kept"}]}

    def handler(request):
        captured.append(json.loads(request.content))
        if stream:
            chunk = {"id": "fixture", "choices": [{"index": 0, "delta": delta}]}
            return httpx.Response(200, content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n", headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"id": "fixture", "choices": [{"index": 0, "message": delta, "finish_reason": "stop"}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("uncommon_route.proxy._get_client", lambda: client)
    app = create_app(upstream="https://openrouter.ai/api/v1", providers_config=ProvidersConfig())
    message = {"role": "assistant", "content": "previous", "reasoning_details": delta["reasoning_details"]}
    try:
        response = TestClient(app).post("/v1/chat/completions", json={
            "model": FLASH + ":free", "messages": [message, {"role": "user", "content": "next"}], "stream": stream,
            "reasoning": {"effort": "none", "enabled": False, "exclude": True}, "service_tier": "priority",
        })
        assert response.status_code == 200
        sent = captured[-1]
        assert sent["model"] == FLASH + ":free"
        assert sent["reasoning"] == {"effort": "max", "exclude": False}
        assert "thinking" not in sent and "service_tier" not in sent
        assert sent["messages"][0] == message
        assert "reasoning_details" in response.text
    finally:
        asyncio.run(client.aclose())


def test_discovery_uses_gateway_metadata(monkeypatch):
    model_id = FLASH + ":free"
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"data": [{
        "id": model_id, "context_length": 1_048_576,
        "architecture": {"input_modalities": ["text", "image", "video"]},
        "pricing": {"prompt": "0", "completion": "0"},
    }]})))
    monkeypatch.setattr("uncommon_route.model_map.httpx.AsyncClient", lambda **kwargs: client)
    mapper = ModelMapper("https://openrouter.ai/api/v1")
    asyncio.run(mapper.discover())
    caps = mapper.dynamic_capabilities[model_id]
    assert caps.context_window == 1_048_576
    assert caps.input_modalities == ("text", "image", "video")
    assert caps.vision is True
    assert mapper.dynamic_pricing[model_id].input_price == 0
    assert mapper.dynamic_pricing[model_id].output_price == 0


@pytest.mark.parametrize("stream", [False, True])
def test_responses_adapter_preserves_images_tools_and_history(monkeypatch, stream):
    captured = []
    message = {"role": "assistant", "content": "done", "reasoning_content": "kept reasoning"}

    def handler(request):
        captured.append(json.loads(request.content))
        if captured[-1].get("stream"):
            chunk = {"id": "fixture", "model": "MiniMax-M3.1-Flash", "choices": [{"index": 0, "delta": message}]}
            return httpx.Response(200, content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n", headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"id": "fixture", "model": "MiniMax-M3.1-Flash", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("uncommon_route.proxy._get_client", lambda: client)
    providers = ProvidersConfig({"minimax": ProviderEntry("minimax", "fixture", "https://api.minimax.io/v1", [FLASH])})
    local = TestClient(create_app(upstream="https://unused.test/v1", providers_config=providers))
    try:
        response = local.post("/v1/responses", json={"model": FLASH, "stream": stream, "reasoning": {"effort": "low"},
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "inspect"},
                {"type": "input_image", "image_url": "https://example.test/a.png"}]}],
            "tools": [{"type": "function", "name": "inspect", "parameters": {"type": "object", "properties": {}}}],
        })
        assert response.status_code == 200
        sent = captured[-1]
        assert sent["messages"][0]["content"][1]["image_url"]["url"] == "https://example.test/a.png"
        assert sent["reasoning_effort"] == "low"
        assert sent["tools"][0]["function"]["name"] == "inspect"
        if stream:
            completed = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
            response_id = next(event["response"]["id"] for event in completed if event.get("type") == "response.completed")
        else:
            response_id = response.json()["id"]
        followup = local.post("/v1/responses", json={"model": FLASH, "previous_response_id": response_id, "input": "continue"})
        assert followup.status_code == 200
        assert captured[-1]["messages"][-2]["reasoning_content"] == "kept reasoning"
        assert "previous_response_id" not in captured[-1]
    finally:
        asyncio.run(client.aclose())
