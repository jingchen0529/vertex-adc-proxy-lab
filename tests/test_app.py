import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from vertex_proxy.app import Settings, create_app
from vertex_proxy.anthropic_gemini import resolve_gemini_model


class AsyncBytes(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes) -> None:
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


class FakeCredentials:
    def __init__(self) -> None:
        self.token = None
        self.expiry = None
        self.refresh_count = 0

    def refresh(self, request) -> None:
        self.refresh_count += 1
        self.token = f"adc-token-{self.refresh_count}"
        self.expiry = datetime.now(timezone.utc) + timedelta(hours=1)


def test_settings_and_global_host() -> None:
    settings = Settings.from_env(
        {
            "GOOGLE_CLOUD_PROJECT": "sample-project",
            "VERTEX_LOCATION": "global",
            "VERTEX_MODELS": "google/gemini-2.5-flash, google/gemini-2.5-pro",
        }
    )
    assert settings.upstream_host == "aiplatform.googleapis.com"
    assert settings.models == ("google/gemini-2.5-flash", "google/gemini-2.5-pro")

    dynamic_settings = Settings.from_env(
        {
            "GOOGLE_CLOUD_PROJECT": "sample-project",
            "VERTEX_LOCATION": "global",
            "VERTEX_MODEL_GARDEN_PUBLISHERS": "google, anthropic, google",
        }
    )
    assert dynamic_settings.model_garden_publishers == ("google", "anthropic")
    assert dynamic_settings.model_garden_cache_seconds == 30.0

    multi_region = Settings(project="sample-project", location="us")
    assert multi_region.upstream_host == "aiplatform.us.rep.googleapis.com"


def test_resolve_gemini_model_passthrough_and_prefix() -> None:
    settings = Settings(
        project="sample-project",
        location="global",
        models=("google/gemini-2.5-flash", "google/gemini-2.5-pro"),
    )
    # Direct Gemini model ID
    assert resolve_gemini_model("gemini-2.5-flash", settings) == "gemini-2.5-flash"
    assert resolve_gemini_model("google/gemini-2.5-pro", settings) == "gemini-2.5-pro"

    # Claude Desktop prefix conversion (claude- -> gemini-)
    assert resolve_gemini_model("claude-2.5-flash", settings) == "gemini-2.5-flash"
    assert resolve_gemini_model("claude-2.5-pro", settings) == "gemini-2.5-pro"
    # Case-insensitive prefix conversion (Claude- -> gemini-)
    assert resolve_gemini_model("Claude-2.5-flash", settings) == "gemini-2.5-flash"
    assert resolve_gemini_model("CLAUDE-2.5-PRO", settings) == "gemini-2.5-pro"


def test_resolve_gemini_model_validation_error() -> None:
    settings = Settings(
        project="sample-project",
        location="global",
        models=("google/gemini-2.5-flash",),
    )
    try:
        resolve_gemini_model("claude-2.5-pro", settings)
        assert False, "Should have raised ValueError"
    except ValueError as exc:
        assert "未在已启用的模型列表中" in str(exc)


def test_openai_proxy_refreshes_adc_and_streams_response() -> None:
    credentials = FakeCredentials()
    seen_requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=AsyncBytes(b'data: {"ok":true}\n\n', b"data: [DONE]\n\n"),
        )

    settings = Settings(
        project="sample-project",
        location="us-central1",
        proxy_api_key="local-secret",
    )
    app = create_app(
        settings,
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions?alt=sse",
            headers={"authorization": "Bearer local-secret"},
            json={
                "model": "google/gemini-2.5-flash",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )

    assert response.status_code == 200
    assert response.text.endswith("data: [DONE]\n\n")
    assert credentials.refresh_count == 1
    assert len(seen_requests) == 1
    upstream = seen_requests[0]
    assert str(upstream.url) == (
        "https://us-central1-aiplatform.googleapis.com/v1/projects/sample-project/"
        "locations/us-central1/endpoints/openapi/chat/completions?alt=sse"
    )
    assert upstream.headers["authorization"] == "Bearer adc-token-1"
    assert upstream.headers.get("x-api-key") is None

    upstream_body_bytes = upstream.read()
    assert "content-length" in upstream.headers
    assert int(upstream.headers["content-length"]) == len(upstream_body_bytes)

    upstream_body = json.loads(upstream_body_bytes)
    assert upstream_body["model"] == "google/gemini-2.5-flash"


def test_rejects_bad_proxy_key_before_adc_refresh() -> None:
    credentials = FakeCredentials()
    settings = Settings(
        project="sample-project",
        location="us-central1",
        proxy_api_key="local-secret",
    )
    app = create_app(settings, credentials=credentials, upstream_transport=httpx.MockTransport(lambda r: None))

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={})

    assert response.status_code == 401
    assert credentials.refresh_count == 0


def test_retries_once_with_fresh_token_after_upstream_401() -> None:
    credentials = FakeCredentials()
    authorizations: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        authorizations.append(request.headers["authorization"])
        if len(authorizations) == 1:
            return httpx.Response(401, stream=AsyncBytes(b'{"error":"expired"}'))
        return httpx.Response(200, stream=AsyncBytes(b'{"ok":true}'))

    app = create_app(
        Settings(project="sample-project", location="us-central1"),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={"messages": []})

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert authorizations == ["Bearer adc-token-1", "Bearer adc-token-2"]
    assert credentials.refresh_count == 2


def test_native_proxy_builds_project_scoped_url() -> None:
    credentials = FakeCredentials()
    seen: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            stream=AsyncBytes(b'{"candidates":[]}'),
        )

    settings = Settings(project="sample-project", location="asia-east1")
    app = create_app(
        settings,
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        response = client.post(
            "/vertex/v1/publishers/google/models/gemini-2.5-flash:generateContent",
            json={"contents": [{"role": "user", "parts": [{"text": "hello"}]}]},
        )

    assert response.status_code == 200
    assert seen == [
        "https://asia-east1-aiplatform.googleapis.com/v1/projects/sample-project/"
        "locations/asia-east1/publishers/google/models/"
        "gemini-2.5-flash:generateContent"
    ]


def test_anthropic_gemini_converts_messages_tools_and_response() -> None:
    credentials = FakeCredentials()
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "application/json", "request-id": "gemini-request"},
            stream=AsyncBytes(
                json.dumps(
                    {
                        "id": "chatcmpl-1",
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "I will inspect it.",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "read_file",
                                                "arguments": '{"path":"README.md"}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 31, "completion_tokens": 9},
                    }
                ).encode("utf-8")
            ),
        )

    app = create_app(
        Settings(
            project="sample-project",
            location="global",
            models=("gemini-2.5-pro",),
        ),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/messages?beta=true",
            json={
                "model": "claude-2.5-pro",
                "system": [
                    {"type": "text", "text": "You are a coding agent.", "cache_control": {"type": "ephemeral"}}
                ],
                "max_tokens": 2048,
                "messages": [
                    {"role": "user", "content": "Inspect the project."},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "old_call",
                                "name": "read_file",
                                "input": {"path": "pyproject.toml"},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "old_call",
                                "content": "project metadata",
                            },
                            {"type": "text", "text": "Now inspect the README."},
                        ],
                    },
                ],
                "tools": [
                    {
                        "name": "read_file",
                        "description": "Read a local file",
                        "input_schema": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    }
                ],
                "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            },
        )

    assert response.status_code == 200
    assert response.headers["request-id"] == "gemini-request"
    result = response.json()
    assert result["model"] == "claude-2.5-pro"
    assert result["stop_reason"] == "tool_use"
    assert result["usage"] == {"input_tokens": 31, "output_tokens": 9}
    assert result["content"] == [
        {"type": "text", "text": "I will inspect it."},
        {
            "type": "tool_use",
            "id": "call_1",
            "name": "read_file",
            "input": {"path": "README.md"},
        },
    ]

    assert len(seen) == 1
    assert str(seen[0].url) == (
        "https://aiplatform.googleapis.com/v1/projects/sample-project/locations/global/"
        "endpoints/openapi/chat/completions"
    )
    upstream = json.loads(seen[0].content)
    assert upstream["model"] == "google/gemini-2.5-pro"
    assert upstream["messages"][0] == {
        "role": "system",
        "content": "You are a coding agent.",
    }
    assert upstream["messages"][2]["tool_calls"][0]["id"] == "old_call"
    assert upstream["messages"][3] == {
        "role": "tool",
        "tool_call_id": "old_call",
        "content": "project metadata",
    }
    assert upstream["messages"][4] == {
        "role": "user",
        "content": "Now inspect the README.",
    }
    assert upstream["tools"][0]["function"]["name"] == "read_file"
    assert upstream["tool_choice"] == "auto"
    assert upstream["parallel_tool_calls"] is False


def test_anthropic_gemini_rejects_unenabled_model() -> None:
    credentials = FakeCredentials()
    app = create_app(
        Settings(
            project="sample-project",
            location="global",
            models=("gemini-2.5-flash",),
        ),
        credentials=credentials,
    )
    with TestClient(app) as client:
        messages = client.post(
            "/v1/messages",
            json={
                "model": "claude-2.5-pro",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

    assert messages.status_code == 400
    assert "未在已启用的模型列表中" in messages.json()["error"]["message"]
    assert credentials.refresh_count == 0


def test_anthropic_gemini_count_tokens_uses_native_api() -> None:
    credentials = FakeCredentials()
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            stream=AsyncBytes(b'{"totalTokens":42,"totalBillableCharacters":120}'),
        )

    app = create_app(
        Settings(
            project="sample-project",
            location="asia-east1",
            models=("google/gemini-2.5-pro",),
        ),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-2.5-pro",
                "system": "You are a coding agent.",
                "messages": [{"role": "user", "content": "Inspect main.py"}],
            },
        )

    assert response.status_code == 200
    assert response.json() == {"input_tokens": 42}
    assert str(seen[0].url) == (
        "https://asia-east1-aiplatform.googleapis.com/v1beta1/projects/sample-project/"
        "locations/asia-east1/publishers/google/models/gemini-2.5-pro:countTokens"
    )


def test_anthropic_gemini_headers_cleanup() -> None:
    import gzip
    credentials = FakeCredentials()
    raw_data = b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
    compressed_data = gzip.compress(raw_data)

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "Content-Type": "application/json",
                "Content-Encoding": "gzip",
                "Content-Length": str(len(compressed_data)),
            },
            stream=AsyncBytes(compressed_data),
        )

    app = create_app(
        Settings(
            project="sample-project",
            location="global",
            models=("gemini-2.5-flash",),
        ),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        res = client.post(
            "/v1/messages",
            json={
                "model": "claude-2.5-flash",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )

    assert res.status_code == 200
    assert "content-encoding" not in res.headers
    assert res.headers.get("content-length") != str(len(compressed_data))
    assert res.headers["content-type"] == "text/event-stream; charset=utf-8"



def test_list_models_discovers_project_chat_image_and_video_models() -> None:
    credentials = FakeCredentials()
    settings = Settings(
        project="sample-project",
        location="us-central1",
        models=("google/gemini-2.5-flash", "google/gemini-2.5-pro"),
    )
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/projects/sample-project/locations/us-central1/publishers/google/models")
        assert request.headers["authorization"].startswith("Bearer adc-token-")
        return httpx.Response(200, json={"publisherModels": [
            {"name": "publishers/google/models/gemini-2.5-flash", "supportedActions": ["predict"]},
            {"name": "publishers/google/models/gemini-nano-banana-2.1", "supportedActions": ["predict"]},
            {"name": "publishers/google/models/veo-3.1-generate-001", "supportedActions": ["predict"]},
            {"name": "publishers/google/models/gemini-embedding-001", "supportedActions": ["predict"]},
            {"name": "publishers/google/models/gemini-4-carbon", "supportedActions": []},
        ]})

    app = create_app(settings, credentials=credentials, upstream_transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        res = client.get("/v1/models")
        assert res.status_code == 200
        data = res.json()["data"]
        discovered = {item["id"]: item for item in data}
        assert set(discovered) == {
            "gemini-2.5-flash",
            "gemini-nano-banana-2.1",
            "veo-3.1-generate-001",
            "gemini-embedding-001",
        }
        assert discovered["gemini-2.5-flash"]["type"] == "chat"
        assert discovered["gemini-nano-banana-2.1"]["type"] == "image"
        assert discovered["veo-3.1-generate-001"]["type"] == "video"
        assert discovered["gemini-nano-banana-2.1"]["endpoint"] == "/v1/images/generations"
        assert discovered["veo-3.1-generate-001"]["endpoint"] == "/v1/videos"
        assert "claude-2.5-flash" not in discovered
        assert discovered["gemini-embedding-001"]["type"] == "embedding"
        assert discovered["gemini-embedding-001"]["adapter"] == "native"
        assert "gemini-4-carbon" not in discovered
        assert client.get("/v1/models/claude-2.5-flash").status_code == 404
        assert client.get("/v1/models/unknown-model").status_code == 404


def test_model_garden_discovers_new_models_and_routes_native_actions() -> None:
    credentials = FakeCredentials()
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/publishers/google/models"):
            return httpx.Response(200, json={
                "publisherModels": [
                    {
                        "name": "publishers/google/models/future-text-model",
                        "supportedActions": {"generateContent": {"resourceTitle": "Chat"}},
                    },
                    {
                        "name": "publishers/google/models/future-image-model",
                        "supportedActions": ["predict"],
                    },
                    {
                        "name": "publishers/google/models/future-embedding-model",
                        "supportedActions": ["predict"],
                    },
                ],
            })
        assert request.url.path.endswith("/publishers/google/models/future-image-model:predict")
        assert json.loads(request.content) == {"instances": [{"prompt": "hello"}]}
        return httpx.Response(200, json={"predictions": [{"ok": True}]})

    app = create_app(
        Settings(project="sample-project", location="global", proxy_api_key="".join(["local", "-secret"])),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer local-secret"}
        response = client.get("/v1/models", headers=headers)
        image_detail = client.get("/v1/models/future-image-model", headers=headers)
        native = client.post(
            "/v1/model-garden/future-image-model",
            headers=headers,
            json={"action": "predict", "request": {"instances": [{"prompt": "hello"}]}},
        )
        invalid_action = client.post(
            "/v1/model-garden/future-image-model",
            headers=headers,
            json={"action": "rawPredict", "request": {}},
        )

    assert response.status_code == 200
    discovered = {item["id"]: item for item in response.json()["data"]}
    assert set(discovered) == {"future-text-model", "future-image-model", "future-embedding-model"}
    assert discovered["future-text-model"]["type"] == "chat"
    assert discovered["future-image-model"]["type"] == "image"
    assert discovered["future-embedding-model"]["type"] == "embedding"
    assert discovered["future-image-model"]["endpoint"] == "/v1/model-garden/google/future-image-model"
    assert discovered["future-image-model"]["supported_actions"] == ["predict"]
    assert image_detail.status_code == 200
    assert image_detail.json()["id"] == "future-image-model"
    assert native.status_code == 200
    assert native.json() == {"predictions": [{"ok": True}]}
    assert invalid_action.status_code == 400
    assert len(seen) == 3


def test_model_garden_can_query_additional_publishers() -> None:
    credentials = FakeCredentials()
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if "/publishers/anthropic/models" in request.url.path:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={
                    "publisherModels": [{
                        "name": "publishers/anthropic/models/claude-future",
                        "supportedActions": ["rawPredict"],
                    }]
                })
            assert request.url.path.endswith("/publishers/anthropic/models/claude-future:rawPredict")
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, json={"publisherModels": []})

    app = create_app(
        Settings(
            project="sample-project",
            location="global",
            proxy_api_key="".join(["local", "-secret"]),
            model_garden_publishers=("google", "anthropic"),
        ),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer local-secret"}
        response = client.get("/v1/models", headers=headers)
        native = client.post(
            "/v1/model-garden/anthropic/claude-future",
            headers=headers,
            json={"action": "rawPredict", "request": {"instances": [{"prompt": "hello"}]}},
        )

    assert response.status_code == 200
    discovered = {item["id"]: item for item in response.json()["data"]}
    assert discovered["anthropic/claude-future"]["publisher"] == "anthropic"
    assert discovered["anthropic/claude-future"]["adapter"] == "native"
    assert native.status_code == 200
    assert native.json() == {"ok": True}
    assert len(seen) == 5


def test_image_generation_adapts_gemini_inline_image_to_openai_shape() -> None:
    import base64
    import json

    credentials = FakeCredentials()
    seen: list[httpx.Request] = []
    image_bytes = b"png-image"

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "candidates": [{
                    "content": {"parts": [
                        {"text": "A blue bird"},
                        {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(image_bytes).decode()}},
                    ]}
                }]
            },
        )

    app = create_app(
        Settings(project="sample-project", location="global", proxy_api_key="".join(["local", "-secret"])),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/images/generations",
            headers={"Authorization": "Bearer local-secret"},
            json={"model": "gemini-nano-banana-2.1", "prompt": "A blue bird", "n": 1},
        )

    assert response.status_code == 200
    assert response.json()["data"] == [{
        "b64_json": base64.b64encode(image_bytes).decode(),
        "mime_type": "image/png",
        "revised_prompt": "A blue bird",
    }]
    assert len(seen) == 1
    assert seen[0].url.path.endswith(
        "/projects/sample-project/locations/global/publishers/google/models/gemini-nano-banana-2.1:generateContent"
    )
    payload = json.loads(seen[0].content)
    assert payload["contents"][0]["parts"][0]["text"] == "A blue bird"
    assert payload["generationConfig"]["responseModalities"] == ["TEXT", "IMAGE"]


def test_image_generation_rejects_unknown_model_without_upstream_call() -> None:
    credentials = FakeCredentials()
    seen: list[httpx.Request] = []
    app = create_app(
        Settings(project="sample-project", location="global", proxy_api_key="".join(["local", "-secret"])),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(lambda request: seen.append(request)),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/images/generations",
            headers={"Authorization": "Bearer local-secret"},
            json={"model": "gemini-4-carbon", "prompt": "test"},
        )
    assert response.status_code == 400
    assert seen == []


def test_image_generation_returns_upstream_error_and_rejects_missing_image_data() -> None:
    credentials = FakeCredentials()
    upstream_status = {"code": 400, "payload": {"error": {"message": "bad image request"}}}

    async def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(upstream_status["code"], json=upstream_status["payload"])

    app = create_app(
        Settings(project="sample-project", location="global", proxy_api_key="".join(["local", "-secret"])),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        upstream_error = client.post(
            "/v1/images/generations",
            headers={"Authorization": "Bearer local-secret"},
            json={"prompt": "test"},
        )
        upstream_status.update(code=200, payload={"candidates": [{"content": {"parts": [{"text": "text only"}]}}]})
        missing_image = client.post(
            "/v1/images/generations",
            headers={"Authorization": "Bearer local-secret"},
            json={"prompt": "test"},
        )
    assert upstream_error.status_code == 400
    assert upstream_error.json()["error"]["message"] == "bad image request"
    assert missing_image.status_code == 502


def test_image_generation_rejects_empty_prompt_without_upstream_call() -> None:
    seen: list[httpx.Request] = []
    app = create_app(
        Settings(project="sample-project", location="global", proxy_api_key="".join(["local", "-secret"])),
        credentials=FakeCredentials(),
        upstream_transport=httpx.MockTransport(lambda request: seen.append(request)),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/images/generations",
            headers={"Authorization": "Bearer local-secret"},
            json={"prompt": "  "},
        )
    assert response.status_code == 400
    assert seen == []


def test_image_generation_only_accepts_single_candidate() -> None:
    seen: list[httpx.Request] = []
    app = create_app(
        Settings(project="sample-project", location="global", proxy_api_key="".join(["local", "-secret"])),
        credentials=FakeCredentials(),
        upstream_transport=httpx.MockTransport(lambda request: seen.append(request)),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/images/generations",
            headers={"Authorization": "Bearer local-secret"},
            json={"prompt": "test", "n": 2},
        )
    assert response.status_code == 400
    assert seen == []


def test_image_generation_requires_proxy_key() -> None:
    app = create_app(
        Settings(project="sample-project", location="global", proxy_api_key="".join(["local", "-secret"])),
        credentials=FakeCredentials(),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/images/generations",
            json={"model": "gemini-nano-banana-2.1", "prompt": "test"},
        )
    assert response.status_code == 401


def test_video_creation_and_polling_use_veo_long_running_operations() -> None:
    import json

    credentials = FakeCredentials()
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith(":predictLongRunning"):
            return httpx.Response(200, json={"name": "projects/sample-project/locations/us-central1/publishers/google/models/veo-3.1-generate-001/operations/op-123"})
        payload = json.loads(request.content)
        assert payload["operationName"].endswith("/operations/op-123")
        return httpx.Response(200, json={"name": payload["operationName"], "done": True, "response": {"videos": [{"gcsUri": "gs://bucket/video.mp4"}]}})

    app = create_app(
        Settings(project="sample-project", location="global", proxy_api_key="".join(["local", "-secret"])),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        created = client.post(
            "/v1/videos",
            headers={"Authorization": "Bearer local-secret"},
            json={"model": "veo-3.1-generate-001", "prompt": "A sunrise over Nairobi"},
        )
        operation_id = created.json()["id"]
        polled = client.get(
            created.json()["poll_url"],
            headers={"Authorization": "Bearer local-secret"},
        )

    assert created.status_code == 200
    assert created.json()["status"] == "processing"
    assert operation_id == "projects/sample-project/locations/us-central1/publishers/google/models/veo-3.1-generate-001/operations/op-123"
    assert polled.status_code == 200
    assert polled.json()["status"] == "completed"
    assert polled.json()["data"][0]["uri"] == "gs://bucket/video.mp4"
    assert str(seen[0].url).startswith("https://us-central1-aiplatform.googleapis.com/")
    assert seen[0].url.path.endswith("/models/veo-3.1-generate-001:predictLongRunning")
    assert json.loads(seen[0].content)["instances"][0]["prompt"] == "A sunrise over Nairobi"
    assert seen[1].method == "POST"
    assert seen[1].url.path.endswith("/models/veo-3.1-generate-001:fetchPredictOperation")


def test_video_creation_rejects_non_veo_model_and_requires_key() -> None:
    credentials = FakeCredentials()
    seen: list[httpx.Request] = []
    app = create_app(
        Settings(project="sample-project", location="global", proxy_api_key="".join(["local", "-secret"])),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(lambda request: seen.append(request)),
    )
    with TestClient(app) as client:
        unauthorized = client.post("/v1/videos", json={"prompt": "test"})
        invalid_model = client.post(
            "/v1/videos",
            headers={"Authorization": "Bearer local-secret"},
            json={"model": "gemini-4-carbon", "prompt": "test"},
        )
    assert unauthorized.status_code == 401
    assert invalid_model.status_code == 400
    assert seen == []


def test_video_polling_returns_processing_and_upstream_failure() -> None:
    credentials = FakeCredentials()
    polling = {"payload": {"name": "projects/sample-project/locations/us-central1/publishers/google/models/veo-3.1-generate-001/operations/op-123", "done": False}}

    async def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=polling["payload"])

    app = create_app(
        Settings(project="sample-project", location="global", proxy_api_key="".join(["local", "-secret"])),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    operation = "projects/sample-project/locations/us-central1/publishers/google/models/veo-3.1-generate-001/operations/op-123"
    with TestClient(app) as client:
        processing = client.get(f"/v1/videos/{operation}", headers={"Authorization": "Bearer local-secret"})
        polling["payload"] = {"name": operation, "done": True, "error": {"code": 9, "message": "generation failed"}}
        failed = client.get(f"/v1/videos/{operation}", headers={"Authorization": "Bearer local-secret"})
        malformed = client.get("/v1/videos/not-an-operation", headers={"Authorization": "Bearer local-secret"})
    assert processing.status_code == 200
    assert processing.json()["status"] == "processing"
    assert failed.json()["status"] == "failed"
    assert failed.json()["error"]["message"] == "generation failed"
    assert malformed.status_code == 400


def test_video_polling_preserves_non_json_upstream_error() -> None:
    operation = "projects/sample-project/locations/us-central1/publishers/google/models/veo-3.1-generate-001/operations/op-400"

    async def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="invalid operationName")

    app = create_app(
        Settings(project="sample-project", location="global", proxy_api_key="".join(["local", "-secret"])),
        credentials=FakeCredentials(),
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        response = client.get(f"/v1/videos/{operation}", headers={"Authorization": "Bearer local-secret"})

    assert response.status_code == 400
    assert response.json()["error"]["message"] == "invalid operationName"


def test_video_polling_maps_google_generated_video_base64_response() -> None:
    credentials = FakeCredentials()
    operation = "projects/sample-project/locations/us-central1/publishers/google/models/veo-3.1-fast-generate-001/operations/op-456"

    async def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "name": operation,
            "done": True,
            "response": {"predictions": [{"videos": [{"bytesBase64Encoded": "YWJj", "mimeType": "video/mp4"}]}]},
        })

    app = create_app(
        Settings(project="sample-project", location="global", proxy_api_key="".join(["local", "-secret"])),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        response = client.get(f"/v1/videos/{operation}", headers={"Authorization": "Bearer local-secret"})
    assert response.status_code == 200
    assert response.json()["data"] == [{"uri": None, "b64_json": "YWJj", "mime_type": "video/mp4"}]


def test_video_polling_rejects_operation_from_another_project_or_region() -> None:
    app = create_app(
        Settings(project="sample-project", location="global", proxy_api_key="".join(["local", "-secret"])),
        credentials=FakeCredentials(),
        upstream_transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})),
    )
    foreign_operations = [
        "projects/other-project/locations/us-central1/publishers/google/models/veo-3.1-generate-001/operations/op-1",
        "projects/sample-project/locations/europe-west4/publishers/google/models/veo-3.1-generate-001/operations/op-1",
        "projects/sample-project/locations/us-central1/publishers/google/models/veo-3.1-generate-001/operations/op-1/extra",
    ]
    with TestClient(app) as client:
        responses = [
            client.get(f"/v1/videos/{operation}", headers={"Authorization": "Bearer local-secret"})
            for operation in foreign_operations
        ]
    assert [response.status_code for response in responses] == [400, 400, 400]


def test_model_discovery_paginates_and_returns_clear_permission_error() -> None:
    credentials = FakeCredentials()
    requests_seen: list[httpx.Request] = []
    page = {"value": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        if request.url.host == "us-central1-aiplatform.googleapis.com":
            return httpx.Response(403, json={"error": {"message": "permission denied"}})
        if request.url.params.get("page_token") == "next":
            return httpx.Response(200, json={"publisherModels": [{"name": "publishers/google/models/gemini-4-argon", "supportedActions": ["predict"]}]})
        page["value"] += 1
        return httpx.Response(200, json={
            "publisherModels": [{"name": "publishers/google/models/gemini-4-carbon", "supportedActions": ["predict"]}],
            "nextPageToken": "next",
        })

    app = create_app(
        Settings(project="sample-project", location="global", proxy_api_key="".join(["local", "-secret"])),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        response = client.get("/v1/models", headers={"Authorization": "Bearer local-secret"})
        unauthorized = client.get("/v1/models")
    assert response.status_code == 200
    assert {item["id"] for item in response.json()["data"]} == {"gemini-4-carbon", "gemini-4-argon"}
    assert response.json()["discovery_errors"]["video"]["status"] == 403
    assert len(requests_seen) == 3
    assert unauthorized.status_code == 401


def test_anthropic_gemini_count_tokens_merges_consecutive_turns_and_handles_thinking() -> None:
    import json
    credentials = FakeCredentials()
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            stream=AsyncBytes(b'{"totalTokens":100}'),
        )

    app = create_app(
        Settings(
            project="sample-project",
            location="asia-east1",
            models=("google/gemini-2.5-pro",),
        ),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "Claude-2.5-pro",
                "messages": [
                    {"role": "user", "content": "Question 1"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "Thinking about it..."},
                            {"type": "tool_use", "id": "tool_1", "name": "get_weather", "input": {"city": "Paris"}},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "tool_1", "content": "22C sunny"},
                        ],
                    },
                    {"role": "tool", "tool_call_id": "tool_1", "content": "cached result"},
                    {"role": "user", "content": "Follow-up question"},
                ],
            },
        )

    assert response.status_code == 200
    assert response.json() == {"input_tokens": 100}

    body = json.loads(seen[0].content.decode("utf-8"))
    contents = body["contents"]
    # Verify contents have strictly alternating roles (user -> model -> user)
    roles = [c["role"] for c in contents]
    assert roles == ["user", "model", "user"]
    # The last user turn should have merged all 3 consecutive user/tool blocks
    assert len(contents[2]["parts"]) == 3


def test_anthropic_gemini_count_tokens_handles_gzipped_upstream_error() -> None:
    import gzip
    credentials = FakeCredentials()
    err_json = b'{"error":{"code":400,"message":"Invalid argument provided","status":"INVALID_ARGUMENT"}}'
    compressed_err = gzip.compress(err_json)

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            headers={
                "content-type": "application/json; charset=UTF-8",
                "content-encoding": "gzip",
            },
            stream=AsyncBytes(compressed_err),
        )

    app = create_app(
        Settings(
            project="sample-project",
            location="asia-east1",
            models=("google/gemini-2.5-pro",),
        ),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-2.5-pro",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

    assert response.status_code == 400
    # Client receives decompressed UTF-8 json, not raw binary gzip
    assert response.json()["error"]["message"] == "Invalid argument provided"


def test_adc_token_provider_reuses_unexpired_token_on_refresh_failure() -> None:
    from datetime import datetime, timedelta, timezone
    from google.auth.credentials import Credentials
    from vertex_proxy.app import AdcTokenProvider
    from google.auth.transport.requests import Request as GoogleAuthRequest

    class FlakyCredentials(Credentials):
        def __init__(self):
            super().__init__()
            self.token = "existing-valid-token"
            self.expiry = datetime.now(timezone.utc) + timedelta(seconds=60)
            self.refresh_attempted = False

        def refresh(self, request):
            self.refresh_attempted = True
            raise ConnectionResetError("Connection reset by peer during OAuth refresh")

    creds = FlakyCredentials()
    auth_req = GoogleAuthRequest()
    # skew is 300s, so needs_refresh is True (since expiry is in 60s < 300s)
    provider = AdcTokenProvider(creds, auth_req, refresh_skew=300.0)

    # In async loop, token() should try to refresh, encounter error, but reuse existing unexpired token
    import asyncio
    token = asyncio.run(provider.token())
    assert creds.refresh_attempted is True
    assert token == "existing-valid-token"


def test_anthropic_messages_supports_case_insensitive_claude_prefix() -> None:
    credentials = FakeCredentials()
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1234567,
                "model": "gemini-3.1-pro-preview",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello there!"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    app = create_app(
        Settings(
            project="sample-project",
            location="global",
            models=("gemini-3.1-pro-preview",),
        ),
        credentials=credentials,
        upstream_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/messages",
            json={
                "model": "Claude-3.1-pro-preview",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

    assert response.status_code == 200
    res_data = response.json()
    assert res_data["role"] == "assistant"
    assert res_data["content"][0]["text"] == "Hello there!"


def test_settings_safety_settings_from_env_json() -> None:
    # Test list format
    env = {
        "GOOGLE_CLOUD_PROJECT": "proj",
        "VERTEX_LOCATION": "global",
        "VERTEX_SAFETY_SETTINGS": json.dumps([
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
        ]),
    }
    s = Settings.from_env(env)
    assert s.safety_settings == (
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    )

    # Test dict format
    env_dict = {
        "GOOGLE_CLOUD_PROJECT": "proj",
        "VERTEX_LOCATION": "global",
        "VERTEX_SAFETY_SETTINGS": json.dumps({
            "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_NONE",
            "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_ONLY_HIGH",
        }),
    }
    s_dict = Settings.from_env(env_dict)
    assert s_dict.safety_settings == (
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"},
    )

    # Test unconfigured
    env_unconfigured = {
        "GOOGLE_CLOUD_PROJECT": "proj",
        "VERTEX_LOCATION": "global",
    }
    s_unconf = Settings.from_env(env_unconfigured)
    assert s_unconf.safety_settings is None


def test_settings_safety_settings_from_config_file(tmp_path: Any) -> None:
    cfg = tmp_path / "proxy_config.json"
    cfg.write_text(json.dumps({
        "safety_settings": [
            {"category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": "BLOCK_NONE"}
        ]
    }), encoding="utf-8")

    env = {
        "GOOGLE_CLOUD_PROJECT": "proj",
        "VERTEX_LOCATION": "global",
        "PROXY_CONFIG_FILE": str(cfg),
    }
    s = Settings.from_env(env)
    assert s.safety_settings == (
        {"category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": "BLOCK_NONE"},
    )


def test_openai_proxy_chat_completions_injects_safety_settings_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    credentials = FakeCredentials()
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, stream=AsyncBytes(b'{"choices": [{"message": {"content": "Hello"}}]}'))

    settings = Settings(
        project="sample-project",
        location="us-central1",
        safety_settings=(
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
        ),
    )
    app = create_app(settings, credentials=credentials, upstream_transport=httpx.MockTransport(handler))

    with caplog.at_level("INFO"):
        with TestClient(app) as client:
            res = client.post(
                "/v1/chat/completions",
                json={"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "hi"}]}
            )
            assert res.status_code == 200

    assert len(seen) == 1
    req_body = json.loads(seen[0].read())
    assert "safetySettings" in req_body
    assert req_body["safetySettings"] == [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    ]
    assert any("safetySettings applied (2 categories)" in r.message for r in caplog.records)
    assert any("HARM_CATEGORY_HARASSMENT" in r.message for r in caplog.records)


def test_openai_proxy_chat_completions_unconfigured_preserves_behavior(caplog: pytest.LogCaptureFixture) -> None:
    credentials = FakeCredentials()
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, stream=AsyncBytes(b'{"choices": [{"message": {"content": "Hello"}}]}'))

    settings = Settings(
        project="sample-project",
        location="us-central1",
        safety_settings=None,
    )
    app = create_app(settings, credentials=credentials, upstream_transport=httpx.MockTransport(handler))

    with caplog.at_level("INFO"):
        with TestClient(app) as client:
            res = client.post(
                "/v1/chat/completions",
                json={"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "hi"}]}
            )
            assert res.status_code == 200

    assert len(seen) == 1
    req_body = json.loads(seen[0].read())
    assert "safetySettings" not in req_body
    assert any("safetySettings: None (using upstream defaults)" in r.message for r in caplog.records)


def test_openai_proxy_diagnoses_prompt_blocked_and_prohibited_content(caplog: pytest.LogCaptureFixture) -> None:
    credentials = FakeCredentials()

    # Input-side blocked response
    async def handler_input_blocked(request: httpx.Request) -> httpx.Response:
        body = json.dumps({
            "promptFeedback": {
                "blockReason": "SAFETY",
                "blockReasonMessage": "Input blocked by safety",
                "safetyRatings": [{"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "probability": "HIGH", "blocked": True}]
            },
            "candidates": []
        }).encode("utf-8")
        return httpx.Response(200, stream=AsyncBytes(body))

    app1 = create_app(Settings(project="sample-project", location="us-central1"), credentials=credentials, upstream_transport=httpx.MockTransport(handler_input_blocked))

    with caplog.at_level("WARNING"):
        with TestClient(app1) as client:
            res = client.post("/v1/chat/completions", json={"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "blocked input"}]})
            assert res.status_code == 200
            assert any("Gemini prompt blocked (input-side)" in r.message for r in caplog.records)

    # Output-side prohibited content response
    async def handler_output_blocked(request: httpx.Request) -> httpx.Response:
        body = json.dumps({
            "candidates": [{
                "finishReason": "PROHIBITED_CONTENT",
                "safetyRatings": [{"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "probability": "HIGH"}]
            }]
        }).encode("utf-8")
        return httpx.Response(200, stream=AsyncBytes(body))

    app2 = create_app(Settings(project="sample-project", location="us-central1"), credentials=credentials, upstream_transport=httpx.MockTransport(handler_output_blocked))

    with caplog.at_level("WARNING"):
        with TestClient(app2) as client:
            res = client.post("/v1/chat/completions", json={"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "test"}]})
            assert res.status_code == 200
            assert any("finishReason=PROHIBITED_CONTENT" in r.message for r in caplog.records)



