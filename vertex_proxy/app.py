from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import google.auth
import httpx
import requests
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from google.auth.credentials import Credentials
from google.auth.transport.requests import Request as GoogleAuthRequest
from starlette.background import BackgroundTask

from vertex_proxy.agent_runtime import AgentRuntime
from vertex_proxy.agent_state import InMemoryAgentStateStore
from vertex_proxy.anthropic_gemini import (
    GeminiCountTokensAdapter,
    anthropic_to_agent_request,
    stream_anthropic_events,
    unary_anthropic_event,
)
from vertex_proxy.openai_responses import (
    responses_to_agent_request,
    stream_responses_events,
    unary_responses_event,
)

LOGGER = logging.getLogger("vertex_proxy")
if not LOGGER.handlers and not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
LOGGER.setLevel(logging.INFO)
_CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
_SAFE_RESOURCE = re.compile(r"^[a-z0-9][a-z0-9._:-]{0,127}$")
_HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
_REQUEST_HEADERS_TO_DROP = _HOP_BY_HOP_HEADERS | {
    "authorization",
    "content-length",
    "host",
    "x-api-key",
    "x-goog-api-key",
    "x-goog-user-project",
}


def _positive_float(value: str, name: str, *, allow_zero: bool = False) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise RuntimeError(f"{name} 必须是数字") from exc
    if parsed < 0 or (parsed == 0 and not allow_zero):
        qualifier = "非负" if allow_zero else "正数"
        raise RuntimeError(f"{name} 必须是{qualifier}")
    return parsed


def _normalize_safety_settings(raw: Any) -> tuple[dict[str, str], ...] | None:
    if not raw:
        return None
    normalized: list[dict[str, str]] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and "category" in item and "threshold" in item:
                normalized.append({
                    "category": str(item["category"]),
                    "threshold": str(item["threshold"]),
                })
    elif isinstance(raw, dict):
        for cat, thresh in raw.items():
            if isinstance(cat, str) and isinstance(thresh, str):
                normalized.append({
                    "category": str(cat),
                    "threshold": str(thresh),
                })
    return tuple(normalized) if normalized else None


def _load_safety_settings_from_env_or_config(source: Mapping[str, str]) -> tuple[dict[str, str], ...] | None:
    raw_env = source.get("VERTEX_SAFETY_SETTINGS")
    if raw_env:
        raw_env_str = raw_env.strip()
        if raw_env_str.startswith("[") or raw_env_str.startswith("{"):
            try:
                parsed = json.loads(raw_env_str)
                return _normalize_safety_settings(parsed)
            except Exception as exc:
                LOGGER.warning("Failed to parse VERTEX_SAFETY_SETTINGS JSON: %s", exc)
        else:
            p = Path(raw_env_str)
            if p.exists() and p.is_file():
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    return _normalize_safety_settings(
                        data.get("safety_settings") if isinstance(data, dict) and "safety_settings" in data else data
                    )
                except Exception as exc:
                    LOGGER.warning("Failed to load safety settings from %s: %s", p, exc)

    config_path_str = source.get("PROXY_CONFIG_FILE") or source.get("VERTEX_PROXY_CONFIG_PATH")
    candidate_paths: list[Path] = []
    if config_path_str:
        candidate_paths.append(Path(config_path_str))
    else:
        candidate_paths.append(Path("proxy_config.json"))
        candidate_paths.append(Path.home() / ".vertex_proxy_config.json")

    for path in candidate_paths:
        if path.exists() and path.is_file():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "safety_settings" in data:
                    res = _normalize_safety_settings(data["safety_settings"])
                    if res is not None:
                        return res
            except Exception as exc:
                LOGGER.warning("Failed to load config from %s: %s", path, exc)

    return None


@dataclass(frozen=True)
class Settings:
    project: str
    location: str
    proxy_api_key: str | None = None
    models: tuple[str, ...] = ()
    model_garden_publishers: tuple[str, ...] = ("google",)
    model_garden_cache_seconds: float = 30.0
    connect_timeout: float = 10.0
    read_timeout: float | None = 300.0
    token_refresh_skew: float = 300.0
    agent_tool_mode: str = "best_effort"
    agent_max_iterations: int = 5
    safety_settings: tuple[dict[str, str], ...] | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        source = os.environ if env is None else env
        project = source.get("GOOGLE_CLOUD_PROJECT", "").strip()
        location = source.get("VERTEX_LOCATION", "").strip().lower()
        if not project:
            raise RuntimeError("缺少环境变量 GOOGLE_CLOUD_PROJECT")
        if not location:
            raise RuntimeError("缺少环境变量 VERTEX_LOCATION")
        if not _SAFE_RESOURCE.fullmatch(project):
            raise RuntimeError("GOOGLE_CLOUD_PROJECT 格式不合法")
        if not _SAFE_RESOURCE.fullmatch(location):
            raise RuntimeError("VERTEX_LOCATION 格式不合法")

        read_timeout = _positive_float(
            source.get("VERTEX_READ_TIMEOUT", "300"),
            "VERTEX_READ_TIMEOUT",
            allow_zero=True,
        )
        raw_models = source.get("VERTEX_MODELS", "")
        models = tuple(dict.fromkeys(item.strip() for item in raw_models.split(",") if item.strip()))
        raw_publishers = source.get("VERTEX_MODEL_GARDEN_PUBLISHERS", "google")
        model_garden_publishers = tuple(
            dict.fromkeys(
                item.strip().lower()
                for item in raw_publishers.split(",")
                if item.strip()
            )
        ) or ("google",)
        model_garden_cache_seconds = _positive_float(
            source.get("VERTEX_MODEL_GARDEN_CACHE_SECONDS", "30"),
            "VERTEX_MODEL_GARDEN_CACHE_SECONDS",
            allow_zero=True,
        )
        agent_tool_mode = source.get("VERTEX_AGENT_TOOL_MODE", "best_effort").strip().lower()
        try:
            agent_max_iterations = int(source.get("VERTEX_AGENT_MAX_ITERATIONS", "5"))
        except ValueError:
            agent_max_iterations = 5
        if agent_max_iterations < 1:
            agent_max_iterations = 1

        safety_settings = _load_safety_settings_from_env_or_config(source)

        return cls(
            project=project,
            location=location,
            proxy_api_key=source.get("VERTEX_PROXY_API_KEY") or None,
            models=models,
            model_garden_publishers=model_garden_publishers,
            model_garden_cache_seconds=model_garden_cache_seconds,
            connect_timeout=_positive_float(
                source.get("VERTEX_CONNECT_TIMEOUT", "10"),
                "VERTEX_CONNECT_TIMEOUT",
            ),
            read_timeout=None if read_timeout == 0 else read_timeout,
            token_refresh_skew=_positive_float(
                source.get("VERTEX_TOKEN_REFRESH_SKEW", "300"),
                "VERTEX_TOKEN_REFRESH_SKEW",
                allow_zero=True,
            ),
            agent_tool_mode=agent_tool_mode if agent_tool_mode in {"best_effort", "strict"} else "best_effort",
            agent_max_iterations=agent_max_iterations,
            safety_settings=safety_settings,
        )

    @property
    def upstream_host(self) -> str:
        if self.location == "global":
            return "aiplatform.googleapis.com"
        if self.location in {"us", "eu"}:
            return f"aiplatform.{self.location}.rep.googleapis.com"
        return f"{self.location}-aiplatform.googleapis.com"

    @property
    def openai_base_url(self) -> str:
        return (
            f"https://{self.upstream_host}/v1/projects/{self.project}"
            f"/locations/{self.location}/endpoints/openapi"
        )

    def native_base_url(self, api_version: str) -> str:
        return self.native_base_url_for_location(api_version, self.location)

    def native_base_url_for_location(self, api_version: str, location: str) -> str:
        if location == "global":
            host = "aiplatform.googleapis.com"
        elif location in {"us", "eu"}:
            host = f"aiplatform.{location}.rep.googleapis.com"
        else:
            host = f"{location}-aiplatform.googleapis.com"
        return (
            f"https://{host}/{api_version}/projects/{self.project}"
            f"/locations/{location}"
        )


_IMAGE_ADAPTER_MODELS = {
    "gemini-nano-banana-2.1",
    "gemini-3.1-flash-image",
    "gemini-3.1-flash-lite-image",
    "gemini-3-pro-image",
}
_VIDEO_ADAPTER_MODELS = {
    "veo-3.1-generate-001",
    "veo-3.1-fast-generate-001",
}


@dataclass(frozen=True)
class ModelDescriptor:
    """A Model Garden catalog entry plus the route this proxy can expose."""

    id: str
    model_id: str
    publisher: str
    source_name: str
    location: str
    supported_actions: tuple[str, ...]
    model_type: str
    adapter: str | None

    @property
    def endpoint(self) -> str:
        if self.adapter == "chat":
            return "/v1/chat/completions"
        if self.adapter == "image":
            return "/v1/images/generations"
        if self.adapter == "video":
            return "/v1/videos"
        return f"/v1/model-garden/{self.publisher}/{self.model_id}"

    @property
    def request_fields(self) -> list[str]:
        if self.adapter == "chat":
            return ["messages"]
        if self.adapter == "image":
            return ["prompt", "n=1", "aspect_ratio", "image_size"]
        if self.adapter == "video":
            return ["prompt", "aspect_ratio", "duration_seconds", "resolution", "sample_count"]
        return ["action", "request"]

    def as_openai_model(self, created: int) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.model_id,
            "name": self.model_id,
            "object": "model",
            "created": created,
            "owned_by": self.publisher,
            "type": self.model_type,
            "endpoint": self.endpoint,
            "base_url": "/v1",
            "location": self.location,
            "publisher": self.publisher,
            "source_name": self.source_name,
            "supported_actions": list(self.supported_actions),
            "availability": "catalog_visible",
            "verification": "not_probed",
            "adapter": self.adapter or "native",
            "request_fields": self.request_fields,
        }


@dataclass(frozen=True)
class ModelCatalogSnapshot:
    models: tuple[ModelDescriptor, ...]
    errors: dict[str, dict[str, Any]]
    created: int

    def by_id(self) -> dict[str, ModelDescriptor]:
        result: dict[str, ModelDescriptor] = {}
        for model in self.models:
            aliases = {model.id, model.model_id, f"{model.publisher}/{model.model_id}"}
            for alias in aliases:
                result[alias.lower()] = model
        return result


class ModelDiscoveryError(RuntimeError):
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self.payload = payload
        super().__init__(f"Model Garden discovery failed with HTTP {status_code}")


class ModelCatalog:
    """Refreshes the project catalog periodically and resolves model aliases."""

    def __init__(self, ttl_seconds: float = 30.0) -> None:
        self._ttl_seconds = ttl_seconds
        self._snapshot: ModelCatalogSnapshot | None = None
        self._refreshed_at = 0.0
        self._lock = asyncio.Lock()

    async def get(
        self,
        config: Settings,
        client: httpx.AsyncClient,
        token_provider: "AdcTokenProvider",
    ) -> ModelCatalogSnapshot:
        if self._snapshot is not None and time.monotonic() - self._refreshed_at < self._ttl_seconds:
            return self._snapshot
        async with self._lock:
            if self._snapshot is not None and time.monotonic() - self._refreshed_at < self._ttl_seconds:
                return self._snapshot
            snapshot = await _discover_model_catalog(config, client, token_provider)
            self._snapshot = snapshot
            self._refreshed_at = time.monotonic()
            return snapshot

    async def resolve(
        self,
        model_id: str,
        config: Settings,
        client: httpx.AsyncClient,
        token_provider: "AdcTokenProvider",
    ) -> ModelDescriptor | None:
        snapshot = await self.get(config, client, token_provider)
        return snapshot.by_id().get(model_id.strip().lower())


def _model_parts(source_name: str) -> tuple[str, str]:
    parts = [part for part in source_name.strip("/").split("/") if part]
    publisher = "google"
    if "publishers" in parts:
        publisher_index = parts.index("publishers")
        if publisher_index + 1 < len(parts):
            publisher = parts[publisher_index + 1]
    model_id = parts[-1] if parts else source_name.strip("/")
    return publisher.lower(), model_id.split("@", 1)[0]


def _model_type(model_id: str, actions: tuple[str, ...]) -> str:
    normalized = model_id.lower()
    action_names = {action.lower() for action in actions}
    if normalized.startswith("veo-") or "video" in normalized:
        return "video"
    if any(marker in normalized for marker in ("image", "imagen", "nano-banana", "banana")):
        return "image"
    if any(marker in normalized for marker in ("embedding", "text-embedding")):
        return "embedding"
    if any(marker in normalized for marker in ("audio", "tts", "speech", "transcrib", "music", "lyria")):
        return "audio"
    if "generatecontent" in action_names or normalized.startswith(("gemini-", "claude-")):
        return "chat"
    return "other"


def _descriptor_from_model_data(model_data: Mapping[str, Any], location: str) -> ModelDescriptor | None:
    source_name = str(model_data.get("name") or "").strip()
    if not source_name:
        return None
    raw_actions = model_data.get("supportedActions") or model_data.get("supported_actions") or []
    if isinstance(raw_actions, Mapping):
        raw_actions = list(raw_actions.keys())
    elif not isinstance(raw_actions, (list, tuple)):
        return None
    actions = tuple(
        dict.fromkeys(
            action.strip()
            for action in raw_actions
            if isinstance(action, str) and action.strip()
        )
    )
    if not actions:
        return None
    publisher, model_id = _model_parts(source_name)
    if not model_id:
        return None
    model_type = _model_type(model_id, actions)
    canonical_id = model_id if publisher == "google" else f"{publisher}/{model_id}"
    normalized_model = model_id.lower()
    action_names = {action.lower() for action in actions}
    adapter: str | None = None
    if publisher == "google" and model_type == "chat" and (
        "generatecontent" in action_names or "predict" in action_names
    ):
        adapter = "chat"
    elif publisher == "google" and normalized_model in _IMAGE_ADAPTER_MODELS and (
        "generatecontent" in action_names or "predict" in action_names
    ):
        adapter = "image"
    elif publisher == "google" and normalized_model in _VIDEO_ADAPTER_MODELS and "predict" in action_names:
        adapter = "video"
    return ModelDescriptor(
        id=canonical_id,
        model_id=model_id,
        publisher=publisher,
        source_name=source_name,
        location=location,
        supported_actions=actions,
        model_type=model_type,
        adapter=adapter,
    )


async def _discover_model_catalog(
    config: Settings,
    client: httpx.AsyncClient,
    token_provider: "AdcTokenProvider",
) -> ModelCatalogSnapshot:
    headers = {
        "authorization": f"Bearer {await token_provider.token()}",
        "x-goog-user-project": config.project,
    }
    locations = list(dict.fromkeys([config.location, "us-central1"]))
    descriptors: dict[str, ModelDescriptor] = {}
    errors: dict[str, dict[str, Any]] = {}
    try:
        for publisher in config.model_garden_publishers:
            for discovery_location in locations:
                host = "aiplatform.googleapis.com" if discovery_location == "global" else f"{discovery_location}-aiplatform.googleapis.com"
                discovery_url = (
                    f"https://{host}/v1beta1/projects/{config.project}/locations/{discovery_location}"
                    f"/publishers/{publisher}/models"
                )
                page_token = None
                for _ in range(100):
                    params: dict[str, Any] = {"page_size": 300}
                    if page_token:
                        params["page_token"] = page_token
                    response = await client.get(discovery_url, params=params, headers=headers)
                    if response.status_code >= 400:
                        is_primary = publisher == "google" and discovery_location == config.location
                        if is_primary:
                            try:
                                payload = response.json()
                            except ValueError:
                                payload = {"error": {"message": response.text}}
                            raise ModelDiscoveryError(response.status_code, payload)
                        error_key = "video" if publisher == "google" and discovery_location == "us-central1" else f"{publisher}:{discovery_location}"
                        errors[error_key] = {
                            "status": response.status_code,
                            "message": f"Model Garden discovery failed for {publisher} in {discovery_location}",
                        }
                        break
                    result = response.json()
                    raw_models = result.get("publisherModels") or result.get("models") or []
                    for model_data in raw_models:
                        if not isinstance(model_data, Mapping):
                            continue
                        descriptor = _descriptor_from_model_data(model_data, discovery_location)
                        if descriptor is None:
                            continue
                        if descriptor.id not in descriptors:
                            descriptors[descriptor.id] = descriptor
                    page_token = result.get("nextPageToken")
                    if not page_token:
                        break
                else:
                    raise ValueError("Model Garden returned too many pages")
    except ModelDiscoveryError:
        raise
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        LOGGER.warning("Model Garden discovery failed: %s", exc.__class__.__name__)
        raise ModelDiscoveryError(502, {"error": {"message": "Could not discover models for this project"}}) from exc
    return ModelCatalogSnapshot(
        models=tuple(descriptors.values()),
        errors=errors,
        created=int(datetime.now(timezone.utc).timestamp()),
    )


class AdcTokenProvider:
    """Serializes ADC refreshes and refreshes shortly before expiry."""

    def __init__(
        self,
        credentials: Credentials,
        auth_request: GoogleAuthRequest,
        refresh_skew: float,
    ) -> None:
        self._credentials = credentials
        self._auth_request = auth_request
        self._refresh_skew = timedelta(seconds=refresh_skew)
        self._lock = asyncio.Lock()

    def _needs_refresh(self) -> bool:
        if not self._credentials.token:
            return True
        expiry = self._credentials.expiry
        if expiry is None:
            return False
        if expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=timezone.utc)
        return expiry <= datetime.now(timezone.utc) + self._refresh_skew

    async def token(self, *, force_refresh: bool = False) -> str:
        async with self._lock:
            if force_refresh or self._needs_refresh():
                try:
                    await asyncio.to_thread(self._credentials.refresh, self._auth_request)
                except Exception as exc:
                    LOGGER.warning("Failed to refresh ADC token: %s", exc)
                    expiry = self._credentials.expiry
                    if expiry is not None:
                        if expiry.tzinfo is None:
                            expiry = expiry.replace(tzinfo=timezone.utc)
                        if expiry > datetime.now(timezone.utc) and self._credentials.token:
                            LOGGER.info("Reusing existing valid ADC token (expires at %s)", expiry)
                            return self._credentials.token
                    raise RuntimeError(f"ADC 凭据刷新失败: {exc}") from exc
            token = self._credentials.token
            if not token:
                raise RuntimeError("ADC 未返回 access token")
            return token


def _request_headers(request: Request, token: str | None = None) -> dict[str, str]:
    headers = {
        name: value
        for name, value in request.headers.items()
        if name.lower() not in _REQUEST_HEADERS_TO_DROP
    }
    if token is not None:
        headers["authorization"] = f"Bearer {token}"
    return headers


def _response_headers(response: httpx.Response) -> dict[str, str]:
    return {
        name: value
        for name, value in response.headers.items()
        if name.lower() not in _HOP_BY_HOP_HEADERS
    }


def _format_json(text: str) -> str:
    if not text:
        return text
    try:
        import json
        parsed = json.loads(text)
        return json.dumps(parsed, indent=2, ensure_ascii=False)
    except Exception:
        return text


def _decompress_response(body: bytes, headers: Mapping[str, str] | None = None) -> bytes:
    if not body:
        return body
    content_encoding = headers.get("content-encoding", "").lower() if headers else ""
    try:
        if "gzip" in content_encoding or body.startswith(b"\x1f\x8b"):
            import gzip
            return gzip.decompress(body)
        elif "deflate" in content_encoding:
            import zlib
            try:
                return zlib.decompress(body)
            except zlib.error:
                return zlib.decompress(body, -zlib.MAX_WBITS)
        elif "br" in content_encoding:
            try:
                import brotli
                return brotli.decompress(body)
            except ImportError:
                pass
    except Exception as exc:
        LOGGER.warning("Decompression failed: %s", exc)
    return body


def _sanitize_headers(headers: Mapping[str, str]) -> dict[str, str]:
    sanitized = {}
    for name, value in headers.items():
        name_lower = name.lower()
        if (
            name_lower in {"authorization", "x-api-key", "x-goog-api-key"}
            or "signature" in name_lower
            or "auth" in name_lower
        ):
            continue
        sanitized[name] = value
    return sanitized


def _safe_decode_body(body: bytes) -> str:
    if not body:
        return ""
    decompressed = _decompress_response(body)
    try:
        return decompressed.decode("utf-8", errors="replace")
    except Exception:
        return "<binary or undecodable body>"


def _log_request(req_id: str, request: Request, req_body_str: str, log_mode: str) -> None:
    if log_mode == "full":
        LOGGER.info(
            "[%s] Received request: %s %s | Headers: %s | Body: %s",
            req_id,
            request.method,
            request.url,
            _sanitize_headers(request.headers),
            _format_json(req_body_str),
        )
    elif log_mode == "messages":
        messages = None
        if req_body_str:
            try:
                data = json.loads(req_body_str)
                if isinstance(data, dict) and "messages" in data:
                    messages = data["messages"]
            except Exception:
                pass
        if messages is not None:
            try:
                msg_str = json.dumps(messages, indent=2, ensure_ascii=False)
            except Exception:
                msg_str = str(messages)
            LOGGER.info("[%s] Request messages: %s", req_id, msg_str)
        else:
            LOGGER.info("[%s] Request Body: %s", req_id, _format_json(req_body_str))


def _log_response(
    req_id: str,
    status_code: int,
    resp_body_str: str,
    log_mode: str,
    resp_headers: Mapping[str, str] | None = None,
    req_info: tuple[Request, str] | None = None,
) -> None:
    is_blocked = (
        "content_filter" in resp_body_str
        or "promptFeedback" in resp_body_str
        or "PROHIBITED_CONTENT" in resp_body_str
        or "prompt_blocked" in resp_body_str
    )
    is_error = status_code != 200 or is_blocked

    if resp_body_str and is_blocked:
        try:
            parsed = json.loads(resp_body_str)
            if isinstance(parsed, dict):
                pf = parsed.get("promptFeedback")
                if isinstance(pf, dict) and pf.get("blockReason"):
                    LOGGER.warning(
                        "[%s] Gemini prompt blocked (input-side): blockReason=%s, message=%s, safetyRatings=%s",
                        req_id,
                        pf.get("blockReason"),
                        pf.get("blockReasonMessage"),
                        pf.get("safetyRatings", []),
                    )
                for cand in parsed.get("candidates", []):
                    fr = cand.get("finishReason")
                    if fr in {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "OTHER"}:
                        LOGGER.warning(
                            "[%s] Gemini generation blocked (output-side): finishReason=%s, safetyRatings=%s",
                            req_id,
                            fr,
                            cand.get("safetyRatings", []),
                        )
                for ch in parsed.get("choices", []):
                    fr = ch.get("finish_reason")
                    if fr in {"content_filter", "safety", "prohibited_content", "other", "prompt_blocked"}:
                        LOGGER.warning(
                            "[%s] OpenAI response finish_reason: %s",
                            req_id,
                            fr,
                        )
        except Exception:
            pass

    if log_mode == "full" or (log_mode == "errors" and is_error):
        if log_mode == "errors" and req_info is not None:
            req, body_str = req_info
            LOGGER.warning(
                "[%s] Request failed on %s %s | Request Headers: %s | Request Body: %s",
                req_id,
                req.method,
                req.url,
                _sanitize_headers(req.headers),
                _format_json(body_str),
            )
        headers_dict = dict(resp_headers) if resp_headers else {}
        LOGGER.info(
            "[%s] Completed response: Status %s | Headers: %s | Body: %s",
            req_id,
            status_code,
            headers_dict,
            _format_json(resp_body_str),
        )


def _error(status_code: int, message: str, error_type: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": error_type}},
    )


def _authorized(request: Request, expected_key: str | None) -> bool:
    if expected_key is None:
        return True
    supplied = request.headers.get("x-api-key", "")
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    return bool(supplied) and secrets.compare_digest(supplied, expected_key)


def _adc_credentials() -> Credentials:
    credentials, _ = google.auth.default(scopes=[_CLOUD_PLATFORM_SCOPE])
    return credentials


def _ensure_thought_signatures(data: dict[str, Any]) -> None:
    """Ensure assistant function calls in conversation history have a thought signature.

    Gemini 2.5 and 3 models enforce thought signatures on function calls in history.
    If missing, Vertex AI returns a 400 INVALID_ARGUMENT error. Google documents
    'skip_thought_signature_validator' as the standard fallback value.
    """
    dummy_sig = "skip_thought_signature_validator"

    messages = data.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role in {"assistant", "model"}:
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        if not isinstance(tc, dict):
                            continue
                        extra_content = tc.setdefault("extra_content", {})
                        if isinstance(extra_content, dict):
                            google_extra = extra_content.setdefault("google", {})
                            if isinstance(google_extra, dict):
                                google_extra.setdefault("thought_signature", dummy_sig)
                        tc.setdefault("thought_signature", dummy_sig)
                        tc.setdefault("thoughtSignature", dummy_sig)
                        fn = tc.get("function")
                        if isinstance(fn, dict):
                            fn.setdefault("thought_signature", dummy_sig)
                            fn.setdefault("thoughtSignature", dummy_sig)

                fn_call = msg.get("function_call")
                if isinstance(fn_call, dict):
                    fn_call.setdefault("thought_signature", dummy_sig)
                    fn_call.setdefault("thoughtSignature", dummy_sig)

    contents = data.get("contents")
    if isinstance(contents, list):
        for item in contents:
            if not isinstance(item, dict):
                continue
            parts = item.get("parts")
            if isinstance(parts, list):
                for part in parts:
                    if not isinstance(part, dict):
                        continue
                    fc = part.get("functionCall")
                    if isinstance(fc, dict):
                        fc.setdefault("thought_signature", dummy_sig)
                        fc.setdefault("thoughtSignature", dummy_sig)
                        part.setdefault("thought_signature", dummy_sig)
                        part.setdefault("thoughtSignature", dummy_sig)


def _prepare_anthropic_request(
    body: bytes,
    config: Settings,
    *,
    count_tokens: bool = False,
) -> tuple[str, bytes]:
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("请求体必须是有效的 JSON 对象") from exc
    if not isinstance(payload, dict):
        raise ValueError("请求体必须是 JSON 对象")

    client_model = payload.get("model")
    if not isinstance(client_model, str) or not client_model.strip():
        raise ValueError("缺少有效的 model 字段")
    vertex_model = config.resolve_anthropic_model(client_model.strip())

    if count_tokens:
        payload["model"] = vertex_model
        upstream_url = config.anthropic_count_tokens_url
    else:
        payload.pop("model", None)
        payload["anthropic_version"] = "vertex-2023-10-16"
        method = "streamRawPredict" if payload.get("stream") is True else "rawPredict"
        upstream_url = config.anthropic_model_url(vertex_model, method)

    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return upstream_url, encoded


def create_app(
    settings: Settings | None = None,
    *,
    credentials: Credentials | None = None,
    upstream_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        config = settings or Settings.from_env()
        adc = credentials or _adc_credentials()

        # requests and httpx both honor HTTP_PROXY/HTTPS_PROXY with trust_env enabled.
        auth_session = requests.Session()
        auth_session.trust_env = True
        try:
            from urllib3.util import Retry
            from requests.adapters import HTTPAdapter
            retry_strategy = Retry(
                total=3,
                backoff_factor=0.5,
                status_forcelist=[500, 502, 503, 504],
                raise_on_status=False,
            )
            adapter = HTTPAdapter(max_retries=retry_strategy)
            auth_session.mount("https://", adapter)
            auth_session.mount("http://", adapter)
        except Exception as exc:
            LOGGER.warning("Could not configure HTTPAdapter retry on auth_session: %s", exc)

        auth_request = GoogleAuthRequest(session=auth_session)
        token_provider = AdcTokenProvider(adc, auth_request, config.token_refresh_skew)
        timeout = httpx.Timeout(
            connect=config.connect_timeout,
            read=config.read_timeout,
            write=config.read_timeout,
            pool=config.connect_timeout,
        )
        client = httpx.AsyncClient(
            timeout=timeout,
            trust_env=True,
            follow_redirects=False,
            transport=upstream_transport,
        )
        state_store = InMemoryAgentStateStore()
        application.state.settings = config
        application.state.token_provider = token_provider
        application.state.upstream_client = client
        application.state.agent_state_store = state_store
        application.state.agent_runtime = AgentRuntime(state_store)
        application.state.model_catalog = ModelCatalog(config.model_garden_cache_seconds)
        LOGGER.info(
            "Vertex proxy ready: project=%s location=%s upstream=%s",
            config.project,
            config.location,
            config.upstream_host,
        )
        try:
            yield
        finally:
            await client.aclose()
            auth_session.close()

    application = FastAPI(
        title="Vertex AI ADC Proxy",
        version="1.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @application.get("/healthz")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/v1/healthz")
    async def openai_health() -> dict[str, str]:
        return {"status": "ok"}

    @application.head("/api/hello", status_code=204)
    async def anthropic_connection_probe() -> Response:
        return Response(status_code=204)

    @application.get("/v1/models")
    async def list_models(request: Request):
        config: Settings = request.app.state.settings
        if not _authorized(request, config.proxy_api_key):
            return _error(401, "Invalid proxy API key", "authentication_error")
        client: httpx.AsyncClient = request.app.state.upstream_client
        token_provider: AdcTokenProvider = request.app.state.token_provider
        try:
            catalog: ModelCatalogSnapshot = await request.app.state.model_catalog.get(
                config,
                client,
                token_provider,
            )
        except ModelDiscoveryError as exc:
            return JSONResponse(status_code=exc.status_code, content=exc.payload)
        return {
            "object": "list",
            "data": [model.as_openai_model(catalog.created) for model in catalog.models],
            "discovery_errors": catalog.errors,
        }

    @application.get("/v1/models/{model_id:path}")
    async def get_model(request: Request, model_id: str):
        config: Settings = request.app.state.settings
        if not _authorized(request, config.proxy_api_key):
            return _error(401, "Invalid proxy API key", "authentication_error")
        try:
            catalog: ModelCatalogSnapshot = await request.app.state.model_catalog.get(
                config,
                request.app.state.upstream_client,
                request.app.state.token_provider,
            )
        except ModelDiscoveryError as exc:
            return JSONResponse(status_code=exc.status_code, content=exc.payload)
        descriptor = catalog.by_id().get(model_id.strip().lower())
        if descriptor is None:
            return _error(404, f"Model '{model_id}' not found in the project Model Garden catalog", "invalid_request_error")
        return descriptor.as_openai_model(catalog.created)

    async def proxy(
        request: Request,
        upstream_url: str | None = None,
        *,
        prepare: Callable[[bytes, Settings], tuple[str, bytes]] | None = None,
        response_adapter: Any | None = None,
        json_response_adapter: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        preprocess_openai_model: bool = False,
        forward_query: bool = True,
        upstream_method: str | None = None,
    ):
        req_id = secrets.token_hex(4)
        config: Settings = request.app.state.settings
        log_mode = os.environ.get("VERTEX_PROXY_LOG_MODE", "full")

        body = await request.body()
        req_body_str = _safe_decode_body(body)

        if not _authorized(request, config.proxy_api_key):
            LOGGER.warning(
                "[%s] Unauthorized request: %s %s",
                req_id,
                request.method,
                request.url,
            )
            _log_response(
                req_id,
                401,
                "Invalid proxy API key",
                log_mode,
                req_info=(request, req_body_str),
            )
            return _error(401, "Invalid proxy API key", "authentication_error")

        if prepare is not None:
            try:
                upstream_url, body = prepare(body, config)
            except ValueError as exc:
                _log_response(
                    req_id,
                    400,
                    str(exc),
                    log_mode,
                    req_info=(request, req_body_str),
                )
                return _error(400, str(exc), "invalid_request_error")
        elif (
            preprocess_openai_model
            and body
            and "application/json" in request.headers.get("content-type", "").lower()
        ):
            try:
                data = json.loads(body)
                if isinstance(data, dict):
                    if "model" in data and isinstance(data["model"], str):
                        model_name = data["model"]
                        if "/" not in model_name:
                            data["model"] = f"google/{model_name}"
                    _ensure_thought_signatures(data)
                    if config.safety_settings:
                        safety_list = [dict(s) for s in config.safety_settings]
                        extra_body = data.setdefault("extra_body", {})
                        if isinstance(extra_body, dict):
                            extra_body.setdefault("safetySettings", safety_list)
                            extra_body.setdefault("safety_settings", safety_list)
                        data.setdefault("safetySettings", safety_list)
                        LOGGER.info(
                            "[%s] Request /v1 safetySettings applied (%d categories): %s",
                            req_id,
                            len(safety_list),
                            json.dumps(safety_list, ensure_ascii=False),
                        )
                    else:
                        LOGGER.info(
                            "[%s] Request /v1 safetySettings: None (using upstream defaults)",
                            req_id,
                        )
                    body = json.dumps(data, ensure_ascii=False).encode("utf-8")
                    req_body_str = _safe_decode_body(body)
            except Exception as exc:
                LOGGER.warning("Failed to preprocess request body: %s", exc)

        _log_request(req_id, request, req_body_str, log_mode)

        client: httpx.AsyncClient = request.app.state.upstream_client
        token_provider: AdcTokenProvider = request.app.state.token_provider
        if upstream_url is None:
            _log_response(
                req_id,
                500,
                "Proxy upstream URL was not prepared",
                log_mode,
                req_info=(request, req_body_str),
            )
            return _error(500, "Proxy upstream URL was not prepared", "internal_error")

        upstream_headers = _request_headers(request)
        if prepare is not None:
            upstream_headers["content-type"] = "application/json"
        method = upstream_method or request.method

        try:
            token = await token_provider.token()
            upstream_headers["authorization"] = f"Bearer {token}"
            upstream_request = client.build_request(
                method,
                upstream_url,
                params=request.query_params.multi_items() if forward_query else None,
                headers=upstream_headers,
                content=body,
            )
            response = await client.send(upstream_request, stream=True)
            if response.status_code == 401:
                await response.aclose()
                token = await token_provider.token(force_refresh=True)
                upstream_request = client.build_request(
                    method,
                    upstream_url,
                    params=request.query_params.multi_items() if forward_query else None,
                    headers={**upstream_headers, "authorization": f"Bearer {token}"},
                    content=body,
                )
                response = await client.send(upstream_request, stream=True)
        except Exception as exc:
            LOGGER.warning("Vertex upstream request failed: %s", exc.__class__.__name__)
            _log_response(
                req_id,
                502,
                f"Vertex upstream unavailable: {exc}",
                log_mode,
                req_info=(request, req_body_str),
            )
            return _error(502, "Vertex upstream unavailable", "upstream_error")

        if response.status_code == 404 and "html" in response.headers.get("content-type", "").lower():
            await response.aclose()
            err_msg = f"The requested URL '{request.url.path}' was not found on this server."
            LOGGER.warning("[%s] Upstream 404 Not Found (HTML) for %s %s", req_id, request.method, request.url.path)
            _log_response(
                req_id,
                404,
                err_msg,
                log_mode,
                req_info=(request, req_body_str),
            )
            return _error(404, err_msg, "invalid_request_error")

        if json_response_adapter is not None:
            try:
                raw_response = await response.aread()
                if response.status_code >= 400:
                    try:
                        parsed_error = json.loads(raw_response)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        parsed_error = None
                    if isinstance(parsed_error, dict):
                        error_body = parsed_error
                    else:
                        raw_message = raw_response.decode("utf-8", errors="replace").strip()
                        error_body = {
                            "error": {
                                "message": raw_message or f"Vertex returned HTTP {response.status_code}",
                                "type": "upstream_error",
                            }
                        }
                    _log_response(
                        req_id,
                        response.status_code,
                        json.dumps(error_body, ensure_ascii=False),
                        log_mode,
                        _response_headers(response),
                        req_info=(request, req_body_str),
                    )
                    return JSONResponse(status_code=response.status_code, content=error_body)
                payload = json.loads(raw_response)
                adapted = json_response_adapter(payload)
                _log_response(
                    req_id,
                    response.status_code,
                    json.dumps(adapted, ensure_ascii=False),
                    log_mode,
                    _response_headers(response),
                    req_info=(request, req_body_str),
                )
                return JSONResponse(status_code=response.status_code, content=adapted)
            except (ValueError, KeyError, TypeError) as exc:
                _log_response(req_id, 502, str(exc), log_mode, req_info=(request, req_body_str))
                return _error(502, f"Invalid Vertex JSON response: {exc}", "upstream_error")
            finally:
                await response.aclose()

        response_headers = _response_headers(response)
        if response_adapter is not None:
            response_headers = response_adapter.response_headers(response, response_headers)

        async def logged_stream_generator():
            accumulated_chunks = []
            try:
                source = (
                    response_adapter.transform(response)
                    if response_adapter is not None
                    else response.aiter_raw()
                )
                async for chunk in source:
                    accumulated_chunks.append(chunk)
                    yield chunk
            finally:
                decompressed_body = _decompress_response(
                    b"".join(accumulated_chunks), response_headers
                )
                content_type = response_headers.get("content-type", "").lower()
                charset = "utf-8"
                if "charset=" in content_type:
                    try:
                        charset = content_type.split("charset=")[-1].strip().split(";")[0]
                    except Exception:
                        charset = "utf-8"

                try:
                    resp_body_str = decompressed_body.decode(charset, errors="replace")
                except Exception:
                    resp_body_str = "<binary or undecodable response>"

                _log_response(
                    req_id,
                    response.status_code,
                    resp_body_str,
                    log_mode,
                    response_headers,
                    req_info=(request, req_body_str),
                )

        return StreamingResponse(
            logged_stream_generator(),
            status_code=response.status_code,
            headers=response_headers,
            background=BackgroundTask(response.aclose),
        )

    @application.post("/v1/responses")
    async def openai_responses(request: Request):
        req_id = secrets.token_hex(4)
        config: Settings = request.app.state.settings
        log_mode = os.environ.get("VERTEX_PROXY_LOG_MODE", "full")

        body = await request.body()
        req_body_str = _safe_decode_body(body)

        if not _authorized(request, config.proxy_api_key):
            _log_response(req_id, 401, "Invalid proxy API key", log_mode, req_info=(request, req_body_str))
            return _error(401, "Invalid proxy API key", "authentication_error")

        try:
            payload = json.loads(body)
            if not isinstance(payload, dict):
                raise ValueError("请求体必须是 JSON 对象")
            agent_req = responses_to_agent_request(payload)
        except Exception as exc:
            _log_response(req_id, 400, str(exc), log_mode, req_info=(request, req_body_str))
            return _error(400, str(exc), "invalid_request_error")

        _log_request(req_id, request, req_body_str, log_mode)
        agent_req.metadata["request_id"] = req_id

        if agent_req.previous_response_id:
            store = request.app.state.agent_state_store
            prev_state = await store.get_response_state(agent_req.previous_response_id)
            if not prev_state:
                err = f"Previous response ID '{agent_req.previous_response_id}' is invalid or expired."
                _log_response(req_id, 400, err, log_mode, req_info=(request, req_body_str))
                return _error(400, err, "invalid_request_error")
            norm_req_model = agent_req.model.removeprefix("google/")
            norm_state_model = prev_state.model.removeprefix("google/")
            if norm_req_model != norm_state_model:
                err = f"Incompatible model '{agent_req.model}' for previous response ID '{agent_req.previous_response_id}' (created with '{prev_state.model}')"
                _log_response(req_id, 400, err, log_mode, req_info=(request, req_body_str))
                return _error(400, err, "invalid_request_error")

        runtime: AgentRuntime = request.app.state.agent_runtime
        client = request.app.state.upstream_client
        token_provider = request.app.state.token_provider

        events_gen = runtime.run(agent_req, config, client, token_provider)

        if payload.get("stream") is True:
            async def logged_stream():
                accum = []
                async for chunk in stream_responses_events(events_gen, agent_req.model.removeprefix("google/")):
                    accum.append(chunk)
                    yield chunk
                resp_text = b"".join(accum).decode("utf-8", errors="replace")
                _log_response(req_id, 200, resp_text, log_mode, {"content-type": "text/event-stream; charset=utf-8"}, req_info=(request, req_body_str))

            return StreamingResponse(
                logged_stream(),
                media_type="text/event-stream; charset=utf-8"
            )
        else:
            try:
                resp_json, resp_headers = await unary_responses_event(events_gen, agent_req.model.removeprefix("google/"))
                _log_response(req_id, 200, json.dumps(resp_json, ensure_ascii=False), log_mode, resp_headers, req_info=(request, req_body_str))
                return JSONResponse(status_code=200, content=resp_json, headers=resp_headers)
            except ValueError as exc:
                _log_response(req_id, 400, str(exc), log_mode, req_info=(request, req_body_str))
                return _error(400, str(exc), "invalid_request_error")
            except Exception as exc:
                _log_response(req_id, 500, str(exc), log_mode, req_info=(request, req_body_str))
                return _error(500, str(exc), "internal_error")

    @application.post("/v1/messages")
    async def anthropic_messages(request: Request):
        req_id = secrets.token_hex(4)
        config: Settings = request.app.state.settings
        log_mode = os.environ.get("VERTEX_PROXY_LOG_MODE", "full")

        body = await request.body()
        req_body_str = _safe_decode_body(body)

        if not _authorized(request, config.proxy_api_key):
            _log_response(req_id, 401, "Invalid proxy API key", log_mode, req_info=(request, req_body_str))
            return _error(401, "Invalid proxy API key", "authentication_error")

        try:
            payload = json.loads(body)
            if not isinstance(payload, dict):
                raise ValueError("请求体必须是 JSON 对象")
            agent_req = anthropic_to_agent_request(payload, config)
        except Exception as exc:
            _log_response(req_id, 400, str(exc), log_mode, req_info=(request, req_body_str))
            return _error(400, str(exc), "invalid_request_error")

        _log_request(req_id, request, req_body_str, log_mode)
        agent_req.metadata["request_id"] = req_id

        if agent_req.previous_response_id:
            store = request.app.state.agent_state_store
            prev_state = await store.get_response_state(agent_req.previous_response_id)
            if not prev_state:
                err = f"Previous response ID '{agent_req.previous_response_id}' is invalid or expired."
                _log_response(req_id, 400, err, log_mode, req_info=(request, req_body_str))
                return _error(400, err, "invalid_request_error")
            norm_req_model = agent_req.model.removeprefix("google/")
            norm_state_model = prev_state.model.removeprefix("google/")
            if norm_req_model != norm_state_model:
                err = f"Incompatible model '{agent_req.model}' for previous response ID '{agent_req.previous_response_id}' (created with '{prev_state.model}')"
                _log_response(req_id, 400, err, log_mode, req_info=(request, req_body_str))
                return _error(400, err, "invalid_request_error")

        runtime: AgentRuntime = request.app.state.agent_runtime
        client = request.app.state.upstream_client
        token_provider = request.app.state.token_provider

        events_gen = runtime.run(agent_req, config, client, token_provider)

        if payload.get("stream") is True:
            async def logged_stream():
                accum = []
                async for chunk in stream_anthropic_events(events_gen, payload.get("model", "")):
                    accum.append(chunk)
                    yield chunk
                resp_text = b"".join(accum).decode("utf-8", errors="replace")
                _log_response(req_id, 200, resp_text, log_mode, {"content-type": "text/event-stream; charset=utf-8"}, req_info=(request, req_body_str))

            return StreamingResponse(
                logged_stream(),
                media_type="text/event-stream; charset=utf-8"
            )
        else:
            try:
                resp_json, resp_headers = await unary_anthropic_event(events_gen, payload.get("model", ""))
                _log_response(req_id, 200, json.dumps(resp_json, ensure_ascii=False), log_mode, resp_headers, req_info=(request, req_body_str))
                return JSONResponse(status_code=200, content=resp_json, headers=resp_headers)
            except ValueError as exc:
                _log_response(req_id, 400, str(exc), log_mode, req_info=(request, req_body_str))
                return _error(400, str(exc), "invalid_request_error")
            except Exception as exc:
                _log_response(req_id, 500, str(exc), log_mode, req_info=(request, req_body_str))
                return _error(500, str(exc), "internal_error")

    @application.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request):
        adapter = GeminiCountTokensAdapter()
        return await proxy(
            request,
            prepare=adapter.prepare,
            response_adapter=adapter,
            forward_query=False,
        )

    @application.post("/v1/images/generations")
    async def generate_image(request: Request):
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError("请求体必须是 JSON 对象")
            model = payload.get("model", "gemini-nano-banana-2.1")
            prompt = payload.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("prompt 必须是非空字符串")
            if model not in {"gemini-nano-banana-2.1", "gemini-3.1-flash-image", "gemini-3.1-flash-lite-image", "gemini-3-pro-image"}:
                raise ValueError("model 必须是已支持的 Gemini 图片模型")
            count = payload.get("n", 1)
            if count != 1 or isinstance(count, bool):
                raise ValueError("当前接口只支持 n=1")
            generation_config: dict[str, Any] = {
                "responseModalities": ["TEXT", "IMAGE"],
            }
            image_config = {}
            if isinstance(payload.get("aspect_ratio"), str):
                image_config["aspectRatio"] = payload["aspect_ratio"]
            if isinstance(payload.get("image_size"), str):
                image_config["imageSize"] = payload["image_size"]
            if image_config:
                generation_config["imageConfig"] = image_config
            native_body = {
                "contents": [{"role": "user", "parts": [{"text": prompt.strip()}]}],
                "generationConfig": generation_config,
            }
            url = f"{request.app.state.settings.native_base_url('v1beta1')}/publishers/google/models/{model}:generateContent"
        except (ValueError, TypeError) as exc:
            return _error(400, str(exc), "invalid_request_error")

        def prepare(_: bytes, config: Settings) -> tuple[str, bytes]:
            return url, json.dumps(native_body, ensure_ascii=False).encode("utf-8")

        def adapt_image_response(result: dict[str, Any]) -> dict[str, Any]:
            images = []
            text_parts = []
            for candidate in result.get("candidates", []):
                for part in candidate.get("content", {}).get("parts", []):
                    if isinstance(part.get("text"), str):
                        text_parts.append(part["text"])
                    image = part.get("inlineData") or part.get("inline_data")
                    if isinstance(image, dict) and isinstance(image.get("data"), str):
                        images.append({
                            "b64_json": image["data"],
                            "mime_type": image.get("mimeType") or image.get("mime_type") or "image/png",
                            "revised_prompt": "".join(text_parts).strip() or prompt.strip(),
                        })
            if not images:
                raise ValueError("Vertex returned no generated image data")
            return {"created": int(datetime.now(timezone.utc).timestamp()), "data": images}

        return await proxy(
            request,
            prepare=prepare,
            json_response_adapter=adapt_image_response,
            forward_query=False,
        )

    @application.post("/v1/videos")
    async def create_video(request: Request):
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError("请求体必须是 JSON 对象")
            model = payload.get("model", "veo-3.1-generate-001")
            prompt = payload.get("prompt")
            if model not in {"veo-3.1-generate-001", "veo-3.1-fast-generate-001"}:
                raise ValueError("model 必须是 veo-3.1-generate-001 或 veo-3.1-fast-generate-001")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("prompt 必须是非空字符串")
            instance: dict[str, Any] = {"prompt": prompt.strip()}
            if isinstance(payload.get("negative_prompt"), str):
                instance["negativePrompt"] = payload["negative_prompt"]
            parameters: dict[str, Any] = {}
            for source, target in (("aspect_ratio", "aspectRatio"), ("duration_seconds", "durationSeconds"), ("resolution", "resolution"), ("sample_count", "sampleCount"), ("seed", "seed")):
                if source in payload:
                    parameters[target] = payload[source]
            native_body = {"instances": [instance], "parameters": parameters}
            location = "us-central1"
            upstream_url = f"https://{location}-aiplatform.googleapis.com/v1/projects/{request.app.state.settings.project}/locations/{location}/publishers/google/models/{model}:predictLongRunning"
        except (ValueError, TypeError) as exc:
            return _error(400, str(exc), "invalid_request_error")

        def prepare(_: bytes, config: Settings) -> tuple[str, bytes]:
            return upstream_url, json.dumps(native_body, ensure_ascii=False).encode("utf-8")

        def adapt_video_creation(result: dict[str, Any]) -> dict[str, Any]:
            operation = result.get("name")
            if not isinstance(operation, str) or not operation:
                raise ValueError("Vertex response did not include an operation name")
            return {
                "id": operation,
                "object": "video",
                "model": model,
                "status": "completed" if result.get("done") else "processing",
                "poll_url": f"/v1/videos/{operation}",
            }

        return await proxy(request, prepare=prepare, json_response_adapter=adapt_video_creation, forward_query=False)

    @application.get("/v1/videos/{operation_id:path}")
    async def get_video(request: Request, operation_id: str):
        try:
            operation = operation_id.strip("/")
            marker = "/publishers/google/models/"
            if marker not in operation or "/operations/" not in operation:
                raise ValueError("operation_id 必须使用创建任务响应中的 id")
            expected_prefix = f"projects/{request.app.state.settings.project}/locations/us-central1"
            if not operation.startswith(expected_prefix + "/"):
                raise ValueError("operation_id 不属于当前项目的 us-central1 区域")
            model = operation.split(marker, 1)[1].split("/", 1)[0]
            if model not in {"veo-3.1-generate-001", "veo-3.1-fast-generate-001"}:
                raise ValueError("operation_id 中的模型不是受支持的 Veo 模型")
            expected_operation = f"{expected_prefix}{marker}{model}/operations/"
            if not operation.startswith(expected_operation) or not operation[len(expected_operation):] or "/" in operation[len(expected_operation):]:
                raise ValueError("operation_id 格式无效")
            request_body = {"operationName": operation}
            location = "us-central1"
            upstream_url = f"https://{location}-aiplatform.googleapis.com/v1/projects/{request.app.state.settings.project}/locations/{location}/publishers/google/models/{model}:fetchPredictOperation"
        except ValueError as exc:
            return _error(400, str(exc), "invalid_request_error")

        def prepare(_: bytes, config: Settings) -> tuple[str, bytes]:
            return upstream_url, json.dumps(request_body).encode("utf-8")

        def adapt_video_operation(result: dict[str, Any]) -> dict[str, Any]:
            done = bool(result.get("done"))
            if "error" in result:
                status = "failed"
            elif done:
                status = "completed"
            else:
                status = "processing"
            response = result.get("response") or {}
            videos = response.get("videos", []) if isinstance(response, dict) else []
            if not videos and isinstance(response, dict):
                videos = response.get("generatedVideos", [])
            if not videos and isinstance(response, dict):
                videos = [video for prediction in response.get("predictions", []) if isinstance(prediction, dict) for video in prediction.get("videos", [])]
            return {
                "id": result.get("name", operation),
                "object": "video",
                "status": status,
                "done": done,
                "error": result.get("error"),
                "data": [
                    {
                        "uri": item.get("gcsUri") or item.get("uri") or (item.get("video") or {}).get("uri"),
                        "b64_json": item.get("bytesBase64Encoded") or (item.get("video") or {}).get("bytesBase64Encoded"),
                        "mime_type": item.get("mimeType", "video/mp4"),
                    }
                    for item in videos
                    if isinstance(item, dict)
                ],
            }

        return await proxy(
            request,
            prepare=prepare,
            json_response_adapter=adapt_video_operation,
            forward_query=False,
            upstream_method="POST",
        )

    @application.post("/v1/model-garden/{model_id:path}")
    async def model_garden_proxy(request: Request, model_id: str):
        config: Settings = request.app.state.settings
        if not _authorized(request, config.proxy_api_key):
            return _error(401, "Invalid proxy API key", "authentication_error")
        try:
            descriptor = await request.app.state.model_catalog.resolve(
                model_id,
                config,
                request.app.state.upstream_client,
                request.app.state.token_provider,
            )
            if descriptor is None:
                return _error(404, f"Model '{model_id}' was not found in the project Model Garden catalog", "invalid_request_error")
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError("请求体必须是 JSON 对象")
            action = payload.get("action")
            if action is None and len(descriptor.supported_actions) == 1:
                action = descriptor.supported_actions[0]
            if not isinstance(action, str) or not action.strip():
                raise ValueError("请求体必须包含 action，且 action 必须来自 supported_actions")
            action_match = next(
                (candidate for candidate in descriptor.supported_actions if candidate.lower() == action.strip().lower()),
                None,
            )
            if action_match is None:
                raise ValueError(
                    f"action '{action}' 不受模型支持，可用 action: {', '.join(descriptor.supported_actions)}"
                )
            native_request = payload.get("request")
            if not isinstance(native_request, dict):
                raise ValueError("请求体必须包含 request JSON 对象")
            upstream_url = (
                config.native_base_url_for_location("v1beta1", descriptor.location)
                + f"/publishers/{descriptor.publisher}/models/{descriptor.model_id}:{action_match}"
            )
            body = json.dumps(native_request, ensure_ascii=False).encode("utf-8")
        except (ValueError, TypeError) as exc:
            return _error(400, str(exc), "invalid_request_error")
        except ModelDiscoveryError as exc:
            return JSONResponse(status_code=exc.status_code, content=exc.payload)

        def prepare(_: bytes, __: Settings) -> tuple[str, bytes]:
            return upstream_url, body

        return await proxy(
            request,
            prepare=prepare,
            json_response_adapter=lambda payload: payload,
            forward_query=False,
        )

    @application.api_route(
        "/v1/{path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    )
    async def openai_proxy(request: Request, path: str):
        config: Settings = request.app.state.settings
        return await proxy(
            request,
            f"{config.openai_base_url}/{path}",
            preprocess_openai_model=True,
        )

    @application.api_route(
        "/vertex/{api_version}/{path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    )
    async def native_proxy(request: Request, api_version: str, path: str):
        if api_version not in {"v1", "v1beta1"}:
            return _error(404, "Only v1 and v1beta1 are supported", "invalid_request_error")
        config: Settings = request.app.state.settings
        return await proxy(request, f"{config.native_base_url(api_version)}/{path}")

    return application


app = create_app()
