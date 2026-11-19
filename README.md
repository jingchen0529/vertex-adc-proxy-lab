# Vertex AI ADC Proxy Lab

**通过一套受保护的 OpenAI 风格接口调用 Vertex AI Gemini 与 Veo。** 服务端使用 Google Application Default Credentials（ADC），客户端只需要代理地址和代理 Key。

**Call Vertex AI Gemini and Veo through a protected, OpenAI-style API.** The server authenticates with Google Application Default Credentials (ADC); clients only need the proxy URL and proxy key.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Vertex AI](https://img.shields.io/badge/Google-Vertex%20AI-4285F4?logo=googlecloud&logoColor=white)](https://cloud.google.com/vertex-ai)
[![License](https://img.shields.io/badge/License-see%20LICENSE-lightgrey)](LICENSE)

本项目是 [SinerZ1/VertexADCProxy](https://github.com/SinerZ1/VertexADCProxy) 的个人改造副本。Python 导入包仍为 `vertex_proxy`。

This is a personal adaptation of [SinerZ1/VertexADCProxy](https://github.com/SinerZ1/VertexADCProxy). The Python import package remains `vertex_proxy`.

## 功能一览 | What You Get

| 接口 / API | 用途 / Purpose | 模型类型 / Model type |
|---|---|---|
| `GET /v1/models` | 动态查询 Model Garden 并返回路由元数据 / Discover Model Garden dynamically and return routing metadata | Chat、Image、Video、Embedding、其他 / Other |
| `POST /v1/chat/completions` | OpenAI 兼容聊天与流式响应 / OpenAI-compatible chat and streaming | Gemini chat |
| `POST /v1/responses` | OpenAI Responses API / OpenAI Responses API | Gemini chat、工具调用 / tools |
| `POST /v1/images/generations` | Gemini 图片生成，返回 Base64 / Gemini image generation, returns Base64 | Gemini image |
| `POST /v1/videos` | 提交 Veo 长任务 / Submit a Veo long-running job | Veo |
| `GET /v1/videos/{operation_id}` | 查询 Veo 任务状态与结果 / Poll Veo job status and result | Veo |
| `POST /v1/messages` | Anthropic Messages 到 Gemini 的协议转换 / Anthropic Messages translation to Gemini | Gemini chat |
| `POST /v1/model-garden/{model_id}` | 按目录声明的 action 调用任意已发现模型 / Call any discovered model with its catalog action | Model Garden 原生格式 / Native format |
| `/vertex/v1/*`, `/vertex/v1beta1/*` | Vertex 原生 REST 透传 / Vertex native REST passthrough | 按原生 API / Native API |

`/v1/models` 不再依赖启动脚本中的固定模型列表。代理会按 `VERTEX_MODEL_GARDEN_PUBLISHERS` 和区域查询项目当前可见的 Model Garden 目录，只保留声明了 `supportedActions` 的条目，并返回 `type`、`publisher`、`supported_actions`、`endpoint`、`location` 和请求字段。`availability: catalog_visible` 表示目录可见且代理知道如何路由，`verification: not_probed` 表示尚未为避免消耗模型额度而自动发起真实推理。已实现适配器的 Gemini 聊天、图片和 Veo 模型会进入对应的便捷接口，其他模型会进入 `/v1/model-garden/{model_id}` 原生路由。

动态发现不等于所有模型都使用同一种请求协议。第三方模型、Embedding、音频模型和新发布模型可能只支持 `predict`、`rawPredict` 或其他 action，客户端必须按目录返回的 `supported_actions` 和模型文档构造 `request`。目录发现不等于成功推理；IAM 权限、地区、配额、模型生命周期和计费仍由 Google Cloud 项目决定。

`/v1/models` no longer depends on a fixed model list in the launcher. The proxy queries the project-visible Model Garden catalog for the publishers and locations configured by `VERTEX_MODEL_GARDEN_PUBLISHERS`, keeps entries with declared `supportedActions`, and returns `type`, `publisher`, `supported_actions`, `endpoint`, `location`, and request fields. `availability: catalog_visible` means the entry is visible and routable by the proxy. `verification: not_probed` means the proxy has not sent a real inference request automatically, so it does not consume model quota. Gemini chat, image, and Veo entries with built-in adapters use their convenience endpoints. Other models use `/v1/model-garden/{model_id}` with the native request shape.

Dynamic discovery does not make every model OpenAI-compatible. Third-party, embedding, audio, and newly released models may expose only `predict`, `rawPredict`, or another action. Clients must construct the `request` body from the returned `supported_actions` and the model's documentation. A catalog entry is a routable candidate, not proof that a real inference request will succeed. IAM, region, quota, model lifecycle, and billing remain subject to the Google Cloud project.

`VERTEX_MODEL_GARDEN_PUBLISHERS` 默认是 `google`。需要查询其他 Model Garden 发布商时，可在启动前设置逗号分隔的发布商名称，例如 `google,anthropic`；如果该发布商或区域不允许目录查询，结果会放在 `discovery_errors` 中。

`VERTEX_MODEL_GARDEN_PUBLISHERS` defaults to `google`. To query other Model Garden publishers, set a comma-separated list before startup, such as `google,anthropic`. If a publisher or region cannot be queried, the response reports it in `discovery_errors`.

目录默认缓存 30 秒，避免每次客户端刷新都重复请求 Google。设置 `VERTEX_MODEL_GARDEN_CACHE_SECONDS=0` 可改为每次请求都重新查询，生产环境建议保留短缓存。

The catalog is cached for 30 seconds by default so client refreshes do not repeat the Google request. Set `VERTEX_MODEL_GARDEN_CACHE_SECONDS=0` to query on every request. A short cache is recommended in production.

## Windows 快速开始 | Windows Quick Start

推荐在已配置 ADC 的 Windows 用户下运行。PowerShell 启动脚本会选择项目 `oceanic-abacus-514523-c0`、生成并以 Windows DPAPI 保存代理 Key。默认聊天与图片服务监听 `10101`；Veo 使用独立的 `us-central1` 服务，监听 `10102`。

Run under the Windows user that owns the configured ADC. The PowerShell launcher selects project `oceanic-abacus-514523-c0` and creates a proxy key protected with Windows DPAPI. Chat and image APIs listen on `10101`; Veo uses a separate `us-central1` process on `10102`.

以下命令均从仓库根目录执行。 / Run the following commands from the repository root.

### 1. 安装依赖 | Install

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

如尚未配置 Google ADC，使用同一 Windows 用户登录：

If ADC has not been configured, sign in as the same Windows user:

```powershell
gcloud auth application-default login
```

### 2. 启动 Gemini 聊天与图片 | Start Chat and Images

在第一个 PowerShell 窗口中：

In the first PowerShell window:

```powershell
.\Start-VertexADCProxy.ps1
```

### 3. 启动 Veo | Start Veo

在第二个 PowerShell 窗口中：

In a second PowerShell window:

```powershell
.\Start-VertexADCProxy.ps1 -Profile Veo
```

本机健康检查：

Local health checks:

```powershell
curl.exe --noproxy "*" -sS http://127.0.0.1:10101/healthz
curl.exe --noproxy "*" -sS http://127.0.0.1:10102/healthz
```

查看同一把代理 Key：

Print the shared proxy key:

```powershell
$key = ( .\Start-VertexADCProxy.ps1 -ShowKey ).Trim()
```

`sk-...` 是本代理的客户端访问 Key，不是 Google API Key。两个服务共用该 Key。不要将 Key 提交到 Git、粘贴到公开渠道，或通过未加密 HTTP 暴露给不可信网络。

`sk-...` is this proxy's client access key, not a Google API key. Both processes share it. Do not commit it, post it publicly, or expose it over unencrypted HTTP to untrusted networks.

## 模型发现 | Discover Models

```powershell
curl.exe --noproxy "*" -sS http://127.0.0.1:10101/v1/models `
  -H "Authorization: Bearer $key"
```

返回项示例 / Example item:

```json
{
  "id": "gemini-nano-banana-2.1",
  "type": "image",
  "endpoint": "/v1/images/generations",
  "base_url": "/v1",
  "location": "global",
  "publisher": "google",
  "supported_actions": ["predict"],
  "availability": "catalog_visible",
  "verification": "not_probed",
  "adapter": "image",
  "request_fields": ["prompt", "n=1", "aspect_ratio", "image_size"]
}
```

客户端按 `endpoint` 和 `adapter` 调用。没有便捷适配器的模型会返回类似 `/v1/model-garden/google/some-model` 的原生路由。Veo 从 `us-central1` 目录查询。Model Garden 查询需要当前 ADC 对应项目具有读取目录的权限。如果 Veo 区域不可查询，响应会在 `discovery_errors.video` 中说明；目录标记不能代替一次真实生成请求。

Route clients by `endpoint` and `adapter`. Models without a convenience adapter expose a native route such as `/v1/model-garden/google/some-model`. Veo is discovered in `us-central1`. Model Garden discovery requires permission to read the directory for the ADC project. If the Veo region cannot be queried, the response reports it in `discovery_errors.video`. A catalog entry is not a substitute for a real inference request.

### 动态原生调用 | Dynamic Native Calls

调用目录中的任意模型时，把目录返回的 `id`、`supported_actions` 和模型原生请求体放进统一包装：

To call any discovered model, use its `id`, one of its `supported_actions`, and the model's native request body:

```powershell
curl.exe --noproxy "*" -sS http://127.0.0.1:10101/v1/model-garden/google/future-image-model `
  -H "Authorization: Bearer $key" `
  -H "Content-Type: application/json" `
  -d '{"action":"predict","request":{"instances":[{"prompt":"A cinematic landscape at sunrise"}]}}'
```

The proxy resolves the model and publisher from the live catalog, selects the model's declared action, and sends the `request` object to the matching Vertex native URL. If a model is not in the current catalog or the action is not declared, the proxy returns a client error before making an inference call. For a model that has a built-in adapter, prefer the adapter endpoint because it translates the request and response into the client-friendly format.

## 聊天 | Chat

```powershell
curl.exe --noproxy "*" -sS http://127.0.0.1:10101/v1/chat/completions `
  -H "Authorization: Bearer $key" `
  -H "Content-Type: application/json" `
  -d '{"model":"gemini-4-carbon","messages":[{"role":"user","content":"Reply only: OK"}],"max_tokens":64,"stream":false}'
```

聊天模型由项目目录动态发现。启动脚本默认清除 `VERTEX_MODELS`，因此不会再把 7 个固定名称写死。保留这个变量只为兼容旧的 GUI 配置，它不会改变目录发现结果，也不会增加 Google 项目实际可用的模型。

Chat models are discovered from the project catalog. The launcher clears `VERTEX_MODELS` by default, so it no longer hardcodes seven names. The variable remains only for compatibility with the older GUI configuration. It does not change catalog discovery and cannot grant access to models that the Google project cannot use.

## 图片生成 | Image Generation

`n` 当前只支持 `1`。图片由 Vertex 返回为 Base64，客户端需自行解码保存。

`n` currently supports only `1`. Vertex returns the image as Base64; the client decodes and saves it.

```powershell
$image = curl.exe --noproxy "*" -sS http://127.0.0.1:10101/v1/images/generations `
  -H "Authorization: Bearer $key" `
  -H "Content-Type: application/json" `
  -d '{"model":"gemini-nano-banana-2.1","prompt":"A cinematic landscape of Nairobi at sunrise","n":1,"aspect_ratio":"16:9","image_size":"1K"}' | ConvertFrom-Json

[IO.File]::WriteAllBytes("image.png", [Convert]::FromBase64String($image.data[0].b64_json))
```

响应中的 `data[].mime_type` 标识实际图片格式。当前接口面向文本生成图片，不提供图片编辑或远程图片 URL 输入。

`data[].mime_type` identifies the returned image format. This endpoint generates images from text; image editing and remote image URL inputs are not implemented.

## 视频生成 | Video Generation

Veo 使用异步长任务。提交后按响应中的 `poll_url` 查询，直到状态为 `completed` 或 `failed`。完成数据可能包含 GCS URI 或 Base64 视频；此代理不下载 GCS 对象。

Veo runs asynchronously. Poll the returned `poll_url` until the status is `completed` or `failed`. Completed data may contain a GCS URI or Base64 video; the proxy does not download GCS objects.

```powershell
$job = curl.exe --noproxy "*" -sS http://127.0.0.1:10102/v1/videos `
  -H "Authorization: Bearer $key" `
  -H "Content-Type: application/json" `
  -d '{"model":"veo-3.1-fast-generate-001","prompt":"A cinematic aerial shot over Nairobi at sunrise","aspect_ratio":"16:9","duration_seconds":8,"resolution":"720p","sample_count":1}' | ConvertFrom-Json

$job
curl.exe --noproxy "*" -sS "http://127.0.0.1:10102$($job.poll_url)" `
  -H "Authorization: Bearer $key"
```

可用模型为目录中具备预测能力且本代理支持的 Veo 3.1 和 Veo 3.1 Fast。每次轮询都会请求 Google；客户端应设置轮询间隔和总超时。

Available models are Veo 3.1 and Veo 3.1 Fast when the project catalog reports prediction support and the proxy has an adapter. Each poll calls Google; clients should set a polling interval and an overall timeout.

## 其他客户端 | Other Clients

### OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:10101/v1",
    api_key="YOUR_PROXY_KEY",
)

response = client.chat.completions.create(
    model="gemini-4-carbon",
    messages=[{"role": "user", "content": "Hello"}],
)
print(response.choices[0].message.content)
```

### Claude Code / Anthropic Messages

本代理可以把 `/v1/messages` 请求转换到 Gemini。客户端显示的 Claude Code 模型名只是客户端选项；这不会让 Vertex 项目获得 Anthropic Claude 模型权限。

The proxy can translate `/v1/messages` requests to Gemini. A Claude Code model label is only a client-side option; it does not grant the Vertex project access to Anthropic Claude models.

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:10101"
$env:ANTHROPIC_AUTH_TOKEN = $key
$env:ANTHROPIC_MODEL = "claude-code-gemini"
$env:ANTHROPIC_CUSTOM_MODEL_OPTION = "claude-code-gemini"
$env:ANTHROPIC_CUSTOM_MODEL_OPTION_NAME = "Gemini via Vertex Proxy"
claude
```

确保代理以 `VERTEX_ANTHROPIC_BACKEND=gemini` 启动。不要同时设置 `CLAUDE_CODE_USE_VERTEX=1`，否则 Claude Code 会绕开本代理。

Start the proxy with `VERTEX_ANTHROPIC_BACKEND=gemini`. Do not set `CLAUDE_CODE_USE_VERTEX=1`, which bypasses this proxy.

## 安全与公网访问 | Security and Public Access

- 公网部署时启用 `VERTEX_PROXY_API_KEY`，并通过 HTTPS 反向代理或受控 VPN 暴露服务。
- `0.0.0.0` 会监听所有网卡；同时配置 Windows 防火墙和云安全组，限制来源地址。
- ADC 凭据留在运行代理的机器或工作负载身份中，不发送给客户端。
- 日志模式可设为 `errors` 或 `none`，避免记录敏感请求正文。
- `/healthz` 只检查进程健康；它不验证模型权限、配额或账单。

- Set `VERTEX_PROXY_API_KEY` for public deployments and expose the service through HTTPS or a controlled VPN.
- `0.0.0.0` listens on all interfaces; configure Windows Firewall and cloud security rules to restrict source addresses.
- Keep ADC credentials on the proxy host or workload identity; never send them to clients.
- Use `errors` or `none` logging to avoid recording sensitive request bodies.
- `/healthz` checks process health only; it does not verify model access, quota, or billing.

## 配置参考 | Configuration

| 变量 / Variable | 用途 / Purpose |
|---|---|
| `GOOGLE_CLOUD_PROJECT` | Vertex 项目 ID / Vertex project ID |
| `VERTEX_LOCATION` | Gemini 聊天/图片位置，如 `global` / Gemini chat and image location, e.g. `global` |
| `VERTEX_PROXY_API_KEY` | 客户端代理 Key / Client proxy key |
| `VERTEX_MODEL_GARDEN_PUBLISHERS` | Model Garden 动态目录的发布商，默认 `google` / Publishers queried by dynamic Model Garden discovery, default `google` |
| `VERTEX_MODEL_GARDEN_CACHE_SECONDS` | 目录缓存秒数，默认 `30`，`0` 表示每次刷新 / Catalog cache seconds, default `30`, `0` refreshes every request |
| `VERTEX_MODELS` | 旧 GUI 配置兼容字段，不控制目录发现 / Legacy GUI compatibility field, not catalog discovery |
| `VERTEX_ANTHROPIC_BACKEND` | `/v1/messages` 后端：`gemini` 或 `claude` / `/v1/messages` backend |
| `VERTEX_ANTHROPIC_GEMINI_MODEL` | Anthropic 转换模式所用 Gemini / Gemini model for Anthropic translation |
| `VERTEX_PROXY_LOG_MODE` | 日志模式：`full`、`messages`、`errors`、`none` / Logging mode |
| `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY` | 可选上游网络代理 / Optional upstream network proxy |

Veo 服务由 `-Profile Veo` 启动，固定使用 `us-central1`；无需另设 `VERTEX_LOCATION`。

The `-Profile Veo` process uses `us-central1`; no separate `VERTEX_LOCATION` setting is needed.

## 开发与测试 | Development and Tests

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[test]'
.\.venv\Scripts\pytest -q
```

测试使用模拟 ADC 和上游传输，不会调用真实 Vertex API，也不会产生模型费用。

Tests use mocked ADC and upstream transport. They do not call the live Vertex API or incur model charges.

## Docker 容器 | Docker

项目包含 Dockerfile；使用容器时自行提供 ADC/工作负载身份、项目、区域和代理 Key。不要把个人 ADC 文件复制进镜像。生产环境优先使用工作负载身份。

The repository includes a Dockerfile. When running in a container, provide ADC/workload identity, project, location, and proxy key. Do not copy personal ADC files into the image; prefer Workload Identity in production.

```bash
docker build -t vertex-adc-proxy-lab .
docker run --rm -p 8000:8000 \
  -e GOOGLE_CLOUD_PROJECT \
  -e VERTEX_LOCATION \
  -e VERTEX_PROXY_API_KEY \
  -e VERTEX_MODEL_GARDEN_PUBLISHERS \
  -e VERTEX_MODELS \
  vertex-adc-proxy-lab
```

## License and Attribution

请查看仓库中的许可证文件。本项目基于 [SinerZ1/VertexADCProxy](https://github.com/SinerZ1/VertexADCProxy) 修改。

See the repository license file. This project is adapted from [SinerZ1/VertexADCProxy](https://github.com/SinerZ1/VertexADCProxy).
