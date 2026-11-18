# Gemini 图片与 Veo 视频接口设计

## 意图

在 VertexADCProxy Lab 中提供面向普通客户端的 Google Gemini 图片生成与 Veo 视频生成接口，并让 `/v1/models` 仅展示 Gemini 模型，消除会被误认为真实 Claude 模型的别名。

## 目标

- `/v1/models` 只返回 `VERTEX_MODELS` 配置项；单模型查询拒绝 `claude-*` 别名。
- `POST /v1/images/generations` 接受 OpenAI 风格 `model`、`prompt`、`n`，调用 Gemini 原生 `generateContent`，以 OpenAI 风格 `data[].b64_json` 返回图片。
- `POST /v1/videos` 提交 Veo 3.1 长任务，返回代理轮询 URL。
- `GET /v1/videos/{operation_id}` 调用 Veo `fetchPredictOperation` 并返回状态、错误或生成视频 URI。
- 上述端点复用代理 Key、ADC、统一错误与上游传输。

## 非目标

- 不提供假设为 OpenAI 标准的视频接口；视频采用本项目明确的 `/v1/videos` 提交及轮询契约。
- 不下载或代理转存生成的视频；完成后将 Vertex/GCS 返回的 URI 交给客户端。
- 不声称模型访问权限、配额或创业赠金抵扣已经获准。

## 接口约定

图片请求字段：`model`（默认 `gemini-nano-banana-2.1`）、`prompt`（必填）、`n`（1 至 4，默认 1）、可选 `aspect_ratio`、`image_size`。上游使用 `responseModalities: ["TEXT", "IMAGE"]` 与 `candidateCount`；适配器提取 `inlineData` 图片并输出 `b64_json` 和 MIME 类型。

视频请求字段：`model`（默认 `veo-3.1-generate-001`，允许 `veo-3.1-fast-generate-001`）、`prompt`（必填）、可选 `aspect_ratio`、`duration_seconds`、`resolution`、`sample_count`、`negative_prompt`、`seed`。代理上游位置固定 `us-central1`，发 `:predictLongRunning`；响应包含 `id`、`status`、`poll_url`、`model`。

轮询端点接受 Vertex 返回的完整 operation 名称作为 URL-safe 路径段（或由响应提供的 id），调用同模型的 `:fetchPredictOperation`，返回 `status`、`done`、`error` 和完成时的生成结果/URI。

## 方法

只扩展当前 `/vertex/{api_version}/{path}` 已有原生 REST 转发链路：为图片及视频增加窄范围的请求/响应适配端点。相比要求客户端自行构造原生请求，这让 OpenAI 客户端更容易集成；同时保留原生端点供高级功能使用。

## 验收

- 回归测试确认模型列表和详情均无 Claude 别名。
- 图片测试验证代理鉴权、模型 allowlist、请求转换、Base64 响应提取、上游错误传播。
- Veo 测试验证长任务提交的模型/位置/参数，安全轮询上游 operation、完成 URI、未完成状态和上游错误。
- 全量 pytest 通过；未使用真实 GCP 凭证的集成测试不替代用户项目中的线上模型/配额/账单核验。
