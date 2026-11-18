# Gemini Image and Veo API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add client-ready Gemini image generation and Veo video job APIs and remove Claude aliases from the model catalog.

**Architecture:** Keep the existing Gemini chat list and Vertex native REST forwarding. Add narrow adapters in `vertex_proxy/app.py` that use the existing authenticated proxy helper and project-scoped native URL builder. Veo jobs remain Vertex long-running operations and are polled through `fetchPredictOperation`.

**Tech Stack:** Python 3.10+, FastAPI, httpx, pytest/TestClient.

**Spec:** `docs/superpowers/specs/2026-11-18-gemini-image-veo-api-design.md`

## Global Constraints

- Preserve the `vertex_proxy` import package and existing ADC transport.
- Require `VERTEX_PROXY_API_KEY` whenever configured, using existing authentication semantics.
- Keep Veo location `us-central1`; image generation uses the configured Vertex location.
- Do not expose credentials in returned payloads or logs.

## Review Focus

- Malformed or unsupported model IDs must return a client error without calling upstream; cover in image and video tests.
- Operation names must be URL-safe and passed as a JSON `operationName`, not interpolated unsafely into arbitrary paths; cover with slash-containing names.
- Upstream errors and incomplete operations must remain distinguishable; cover both polling states and error responses.
- Missing image parts must not produce a false successful empty image list; cover with a malformed successful upstream response.
- Authentication must protect every new endpoint; cover missing/incorrect key.

---

### Task 1: Gemini-only model catalogue

**Files:** `vertex_proxy/app.py`, `tests/test_app.py`

- [ ] Replace alias-focused test with a test asserting only configured Gemini IDs are returned and `GET /v1/models/claude-...` returns 404.
- [ ] Run the focused test and confirm it fails because aliases are currently emitted/accepted.
- [ ] Remove alias generation and alias-to-Gemini resolution from model list/detail handlers.
- [ ] Run the focused test and confirm it passes.

### Task 2: Image generation endpoint

**Files:** `vertex_proxy/app.py`, `tests/test_app.py`

- [ ] Add tests for authenticated success/request conversion/base64 extraction, invalid model or prompt, missing image parts, upstream error, and missing-key rejection.
- [ ] Run the focused tests and confirm the endpoint is missing.
- [ ] Implement `POST /v1/images/generations`, using the existing proxy helper with a prepared native URL/body; return OpenAI-style `data` entries with `b64_json`, `mime_type`, and `revised_prompt`.
- [ ] Run image tests and confirm they pass.

### Task 3: Veo submit and poll endpoints

**Files:** `vertex_proxy/app.py`, `tests/test_app.py`

- [ ] Add tests for authenticated submission, model validation, upstream operation wrapping, URL-safe poll IDs, incomplete polling, completed result, upstream error, and missing-key rejection.
- [ ] Run the focused tests and confirm the endpoints are missing.
- [ ] Implement `POST /v1/videos` with Veo 3.1 allowlist and `us-central1` URL; implement `GET /v1/videos/{operation_id}` using the model-scoped `:fetchPredictOperation` method.
- [ ] Run Veo tests and confirm they pass.

### Task 4: Documentation and Windows instructions

**Files:** `README.md`, `AGENTS.md`

- [ ] Document routes, JSON payloads/responses, Veo async polling, Windows env configuration, and copy-paste curl.exe examples.
- [ ] Verify examples name only Gemini chat models and explain Veo region/long-running semantics.

### Task 5: Full verification

- [ ] Run `.venv311/bin/pytest -q` and confirm the complete suite passes.
- [ ] Run `git diff --check` and inspect final diff/status.
- [ ] Report automated verification separately from live GCP validation, which is not run here.
