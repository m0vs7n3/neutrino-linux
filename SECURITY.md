# Security policy

## Supported versions

| Version | Supported |
|---|:---:|
| `v0.3.x` (latest release) | ✅ |
| `< v0.3` | ❌ |

Please reproduce findings on the latest `master` or the latest release before
reporting.

## Reporting a vulnerability

**Do not open a public issue for security problems.** Use GitHub's private
vulnerability reporting:

1. Open the repository's **Security** tab.
2. Click **Report a vulnerability** (GitHub Security Advisories).
3. Include affected version/commit, reproduction steps, impact and any
   suggested fix.

Reports are acknowledged on a best-effort basis; this is a volunteer project
with no bug-bounty program.

## Scope

In scope for this repository:

- the Python HTTP server (`tools/neutrino.py serve`) — request parsing/framing,
  authentication, Host/Origin/CORS checks, path/header handling, denial of
  service through resource limits;
- the native weights loader (`FV51MAC1` parsing in `src/fv51_weights.cpp`) and
  C ABI (`src/ffi.cpp`);
- build/install/download scripts (`scripts/`) — checksum verification, file
  handling, launcher permissions;
- bundled tokenizer/chat-template assets or docs that could cause unsafe
  behavior in a default setup.

Usually out of scope:

- **Model output quality, hallucinations or refusals** from the underlying
  checkpoint;
- a server intentionally exposed to an untrusted network without setting
  `--api-key`, `--cors-origin`, `--allowed-host` or a reverse proxy;
- arbitrary local denial of service by running multiple model processes on a
  memory-constrained machine;
- third-party model weights or the proprietary Fermion SDK/runtime;
- the known limitations documented in the README (no speculative decoding,
  simplified K4/V2 KV, non-streaming `/v1/responses`).

## Security model (defaults)

- `serve` binds `127.0.0.1:8000` only (never 8080/8090).
- API authentication is optional (`--api-key` / `NEUTRINO_API_KEY`).
- CORS is denied by default (`--cors-origin` enables a specific origin or `*`).
- Requests from unknown `Host` headers and foreign `Origin` headers are
  rejected (`--allowed-host` permits reverse-proxy hostnames).
- Request bodies are capped (`--max-body-bytes`, default 32 MiB), handler
  threads are bounded, and the single generation slot uses a queue timeout.
- Prompt text is checked against a context-derived character budget before
  Jinja rendering/tokenization; concurrent validation (body read/parse/
  validate/tokenize) is capped at `min(max_request_threads, 4)`, and raw
  body/text buffers are released promptly after JSON parsing.
- Ambiguous/duplicate `Content-Length`/`Transfer-Encoding` framing, invalid
  JSON, non-finite numbers and malformed headers are rejected.
- Queued requests poll for a closed client and release their handler slot; a
  valid TCP half-closed reader is not cancelled (one legal `100 Continue`
  interim probe only when queue wait sees FIN), and server-side cancellation
  emits a sanitized terminal SSE error event when the client is still present.
- Weights are loaded read-only from a user-supplied path and validated before
  execution: manifest numbers must be finite and integral in range, tensor
  bounds/shapes are checked, and every `embed.tier_of_tok`/`embed.row_of_tok`
  entry must map to an existing row in tiers 0/1/2/3; decode repeats the
  bounds check defensively. Download writes a mode-0600 `mktemp` file in the
  destination directory, removes it on failure/interrupt, refuses symlink or
  non-regular destinations, and verifies SHA-256 before the atomic rename.
- After an engine/GPU failure the server reports `/health` 503 and exits so a
  supervisor (e.g. systemd `Restart=on-failure`) can restart it.
