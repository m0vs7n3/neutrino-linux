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
- Ambiguous/duplicate `Content-Length`/`Transfer-Encoding` framing, invalid
  JSON, non-finite numbers and malformed headers are rejected.
- Weights are loaded read-only from a user-supplied path and validated before
  execution; download checksum is verified before the final rename.
- After an engine/GPU failure the server reports `/health` 503 and exits so a
  supervisor (e.g. systemd `Restart=on-failure`) can restart it.
