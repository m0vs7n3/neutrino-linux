<p align="center">
  <img src="assets/brand/banner.svg" alt="neutrino-linux — real Neutrino-2 inference, native on Linux" width="100%">
</p>

<p align="center">
  <a href="https://github.com/m0vs7n3/neutrino-linux/actions/workflows/ci.yml"><img src="https://github.com/m0vs7n3/neutrino-linux/actions/workflows/ci.yml/badge.svg?branch=master" alt="CI"></a>
  <a href="https://github.com/m0vs7n3/neutrino-linux/releases/latest"><img src="https://img.shields.io/github/v/release/m0vs7n3/neutrino-linux?style=flat-square&color=22d3ee&label=release" alt="Latest release"></a>
  <img src="https://img.shields.io/badge/platform-Linux%20aarch64-0f172a?style=flat-square" alt="Platform: Linux aarch64">
  <img src="https://img.shields.io/badge/Vulkan-1.3%20Aurora-3b82f6?style=flat-square" alt="Vulkan 1.3 Aurora">
  <img src="https://img.shields.io/badge/python-3.11%2B-f59e0b?style=flat-square" alt="Python 3.11+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/code%20license-MIT-22c55e?style=flat-square" alt="Code license: MIT"></a>
  <a href="MODEL_LICENSE.md"><img src="https://img.shields.io/badge/model%20license-Fermion%20Community%201.1-8b5cf6?style=flat-square" alt="Model license: Fermion Community License 1.1"></a>
</p>

<p align="center">
  <strong>Native Linux/aarch64 inference for the real <code>FermionResearch/Neutrino-2</code> checkpoint.</strong><br>
  No macOS. No FEX. No substitutes.
</p>

`neutrino-linux` is a C++20 engine and Python frontend that `mmap`s the real
4.84 GB `FV51MAC1` checkpoint, parses its 1,149-tensor directory and codebooks,
implements the 48-pass looped MoE + block-attention-residual graph, and runs it
natively with **Vulkan Aurora** on Apple M5 Linux (plus a CPU NEON fallback).
It ships a polished CLI and an OpenAI-compatible HTTP server with live SSE
streaming, tool-call parsing, prompt-state caching, and reproducible
real-weight verification.

**At a glance:** 25.1–25.5 tok/s prefill on a 1K prompt, ~26.9 tok/s short
decode, 19.8–20.3 / 16.6–17.7 / 13.9–14.0 / 10.0–10.3 tok/s at 16K / 32K /
65K / 131K positions, 980 MiB KV at 131K, and exact recall of an identifier
buried in an 8K-token prompt (final-tree run: 326.8 s). All numbers are
measured on real weights on the machine above; see
[Performance](#performance) and [`docs/benchmarks.json`](docs/benchmarks.json).

> [!NOTE]
> **Status: v0.3.0 — usable end-to-end on real weights.** Speculative decoding
> and exact Fermion `k4v2`/`k3v2` bitstream compatibility are **not**
> implemented — see [Limitations and not-yet-met gates](#limitations-and-not-yet-met-gates).
> New in 0.3.0: prompt-state cache for multi-turn reuse, LM-head skipping on
> prompt tokens, CPU NEON kernels, stricter weights loading, and hardened
> Vulkan/HTTP paths ([release notes](https://github.com/m0vs7n3/neutrino-linux/releases/tag/v0.3.0)).

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#using-the-cli">CLI</a> ·
  <a href="#openai-compatible-server">HTTP API</a> ·
  <a href="#architecture-overview">Architecture</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#testing-and-verification">Verification</a> ·
  <a href="#documentation-map">Docs</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

## Highlights

- **Real model, real weights** — verifies and loads the 1,149-tensor
  `FV51MAC1` checkpoint; no mocked or synthetic weights in end-to-end runs.
- **Two backends, one graph**
  - **Vulkan Aurora** — full GPU-resident token graph: all 48 passes plus the
    LM head in a single compute submission per token, 4.62 GB of weights
    uploaded in 4 chunks, compressed global KV.
  - **CPU NEON** — fp32-accumulating reference path with NEON NF4/NF5/NF3
    matvecs and fp16 KV, usable anywhere aarch64 Linux + Vulkan loader are
    available (scalar fallback on x86_64).
  - `--backend auto` (default) picks Vulkan when it initializes and falls back
    to CPU otherwise.
- **Native performance work** — fused compute shaders for block residual /
  message gate / RMSNorm / R51 / router, attention prep and store, output
  projection + sconv + residual, SwiGLU + R51; single-dispatch 8-expert
  hybrid-VQ MoE; persistent mapped scratch; compact Hadamard-rotated K4/V2
  global KV.
- **Frontend and server** — `neutrino chat`, `neutrino bench`,
  `neutrino serve`; OpenAI-compatible `/v1/chat/completions`,
  `/v1/completions`, non-streaming `/v1/responses`, `/v1/models`, `/health`,
  `/metrics`; live token-by-token SSE; tool-call parsing; stop strings; auth;
  bounded single-generation queue; cancellation; CORS; JSON request logging;
  TOML config; systemd user unit template.
- **Prompt-state cache** — snapshots local KV rings and conv states at prompt
  end (~184 MiB) and restores them for later turns that share the prompt
  prefix, including conversations where generated reasoning is not echoed
  back. Exact repeated prompts reuse saved logits.
- **Reproducible checks** — synthetic kernel tests, strict Vulkan-vs-CPU
  matvec parity, full-graph parity, a 394-check offline regression suite,
  server/frontend tests, an 8K needle test, and captured evidence in
  [`docs/verification.md`](docs/verification.md) and
  [`docs/benchmarks.json`](docs/benchmarks.json).

## Requirements

| Component | Needed for | Notes |
|---|---|---|
| Linux **aarch64** | everything | Developed and measured on Apple M5 (G17G C0), Arch Linux ARM / Aurora. |
| Apple M5 + Mesa **Vulkan Aurora** driver | GPU path | Tested with Aurora; CPU fallback works without a working Aurora device. |
| C++20 compiler (`g++`/`gcc`, NEON) | build | Tested with GCC 16.1.1. CMake uses native architecture flags (`-mcpu=native` on aarch64, `-march=native` on x86_64), so build on the machine you will run on. |
| CMake ≥ 3.20, Ninja (or Make) | build | `cmake -S . -B build -G Ninja ...` is the tested path. |
| `glslc` (shaderc) | build | Compiles 33 GLSL compute shaders to embedded SPIR-V (Vulkan 1.3); hybrid-VQ R=4..8 variants included. |
| Vulkan loader + headers | build and runtime | `CMakeLists.txt` requires `find_package(Vulkan)` even for CPU-only use; runtime uses the loader and Aurora ICD when present. |
| Python **3.11+** (tested 3.13.18) | CLI/server | Needed for `tomllib`; packages `tokenizers>=0.20,<1.0`, `jinja2`, `numpy` live in the project `.venv`. |
| Real weights | everything real | `models/neutrino-2-mac.weights`, 4,841,920,896 bytes, SHA-256 below; **gitignored**, not redistributed. |

Machine notes: the reference machine has **14 GiB unified memory**; run **only
one model process at a time**. The checkpoint is distributed by Fermion
Research for `FermionResearch/Neutrino-2` under the Fermion Community License
1.1 (full text in [`MODEL_LICENSE.md`](MODEL_LICENSE.md); see also
[`NOTICE`](NOTICE)). Weights are not covered by this repo's MIT license and
are not redistributed here.

## Quickstart

**TL;DR** (once prerequisites below are installed):

```bash
git clone https://github.com/m0vs7n3/neutrino-linux.git
cd neutrino-linux
python3 -m venv .venv
.venv/bin/pip install 'tokenizers>=0.20,<1.0' jinja2 numpy
./scripts/download_weights.sh
./scripts/install_local.sh
neutrino chat --backend vulkan --no-thinking "What is 2+2? Answer with the number."
```

### 1. Clone and install Python dependencies

```bash
git clone https://github.com/m0vs7n3/neutrino-linux.git
cd neutrino-linux

# Option A: uv (recommended in the original environment)
uv venv .venv
uv pip install --python .venv/bin/python 'tokenizers>=0.20,<1.0' jinja2 numpy

# Option B: plain venv + pip
python3 -m venv .venv
.venv/bin/python -m pip install 'tokenizers>=0.20,<1.0' jinja2 numpy
```

### 2. Install build prerequisites

Install a C++20 compiler, CMake, Ninja, `glslc`/shaderc, the Vulkan loader and
headers, and (for the GPU path) the Vulkan Aurora ICD through your distribution
or the Aurora/Mesa setup for your image. On the reference machine:
`g++ 16.1.1`, `cmake 4.5.2`, `glslc 2026.5`, Python 3.13.18.

### 3. Build and smoke-test the native code

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j "$(nproc)"
./build/test_kernels        # pure synthetic kernels; no GPU or weights needed
```

Build outputs include `build/neutrino_cpu`, `build/libneutrino_ffi.so`, and
`build/{test_kernels,test_vulkan,test_graph,bench_graph}`.

### 4. Place the real weights

Put the checkpoint at `models/neutrino-2-mac.weights` (relative to the repo
root), or point to it with `--weights PATH` / `NEUTRINO_WEIGHTS`. The file is
covered by `models/*.weights` in `.gitignore` and is **not** part of this
repository.

To download it on an aarch64 Linux machine, use the helper script (it fetches
from the `FermionResearch/Neutrino-2` distribution, resumes partial downloads,
and verifies the SHA-256; override the source with `NEUTRINO_WEIGHTS_URL` if
needed, and note that downloading means accepting the Fermion Community
License 1.1):

```bash
./scripts/download_weights.sh                    # or: ./scripts/download_weights.sh /path/to/weights
# or simply place an existing neutrino-2-mac.weights at models/neutrino-2-mac.weights
```

Always verify the file before running:

```bash
sha256sum models/neutrino-2-mac.weights
# 08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2

stat -c '%s bytes' models/neutrino-2-mac.weights
# 4841920896 bytes

.venv/bin/python tools/inspect_weights.py models/neutrino-2-mac.weights
# VALIDATION PASSED: 100% of tensors parsed cleanly.
```

### 5. Install the `neutrino` launcher (optional)

`scripts/install_local.sh` is portable (it locates the repo from its own
path), builds the project, installs `libneutrino_ffi.so` under
`~/.local/lib/neutrino-linux/`, and writes a `~/.local/bin/neutrino` wrapper
that uses this repo's `.venv`:

```bash
./scripts/install_local.sh                    # honours PREFIX, JOBS, NEUTRINO_PYTHON
# or, without installing:
.venv/bin/python tools/neutrino.py --help
```

The rest of the README writes `neutrino ...`; if you did not install the
launcher, substitute `.venv/bin/python tools/neutrino.py ...` (run from the
repo root).

## Using the CLI

Pass common options (`--backend`, `--ctx`, `--threads`, `--weights`, `--lib`,
`--kv-mode`, `--config`) to the subcommand, e.g. `neutrino chat --backend ...`;
`--config` may also be given before the subcommand. `--backend` is `auto`
(default), `vulkan`, or `cpu`; `--ctx` defaults to 8192 and `--threads` to 4.
Reasoning effort is one of `none|minimal|low|medium|high|xhigh|max` (or a
number in `[0, 0.99]`).

```bash
# Chat (default effort for chat is medium)
neutrino chat --backend vulkan --ctx 8192 --threads 2 --effort medium \
  "What is 17 * 23? Think step by step, then give the final answer."

# Greedy/no-thinking chat; CPU fallback
neutrino chat --backend cpu --ctx 8192 --threads 4 --effort none --no-thinking \
  "Write a Python function sum_squares(n) ..."

# Show reasoning, token stats, or machine-readable output
neutrino chat --show-thinking --stats "What is 2+2?"
neutrino chat --json --max-tokens 16 --temperature 0 "What is 6*7?"

# Benchmark prefill/decode (bench defaults: effort none, temp 0, max-tokens 32)
neutrino bench --backend vulkan --ctx 512 --threads 2 --max-tokens 32 --temperature 0 \
  "What is 2+2? Answer with the number."

# OpenAI-compatible server (default listen: 127.0.0.1:8000)
.venv/bin/python tools/neutrino.py serve --backend vulkan --host 127.0.0.1 --port 8000 \
  --ctx 8192 --threads 2 --warmup
```

The native low-level CLI needs no Python and takes token IDs directly (token
IDs in, top logits/benchmark out):

```bash
# token IDs in, timings + top logits out
./build/neutrino_cpu --backend vulkan --ctx 8192 --threads 2 --tokens 200000,1775

# benchmark steps (1 warmup step then N steps, reports tok/s and peak RSS)
./build/neutrino_cpu --backend vulkan --ctx 8192 --threads 2 --bench 16
# other flags: --weights PATH, --no-logits, NEUTRINO_WEIGHTS / --backend cpu
```

## OpenAI-compatible server

Start `neutrino serve` (see [Quickstart](#quickstart) or the launcher install
above), then query it with plain HTTP. The default port is **8000**; the server
never touches 8080 or 8090 (used by other local services on the reference
machine).

**Non-streaming request:**

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "neutrino-2",
    "messages": [{"role": "user", "content": "What is 6*7? Answer with the number."}],
    "reasoning_effort": "none",
    "max_tokens": 16,
    "temperature": 0
  }'
```

The response has the usual OpenAI `choices`/`usage` shape plus `fermion_stats`
(prefill/decode timing, `spec_active: false`). With the real weights on the
Vulkan backend, this returns `content: "42"` and `finish_reason: "stop"`.

**Live SSE streaming:**

```bash
curl -N -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "neutrino-2",
    "messages": [{"role": "user", "content": "What is 6*7? Answer with the number."}],
    "reasoning_effort": "none",
    "max_tokens": 16,
    "temperature": 0,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

SSE chunks are emitted **live, token by token** (not batched after
completion): an initial role chunk, `delta` chunks for `reasoning_content` /
`content` (tool calls only once complete), a final chunk with `finish_reason`
(no non-standard `usage` field), a separate `choices: []` usage chunk when
`stream_options.include_usage` is true, then `data: [DONE]`. A captured live
CPU-backend chunk stream (trimmed request ID/fields) looks like:

```text
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"4"},"finish_reason":null}]}
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":46,"completion_tokens":2,"total_tokens":48}}
data: [DONE]
```

Quick checks:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/metrics | head
```

Supported chat request fields include `messages`, `reasoning_effort` (also
`reasoning.effort`), `enable_thinking`, `max_tokens` /
`max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop`,
`thinking_budget`, `tools`, `tool_choice`, `stream`, `stream_options`, and
`n` (only `1`). Endpoints, error envelopes, auth/CORS, queue semantics, TOML
config and the systemd unit are specified in **[`docs/api.md`](docs/api.md)**.

## systemd user service

`scripts/neutrino.service` is a template user unit that runs
`~/.local/bin/neutrino serve --config ~/.config/neutrino/config.toml`. Install
the launcher first (Quickstart step 5), then:

```bash
mkdir -p ~/.config/neutrino ~/.config/systemd/user
cat > ~/.config/neutrino/config.toml <<'EOF'
host = "127.0.0.1"
port = 8000
ctx = 8192
threads = 2
backend = "auto"
effort = "medium"
max_tokens = 1024
api_key = ""
queue_timeout = 120.0
kv_mode = "k4v2"
EOF

cp scripts/neutrino.service ~/.config/systemd/user/neutrino.service
systemctl --user daemon-reload
systemctl --user enable --now neutrino.service
systemctl --user status neutrino.service
journalctl --user -u neutrino.service -f
```

The server keeps one generation slot, restarts on failure after 3 s, handles
`SIGTERM` gracefully, and logs the serving URL at startup. If your launcher or
checkout is not at the default paths, edit `ExecStart` (and `Documentation`)
in the copied unit.

## Configuration

Precedence is **CLI flag > environment variable > TOML config > built-in
default**. The default config path is `~/.config/neutrino/config.toml`; a
missing default file is ignored, while an explicitly supplied missing path is
an error. Config keys may sit at top level or under a `[server]` table;
**unknown keys are rejected with a config error**. `--log-json` and `--warmup`
are CLI-only flags. `NEUTRINO_ROOT` optionally overrides the repo root used
for default assets/weights/lib when the frontend is launched from elsewhere.

| Setting | CLI | Environment | TOML key | Default | Notes |
|---|---|---|---|---|---|
| Config file | `--config PATH` | `NEUTRINO_CONFIG` | — | `~/.config/neutrino/config.toml` if present | Missing explicit path is an error. |
| Weights | `--weights PATH` | `NEUTRINO_WEIGHTS` | `weights` | `models/neutrino-2-mac.weights` | Relative to repo root for the Python frontend. |
| Native library | `--lib PATH` | `NEUTRINO_LIB` | `lib` | `build/libneutrino_ffi.so` (installed launcher: `~/.local/lib/neutrino-linux/libneutrino_ffi.so`) | `libneutrino_ffi.so`. |
| Context length | `--ctx N` | — | `ctx` | `8192` | Must be ≥ 2; KV scales with it. |
| CPU threads | `--threads N` | — | `threads` | `4` | Must be ≥ 1; used by CPU math and frontend helpers. |
| Backend | `--backend cpu\|vulkan\|auto` | — | `backend` | `auto` | `auto` falls back to CPU if Vulkan init fails. |
| KV mode | `--kv-mode k4v2\|fp16` | `NEUTRINO_KV_MODE` | `kv_mode` | `k4v2` | Vulkan global KV: compressed K4/V2 or fp16 A/B. Also maps to `N2_KV_MODE` for native binaries; fp16 does not fit 131K on 14 GiB. |
| Reasoning effort | `--effort E` | — | `effort` | `medium` (`chat`/`serve`), `none` (`bench`) | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or 0..0.99. |
| Max new tokens | `--max-tokens N` | — | `max_tokens` | `1024` (`chat`/`serve`), `32` (`bench`) | Server default when a client omits `max_tokens`. |
| Host | `--host ADDR` | `NEUTRINO_HOST` | `host` | `127.0.0.1` | `serve` only. |
| Port | `--port PORT` | `NEUTRINO_PORT` | `port` | `8000` | `serve` only; avoid 8080/8090. |
| API key | `--api-key KEY` | `NEUTRINO_API_KEY` | `api_key` | empty (auth off) | `--api-key ""` disables auth. Protects `/v1/*` except health/metrics. |
| Queue timeout | `--queue-timeout S` | — | `queue_timeout` | `120` | Max wait for the one generation slot; `0` fails fast with 429. |
| CORS origin | `--cors-origin ORIGIN` | — | `cors_origin` | none | Web origin that may use the server from a browser, or `*`. |
| Host names | `--allowed-host NAME` | — | `allowed_hosts` | none | Names clients may use besides `localhost` and IP addresses. |
| Request body limit | `--max-body-bytes N` | — | `max_body_bytes` | `33554432` (32 MiB) | Larger bodies get HTTP 413. |
| Output ceiling | `--max-new-ceiling N` | — | `max_new_ceiling` | none | Clamps client-requested output tokens. |
| Client timeout | `--client-timeout S` | — | `client_timeout` | `60` | Socket read/write timeout. |
| Request thread cap | `--max-request-threads N` | — | `max_request_threads` | `32` | Max concurrent HTTP handler threads (`1..512`); excess connections get HTTP 503 `too_many_requests`. |
| JSON request log | `--log-json` | — | — | off | One JSON object per request line on stderr. |
| Warmup | `--warmup` | — | — | off | Run one tiny model step before reporting ready. |

Invalid values (unknown backend/effort/kv_mode, unknown config keys, bad TOML,
`ctx < 2`, `threads < 1`, port out of range, non-positive timeout) exit with
status 2 and a `neutrino: error: ...` message. See
[`docs/troubleshooting.md`](docs/troubleshooting.md) for fixes.

## Architecture overview

```mermaid
flowchart TB
    subgraph FE["Python frontend · tools/neutrino.py"]
        direction LR
        CLI["CLI · chat / bench"]
        HTTP["OpenAI HTTP + SSE"]
        CORE["Tokenizer · chat template · sampler · parser"]
        CLI --> CORE
        HTTP --> CORE
    end

    subgraph ABI["C ABI"]
        LIB["libneutrino_ffi.so"]
    end

    subgraph CPP["C++20 engine"]
        W["FV51Weights · mmap + codebooks"]
        CPU["EngineCPU · NEON kernels · fp16 KV"]
        VK["Vulkan Aurora · full GPU token graph"]
        W --> CPU
        W --> VK
        CPU --> VK
    end

    CKPT["models/neutrino-2-mac.weights · 4.84 GB · FV51MAC1"] --> W
    CORE --> LIB
    LIB --> CPU
    LIB --> VK
```

One token flows through:

```text
embedding decode + RMSNorm (CPU) → mapped scratch
  → pre-loop physical layers L00..L05                    (6 passes)
  → loop iteration 0: L06..L17, no message gate          (12 passes)
  → iterations 1 & 2: derive 12 messages from previous iteration,
    restore pre-loop residual, L06..L17 with message gates (24 passes)
  → tail physical layers L18..L23                        (6 passes)
  → final block-attention residual → RMSNorm → R51
  → LM head tiers (NF4, NF3, hybrid VQ, fp16 rows) → softcap/permutation
  → logits to sampler (Python) or top-logits printout (native CLI)
```

On the Vulkan path, embedding is copied into the mapped scratch buffer on the
CPU; all 48 passes and the LM head are recorded into **one command buffer per
token** and submitted once. CPU only does the embedding lookup, waits on the
fence, and scatters/softcaps the final logits over 4 host threads.

Key details are covered in **[`docs/architecture.md`](docs/architecture.md)**:
pipeline/dataflow, fused stages, KV layouts (fp16 ring + compressed K4/V2),
every compute shader, threading, the C ABI, and the frontend's streaming
pipeline. The reverse-engineered model format and math are in
[`docs/spec.md`](docs/spec.md); the draft-head spec (not implemented) is in
[`docs/draft_head.md`](docs/draft_head.md).

## Performance

All results below are real-weight measurements on the machine described above
(Apple M5 G17G C0, Arch Linux ARM, Mesa Vulkan Aurora, 14 GiB unified memory),
using the final compressed-KV build. The canonical machine-readable table is
[`docs/benchmarks.json`](docs/benchmarks.json); full captured logs are in
[`docs/verification.md`](docs/verification.md) §7.

| Workload | Backend | Result | Peak RSS / KV |
|---|---|---:|---|
| 1,019-token prefill (985 user tokens; 82× filler sentence), greedy | Vulkan full GPU graph, compressed KV | **25.10 tok/s** (40.601 s) final build | graph allocation* |
| 8-token decode from the same run | Vulkan full GPU graph, compressed KV | **26.92 tok/s** (0.297 s) | graph allocation* |
| Context 16,384, position 16,381 | Vulkan full GPU graph, compressed KV | **19.8–20.3 tok/s** (47.5–48.6 ms/token) | KV 246 MiB, RSS 7,631–7,748 MiB |
| Context 32,768, position 32,765 | Vulkan full GPU graph, compressed KV | **16.6–17.7 tok/s** (53.7–55.7 ms/token) | KV 380 MiB, scratch 136 MiB, RSS 7,830–8,127 MiB |
| Context 65,536, position 65,533 | Vulkan full GPU graph, compressed KV | **13.9–14.0 tok/s** (67.9–69.9 ms/token) | KV 580 MiB, scratch 140 MiB, RSS 7,810–8,613 MiB |
| Context 131,072, position 131,069 | Vulkan full GPU graph, compressed KV | **10.0–10.3 tok/s** (95.9–97.9 ms/token) | KV **980 MiB**, scratch 146 MiB, RSS 8,652–9,365 MiB |
| Real 8K needle: 8,016-token prompt, `ctx 12288` | Vulkan full GPU graph, compressed KV | recalled **`739184`** exactly; 326.8 s end-to-end on final tree (earlier 358.4 s) | — |
| `2+2` / coding / reasoning prompts, `--threads 4` | CPU NEON (fp32 math, fp16 KV) | historical pre-NEON range ~0.6–1.3 tok/s (e.g. 1.21 prefill / 1.07 decode on `2+2`) | — |

\* Unified-memory Vulkan allocation: 4.62 GB uploaded weights in 4 chunks,
136–146 MiB graph scratch at 32K–131K (small weights, L0/L51/R51 tables,
hybrid codebooks and attention partials), 3 MiB conv states, plus the KV
buffer. `vkAllocateMemory` succeeded with the desktop session running;
`maxAlloc=137.44 GB`.

**Method notes — read before comparing numbers.**

- **1K prefill / short decode:** real prefill + generation through
  `.venv/bin/python tools/neutrino.py bench --backend vulkan --ctx 2048 --max-tokens 8 --no-thinking`
  on a `The quick brown fox jumps over the lazy dog.` × 82 prompt. Prompt
  tokens include the chat template (985 user tokens → 1019 total); finish
  reason is `length` (8 generated tokens). Greedy.
- **32K / 65K / 131K rows:** produced by `tests/bench_graph.cpp`
  (`./build/bench_graph <ctx> 0 1 <ctx-2>`). It allocates the full KV buffer
  at the requested context, runs one token at the target position, and
  reports GPU submit→fence time for all 48 passes + LM head. These are
  **kernel-level position-stepped timings**; KV slots beyond the position
  were not filled by a full prefill.
- **8K needle:** full real prefill + generation via
  `scripts/needle_test.py --backend vulkan --ctx 12288 --threads 4 --fillers 420`
  (prompt chars 49336, 8016 tokens, elapsed 326.8 s on the final v0.3.0 tree,
  including load/prefill/decode; an earlier round measured 358.4 s). The
  prompt buries a neutral numeric archive identifier near the start; the
  compressed-KV graph answered `739184`.
- **CPU:** earlier verification runs (before the v0.3.0 NEON NF4/NF5/NF3
  kernels) measured 1.21 tok/s prefill / 1.07 tok/s decode on `2+2`,
  1.24 / 1.27 on a coding prompt, and 1.24 / 1.14 on a reasoning prompt
  (`--threads 4`). Exact numbers vary by prompt, system load and run. A
  synthetic NF4 microbenchmark measured ~4.9× scalar-vs-NEON on one core.
- **v0.3.0 additions:** `docs/verification.md` §10 records the final-tree
  checks (matvec/graph parity, parity gate, prompt-snapshot smoke, 8K needle in
  326.8 s, 16/16 real-CPU server tests) run under heavy unrelated external
  CPU load; quiet-condition throughput numbers above are historical and were
  not re-benchmarked in that loaded window.

**Verification gates** (from `docs/benchmarks.json`):

| Gate | Status |
|---|---|
| 1K prefill ≥ 25 tok/s | **MET** — 25.10 tok/s on 1,019 tokens (range 25.1–25.5 across runs) |
| Decode ≥ 10 tok/s at 16K | **MET with margin** — 19.8–20.3 tok/s at 16K; 10.0–10.3 tok/s at 131K (position-stepped) |
| KV at 131K ≤ 1.1 GiB | **MET** — 980 MiB |
| Peak RSS ≤ 10 GiB at 32K / 65K / 131K | **MET** — max observed 8,127 / 8,613 / 9,365 MiB |
| 8K needle exact recall | **MET** — `739184` from 8,016-token prompt |
| Spec decode with real Neutrino-2-Draft | **NOT MET** — not implemented |
| Exact `k4v2`/`k3v2` Fermion bitstream | **NOT MET** — simplified per-token K4/V2; no separate `k3v2` mode |

> Historical numbers in `docs/verification.md` §6.2 (pre-compressed-KV and
> earlier pre-reboot runs) differ from the final build; §7 is the final
> post-reboot verification and supersedes them.

## Compressed KV: memory and quality

Global passes use a simplified **per-token K4/V2** cache in the Vulkan graph:
per token, per KV head, K is Hadamard-rotated and quantized to 4-bit (LM4
centroids) and V to 2-bit (LM2 centroids), with fp16 per-token std scales
(800 bytes/token/pass: 512 B K + 256 B V + 32 B scales). Local passes keep an
fp16 1152-slot ring (~180 MiB fixed). Eight global passes × 800 B = 6.4 KiB
per context token.

| `--ctx` | KV cache (measured) | Graph scratch | Peak RSS | Decode (position-stepped) |
|---:|---:|---:|---:|---:|
| 32,768 | 380 MiB | 136 MiB | 7,830–8,127 MiB | 16.6–17.7 tok/s |
| 65,536 | 580 MiB | 140 MiB | 7,810–8,613 MiB | 13.9–14.0 tok/s |
| 131,072 | **980 MiB** | 146 MiB | 8,652–9,365 MiB | 10.0–10.3 tok/s |

The local ring is ~180 MiB fixed; the compressed global part scales at
~6.4 KiB per context token (8 passes × 800 B). All three contexts stay below
the 10 GiB peak-RSS gate, and 131K KV stays below the 1.1 GiB target.
**Only one model process should run at a time on a 14 GiB machine.**

Quality: the reference is the fp32 / fp16-KV CPU engine; the GPU graph uses
compressed global KV. Kernel-level parity of every Vulkan matvec against the
CPU math is strict (max diff ~1e-6; attention/projections ≤ 4.65e-6, MoE
≤ 6.6e-7, head ≤ 4.1e-6). End-to-end single-token top-8 token IDs match, with
logits differing by ≤ ~2e-3 from fp32 accumulation order.

Full-graph `test_graph` steps on the final v0.3.0 tree
(`docs/verification.md` §10):

| Step token | Max logit diff | Cosine | Top-1 equal |
|---:|---:|---:|:---:|
| 0 | 1.347 | 0.9995112 | yes |
| 9707 | 2.175 | 0.9987552 | yes |
| 13 | 1.737 | 0.9994455 | yes |

Parity fixtures (`tests/test_parity.py`, final tree): `prompt_2plus2` — greedy
tokens identical, max diff 3.045, cosine 0.99384232; `embedding_tiers` —
greedy tokens identical, max diff 3.609, cosine 0.99726943. Slight variation
from earlier reports comes from NEON/FMA accumulation order on the CPU
reference; both stay well inside the parity gate.

With `N2_KV_MODE=fp16` (or `--kv-mode fp16` / `NEUTRINO_KV_MODE=fp16`) the
graph's global KV returns to fp16 for A/B comparison: max logit diff
0.013–0.21, cosine 0.999989–0.9999999; step 1 has a discrete expert-routing
flip that changes top-1 there, while the compressed-KV result keeps top-1
equal. fp16 global KV is too large for 131K on a 14 GiB machine.

This format is **not byte-compatible** with Fermion's reference `k4v2`/`k3v2`
bitstream and does not implement block whitening, hash signs, sink/tail tiers,
or a separate `k3v2` mode; see [`docs/compressed_kv.md`](docs/compressed_kv.md).

## Testing and verification

The repository keeps captured evidence in [`docs/verification.md`](docs/verification.md)
and [`docs/benchmarks.json`](docs/benchmarks.json). Do **not** run heavy GPU or
real-weight tests concurrently with another model process.

```bash
# Build-time / CPU-only checks (no weights, no GPU)
./build/test_kernels
./scripts/validate_shaders.sh
.venv/bin/python tests/test_frontend.py
.venv/bin/python tests/test_harness.py
./scripts/deep_test.sh                                        # 394 offline checks
NEUTRINO_SKIP_SLOW=1 .venv/bin/python tests/test_server.py   # fast suite, ~4 s

# Real-weight GPU checks (healthy Aurora GPU; one model process at a time)
./build/test_vulkan models/neutrino-2-mac.weights   # strict kernel parity vs CPU
./build/test_graph  models/neutrino-2-mac.weights   # full graph vs CPU tolerance
./build/bench_graph 131072 0 1 131070               # KV, RSS, position-stepped decode
.venv/bin/python tests/test_parity.py               # CPU vs Vulkan fixed fixtures

# Real CPU generation tests (~75 s quiet; slower under CPU load)
.venv/bin/python tests/test_server.py               # 16 tests incl. non-stream + live SSE

# Real 8K needle, full prefill + generation
.venv/bin/python scripts/needle_test.py --backend vulkan --ctx 12288 --fillers 420

# Full verification helper (portable; flags below)
RUN_VULKAN=1 ./scripts/verify_all.sh                # adds real-weight GPU suite
RUN_FULL=1   ./scripts/verify_all.sh                # adds slow real CPU generation tests
```

`scripts/verify_all.sh` builds, runs synthetic kernels, frontend tests,
fuzz/error-handling tests, the fast fake-engine harness
(`tests/test_harness.py`), the 394-check offline suite
(`scripts/deep_test.sh`), and fast server tests, then validates weights if
present; with `RUN_VULKAN=1` it runs real-weight kernel and graph parity plus
graph benchmarks; with `RUN_FULL=1` it runs the slow real generation server
suite. `.github/workflows/ci.yml` runs the offline shader validation, build,
fast tests and deep suite on both `ubuntu-latest` (x86_64) and
`ubuntu-24.04-arm` (aarch64).
`./build/test_vulkan` and `./build/test_graph` check parity on real weights;
`tests/test_vulkan.cpp` reports max diffs around 1e-6 and cosine 1.000000 on
the matvec checks, while `tests/test_graph.cpp` checks the compressed-KV
tolerance (identical top-1 tokens, high cosine).

Real-weight output samples from `docs/verification.md`:

| Prompt | Backend | Result |
|---|---|---|
| `What is 2+2? Answer with the number.` (`effort=none`, greedy) | CPU / Vulkan | `4` then EOS |
| `What is 6*7? Answer with the number.` via `/v1/chat/completions` | Vulkan | `"42"`, `finish_reason: "stop"` |
| `Write a Python function sum_squares(n) ... Output only the Python code.` (`effort=none`, greedy) | CPU / Vulkan | identical Python code block: `def sum_squares(n): return sum(i * i for i in range(1, n + 1))` |
| `What is 17 * 23? Think step by step, then give the final answer.` (`effort=medium`) | Vulkan | reasons `17*20 + 17*3 = 340 + 51 = 391`; ends with `391` |
| `Prove that there are infinitely many primes of the form 4k + 3.` (`effort=medium`, short budget) | Vulkan | starts the standard `N = 4p1...pn - 1` proof; hits token budget (`finish=length`) |

The 8K needle run and the final post-reboot verification are in
[`docs/verification.md`](docs/verification.md) §7.

## Project layout

| Path | Purpose |
|---|---|
| `src/fv51_weights.{hpp,cpp}` | `FV51MAC1` mmap loader, JSON manifest/tensor directory, codebook expansion, inverse LM-head permutation |
| `src/kernels_cpu.{hpp,cpp}` | CPU math: embedding, RMSNorm, R51 rotations, block AttnRes, message gates, sconv, NF4/NF5/NF3 + hybrid VQ matvecs, LM head |
| `src/engine_cpu.{hpp,cpp}` | 48-pass execution schedule, KV caches, attention, MoE router/experts, optional Vulkan graph/batched acceleration |
| `src/vulkan_backend.{hpp,cpp}` | Vulkan Aurora backend: 4.62 GB weight upload, full GPU-resident token graph, compressed/fp16 global KV, LM head, mapped scratch |
| `src/shaders/*.comp` | 33 GLSL compute shaders (NF4/NF5/NF3, hybrid VQ r4–r8, fused block/gate/norm/R51/router, attention, compressed KV store/dequant, LM head); embedded as SPIR-V at build time |
| `src/ffi.cpp` | C ABI (`libneutrino_ffi.so`) consumed by the Python frontend via `ctypes` |
| `src/main_cpu.cpp` | Native CLI (`build/neutrino_cpu`) for token/logit/benchmark debugging without Python |
| `tools/neutrino.py` | CLI (`chat`, `bench`, `serve`), tokenizer/chat template, sampler, streaming parser, tool parsing, OpenAI HTTP server, config/auth/metrics |
| `tools/inspect_weights.py` | Manifest/tensor validation utility |
| `tests/test_kernels.cpp` | Synthetic kernel tests (FWHT, RMSNorm, block AttnRes, NF4/NF5/NF3 references, hybrid codes) |
| `tests/test_vulkan.cpp`, `tests/test_graph.cpp`, `tests/bench_graph.cpp` | Real-weight matvec parity, full-graph parity, and KV/RSS/position-stepped decode benchmark |
| `tests/test_frontend.py`, `tests/test_fuzz.py`, `tests/test_security.py`, `tests/test_harness.py`, `tests/test_deep.py`, `tests/fake_weights.py` | Tokenizer/chat-template/parser tests; error-handling fuzz tests; input-hardening/security tests; offline self-contained fake-engine server/CLI swarm harness; deep offline regression suite (394 checks incl. fake weights loader) |
| `tests/test_server.py`, `tests/test_parity.py` | HTTP API/auth/SSE/queue/cancel/metrics tests; CPU vs Vulkan fixture parity |
| `tests/parity_runner.py` | Runs a fixed token fixture on one backend and dumps logits |
| `scripts/` | `download_weights.sh`, `install_local.sh`, `verify_all.sh`, `swarm_test.sh`, `deep_test.sh`, `validate_shaders.sh`, `bench_contexts.sh`, `needle_test.py`, `neutrino.service` |
| `Makefile` | Optional convenience targets: `make build`, `install`, `download`, `test`, `test-gpu`, `test-full`, `bench`, `bench-contexts`, `needle`, `clean` |
| `assets/brand/` | Original MIT-licensed repository banner (`banner.svg`) |
| `.github/` | CI workflow (x86_64 + ARM64), issue forms, PR template, Dependabot |
| `assets/tokenizer/` | Bundled model assets (200,058-token `tokenizer.json` unchanged; `chat_template.jinja` and `config.json` modified — see [`NOTICE`](NOTICE)) |
| `models/neutrino-2-mac.weights` | Real weights (gitignored; user-supplied) |
| `docs/` | Documentation index [`docs/README.md`](docs/README.md): spec, architecture, API, compressed KV, draft head, benchmarks, verification, troubleshooting |

## Troubleshooting

- **Missing weights / bad checksum:** the engine refuses to start or reports
  `load failed: ...`; confirm `models/neutrino-2-mac.weights` exists (path
  relative to the repo root or set `--weights` / `NEUTRINO_WEIGHTS`) and match
  the SHA-256 above. `tools/inspect_weights.py` should print
  `VALIDATION PASSED: 100% of tensors parsed cleanly.`
- **Vulkan init fails in `--backend vulkan`:** `--backend vulkan` fails hard;
  use `--backend auto` or `--backend cpu` to run the CPU path. If Vulkan
  reports a lost device / Aurora firmware fault (`fail-stop (EIO)`), reboot
  before retrying GPU work; the CPU path is unaffected.
- **Out of memory:** only one model process at a time on a 14 GiB machine;
  lower `--ctx` or stop other GPU/model processes before loading 32K–131K
  contexts.
- **Port already in use:** the server defaults to `127.0.0.1:8000` and avoids
  **8080** and **8090** (used by other local services). Pick `--port 8000`–`8010`
  or set `port` in config; check with `ss -ltnp`.
- **Python/import or library-path errors:** run commands with
  `.venv/bin/python` (or install the launcher with
  `scripts/install_local.sh`), reinstall `tokenizers`, `jinja2`, `numpy` into
  `.venv`, and point `NEUTRINO_LIB` / `--lib` at `libneutrino_ffi.so` if it is
  not in `build/` or `~/.local/lib/neutrino-linux/`.
- **Config errors:** invalid values exit with status 2 and a
  `neutrino: error: ...` message; remember precedence is CLI > environment >
  config > default.

See **[`docs/troubleshooting.md`](docs/troubleshooting.md)** for detailed
symptoms, error strings, and fixes.

## Limitations and not-yet-met gates

- **Speculative decoding is not implemented.** The real
  `neutrino-2-draft-mac-v4.weights` (`FEAG3M01`) checkpoint was reverse
  engineered in [`docs/draft_head.md`](docs/draft_head.md), but draft-head
  execution, batched/tree target verification, acceptance sampling, and the
  bit-identical greedy / target-distribution sampling gate are not delivered
  (`spec_active` is always `false`).
- **No exact Fermion `k4v2`/`k3v2` bitstream compatibility.** The runtime uses
  the simplified per-token K4/V2 compressed format described in
  [`docs/compressed_kv.md`](docs/compressed_kv.md); a separate `k3v2` mode is
  not exposed. `N2_KV_MODE=fp16` / `--kv-mode fp16` is available for A/B
  quality comparison, not for 131K on 14 GiB.
- **Long-context evidence is position-stepped kernel checks plus a real 8K
  needle run.** A full 16K/32K/65K/131K prefill followed by 256 generated
  tokens was not run end-to-end (full long-context prefill is slow); the 8K
  needle run (final tree: exact `739184`, 326.8 s) is a full real prefill +
  generation.
- **Prefill is sequential** (no batched/GEMM prefill frame), so prefill and
  decode throughput are close (~25.1–25.5 prefill / ~26.9 tok/s short decode).
- **`/v1/responses` is non-streaming only** (`stream: true` returns 501
  `not_implemented`). `tool_choice` values are validated, but only `none`
  removes tools; there is no constrained-decoding grammar to force a specific
  tool call. Repetition stopping is heuristic (8/16-gram repeat guards).
- **Single generation slot.** The server serializes generation behind one
  semaphore; additional requests wait up to `--queue-timeout` and get 429
  `queue_timeout` with `Retry-After: 1` on timeout. Cancellation is checked
  between prefill/decode steps; SSE is live token-by-token.
- **Aurora firmware incident:** on an earlier build, a long-context prefill
  crashed the Aurora GPU firmware (`fail-stop (EIO); GPU unusable until
  reboot`). After rebooting, the final suite (including the 8K needle) ran
  cleanly. The CPU backend is unaffected by GPU faults. See
  [`docs/troubleshooting.md`](docs/troubleshooting.md) if Vulkan reports a lost
  device.
- **Memory:** only one model process at a time on this 14 GiB machine; peak
  RSS is ~7.6–9.4 GiB across 16K–131K contexts (plus ~184 MiB when the
  prompt-state snapshot is populated).

## Documentation map

| Document | What you'll find |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | Dataflow, fused stages, KV layout, prompt-state snapshot, shaders, C ABI, streaming pipeline |
| [`docs/api.md`](docs/api.md) | OpenAI-compatible endpoints, request/response fields, errors, auth/CORS, streaming details |
| [`docs/spec.md`](docs/spec.md) | `FV51MAC1` container, model geometry, compute/math specification |
| [`docs/compressed_kv.md`](docs/compressed_kv.md) | Simplified K4/V2 runtime format vs Fermion `k4v2`/`k3v2` reference |
| [`docs/draft_head.md`](docs/draft_head.md) | `Neutrino-2-Draft` (`FEAG3M01`/`FEAG3M02`) notes — not implemented |
| [`docs/verification.md`](docs/verification.md) | Captured evidence: parity, benchmarks, 8K needle, review rounds, snapshot tests |
| [`docs/benchmarks.json`](docs/benchmarks.json) | Canonical machine-readable performance/quality/gate data |
| [`docs/troubleshooting.md`](docs/troubleshooting.md) | Common failures, GPU/driver recovery, config and OOM advice |
| [`docs/README.md`](docs/README.md) | Short index of all documentation |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) | How to contribute, report vulnerabilities privately, and community expectations |
| [`CHANGELOG.md`](CHANGELOG.md) · [`NOTICE`](NOTICE) · [`MODEL_LICENSE.md`](MODEL_LICENSE.md) | Release history, third-party attribution, Fermion model license |

## License and attribution

**Powered by Neutrino, Fermion Research.**

- **Original source code** in this repository is released under the **MIT
  License** — see [`LICENSE`](LICENSE).
- **Model weights** (`neutrino-2-mac.weights`) are **not redistributed here**.
  They are published by Fermion Research under the **Fermion Community License
  1.1** (full text: [`MODEL_LICENSE.md`](MODEL_LICENSE.md)); free use covers
  the personal, research/education, small-organisation and evaluation cases
  defined in that license, while other commercial use requires a license from
  Fermion. Obtain weights from `FermionResearch/Neutrino-2`.
- **Bundled assets** in `assets/tokenizer/` are model materials governed by the
  Fermion Community License 1.1, not MIT: `tokenizer.json` is unchanged;
  `chat_template.jinja` changes the default identity string to “a model by
  Fermion Research”; `config.json` changes `architectures` to
  `Neutrino2ForCausalLM` and removes `vocab_size`, `max_position_embeddings`
  and `library_name`. Changes are also listed in [`NOTICE`](NOTICE).
- Neutrino-2 derives from Thinking Machines Lab's **Inkling-2-Mini**
  (Apache-2.0; copy in [`third_party/Apache-2.0.txt`](third_party/Apache-2.0.txt)).
- **Repository branding** (`assets/brand/banner.svg`) is original artwork
  released under the same MIT license as the source code.
- This project is an independent Linux runtime and is **not affiliated with or
  endorsed by Fermion Research**. See [`NOTICE`](NOTICE) for the upstream
  notice and details.

<p align="center">
  <sub>Built for Linux aarch64 + Vulkan Aurora · Powered by Neutrino, Fermion Research</sub><br>
  <sub>Independent project — not affiliated with or endorsed by Fermion Research.</sub>
</p>
