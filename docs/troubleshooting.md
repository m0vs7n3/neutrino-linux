# Troubleshooting

Quick fixes for the most common problems running `neutrino-linux`. For build,
CLI, server, and config details see the [README](../README.md) and
[`api.md`](api.md); for internals see [`architecture.md`](architecture.md).

| Symptom | Likely cause | Jump to |
|---|---|---|
| `failed to create engine: failed to open ...` / checksum mismatch | Missing or wrong weights file | [Missing or invalid weights](#missing-or-invalid-weights) |
| `vulkan init failed: ...`, `vkQueueSubmit failed`, device lost, `fail-stop (EIO)` | Aurora/Vulkan driver fault or wedged GPU | [Vulkan Aurora / GPU faults](#vulkan-aurora--gpu-faults-device-lost) |
| Allocation failure, killed process, system freeze/swap storm | Two models loaded or context too large for 14 GiB | [Memory and one-model-at-a-time](#memory-and-one-model-at-a-time) |
| `Address already in use`, 503/timeouts from another local app | Port conflict, especially 8080/8090 | [Port conflicts](#port-conflicts-8080-and-8090) |
| `ModuleNotFoundError`, `OSError: libneutrino_ffi.so`, `ctypes.CDLL` failure | Wrong Python or library path | [Python venv and library path](#python-venv-and-library-path) |
| Vulkan unavailable; want to run at all | GPU not usable/initialized | [CPU fallback](#cpu-fallback) |
| `neutrino: error: ...` and exit status 2 | Bad CLI/env/TOML config | [Configuration errors](#configuration-errors) |
| `neutrino: error: ...` and exit status 1 | Startup failure (missing weights/native library, bad value) | [Python venv and library path](#python-venv-and-library-path) / [Missing or invalid weights](#missing-or-invalid-weights) |

---

## Missing or invalid weights

The weights are **not** in git (`models/*.weights` is ignored) and are not
redistributed. Obtain the real checkpoint under the Fermion Community License
(see [`NOTICE`](../NOTICE)) — `scripts/download_weights.sh` fetches it from
the `FermionResearch/Neutrino-2` distribution (override with
`NEUTRINO_WEIGHTS_URL`) into a private `mktemp` file in the destination
directory (mode 0600, removed on failure/interrupt; not resumable across runs),
refuses symlink/non-regular destinations, and verifies the SHA-256 before the
atomic rename.
You can also place an existing file at `models/neutrino-2-mac.weights`
relative to the repo root, pass `--weights PATH`, or set `NEUTRINO_WEIGHTS`.
The Python frontend resolves the default relative to the repo root (or
`NEUTRINO_ROOT` if set).

Verify the file:

```bash
sha256sum models/neutrino-2-mac.weights
# 08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2

stat -c '%s bytes' models/neutrino-2-mac.weights
# 4841920896 bytes

.venv/bin/python tools/inspect_weights.py models/neutrino-2-mac.weights
# VALIDATION PASSED: 100% of tensors parsed cleanly.
```

Common error strings:

- `load failed: failed to open <path>` — wrong path. The Python frontend
  defaults to `<repo>/models/neutrino-2-mac.weights` (or `NEUTRINO_ROOT`);
  `./build/neutrino_cpu` uses `$NEUTRINO_WEIGHTS`, else
  `$NEUTRINO_ROOT/models/neutrino-2-mac.weights`, else the cwd-relative
  `./models/neutrino-2-mac.weights`; `./build/bench_graph` is cwd-relative.
  Pass `--weights` / `NEUTRINO_WEIGHTS`.
- `neutrino: error: failed to create engine: failed to open ...` — same, from
  Python (printed without a traceback, exit 1).
- `ERROR: Bad magic` / `ERROR: File too small` from `tools/inspect_weights.py`
  — not a weights container; exits 2 without a traceback.
- `invalid magic (expected FV51MAC1)` or `file too small` — not the
  `neutrino-2-mac.weights` checkpoint (or a truncated download).
- `tensor out of bounds: ...`, `missing required tensor: ...`, or a checksum
  mismatch — corrupted or wrong file; re-copy/re-download and re-check
  SHA-256.
- `mmap failed` — address space/VM limits or disk I/O problem; check free
  memory and that the file is readable (`ls -l`, `df -h`).

---

## Vulkan Aurora / GPU faults (device lost)

The GPU path targets Mesa's **Vulkan Aurora** driver on the Apple M5
aarch64 setup. Typical symptoms of a driver/device fault:

```text
drm_aurora 582600000.gpu: Aurora GPU firmware crashed; aborting in-flight fences
drm_aurora 582600000.gpu: fail-stop (EIO); GPU unusable until reboot
RuntimeError: vkWaitForFences failed
```

or, from the newer runtime error handling:

```text
failed to create engine: ...
Vulkan device lost (Aurora GPU fault); reboot required
Vulkan fence timeout (GPU may be wedged; try rebooting if Vulkan device is lost)
```

What happened: on an earlier build, a real ~8K-token prefill crashed the Aurora
firmware (`fail-stop (EIO)`) during the needle test; after rebooting the
machine, the final build passed the complete suite, including the 8K needle
(`docs/verification.md` §6.4 and §7). A wedged/lost device is a **machine-level
GPU fault**, not something a retry loop fixes.

What to do:

1. **Reboot** the machine before running any Vulkan test or server again.
   Until reboot, `vkQueueSubmit` can fail with a lost device and GPU work is
   unusable.
2. Do **not** kill/restart only the process and assume the GPU is healthy; a
   reboot is required after `fail-stop (EIO)` / device lost.
3. Keep using the **CPU backend** in the meantime if you need inference:
   `--backend cpu` (or `--backend auto` only if Vulkan init fails cleanly;
   a lost device during execution does not transparently switch mid-request).
4. After reboot, confirm the GPU is healthy with a low-risk check before long
   prompts, and run **one GPU model process at a time**:

   ```bash
   ./build/test_kernels
   ./build/test_vulkan models/neutrino-2-mac.weights   # short matvec parity
   ./build/test_graph  models/neutrino-2-mac.weights   # short graph parity
   ```

5. If Vulkan initialization itself fails (`vulkan init failed: ...`,
   `failed to create engine: vulkan init failed: ...`), check that the Vulkan
   loader and Aurora ICD are installed/visible to the user (`vulkaninfo
   --summary`), that the GPU device is not already wedged, and that no other
   leftover process is holding it. `--backend vulkan` refuses to fall back;
   `--backend auto` falls back to CPU only when initialization fails, not when
   a submitted GPU command hits device-lost.

Avoid running unrelated heavy GPU/compositor workloads or multiple model
processes while testing long contexts. If a command hangs, the current graph
step has a 120 s fence timeout so it surfaces as an error rather than waiting
forever; still reboot if the device is reported lost.

---

## Memory and one-model-at-a-time

The reference machine has **14 GiB unified memory**. Measured peak RSS for the
Vulkan graph is **7,830–8,127 / 7,810–8,613 / 8,652–9,365 MiB** at 32K / 65K / 131K (observed ranges across runs)
contexts (KV is 380 / 580 / 980 MiB, graph scratch 136 / 140 / 146 MiB, plus
4.62 GB of uploaded weights and ~3 MiB conv states). CPU memory is smaller but
the CPU path is much slower (~0.6–1.3 tok/s).

Rules of thumb:

- **Run only one model process at a time** — one server, CLI command, or
  benchmark. Stop any existing `neutrino serve` (`systemctl --user stop
  neutrino.service`), `neutrino chat`/`bench`, `test_vulkan`, `test_graph`,
  `bench_graph`, or `needle_test.py` before starting another.
- **Choose an explicit `--ctx`.** The default is 8192; larger contexts grow
  global KV by ~6.4 KiB per context token (compressed K4/V2) and the CPU side
  allocates its own KV at engine init. Lower `--ctx` if memory is tight.
- **Keep the default compressed KV.** `kv_mode = "fp16"` /
  `--kv-mode fp16` / `N2_KV_MODE=fp16` is for A/B quality checks; fp16 global
  KV is too large for 131K on 14 GiB and will fail allocation or OOM.
- **Do not run GPU tests in parallel with a server** or with each other; the
  verification helper is meant to run sequentially.
- **Check for leftovers** with `free -h`, `ps aux | grep -E
  'neutrino|test_(graph|vulkan)|bench_graph'`, and `nvidia-smi`-equivalent GPU
  tools if available. On OOM, the kernel may kill the process or a Vulkan
  allocation fails during engine creation; free memory and retry with a
  smaller context.
- Initialization order matters on unified memory: the FFI creates Vulkan
  state before CPU KV vectors so large contexts don't fragment memory (a
  previous 32K failure was fixed this way, `docs/verification.md` §5). If you
  modify/run lower-level tools, avoid pre-allocating huge host buffers before
  `VulkanBackend::init`.

If the host is swapping heavily or the desktop becomes unresponsive, stop the
process (or wait for the fence timeout to report an error), free memory, and
retry with one process and a smaller `--ctx`.

---

## Port conflicts (8080 and 8090)

The server defaults to **`127.0.0.1:8000`** and is deliberately documented to
**avoid 8080 and 8090**, which are used by other local services on the
reference machine (8080 is used by a local static HTTP server and 8090 by
local LLM servers). The `neutrino` server never binds those ports by default.

If you see `OSError: [Errno 98] Address already in use` or connections hitting
the wrong app:

```bash
ss -ltnp | grep -E ':(8000|8010|8080|8090)\b'
curl -s http://127.0.0.1:8000/health | head
```

Pick a free port in a safe range, for example:

```bash
neutrino serve --host 127.0.0.1 --port 8000 ...
# or
neutrino serve --host 127.0.0.1 --port 8010 ...
```

Port can also come from `NEUTRINO_PORT` or TOML `port` (precedence: CLI >
environment > config > default). If a systemd service is using a port, edit
`~/.config/neutrino/config.toml` (or the unit's `ExecStart` arguments), then
`systemctl --user restart neutrino.service`. Remember the single-generation
slot is separate from ports: multiple HTTP connections are accepted up to
`--max-request-threads` (default 32) and extra connections get HTTP 503
`too_many_requests`; generation itself is serialized and waiters can get 429
`queue_timeout` after `--queue-timeout` seconds. Choose `--queue-timeout 0`
to fail immediately instead of waiting.

Do not point the server at 8080/8090 to "make it match" another tool; use
8000–8010 or another free port for OpenAI-compatible clients.

---

## Python venv and library path

The Python frontend needs Python 3.11+ (for `tomllib`; tested on 3.13.18)
with `tokenizers>=0.20,<1.0`, `jinja2`, and `numpy`. Dependencies live in the
project `.venv`:

```bash
# from repo root
.venv/bin/python tools/neutrino.py --version
.venv/bin/python tools/neutrino.py chat --backend cpu --ctx 1024 "What is 2+2?"
# install/reinstall deps if needed
.venv/bin/python -m pip install 'tokenizers>=0.20,<1.0' jinja2 numpy
```

Common errors and fixes:

- **`ModuleNotFoundError: No module named 'tokenizers'` / `'jinja2'` /
  `'numpy'`** — you are using system `python3` or another venv. Run through
  `.venv/bin/python`, or rebuild `.venv` with `python3 -m venv .venv` and
  install the three packages. `scripts/install_local.sh` writes a
  `~/.local/bin/neutrino` launcher pointing at this repo's `.venv/bin/python`
  (override with `NEUTRINO_PYTHON=/path/to/python`).
- **`ModuleNotFoundError: No module named 'tomllib'`** — Python < 3.11; use a
  newer interpreter for `.venv`.
- **`neutrino: error: cannot load native library ...`** or
  `neutrino: error: failed to create engine: ...` — startup failures are
  reported concisely with exit status 1 (no traceback). Set `NEUTRINO_DEBUG=1`
  to print the Python traceback when debugging. The shared library is missing
  or stale: build it (`cmake --build build -j "$(nproc)"`) or point to it with
  `--lib PATH` / `NEUTRINO_LIB`. The default for the frontend is
  `<repo>/build/libneutrino_ffi.so` (or `NEUTRINO_ROOT`); the installed
  launcher exports `NEUTRINO_LIB=~/.local/lib/neutrino-linux/libneutrino_ffi.so`.
  Rebuild after pulling changes so the library and Python script match
  (especially `--kv-mode` and newer ABI/error handling).
- **Tokenizer/template errors after moving files** — `tools/neutrino.py`
  locates `assets/tokenizer/` via its parent directory (`<repo>`). If you
  moved the script out of the repo, run it in place, use the installed
  launcher, or set `NEUTRINO_ROOT=<repo>` so assets and default weights/lib
  resolve from the original repo. Do not copy only `tools/neutrino.py` without
  `assets/` and the native library.
- **Wrong weights picked up** — `--weights` overrides `NEUTRINO_WEIGHTS`
  overrides TOML `weights`, which overrides the default
  `<repo>/models/neutrino-2-mac.weights`. Check precedence when experimenting.
- **Install path** — `scripts/install_local.sh` is relocatable and supports
  `PREFIX=~/.local`, `JOBS=N`, and `NEUTRINO_PYTHON=...`. After installing,
  `~/.local/bin/neutrino` -> `~/.local/lib/neutrino-linux/libneutrino_ffi.so`.
  If `~/.local/bin` is not on `PATH`, use the full path or add it to `PATH`.

---

## CPU fallback

The CPU backend is the fp32 / fp16-KV reference path. It needs no working
Aurora GPU at runtime (the binary is still linked against the Vulkan loader
and requires it at build time) and is much slower: measured ~0.6–1.3 tok/s on
the reference machine (`docs/verification.md` §3 and §6.6), with `--threads 4`
recommended.

- Use `--backend auto` (default): if Vulkan initialization fails, the engine
  starts on CPU and reports `CPU (Vulkan unavailable: ...)`. If Vulkan
  initializes, it uses the Vulkan path.
- Force CPU when the GPU is busy/wedged or for debugging:
  `--backend cpu` (also valid for `chat`, `bench`, `serve`, and the native
  `/build/neutrino_cpu --backend cpu`).
- `--backend vulkan` is strict: it returns an error if Vulkan cannot
  initialize rather than silently falling back.
- Check which path actually loaded from the startup line
  (`[neutrino] backend=vulkan: ...` or `backend=cpu`), the native CLI's
  `Loaded ... backend=...`, or `GET /health` (`"backend": "cpu"` / `"vulkan"`).
- CPU still needs the real weights and `--ctx` sized to memory; it is not a
  way to run 131K contexts on 14 GiB. For quick smoke tests use a small
  context (`--ctx 256`–`1024`) and `effort=none`.
- On CPU, a `2+2` test with `effort=none`, `temperature=0` (greedy) should
  produce `4` then EOS; the test suite uses real CPU generation for
  non-streaming and live SSE checks.

---

## Configuration errors

The frontend exits with status 2 and prints `neutrino: error: ...` for invalid
configuration; expected runtime/startup failures (missing weights or library,
invalid weights file, API/value errors) print the same concise form and exit 1.
`NEUTRINO_DEBUG=1` prints the traceback for those expected errors. Precedence is **CLI > environment > TOML > default**; the
default config path is `~/.config/neutrino/config.toml` (missing default file
is ignored, an explicit missing `--config`/`NEUTRINO_CONFIG` path is an
error). Keys may be top-level or under `[server]`; **unknown keys are
rejected**.

| Error text (example) | Fix |
|---|---|
| `config file not found: <path>` | Explicit `--config`/`NEUTRINO_CONFIG` path doesn't exist. Create it or remove the flag/env. |
| `failed to load config <path>: ...` | TOML syntax error; validate quoting/tables. |
| `config <path> must be a TOML table` | The file must be a TOML table at top level. |
| `unknown config key(s): foo` | Remove the misspelled/unsupported key. Allowed keys: `host`, `port`, `ctx`, `threads`, `backend`, `kv_mode`, `effort`, `max_tokens`, `api_key`, `queue_timeout`, `cors_origin`, `allowed_hosts`, `max_body_bytes`, `max_new_ceiling`, `client_timeout`, `max_request_threads`, `weights`, `lib`. |
| `backend must be one of cpu, vulkan, auto` | Use one of those exact lowercase values. |
| `kv_mode must be one of k4v2, fp16` | Use `k4v2` (default compressed) or `fp16` (A/B; not for 131K on 14 GiB). |
| `effort: unknown reasoning_effort ...` | Use `none\|minimal\|low\|medium\|high\|xhigh\|max` or a number in `[0, 0.99]`. |
| `ctx must be >= 2`, `threads must be >= 1`, `max_tokens must be >= 1` | Raise the value; `threads` also must be a positive integer. |
| `port must be in 1..65535`, `queue_timeout must be >= 0`, `max_body_bytes must be >= 1`, `client_timeout must be > 0`, `max_new_ceiling must be >= 1`, `max_request_threads must be in 1..512` | Use values in range; booleans/strings are rejected for numeric keys. |
| `... must be an integer` / `must be a number` / `must be finite` / `must be a string` | Match the TOML value type to the key (no `true` for an integer, no `nan`/`inf`, strings for `backend`/`effort`/`weights`/`lib`/`api_key`). |
| `--config` ignored/overridden values | Check CLI flags first; environment (`NEUTRINO_*`) beats the config file. |

Notes:

- `--log-json` and `--warmup` are CLI-only; do not put them in TOML.
- `api_key = ""` (or `--api-key ""` / empty `NEUTRINO_API_KEY`) disables auth;
  a non-empty key protects `/v1/*` except `/health`, `/v1/health`, and
  `/metrics`.
- `NEUTRINO_ROOT` selects the repo root for default assets/weights/lib when
  you launch the script from elsewhere (and for `neutrino_cpu` weights when
  `NEUTRINO_WEIGHTS` is unset); `NEUTRINO_WEIGHTS`, `NEUTRINO_LIB`,
  `NEUTRINO_CONFIG`, `NEUTRINO_HOST`, `NEUTRINO_PORT`, `NEUTRINO_API_KEY`,
  `NEUTRINO_KV_MODE` are also honored as described in
  [`api.md`](api.md). `N2_KV_MODE=fp16` is read directly by the native
  Vulkan backend as well.
- Test a config without starting generation by checking the server's startup
  line and `/health`; remember loading real weights takes time and memory, so
  stop other model processes first.

---

## Other checks

- **Build failures:** verify `cmake`, `ninja`, a C++20 compiler, `glslc`, and
  the Vulkan headers/loader are installed. `glslc` must be able to compile
  Vulkan 1.3 shaders. The build uses native architecture flags
  (`-mcpu=native` on aarch64, `-march=native` on x86_64), so build on the
  target machine (not a cross-compile host with a different CPU).
- **`glslc` not found:** install shaderc, or ensure it is on `PATH`; CMake
  invokes `glslc` at build time and embeds the resulting SPIR-V arrays into
  the C++ library.
- **Warnings about slow generation:** this runtime is sequential-prefill and
  single-request; long prompts on CPU can take minutes, and 8K+ prompts on
  Vulkan can take several minutes (`docs/verification.md`). Prefer short
  contexts for smoke tests.
- **Where to get more detail:** [`api.md`](api.md) for HTTP/config,
  [`architecture.md`](architecture.md) for internals,
  [`verification.md`](verification.md) for captured error/evidence logs,
  [`benchmarks.json`](benchmarks.json) for measured numbers.
