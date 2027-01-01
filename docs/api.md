# Neutrino-2 OpenAI-compatible API (`neutrino serve`)

Part of [`neutrino-linux`](../README.md). See the [README](../README.md) for
build/install/weights/CLI quickstart, [`architecture.md`](architecture.md) for
internals, and [`troubleshooting.md`](troubleshooting.md) for common failures.

`tools/neutrino.py serve` (installed as `~/.local/bin/neutrino`) exposes the
native C++/Vulkan/CPU engine behind a small, dependency-free Python HTTP server.
The default listen address is `127.0.0.1:8000` (deliberately **not** 8080/8090,
which are used by other local services).

```bash
.venv/bin/python tools/neutrino.py serve --backend cpu --ctx 1024 --port 8000
# or, after scripts/install_local.sh:
~/.local/bin/neutrino serve --config ~/.config/neutrino/config.toml
```

## CLI and configuration

```text
neutrino --version              # neutrino-linux 0.3.0
neutrino --help
neutrino serve --help
```

Global / common options (also available on each subcommand):

| Option | Meaning |
|---|---|
| `--config PATH` | TOML config file (default `~/.config/neutrino/config.toml` if it exists; missing default is ignored, explicit missing path is an error) |
| `--weights PATH` | Model weights (env `NEUTRINO_WEIGHTS`) |
| `--lib PATH` | `libneutrino_ffi.so` (env `NEUTRINO_LIB`) |
| `--ctx N` | KV context length (default 8192) |
| `--threads N` | CPU threads (default 4) |
| `--backend cpu\|vulkan\|auto` | Inference backend (default `auto`) |
| `--kv-mode k4v2\|fp16` | Vulkan global KV mode: `k4v2` compressed (default) or `fp16` for A/B (env `NEUTRINO_KV_MODE`; maps to native `N2_KV_MODE`) |

`serve`-specific options:

| Option | Default | Meaning |
|---|---|---|
| `--host ADDR` | `127.0.0.1` | Bind address |
| `--port PORT` | `8000` (env `NEUTRINO_PORT`) | Listen port |
| `--effort EFFORT` | `medium` | Default reasoning effort |
| `--max-tokens N` | `1024` | Default `max_tokens` when a client omits it |
| `--api-key KEY` | none (env `NEUTRINO_API_KEY`) | Require `Authorization: Bearer KEY`; `--api-key ""` disables |
| `--queue-timeout SECONDS` | `120` | Max wait for the single generation slot; `0` means fail immediately if busy |
| `--cors-origin ORIGIN` | none | Web origin that may use the server from a browser, or `*` |
| `--allowed-host NAME` | none | Host name clients may use besides `localhost` and IP addresses; repeatable |
| `--log-json` | off | One JSON object per request line on stderr |
| `--max-body-bytes N` | `33554432` (32 MiB) | Request body limit, returns HTTP 413 above it |
| `--max-new-ceiling N` | none | Optional cap on requested `max_tokens` / `max_completion_tokens` / `max_output_tokens` (clamped) |
| `--client-timeout SECONDS` | `60` | Socket read/write timeout |
| `--max-request-threads N` | `32` | Max concurrent HTTP request handler threads (`1..512`); excess connections get HTTP 503 `too_many_requests` |
| `--warmup` | off | Run one tiny model step before printing serving/ready |

Precedence for configurable values: CLI flag > environment variable > config
file > built-in default. Supported config keys (top-level or under a `[server]`
table; unknown keys are rejected with a config error):

```toml
# ~/.config/neutrino/config.toml
host = "127.0.0.1"
port = 8000
ctx = 8192
threads = 4
backend = "auto"          # "cpu" | "vulkan" | "auto"
kv_mode = "k4v2"          # "k4v2" compressed | "fp16" A/B
effort = "medium"         # none|minimal|low|medium|high|xhigh|max
max_tokens = 1024
api_key = ""              # empty/absent disables auth
queue_timeout = 120.0
# optional extras: cors_origin, allowed_hosts, max_body_bytes, max_new_ceiling, client_timeout,
# max_request_threads, weights, lib
```

`--log-json` and `--warmup` are CLI-only (not TOML keys). Environment
variables: `NEUTRINO_WEIGHTS`, `NEUTRINO_LIB`, `NEUTRINO_API_KEY`,
`NEUTRINO_PORT`, `NEUTRINO_KV_MODE`, `NEUTRINO_CONFIG` (config path), and
`NEUTRINO_ROOT` (repo root used for default assets/weights/lib when the
script is launched from elsewhere). `NEUTRINO_HOST` is also honored for
`serve`.

Existing subcommands are unchanged:

```bash
neutrino chat "What is 2+2?" --no-thinking --max-tokens 16 --json
neutrino bench "What is 2+2? Answer with the number." --backend cpu
```

`chat` and `bench` return the same `GenResult` as before (`generate()` is kept
compatible and is implemented on top of `generate_stream()`).

`chat` and `bench` options:

| Option | Default | Meaning |
|---|---|---|
| `--system TEXT` | none (template identity) | Prepend `{"role":"system","content":TEXT}` before the user message; normalization/template rules below still apply |
| `--seed N` | `chat`: random; `bench`: `0` | Sampling seed; the resolved seed is printed to stderr as `seed <N>` and included as `"seed"` in `--json` |
| `--effort EFFORT` | `chat`: `medium`; `bench`: `none` | Reasoning effort |
| `--max-tokens N` | `chat`: `1024`; `bench`: `32` | Maximum new tokens |
| `--temperature X` | `chat`: `0.6`; `bench`: `0.0` | Sampling temperature (`0` is greedy) |
| `--top-p X` | `0.95` | Nucleus sampling |
| `--no-thinking` | off | Disable thinking/reasoning output and budget |
| `--thinking-budget N` | automatic | Override thinking token budget |
| `--show-thinking` | off | Chat only: print reasoning before the answer |
| `--stats` | off | Chat only: print timing stats to stderr |
| `--json` | off | Chat: content, reasoning_content, finish_reason, seed, usage, stats. Bench: seed, prompt_tokens, completion_tokens, prefill_s, prefill_tok_s, decode_s, decode_tok_s, finish_reason, content |

`--help` and `--version` never load weights or the native library and work when
both are absent; the `--weights`/`--lib` help text shows the runtime defaults
(from `NEUTRINO_WEIGHTS`/`NEUTRINO_LIB` or the resolved `NEUTRINO_ROOT`/repo).
Expected CLI startup failures (missing/invalid weights, missing native library,
bad value/API errors) print `neutrino: error: <message>` to stderr and exit 1;
configuration errors exit 2. Set `NEUTRINO_DEBUG=1` to print the Python
traceback for those errors. `tools/inspect_weights.py` prints `ERROR: ...` and
exits 2 for missing or invalid files.

The native low-level CLI `build/neutrino_cpu` has `--help`/`--version`, rejects
unknown flags and non-numeric/out-of-range values with exit 2 before loading
weights, and requires `--tokens` or `--bench`. Its weights default is
`$NEUTRINO_WEIGHTS`, else `$NEUTRINO_ROOT/models/neutrino-2-mac.weights`, else
`./models/neutrino-2-mac.weights` (`--threads` defaults to 8, `--ctx` 8192).

### Prompt identity normalization

`NeutrinoTokenizer.normalize_messages` runs before every chat-template render
(HTTP endpoints and `chat`/`bench`):

- `developer` messages become `system`; assistant `tool_calls` argument JSON
  strings are parsed into objects; `null` content becomes `""`.
- For the first `system`/`developer` message with string content,
  `DEFAULT_IDENTITY` (`You are Neutrino-2, a model by Fermion Research.`) is
  prepended unless the content already contains `neutrino-2` or
  `fermion research` (case-insensitive), starts with `You are` (case-insensitive),
  or is blank. Only the first system/developer message is normalized this way.
- The Jinja chat template independently inserts the default identity before
  the first system/developer message unless its content contains `neutrino`
  (case-insensitive), and emits the default identity when no system/developer
  message exists; blank system content emits only the default identity.
- To replace the default persona/system prompt, use a first system message that
  mentions `Neutrino-2` (e.g. `--system "You are Neutrino-2. Be terse."` or an
  OpenAI `system` message or Responses `instructions` with that text): both the
  normalizer and template then keep your content exactly. Starting with
  `You are` alone skips `normalize_messages` but the template still prepends
  the default identity unless `neutrino` appears.
- There is no switch that emits zero identity with the chat template; to omit
  the chat template/identity entirely use raw `POST /v1/completions` or the
  native `neutrino_cpu` token CLI. Without `--system`, `chat` and `bench`
  render the same default identity as the HTTP chat endpoints.

## HTTP endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health`, `/v1/health` | Liveness/status JSON (no auth required) |
| `GET` | `/metrics` | Prometheus text counters (no auth required) |
| `GET` | `/v1/models`, `/models` | OpenAI model list (`neutrino-2`) |
| `GET` | `/v1/models/neutrino-2` | Single model object (404 otherwise) |
| `GET` | `/` | Small service description |
| `POST` | `/v1/chat/completions`, `/chat/completions` | Chat completion, streaming or non-streaming |
| `POST` | `/v1/completions`, `/completions` | Raw text completion, streaming or non-streaming |
| `POST` | `/v1/responses`, `/responses` | Responses API (non-streaming JSON or Responses-style SSE with `stream:true`) |
| `OPTIONS` | any | CORS preflight (204) |

Successful responses carry `X-Request-ID` (echoing an incoming
`X-Request-ID`, otherwise generated). Request logging goes to stderr; with
`--log-json` each request is one JSON object containing `ts`, `request_id`,
`method`, `path`, `endpoint`, `status`, `duration_ms`, `stream`,
`prompt_tokens`, `completion_tokens`, `finish_reason`, `error_code`, etc.

### Errors

All errors use the OpenAI error envelope:

```json
{"error":{"message":"...","type":"invalid_request_error","param":null,"code":null}}
```

| Status | When |
|---|---|
| 400 | Invalid JSON, bad role/content, invalid parameter, context overflow (`code: "context_length_exceeded"`), empty prompt |
| 401 | API key configured and missing/invalid (`code: "invalid_api_key"`, `WWW-Authenticate: Bearer`) |
| 404 | Unknown path/model |
| 405 | Unsupported method |
| 408 | Client body read timeout |
| 413 | Body exceeds `--max-body-bytes` (`code: "request_too_large"`) |
| 429 | Single generation slot not available within `--queue-timeout` (`code: "queue_timeout"`, `Retry-After: 1`) |
| 500 | Engine/generation failure (e.g. Vulkan device lost); `/health` then returns 503 and `serve` exits so systemd can restart it |
| 503 | All `--max-request-threads` HTTP handler slots are busy (`code: "too_many_requests"`, `type: "server_error"`); returned before a handler thread is started |

JSON bodies must be valid strict JSON (non-finite numbers such as `NaN` /
`Infinity`, nesting deeper than 64, invalid Unicode surrogates, and
conflicting/invalid `Content-Length`/`Transfer-Encoding` headers, duplicate
`Content-Length`, missing/duplicate/malformed `Host` headers, and requests from
foreign `Origin`/`Host` values (including CORS preflight) are rejected). A
non-finite logit from the engine marks the engine failed, flips `/health` to
503, and causes `serve` to exit (systemd restarts it). Requests are fully
validated and rendered/tokenized (including the context length check)
**before** the generation queue is acquired, so malformed or over-long
requests never trigger model work. Before Jinja rendering/tokenization, the
prompt input text is checked against a context-derived character budget
(`(max_seq - 1) * max_token_bytes`, where `max_token_bytes` is an upper bound
from the tokenizer vocabulary); oversized chat/completions/Responses inputs
fail early with 400 `context_length_exceeded`. Concurrent validation (body
read, JSON parse, validation, tokenization) is capped at
`min(max_request_threads, 4)` slots, and raw body/text buffers are released
after JSON decoding.

### `POST /v1/chat/completions`

Request fields:

- `messages` (required): non-empty list (max 256) of `{role, content}` where
  `role` is `system|developer|user|assistant|tool`; `content` is a string, a
  list of text parts (strings, or objects with `type:
  "text"|"input_text"|"output_text"|"refusal"`; `output_text`/`refusal` parts
  from previous Responses API output are normalized to text), or `null` only
  for an assistant message with non-empty `tool_calls`. Other roles require
  non-null content. Assistant `tool_calls` must contain a `function` object
  with a non-empty `name`; arguments are parsed and canonicalized for the
  prompt template.
- `model`: string (informational; only `neutrino-2` is served).
- `max_tokens` / `max_completion_tokens`: integer ≥ 1 (clamped by
  `--max-new-ceiling` if set). The effective cap is also bounded by remaining
  context.
- `temperature`: number in `[0, 2]` (default 0.6).
- `top_p`: number in `[0, 1]` (default 0.95).
- `seed`: integer (reproducible sampling; reduced modulo `2**32`).
- `stop`: string or list of strings (max 16 sequences, each ≤ 256 chars).
  Applied to `content` with a hold-back buffer: bytes of a potential stop
  string are never streamed, and generation stops when the string is complete
  (`finish_reason: "stop"`).
- `reasoning_effort`: `none|minimal|low|medium|high|xhigh|max` or numeric in
  `[0, 0.99]`; also accepted as `reasoning.effort`. Unknown values return 400.
- `enable_thinking`: boolean (also accepted via `chat_template_kwargs.enable_thinking`);
  `false` suppresses thinking and the thinking budget.
- `thinking_budget`: integer ≥ 0; overrides the automatic thinking budget.
  When exhausted, the model is nudged with
  `"\n\nTime to summarize and give the final answer."` plus end-thinking /
  content markers (the same circuit breaker as before). A separate
  token-level 8-gram repeated 4 times breaker nudges thinking earlier, and a
  16-gram repeated 4 times breaker stops non-tool content loops.
- `tools`: list of OpenAI function tools `{type:"function", function:{name,
  description?, parameters?}}` (flat `{name,...}` also accepted), max 128
  tools; names ≤ 256 chars and descriptions ≤ 65,536 chars. Validated strictly
  (function type, non-empty unique names, string description, object
  parameters).
- `tool_choice`: `"none"|"auto"|"required"` or named
  `{"type":"function","function":{"name":"..."}}` (must name a declared tool).
  `"none"` removes tools from the prompt. `auto` and `required` are validated
  and passed through (`auto` is allowed even when `tools` is empty/omitted;
  `required` and named choices need tools); the engine has no
  constrained-decoding grammar to force a specific tool. Parsed tool calls are
  returned/streamed only once complete.
- `stream`: boolean.
- `stream_options`: `{"include_usage": true|false}`.
- `n`: only `1` is supported (other values return 400).
- Unsupported fields fail explicitly with 400 `code: "unsupported_parameter"`
  instead of being silently ignored: `presence_penalty`/`frequency_penalty`
  other than `0`, `logit_bias`, truthy `logprobs`, `top_logprobs` other than
  `0`/`null`; `response_format` may only be absent, `null`, or
  `{"type":"text"}`. `parallel_tool_calls` is accepted as a boolean and
  ignored (this runtime has no parallel-call grammar).

Non-streaming response has the usual shape plus `fermion_stats`:

```json
{
  "id": "chatcmpl-...", "object": "chat.completion", "created": 1798125261,
  "model": "neutrino-2", "system_fingerprint": null,
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "42"},
               "logprobs": null, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 46, "completion_tokens": 2, "total_tokens": 48,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {}},
  "fermion_stats": {"prompt_tokens": 46, "prefill_new_tokens": 46,
                    "completion_tokens": 2, "prefill_s": 12.4,
                    "decode_tok_s": 3.2, "spec_active": false,
                    "cache_source": "cold"}
}
```

`message` may also include `reasoning_content` and/or `tool_calls`
(`[{"id":"call_...","type":"function","function":{"name":"...","arguments":"{...}"}}]`).
`finish_reason` is `stop`, `length`, or `tool_calls`. `fermion_stats.cache_source`
is `"cold"`, `"previous_turn"` (live engine state held more of the prompt), or
`"prompt_state"` (restored prompt-end snapshot); `cached_tokens` counts prompt
tokens reused from either state and `prefill_new_tokens` is the remainder.

#### Streaming (`stream: true`)

SSE (`text/event-stream`) chunks are emitted **live, token by token** while the
engine decodes (not after completion). Each `data: {...}` chunk has
`object: "chat.completion.chunk"`, and the order is:

1. One initial role chunk: `delta: {"role":"assistant","content":""}`.
2. Live reasoning/content delta chunks: `delta: {"reasoning_content":"..."}` or
   `delta: {"content":"..."}`. Tool calls are emitted only once parsed as a
   complete delta: `delta: {"tool_calls":[{"index":0,"id":"call_...","type":"function","function":{"name":"...","arguments":"..."}}]}`.
3. One final chunk with `delta: {}` and `finish_reason`
   (`stop|length|tool_calls`). It carries no non-standard `usage` field.
4. If `stream_options.include_usage` is true, one extra chunk with
   `choices: []` and top-level `usage` (only then is usage sent in a stream).
5. `data: [DONE]`.

If the client disconnects, the next SSE write fails, the server sets a cancel
flag, closes the generator, and releases the engine/queue slot between tokens.
A read-side FIN alone is treated as a possible valid TCP half-close and does
not cancel; reset or write failure cancels. Server-initiated cancellation
while the client is still connected (for example graceful shutdown) emits a
sanitized terminal SSE `error` event with `code: "cancelled"` and then ends
the stream (`data: [DONE]` for chat/completions, named `error` event for
`/v1/responses`).

### `POST /v1/completions`

Raw text completion (no chat template): `prompt` (string or one-element string
list; token-id prompts are not supported), `max_tokens` (default 16, ≥ 1),
`temperature`, `top_p`, `seed`, `stop`, `stream`,
`stream_options.include_usage`; `n` must be 1. `echo` and `suffix` are
rejected (400). Marker tokens truncate the completion text. Streaming emits
`object: "text_completion"` chunks, a finish chunk with `finish_reason`, one
extra `choices: []` usage chunk only when `include_usage` is true, and
`data: [DONE]`.

### `POST /v1/responses`

Accepts `input` as a string, list of message items, or list of strings;
`messages` is also accepted; `stream: true` selects Responses-style SSE
(no `[DONE]`). Previous
`output` items can be passed back: `message` content with `output_text` parts
is normalized, `function_call` items require `call_id`/`name`/string
`arguments`, `function_call_output` requires `call_id` and string or text-part
output, and `reasoning` items are accepted and skipped. `instructions` becomes
a leading system message. `max_output_tokens` maps to `max_tokens`; `tools` in
flat Responses form (`{"type":"function","name":...}`) are converted to chat
tools; `reasoning.effort`, `temperature`, `top_p`, `seed`, `stop`,
`thinking_budget`, `enable_thinking` are supported. `previous_response_id`,
`conversation`, `store: true`, `truncation` other than `"disabled"`, and
non-text `text.format` are rejected with 400 `unsupported_parameter`.

Response object contains `id` (`resp_...`), `object: "response"`, `status`
(`completed` or `incomplete` with `incomplete_details.reason:
"max_output_tokens"` when `finish_reason == "length"`), `output` (message with
`content: [{"type":"output_text","text":...}]`, plus `function_call` items for
tool calls), a convenience top-level `output_text`, `tools`, `tool_choice`,
`parallel_tool_calls`, `max_output_tokens`, `metadata`, `store: false`,
`truncation: "disabled"`, and Responses-style `usage` (`input_tokens`,
`output_tokens`, `total_tokens`, `input_tokens_details` with
`cached_tokens`/`cache_write_tokens`, `output_tokens_details` with
`reasoning_tokens`). `reasoning_content` is included at top level when
present. This non-streaming response shape is unchanged.

#### Responses streaming (`stream: true`)

SSE frames use named events: each frame is `event: <type>` followed by
`data: <json>`, where the JSON object carries the same `type` and a
monotonically increasing `sequence_number` starting at 0. The response ends
with a terminal `response.completed` or `response.incomplete` event and then
connection close; **there is no `data: [DONE]`** (that terminator is specific
to chat/completions). The emitted event set is:

| Event type | Key fields | When |
|---|---|---|
| `response.created` | `response` (status `in_progress`, `output: []`, `usage: null`) | First frame |
| `response.in_progress` | `response` | Second frame |
| `response.output_item.added` | `output_index`, `item` | Item starts (`message`/`reasoning`/`function_call`) |
| `response.content_part.added` | `item_id`, `output_index`, `content_index`, `part` | Message text part opens (`output_text`, empty `annotations: []`) |
| `response.output_text.delta` | `item_id`, `output_index`, `content_index`, `delta` | Each live content delta |
| `response.output_text.done` | `item_id`, `output_index`, `content_index`, `text` | Full message text |
| `response.content_part.done` | `item_id`, `output_index`, `content_index`, `part` | Completed `output_text` part |
| `response.output_item.done` | `output_index`, `item` | Item completes with final content/arguments |
| `response.reasoning_summary_part.added` | `item_id`, `output_index`, `summary_index`, `part` | Reasoning summary opens (`summary_text`) |
| `response.reasoning_summary_text.delta` | `item_id`, `output_index`, `summary_index`, `delta` | Live reasoning delta |
| `response.reasoning_summary_text.done` | `item_id`, `output_index`, `summary_index`, `text` | Full reasoning summary text |
| `response.reasoning_summary_part.done` | `item_id`, `output_index`, `summary_index`, `part` | Completed summary part |
| `response.function_call_arguments.delta` | `item_id`, `output_index`, `delta` | Parsed tool call arguments (emitted once complete) |
| `response.function_call_arguments.done` | `item_id`, `output_index`, `arguments` | Full arguments JSON string |
| `response.completed` | `response` (status `completed`, final `output`, `output_text`, `usage`, `fermion_stats`) | Normal terminal frame |
| `response.incomplete` | `response` (status `incomplete`, `incomplete_details.reason: "max_output_tokens"`) | Terminal frame when `finish_reason == "length"` |
| `error` | `type: "error"`, `sequence_number`, `code: "generation_failed"`, `message: "generation failed"`, `param: null`, nested `error` envelope | Engine/generation failure mid-stream (sanitized; no traceback or `[DONE]`) |

For text output, item `output_index`/`content_index` are 0 and every event for
that message shares the same `item_id` (`msg_...`). A reasoning item
(`rs_...`) is emitted at the next `output_index` with the reasoning summary
events and is included in the completed `output` before the message, with
`reasoning_content` also present at top level (matching the non-streaming
convenience field). Tool calls (`fc_...`) stream `item_id`/`output_index` with
the parsed arguments string and appear in `output` in the same shape as the
non-streaming `function_call` items (`id`, `type`, `status`, `arguments`,
`call_id`, `name`); an empty non-tool response emits an empty message item.
`max_output_tokens`, `temperature`, `top_p`, `seed`, `stop` (same content
hold-back), `instructions`, `input`/`messages`, `tools`, `tool_choice`,
reasoning fields and prompt-cache reuse behave as in the chat endpoints;
`usage` in the terminal response matches the non-streaming Responses usage
(including `cached_tokens`). Validation, queueing, single-slot enforcement,
disconnect cancellation and error sanitization match chat SSE: disconnects
cancel the generation without an error frame, and queue timeout/slot busy
errors are returned before SSE starts as normal JSON error envelopes.

### `GET /health` and `GET /v1/health`

```json
{"status":"ok","model":"neutrino-2","backend":"vulkan",
 "backend_info":"...","context_window":8192,"version":"0.3.0",
 "uptime_s":12.3,"active_generations":0,"queue_timeout":120.0}
```

With `--warmup`, one tiny engine step runs before the serving/ready line is
printed and the port starts accepting requests.

### `GET /metrics`

Prometheus 0.0.4 text format (`text/plain; version=0.0.4; charset=utf-8`) with
counters/gauges such as:

```text
neutrino_requests_total{method="POST",endpoint="chat_completions",status="200"} 1
neutrino_errors_total{code="invalid_request_error"} 2
neutrino_tokens_prompt_total 46
neutrino_tokens_completion_total 2
neutrino_tokens_total 48
neutrino_cancelled_requests_total 0
neutrino_requests_in_flight 0
neutrino_uptime_seconds 12.3
```

## Queue, concurrency, cancellation, shutdown

- A single generation slot (`Semaphore(1)`) protects the engine. Additional
  requests wait up to `--queue-timeout`; if the wait expires the server returns
  429 `queue_timeout` with `Retry-After: 1`. Queued waiters poll their socket
  (about every 0.2 s); a closed client frees the handler slot promptly and logs
  status 499 without acquiring the generation slot. When FIN is seen while
  queued, the server writes one legal `HTTP/1.1 100 Continue` interim response
  and checks `SO_ERROR`: RST/EPIPE means closed, while a valid half-closed
  reader stays queued and receives the normal final response.
- HTTP handler concurrency is capped by `--max-request-threads` (default 32,
  config `max_request_threads`). When all slots are in use, new connections
  receive an immediate 503 JSON error with `code: "too_many_requests"`; this
  is separate from the generation queue's 429.
- Streaming writes are flushed per delta. A broken pipe/reset/timeout on write
  sets the request's cancel flag; the generator checks cancellation before each
  prefill/decode step and raises, `finally` closes the generator (releasing the
  engine lock) and frees the queue slot. A client FIN is not treated as a
  cancel (half-close compatibility); full-close while a non-streaming request
  is in a long silent prefill is only observed on the next write/response or
  SSE progress keep-alive (TCP limitation).
- `SIGINT`/`SIGTERM` trigger graceful shutdown: active generations are
  cancelled, the serving loop stops, the engine lock is drained, and the
  engine/weights are closed. The server never touches ports 8080/8090.
- Engine errors return 500 for non-streaming requests. Chat/completions
  streams emit a sanitized SSE error event then `[DONE]`; `/v1/responses`
  streams emit a sanitized named `error` event and end without `[DONE]`.
  `/health` then answers 503 and the server exits with code 1, so that systemd
  starts a fresh process.

## API key auth and CORS

If `--api-key` / `NEUTRINO_API_KEY` / config `api_key` is non-empty, all
`/v1/*` endpoints except `/health` and `/v1/health` (and `/metrics`) require
`Authorization: Bearer KEY` (or `X-API-Key: KEY`). Missing/invalid keys return
401 JSON. Preflight `OPTIONS` is unauthenticated. Requests with a foreign
`Origin` or an unknown `Host` name get 403. With `--cors-origin`, that origin is
accepted and sent back as `Access-Control-Allow-Origin` on every response,
including SSE and errors.

## systemd user unit

`scripts/neutrino.service` is a user unit template:

```ini
[Service]
ExecStart=%h/.local/bin/neutrino serve --config %h/.config/neutrino/config.toml
Restart=on-failure
RestartSec=3
KillSignal=SIGTERM
TimeoutStopSec=30
```

Install with:

```bash
mkdir -p ~/.config/systemd/user ~/.config/neutrino
cp scripts/neutrino.service ~/.config/systemd/user/neutrino.service
# create ~/.config/neutrino/config.toml (set port; default 8000)
systemctl --user daemon-reload
systemctl --user enable --now neutrino.service
systemctl --user status neutrino.service
journalctl --user -u neutrino.service -f
```

## Implementation notes

- `Generator.generate_stream(...)` yields live events:
  `{"type":"delta","field":"reasoning_content"|"content","text":...}`,
  `{"type":"tool_call","index":0,"tool_call":{...}}`,
  optional `{"type":"raw_delta","text":...}` (for raw completions), and
  `{"type":"done","result":GenResult,"stats":{...}}`. `Generator.generate(...)`
  consumes it and returns `GenResult`, preserving the CLI/bench API.
- Output parsing is incremental with marker-boundary hold-back, so special
  markers split across tokens are not leaked; UTF-8 sequences split across
  byte-level tokens are held until complete. Stop strings use a character
  hold-back buffer on `content`.
- `/v1/chat/completions`, `/v1/completions` and `/v1/responses` streaming are
  supported; Responses uses named events and terminates with
  `response.completed`/`response.incomplete` (no `[DONE]`).
