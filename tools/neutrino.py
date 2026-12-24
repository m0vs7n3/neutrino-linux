#!/usr/bin/env python3
"""Native Linux frontend for FermionResearch/Neutrino-2 (FV51MAC1).

The C++ engine (libneutrino_ffi.so) does all model math natively; this script
provides the Neutrino prompt template, tokenizer, sampler, OpenAI-compatible
HTTP server and a small CLI. Self-contained venv: .venv/bin/python.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from jinja2 import Environment
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets" / "tokenizer"
DEFAULT_WEIGHTS = ROOT / "models" / "neutrino-2-mac.weights"
DEFAULT_LIB = Path(os.environ.get("NEUTRINO_LIB", ROOT / "build" / "libneutrino_ffi.so"))

VOCAB_SIZE = 200058
EOS_IDS = {200006, 200011}
MARKERS = [
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|message_model|>",
    "<|message_user|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<|end_turn|>",
    "<|unused_200011|>",
]
_EFFORT = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.45,
    "high": 0.8,
    "xhigh": 0.95,
    "max": 0.95,
}
DEFAULT_IDENTITY = "You are Neutrino-2, a model by Fermion Research."


class NativeEngine:
    def __init__(self, weights: Path, max_seq: int, threads: int, lib_path: Path = DEFAULT_LIB, backend: str = "auto"):
        self.lib = ctypes.CDLL(str(lib_path))
        L = self.lib
        L.n2_create.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
        L.n2_create.restype = ctypes.c_void_p
        L.n2_create_backend.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        L.n2_create_backend.restype = ctypes.c_void_p
        L.n2_backend.argtypes = [ctypes.c_void_p]
        L.n2_backend.restype = ctypes.c_int
        L.n2_backend_info.argtypes = [ctypes.c_void_p]
        L.n2_backend_info.restype = ctypes.c_char_p
        L.n2_destroy.argtypes = [ctypes.c_void_p]
        L.n2_reset.argtypes = [ctypes.c_void_p]
        L.n2_pos.argtypes = [ctypes.c_void_p]
        L.n2_pos.restype = ctypes.c_uint32
        L.n2_kv_bytes.argtypes = [ctypes.c_void_p]
        L.n2_kv_bytes.restype = ctypes.c_uint64
        L.n2_step.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
        L.n2_step.restype = ctypes.c_int
        L.n2_last_error.argtypes = [ctypes.c_void_p]
        L.n2_last_error.restype = ctypes.c_char_p
        err = ctypes.create_string_buffer(512)
        mode = {"cpu": 0, "vulkan": 1, "auto": 2}.get(str(backend).lower())
        if mode is None:
            raise ValueError(f"unknown backend: {backend}")
        self.handle = L.n2_create_backend(str(weights).encode(), int(max_seq), int(threads), mode, err, 512)
        if not self.handle:
            raise RuntimeError(f"failed to create engine: {err.value.decode()}")
        self.max_seq = int(max_seq)
        self.threads = int(threads)
        self.backend = "vulkan" if L.n2_backend(self.handle) == 1 else "cpu"
        self.backend_info = L.n2_backend_info(self.handle).decode()
        self._logits = np.zeros(VOCAB_SIZE, dtype=np.float32)
        self._logits_ptr = self._logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def close(self):
        if getattr(self, "handle", None):
            self.lib.n2_destroy(self.handle)
            self.handle = None

    def reset(self):
        self.lib.n2_reset(self.handle)

    def pos(self) -> int:
        return int(self.lib.n2_pos(self.handle))

    def kv_bytes(self) -> int:
        return int(self.lib.n2_kv_bytes(self.handle))

    def last_error(self) -> str:
        return self.lib.n2_last_error(self.handle).decode()

    def step(self, token: int, want_logits: bool = True) -> Optional[np.ndarray]:
        r = self.lib.n2_step(self.handle, int(token), self._logits_ptr if want_logits else None)
        if r != 0:
            raise RuntimeError(self.last_error())
        return self._logits if want_logits else None


class NeutrinoTokenizer:
    def __init__(self, tok_dir: Path = ASSETS):
        self.tok = Tokenizer.from_file(str(Path(tok_dir) / "tokenizer.json"))
        self.eos_ids = set(EOS_IDS)
        tmpl_src = (Path(tok_dir) / "chat_template.jinja").read_text(encoding="utf-8")
        tmpl_src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tmpl_src)
        self.env = Environment(trim_blocks=True, lstrip_blocks=True)
        self.env.globals["raise_exception"] = self._raise_exc
        self.env.filters["tojson"] = lambda v, **kw: json.dumps(
            v, ensure_ascii=False, sort_keys=bool(kw.get("sort_keys", False)),
            separators=kw.get("separators", None),
        )
        self.tmpl = self.env.from_string(tmpl_src)

    @staticmethod
    def _raise_exc(msg):
        raise ValueError(msg)

    @staticmethod
    def normalize_messages(messages: list[dict]) -> list[dict]:
        norm = []
        injected_sys_id = False
        for m in messages:
            d = dict(m)
            if d.get("role") == "developer":
                d["role"] = "system"
            if d.get("role") == "system" and not injected_sys_id and isinstance(d.get("content"), str):
                c = d["content"]
                cl = c.lower()
                if "neutrino-2" not in cl and "fermion research" not in cl:
                    cs = c.lstrip()
                    if cs and not re.match(r"^you\s+are\b", cs, re.I):
                        d["content"] = DEFAULT_IDENTITY + "\n\n" + c
                injected_sys_id = True
            if d.get("role") == "assistant" and d.get("tool_calls"):
                new_tcs = []
                for tc in d["tool_calls"]:
                    tcd = dict(tc)
                    fn = dict(tcd.get("function") or {})
                    a = fn.get("arguments", {})
                    if isinstance(a, str):
                        try:
                            a = json.loads(a) if a.strip() else {}
                        except Exception:
                            a = {"raw": a}
                    if not isinstance(a, dict):
                        a = {"value": a}
                    fn["arguments"] = a
                    tcd["function"] = fn
                    new_tcs.append(tcd)
                d["tool_calls"] = new_tcs
            if d.get("content") is None:
                d["content"] = ""
            norm.append(d)
        return norm

    @staticmethod
    def _effort_value(reasoning_effort: Any, enable_thinking: Optional[bool]) -> float:
        if enable_thinking is False:
            return 0.0
        if reasoning_effort is None:
            return 0.45
        if isinstance(reasoning_effort, (int, float)):
            return float(reasoning_effort)
        k = str(reasoning_effort).strip().lower()
        if k in _EFFORT:
            return _EFFORT[k]
        try:
            return float(k)
        except ValueError:
            return 0.45

    def render(self, messages: list[dict], reasoning_effort: Any = "medium",
               tools: Optional[list] = None, enable_thinking: Optional[bool] = None) -> str:
        norm = self.normalize_messages(messages)
        eff = reasoning_effort
        if enable_thinking is False:
            eff = "none"
        kwargs = dict(messages=norm, add_generation_prompt=True, reasoning_effort=eff, tools=tools or None)
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        return self.tmpl.render(**kwargs)

    def encode_messages(self, messages: list[dict], reasoning_effort: Any = "medium",
                        tools: Optional[list] = None, enable_thinking: Optional[bool] = None) -> tuple[list[int], str]:
        text = self.render(messages, reasoning_effort, tools, enable_thinking)
        ids = self.tok.encode(text, add_special_tokens=False).ids
        if tools and ids[-2:] == [200001, 200004]:
            ids = ids[:-1]
        return ids, text

    def decode(self, ids: Iterable[int], skip_special: bool = False) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=skip_special)


def default_thinking_budget(max_tokens: int, effort: Any, enable_thinking: Optional[bool]) -> int:
    if enable_thinking is False:
        return 0
    if isinstance(effort, (int, float)):
        e = float(effort)
    else:
        e = _EFFORT.get(str(effort or "medium").strip().lower(), 0.45)
    if e <= 0:
        return 0
    mt = max(0, int(max_tokens))
    if mt < 768:
        return max(0, mt // 2)
    if e <= 0.25:
        return min(2048, max(512, mt - 1024))
    if e <= 0.6:
        return min(4096, max(1024, mt - 2048))
    if e >= 0.9:
        return max(2048, mt - 2048)
    return min(12288, max(2048, mt - 2048))


def sample_logits(logits: np.ndarray, temperature: float, top_p: float, rng: np.random.Generator) -> int:
    if temperature <= 1e-5:
        return int(np.argmax(logits))
    l = logits.astype(np.float64) / float(temperature)
    mx = float(np.max(l))
    cand = np.flatnonzero(l >= mx - 18.0)
    vals = l[cand]
    vals = np.exp(vals - mx)
    vals /= vals.sum()
    if top_p < 1.0:
        order = np.argsort(-vals, kind="stable")
        cum = np.cumsum(vals[order])
        cut = int(np.searchsorted(cum, top_p)) + 1
        keep = order[:cut]
        cand = cand[keep]
        vals = vals[keep]
        vals = vals / vals.sum()
    idx = int(rng.choice(len(cand), p=vals))
    return int(cand[idx])


@dataclass
class GenResult:
    content: str
    reasoning_content: str
    raw: str
    generated_ids: list[int]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    prefill_s: float
    decode_s: float
    prefill_tps: float
    decode_tps: float
    thinking_budget: int
    forced_summary: bool = False
    tool_calls: list[dict] = None

    def __post_init__(self):
        if self.tool_calls is None:
            self.tool_calls = []

    def usage(self) -> dict:
        out = {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {},
        }
        return out


def parse_generated(raw: str, initial_mode: str = "header") -> tuple[str, str, list[dict]]:
    """Split generated Neutrino text into (content, reasoning_content, tool_calls)."""
    # Tokenizer markers are literal strings when special tokens are decoded.
    pos = 0
    mode = initial_mode
    content: list[str] = []
    reasoning: list[str] = []
    tool_buf: Optional[list[str]] = None
    tool_calls: list[dict] = []
    marker_re = re.compile("|".join(re.escape(m) for m in MARKERS))

    def flush_tool():
        nonlocal tool_buf
        if tool_buf is None:
            return
        payload = "".join(tool_buf).strip()
        tool_buf = None
        if not payload:
            return
        obj = None
        for cut in range(0, min(6, len(payload)) + 1):
            try:
                obj = json.loads(payload[: len(payload) - cut] if cut else payload)
                break
            except Exception:
                continue
        if isinstance(obj, dict):
            name = obj.get("name") or obj.get("tool") or ""
            args = obj.get("args", obj.get("arguments", {}))
            if isinstance(args, str):
                args_s = args
            else:
                args_s = json.dumps(args, separators=(",", ":"), ensure_ascii=False)
            tool_calls.append({
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {"name": str(name), "arguments": args_s},
            })
        else:
            content.append(payload)

    while pos < len(raw):
        m = marker_re.search(raw, pos)
        if m is None:
            chunk = raw[pos:]
            if mode == "think":
                reasoning.append(chunk)
            elif mode == "tool":
                if tool_buf is None:
                    tool_buf = []
                tool_buf.append(chunk)
            elif mode in ("text",):
                content.append(chunk)
            break
        if m.start() > pos:
            chunk = raw[pos:m.start()]
            if mode == "think":
                reasoning.append(chunk)
            elif mode == "tool":
                if tool_buf is None:
                    tool_buf = []
                tool_buf.append(chunk)
            elif mode == "text":
                content.append(chunk)
        tag = m.group(0)
        pos = m.end()
        if tag == "<|content_thinking|>":
            mode = "think"
        elif tag == "<|content_text|>":
            mode = "text"
        elif tag in ("<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>"):
            mode = "tool"
            tool_buf = []
        elif tag in ("<|message_model|>", "<|message_user|>", "<|message_system|>", "<|message_tool|>"):
            flush_tool()
            mode = "header"
        elif tag == "<|end_message|>":
            flush_tool()
            mode = "header"
        elif tag in ("<|content_model_end_sampling|>", "<|end_turn|>", "<|unused_200011|>"):
            pass
    flush_tool()
    return "".join(content), "".join(reasoning), tool_calls


def initial_mode_from_prompt(prompt_text: str) -> str:
    t = prompt_text.rstrip()
    if t.endswith("<|content_text|>"):
        return "text"
    if t.endswith("<|content_invoke_tool_json|>"):
        return "tool"
    return "header"


class Generator:
    def __init__(self, engine: NativeEngine, tok: NeutrinoTokenizer):
        self.engine = engine
        self.tok = tok
        self._lock = threading.Lock()

    def generate(self, messages: list[dict], *, reasoning_effort: Any = "medium",
                 enable_thinking: Optional[bool] = None, max_tokens: int = 512,
                 temperature: float = 0.6, top_p: float = 0.95, seed: Optional[int] = None,
                 tools: Optional[list] = None, thinking_budget: Optional[int] = None,
                 stop: Optional[list[str]] = None,
                 prompt_override: Optional[tuple[list[int], str]] = None) -> GenResult:
        with self._lock:
            if prompt_override is not None:
                prompt_ids, prompt_text = prompt_override
            else:
                prompt_ids, prompt_text = self.tok.encode_messages(
                    messages, reasoning_effort, tools, enable_thinking)
            if len(prompt_ids) >= self.engine.max_seq:
                raise ValueError(f"context_length_exceeded: prompt {len(prompt_ids)} >= ctx {self.engine.max_seq}")
            max_tokens = max(1, min(int(max_tokens), self.engine.max_seq - len(prompt_ids)))
            if enable_thinking is False:
                effort_val = 0.0
            else:
                effort_val = self.tok._effort_value(reasoning_effort, enable_thinking)
            if effort_val <= 0.0:
                budget = 0
            elif thinking_budget is not None:
                budget = max(0, int(thinking_budget))
            else:
                budget = default_thinking_budget(max_tokens, reasoning_effort, enable_thinking)
            rng = np.random.default_rng(seed if seed is not None else np.random.default_rng().integers(0, 2**63 - 1))
            self.engine.reset()
            t0 = time.perf_counter()
            last_logits = None
            for i, tid in enumerate(prompt_ids):
                last_logits = self.engine.step(tid, want_logits=(i == len(prompt_ids) - 1))
            t1 = time.perf_counter()

            generated: list[int] = []
            forced_queue: list[int] = []
            forced_summary = False
            think_open = False
            think_done = False
            think_len = 0
            finish_reason = "stop"
            t_decode0 = time.perf_counter()
            logits = last_logits
            while len(generated) < max_tokens:
                if forced_queue:
                    tok_id = forced_queue.pop(0)
                else:
                    tok_id = sample_logits(logits, temperature, top_p, rng)
                if tok_id in EOS_IDS:
                    finish_reason = "stop"
                    break
                generated.append(tok_id)
                # Update thinking state for the budget circuit breaker.
                if tok_id == 200008:
                    think_open = True
                    think_done = False
                    think_len = 0
                elif tok_id == 200010 and think_open and not think_done:
                    think_done = True
                    think_open = False
                elif tok_id == 200004 and think_open:
                    think_done = True
                    think_open = False
                elif think_open and tok_id not in (200001, 200004, 200008, 200010):
                    think_len += 1
                if len(generated) >= max_tokens:
                    finish_reason = "length"
                    break
                if (think_open and not think_done and not forced_queue and budget > 0
                        and think_len >= budget and len(generated) + 4 < max_tokens):
                    forced_summary = True
                    nudge = self.tok.tok.encode("\n\nTime to summarize and give the final answer.", add_special_tokens=False).ids
                    forced_queue.extend(nudge + [200010, 200001, 200004])
                    think_open = False
                    think_done = True
                logits = self.engine.step(tok_id, want_logits=True)
            else:
                finish_reason = "length"
            if len(generated) >= max_tokens and finish_reason == "stop":
                finish_reason = "length"
            t_decode1 = time.perf_counter()
            raw = self.tok.decode(generated, skip_special=False)
            content, reasoning, tool_calls = parse_generated(raw, initial_mode_from_prompt(prompt_text))
            if stop:
                for s in stop:
                    if s and s in content:
                        content = content[:content.index(s)]
                        break
            if tool_calls:
                finish_reason = "tool_calls"
            prefill_s = t1 - t0
            decode_s = t_decode1 - t_decode0
            n_dec = len(generated)
            return GenResult(
                content=content,
                reasoning_content=reasoning,
                raw=raw,
                generated_ids=generated,
                finish_reason=finish_reason,
                prompt_tokens=len(prompt_ids),
                completion_tokens=n_dec,
                prefill_s=prefill_s,
                decode_s=decode_s,
                prefill_tps=(len(prompt_ids) / prefill_s) if prefill_s > 0 else 0.0,
                decode_tps=(n_dec / decode_s) if decode_s > 0 else 0.0,
                thinking_budget=budget,
                forced_summary=forced_summary,
                tool_calls=tool_calls,
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def make_generator(args) -> tuple[NativeEngine, NeutrinoTokenizer, Generator]:
    tok = NeutrinoTokenizer()
    eng = NativeEngine(Path(args.weights), args.ctx, args.threads, Path(args.lib), backend=getattr(args, "backend", "auto"))
    print(f"[neutrino] backend={eng.backend}: {eng.backend_info}", file=sys.stderr, flush=True)
    return eng, tok, Generator(eng, tok)


def cmd_chat(args):
    eng, tok, gen = make_generator(args)
    try:
        messages = [{"role": "user", "content": args.prompt}]
        res = gen.generate(messages, reasoning_effort=args.effort, enable_thinking=False if args.no_thinking else None,
                           max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p,
                           seed=args.seed, thinking_budget=args.thinking_budget)
        if args.json:
            print(json.dumps({
                "content": res.content,
                "reasoning_content": res.reasoning_content,
                "finish_reason": res.finish_reason,
                "usage": res.usage(),
                "stats": {"prefill_s": res.prefill_s, "prefill_tps": res.prefill_tps,
                          "decode_s": res.decode_s, "decode_tps": res.decode_tps,
                          "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens},
            }, ensure_ascii=False, indent=2))
        else:
            if args.show_thinking and res.reasoning_content:
                print("--- thinking ---")
                print(res.reasoning_content)
                print("--- answer ---")
            print(res.content)
            if args.stats:
                print(f"[prefill {res.prompt_tokens} tok {res.prefill_s:.2f}s {res.prefill_tps:.2f} tok/s; "
                      f"decode {res.completion_tokens} tok {res.decode_s:.2f}s {res.decode_tps:.2f} tok/s; "
                      f"finish={res.finish_reason}]", file=sys.stderr)
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP server
# ---------------------------------------------------------------------------
def make_server(gen: Generator, host: str, port: int, default_effort: str = "medium",
                default_max_tokens: int = 512) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            sys.stderr.write("[neutrino] " + (fmt % a) + "\n")

        def _send_json(self, obj: dict, code: int = 200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _send_error(self, code: int, msg: str, typ: str = "invalid_request_error"):
            self._send_json({"error": {"message": msg, "type": typ, "param": None, "code": None}}, code)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/v1/health"):
                self._send_json({"status": "ok", "model": "neutrino-2", "backend": gen.engine.backend, "backend_info": gen.engine.backend_info})
            elif path in ("/v1/models", "/models"):
                self._send_json({"object": "list", "data": [{
                    "id": "neutrino-2", "object": "model", "created": 0, "owned_by": "fermion-research",
                    "context_window": gen.engine.max_seq,
                }]})
            elif path == "/":
                self._send_json({"name": "neutrino-linux", "model": "neutrino-2",
                                 "endpoints": ["/v1/models", "/v1/chat/completions", "/v1/completions", "/health"]})
            else:
                self._send_error(404, "not found", "not_found_error")

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path in ("/chat/completions", "/v1/chat/completions"):
                return self._chat_completions()
            if path in ("/completions", "/v1/completions"):
                return self._completions()
            self._send_error(404, "not found", "not_found_error")

        def _read_json(self) -> Optional[dict]:
            try:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n)
                obj = json.loads(raw.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("body must be an object")
                return obj
            except Exception as e:
                self._send_error(400, f"invalid JSON body: {e}")
                return None

        def _chat_completions(self):
            req = self._read_json()
            if req is None:
                return
            messages = req.get("messages")
            if not isinstance(messages, list) or not messages:
                return self._send_error(400, "messages must be a non-empty list")
            for m in messages:
                if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
                    return self._send_error(400, f"invalid message role: {m!r}")
                c = m.get("content")
                if c is not None and not isinstance(c, str) and not isinstance(c, list):
                    return self._send_error(400, "unsupported message content")
            max_tokens = req.get("max_tokens", req.get("max_completion_tokens", default_max_tokens))
            try:
                max_tokens = int(max_tokens)
                if max_tokens < 1:
                    raise ValueError
            except Exception:
                return self._send_error(400, "max_tokens must be a positive integer")
            temp = float(req.get("temperature", 0.6))
            top_p = float(req.get("top_p", 0.95))
            if not (0.0 <= temp <= 2.0) or not (0.0 < top_p <= 1.0):
                return self._send_error(400, "invalid temperature or top_p")
            effort = req.get("reasoning_effort", req.get("reasoning", {}).get("effort") if isinstance(req.get("reasoning"), dict) else None)
            effort = effort if effort is not None else default_effort
            enable_thinking = req.get("enable_thinking")
            if enable_thinking is None and isinstance(req.get("chat_template_kwargs"), dict):
                enable_thinking = req["chat_template_kwargs"].get("enable_thinking")
            thinking_budget = req.get("thinking_budget")
            tools = req.get("tools")
            tool_choice = req.get("tool_choice")
            if tool_choice == "none":
                tools = None
            seed = req.get("seed")
            if seed is not None:
                seed = int(seed) % (2**32)
            stop = req.get("stop")
            if isinstance(stop, str):
                stop = [stop]
            stream = bool(req.get("stream", False))
            try:
                res = gen.generate(messages, reasoning_effort=effort, enable_thinking=enable_thinking,
                                   max_tokens=max_tokens, temperature=temp, top_p=top_p, seed=seed,
                                   tools=tools, thinking_budget=thinking_budget if thinking_budget is not None else None,
                                   stop=stop)
            except ValueError as e:
                msg = str(e)
                code = "context_length_exceeded" if "context_length_exceeded" in msg else None
                return self._send_json({"error": {"message": msg, "type": "invalid_request_error", "param": None, "code": code}}, 400)
            except Exception as e:
                return self._send_error(500, f"generation failed: {e}", "server_error")
            cid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            msg: dict[str, Any] = {"role": "assistant", "content": res.content if res.content or not res.tool_calls else None}
            if res.reasoning_content:
                msg["reasoning_content"] = res.reasoning_content
            if res.tool_calls:
                msg["tool_calls"] = res.tool_calls
            stats = {"prompt_tokens": res.prompt_tokens, "prefill_new_tokens": res.prompt_tokens,
                     "completion_tokens": res.completion_tokens, "prefill_s": res.prefill_s,
                     "decode_tok_s": res.decode_tps, "spec_active": False, "cache_source": "cold"}
            usage = res.usage()
            if not stream:
                self._send_json({
                    "id": cid, "object": "chat.completion", "created": created, "model": "neutrino-2",
                    "system_fingerprint": None,
                    "choices": [{"index": 0, "message": msg, "logprobs": None, "finish_reason": res.finish_reason}],
                    "usage": usage, "fermion_stats": stats,
                })
                return
            # Streaming: emit reasoning/content deltas once generation completes.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            def send(obj):
                self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.flush()
            chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": "neutrino-2",
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
            send(chunk)
            def emit(field: str, text: str, step: int = 24):
                for i in range(0, len(text), step):
                    send({"id": cid, "object": "chat.completion.chunk", "created": created, "model": "neutrino-2",
                          "choices": [{"index": 0, "delta": {field: text[i:i+step]}, "finish_reason": None}]})
            if res.reasoning_content:
                emit("reasoning_content", res.reasoning_content)
            if res.content:
                emit("content", res.content)
            for i, tc in enumerate(res.tool_calls):
                send({"id": cid, "object": "chat.completion.chunk", "created": created, "model": "neutrino-2",
                      "choices": [{"index": 0, "delta": {"tool_calls": [{
                          "index": i, "id": tc["id"], "type": "function", "function": tc["function"]}]}, "finish_reason": None}]})
            send({"id": cid, "object": "chat.completion.chunk", "created": created, "model": "neutrino-2",
                  "choices": [{"index": 0, "delta": {}, "finish_reason": res.finish_reason,
                               "usage": usage}]})
            if isinstance(req.get("stream_options"), dict) and req["stream_options"].get("include_usage"):
                send({"id": cid, "object": "chat.completion.chunk", "created": created, "model": "neutrino-2",
                      "choices": [], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True

        def _completions(self):
            req = self._read_json()
            if req is None:
                return
            prompt = req.get("prompt")
            if isinstance(prompt, list) and len(prompt) == 1:
                prompt = prompt[0]
            if not isinstance(prompt, str):
                return self._send_error(400, "prompt must be a string")
            if req.get("echo") or req.get("suffix") is not None:
                return self._send_error(400, "echo and suffix are not supported")
            max_tokens = int(req.get("max_tokens", 16))
            temp = float(req.get("temperature", 0.6))
            top_p = float(req.get("top_p", 0.95))
            seed = req.get("seed")
            if seed is not None:
                seed = int(seed) % (2**32)
            ids = gen.tok.tok.encode(prompt, add_special_tokens=False).ids
            try:
                # Raw completion: no chat template. Strip the trailing whitespace that
                # the original runtime also strips, then prepend nothing.
                res = gen.generate([], reasoning_effort="none", enable_thinking=False, max_tokens=max_tokens,
                                   temperature=temp, top_p=top_p, seed=seed,
                                   prompt_override=(ids, prompt))
            except ValueError as e:
                return self._send_json({"error": {"message": str(e), "type": "invalid_request_error", "param": None, "code": "context_length_exceeded"}}, 400)
            except Exception as e:
                return self._send_error(500, f"generation failed: {e}", "server_error")
            text = res.raw
            for mk in MARKERS:
                if mk in text:
                    text = text.split(mk, 1)[0]
            self._send_json({
                "id": "cmpl-" + uuid.uuid4().hex[:24], "object": "text_completion", "created": int(time.time()),
                "model": "neutrino-2", "choices": [{"index": 0, "text": text, "logprobs": None,
                "finish_reason": res.finish_reason}], "usage": res.usage(),
            })

    return ThreadingHTTPServer((host, port), Handler)


def cmd_serve(args):
    eng, tok, gen = make_generator(args)
    srv = make_server(gen, args.host, args.port, args.effort, args.max_tokens)
    print(f"[neutrino] serving neutrino-2 on http://{args.host}:{args.port}/v1 (ctx={args.ctx}, threads={args.threads})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        eng.close()


def cmd_bench(args):
    eng, tok, gen = make_generator(args)
    try:
        messages = [{"role": "system", "content": DEFAULT_IDENTITY}, {"role": "user", "content": args.prompt}]
        res = gen.generate(messages, reasoning_effort=args.effort, enable_thinking=False if args.no_thinking else None,
                           max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p,
                           seed=0, thinking_budget=args.thinking_budget)
        print(f"prefill: {res.prompt_tokens} tokens in {res.prefill_s:.3f}s -> {res.prefill_tps:.2f} tok/s")
        print(f"decode:  {res.completion_tokens} tokens in {res.decode_s:.3f}s -> {res.decode_tps:.2f} tok/s")
        print("finish:", res.finish_reason)
        print("answer:", res.content[:400].replace("\n", "\\n"))
    finally:
        eng.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Neutrino-2 native Linux frontend")
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    common.add_argument("--lib", default=str(DEFAULT_LIB))
    common.add_argument("--ctx", type=int, default=8192)
    common.add_argument("--threads", type=int, default=4)
    common.add_argument("--backend", choices=["cpu", "vulkan", "auto"], default="auto")

    c = sub.add_parser("chat", parents=[common])
    c.add_argument("prompt")
    c.add_argument("--effort", default="medium")
    c.add_argument("--max-tokens", type=int, default=1024)
    c.add_argument("--temperature", type=float, default=0.6)
    c.add_argument("--top-p", type=float, default=0.95)
    c.add_argument("--seed", type=int, default=None)
    c.add_argument("--no-thinking", action="store_true")
    c.add_argument("--thinking-budget", type=int, default=None)
    c.add_argument("--show-thinking", action="store_true")
    c.add_argument("--stats", action="store_true")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_chat)

    s = sub.add_parser("serve", parents=[common])
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--effort", default="medium")
    s.add_argument("--max-tokens", type=int, default=1024)
    s.set_defaults(func=cmd_serve)

    b = sub.add_parser("bench", parents=[common])
    b.add_argument("prompt", nargs="?", default="What is 2+2? Answer with the number.")
    b.add_argument("--effort", default="none")
    b.add_argument("--max-tokens", type=int, default=32)
    b.add_argument("--temperature", type=float, default=0.0)
    b.add_argument("--top-p", type=float, default=0.95)
    b.add_argument("--no-thinking", action="store_true")
    b.add_argument("--thinking-budget", type=int, default=None)
    b.set_defaults(func=cmd_bench)
    return p


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
