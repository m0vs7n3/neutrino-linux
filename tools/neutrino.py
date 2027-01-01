#!/usr/bin/env python3
"""Native Linux frontend for FermionResearch/Neutrino-2 (FV51MAC1).

The C++ engine (libneutrino_ffi.so) does all model math natively; this script
provides the Neutrino prompt template, tokenizer, sampler, OpenAI-compatible
HTTP server and a small CLI. Self-contained venv: .venv/bin/python.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import hmac
import ipaddress
import json
import math
import os
import re
import select
import signal
import socket
import sys
import textwrap
import threading
import time
import tomllib
import traceback
import uuid
from collections import Counter
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import numpy as np
from jinja2 import Environment
from tokenizers import Tokenizer

VERSION = "0.3.0"
VERSION_STRING = f"neutrino-linux {VERSION}"
MODEL_ID = "neutrino-2"
_ROOT_ENV = os.environ.get("NEUTRINO_ROOT")
ROOT = Path(_ROOT_ENV).expanduser().resolve() if _ROOT_ENV else Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets" / "tokenizer"
DEFAULT_WEIGHTS = ROOT / "models" / "neutrino-2-mac.weights"
DEFAULT_LIB = ROOT / "build" / "libneutrino_ffi.so"
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "neutrino" / "config.toml"


def runtime_default_weights() -> Path:
    env = os.environ.get("NEUTRINO_WEIGHTS")
    return Path(env).expanduser() if env else DEFAULT_WEIGHTS


def runtime_default_lib() -> Path:
    env = os.environ.get("NEUTRINO_LIB")
    return Path(env).expanduser() if env else DEFAULT_LIB


def _help_default_weights() -> str:
    env = os.environ.get("NEUTRINO_WEIGHTS")
    return f"{env} (NEUTRINO_WEIGHTS)" if env else f"$NEUTRINO_WEIGHTS or {DEFAULT_WEIGHTS}"


def _help_default_lib() -> str:
    env = os.environ.get("NEUTRINO_LIB")
    return f"{env} (NEUTRINO_LIB)" if env else f"$NEUTRINO_LIB or {DEFAULT_LIB}"


def _load_native_lib(lib_path: Path):
    try:
        return ctypes.CDLL(str(lib_path))
    except OSError as e:
        raise RuntimeError(
            f"cannot load native library {lib_path} (set --lib / NEUTRINO_LIB): {e}") from e
DEFAULT_MAX_BODY_BYTES = 32 * 1024 * 1024
DEFAULT_QUEUE_TIMEOUT = 120.0
MAX_VALIDATION_THREADS = 4
MAX_MESSAGES = 256
MAX_STOPS = 16
MAX_STOP_CHARS = 256
MAX_TOOLS = 128
MAX_TOOL_NAME_CHARS = 256
MAX_TOOL_DESC_CHARS = 65536
ALLOWED_CONFIG_KEYS = {
    "host", "port", "ctx", "threads", "backend", "kv_mode", "effort",
    "max_tokens", "api_key", "queue_timeout", "cors_origin", "allowed_hosts", "max_body_bytes",
    "max_new_ceiling", "client_timeout", "max_request_threads", "weights", "lib",
}

VALID_ROLES = ("system", "developer", "user", "assistant", "tool")
ALLOWED_TOOL_CHOICES = ("none", "auto", "required")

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
MAX_MARKER_LEN = max(len(m) for m in MARKERS)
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
    def __init__(self, weights: Path, max_seq: int, threads: int, lib_path: Path = None, backend: str = "auto"):
        lib_path = Path(lib_path) if lib_path is not None else runtime_default_lib()
        self.lib = _load_native_lib(lib_path)
        L = self.lib
        try:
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
            L.n2_step.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
            L.n2_step.restype = ctypes.c_int
            L.n2_last_error.argtypes = [ctypes.c_void_p]
            L.n2_last_error.restype = ctypes.c_char_p
            L.n2_save_state.argtypes = [ctypes.c_void_p]
            L.n2_save_state.restype = ctypes.c_int
            L.n2_restore_state.argtypes = [ctypes.c_void_p]
            L.n2_restore_state.restype = ctypes.c_int
            L.n2_has_saved_state.argtypes = [ctypes.c_void_p]
            L.n2_has_saved_state.restype = ctypes.c_int
        except AttributeError as e:
            raise RuntimeError(
                f"incompatible native library {lib_path} (missing symbol: {e}); "
                "rebuild or set --lib / NEUTRINO_LIB") from e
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

    def last_error(self) -> str:
        return self.lib.n2_last_error(self.handle).decode()

    def save_state(self) -> None:
        if self.lib.n2_save_state(self.handle) != 0:
            raise RuntimeError(self.last_error())

    def restore_state(self) -> None:
        if self.lib.n2_restore_state(self.handle) != 0:
            raise RuntimeError(self.last_error())

    def has_saved_state(self) -> bool:
        return bool(self.lib.n2_has_saved_state(self.handle))

    def step(self, token: int, want_logits: bool = True) -> Optional[np.ndarray]:
        r = self.lib.n2_step(self.handle, int(token), self._logits_ptr if want_logits else None)
        if r != 0:
            raise RuntimeError(self.last_error())
        return self._logits if want_logits else None


class NeutrinoTokenizer:
    def __init__(self, tok_dir: Path = ASSETS):
        self.tok = Tokenizer.from_file(str(Path(tok_dir) / "tokenizer.json"))
        self.max_token_bytes = max((len(tok.encode("utf-8")) for tok in self.tok.get_vocab()), default=1)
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
        # Control markers inside user or tool text must stay plain text. They are taken out
        # before the template runs and encoded in two pieces, which the tokenizer does not
        # recognise as a marker.
        nonce, markers = uuid.uuid4().hex, []

        def shield(x):
            if isinstance(x, str):
                return re.sub(r"<\|[a-z0-9_]+\|>",
                              lambda m: f"[[{nonce}:{markers.append(m[0]) or len(markers) - 1}]]", x)
            if isinstance(x, dict):
                return {shield(k): shield(v) for k, v in x.items()}
            return [shield(v) for v in x] if isinstance(x, list) else x

        text = self.render(shield(messages), reasoning_effort, shield(tools), enable_thinking)
        ids: list[int] = []
        for i, part in enumerate(re.split(rf"\[\[{nonce}:(\d+)\]\]", text)):
            for piece in ("<|", markers[int(part)][2:]) if i % 2 else (part,):
                ids += self.tok.encode(piece, add_special_tokens=False).ids
        if tools and ids[-2:] == [200001, 200004]:
            ids = ids[:-1]
        plain_text = re.sub(rf"\[\[{nonce}:(\d+)\]\]",
                            lambda m: markers[int(m.group(1))], text)
        return ids, plain_text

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
        budget = min(2048, max(512, mt - 1024))
    elif e <= 0.6:
        budget = min(4096, max(1024, mt - 2048))
    elif e >= 0.9:
        budget = max(2048, mt - 2048)
    else:
        budget = min(12288, max(2048, mt - 2048))
    # Always leave room for the answer: 1,024 tokens, or half of a small limit.
    return min(budget, mt - min(mt // 2, 1024))


def sample_logits(logits: np.ndarray, temperature: float, top_p: float, rng: np.random.Generator) -> int:
    if not np.isfinite(logits).all():
        raise RuntimeError("the engine returned broken numbers (NaN or infinity)")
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
    repetition_stopped: bool = False
    cached_tokens: int = 0

    def __post_init__(self):
        if self.tool_calls is None:
            self.tool_calls = []

    def usage(self) -> dict:
        out = {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": self.cached_tokens},
            "completion_tokens_details": {},
        }
        return out


def parse_generated(raw: str, initial_mode: str = "header") -> tuple[str, str, list[dict]]:
    """Split generated Neutrino text into (content, reasoning_content, tool_calls)."""
    parser = IncrementalParser(initial_mode)
    parser.feed(raw)
    parser.finish()
    return "".join(parser.content_parts), "".join(parser.reasoning_parts), parser.tool_calls


def initial_mode_from_prompt(prompt_text: str) -> str:
    t = prompt_text.rstrip()
    if t.endswith("<|content_text|>"):
        return "text"
    if t.endswith("<|content_invoke_tool_json|>"):
        return "tool"
    return "header"


class GenerationCancelled(Exception):
    """Raised inside a generation when the caller cancels the request."""


class APIError(Exception):
    """An error that maps directly onto an OpenAI-style HTTP error body."""

    def __init__(self, status: int, message: str, type_: str = "invalid_request_error",
                 param: Optional[str] = None, code: Optional[str] = None,
                 headers: Optional[dict] = None):
        super().__init__(message)
        self.status = int(status)
        self.message = message
        self.type = type_
        self.param = param
        self.code = code
        self.headers = headers or {}


class ClientDisconnected(Exception):
    """Raised when a queued client socket is closed before generation starts."""


def _prompt_text_chars(messages: list[dict], tools: Any = None) -> int:
    """Lower-bound character count of text that enters the prompt template."""
    total = 0

    def add(v: Any) -> None:
        nonlocal total
        if isinstance(v, str):
            total += len(v)
        elif isinstance(v, dict):
            for k, val in v.items():
                add(k)
                add(val)
        elif isinstance(v, (list, tuple)):
            for x in v:
                add(x)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            total += 1

    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if not (role in ("system", "developer") and isinstance(content, str)
                and not content.strip()):
            add(content)
        if role == "assistant" and isinstance(m.get("reasoning_content"), str):
            add(m["reasoning_content"])
        if isinstance(m.get("name"), str):
            add(m["name"])
        tcs = m.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if not isinstance(fn, dict):
                    continue
                add(fn.get("name"))
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        add(json.loads(args))
                    except Exception:
                        add(args)
                else:
                    add(args)
    add(tools)
    return total


def _is_cancelled(cancel: Any) -> bool:
    if cancel is None:
        return False
    try:
        if callable(cancel):
            return bool(cancel())
        return bool(cancel.is_set())
    except Exception:
        return False


class IncrementalDecoder:
    """Decode generated token ids incrementally, avoiding partial UTF-8 leaks.

    Byte-level BPE may decode a trailing incomplete UTF-8 sequence as U+FFFD.
    We hold back trailing replacement characters until the sequence is complete.
    """

    def __init__(self, tok: NeutrinoTokenizer):
        self.tok = tok
        self.ids: list[int] = []
        self.emitted = ""

    def add(self, tid: int) -> str:
        self.ids.append(int(tid))
        full = self.tok.decode(self.ids, skip_special=False)
        if full.startswith(self.emitted):
            tail = full[len(self.emitted):]
        else:
            # Defensive fallback: never try to retract already streamed text.
            tail = full[len(self.emitted):] if len(full) > len(self.emitted) else ""
        cut = len(tail)
        while cut > 0 and tail[cut - 1] == "\ufffd":
            cut -= 1
        out = tail[:cut]
        if out:
            self.emitted += out
        return out

    def finish(self) -> str:
        full = self.tok.decode(self.ids, skip_special=False)
        if full.startswith(self.emitted):
            tail = full[len(self.emitted):]
            self.emitted = full
            return tail
        return ""


def _parse_tool_payload(payload: str) -> Optional[dict]:
    payload = payload.strip()
    if not payload:
        return None
    obj = None
    for cut in range(0, min(6, len(payload)) + 1):
        try:
            obj = json.loads(
                payload[: len(payload) - cut] if cut else payload,
                parse_constant=_reject_json_constant,
            )
            break
        except Exception:
            continue
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("tool")
    if not isinstance(name, str) or not name.strip():
        return None
    args = obj.get("args")
    if args is None:
        args = obj.get("arguments")
    if args is None:
        args = {}
    if isinstance(args, str):
        args_s = args
    else:
        try:
            args_s = json.dumps(args, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        except ValueError:
            return None
    return {
        "id": "call_" + uuid.uuid4().hex[:24],
        "type": "function",
        "function": {"name": name.strip(), "arguments": args_s},
    }


class IncrementalParser:
    """Incremental version of parse_generated with the same marker semantics.

    Events are tuples: ("content", text), ("reasoning", text), ("tool_call", tc).
    Markers can be split across token boundaries; a suffix that could be a marker
    prefix is always held back.
    """

    def __init__(self, initial_mode: str = "header"):
        self.mode = initial_mode
        self.buf = ""
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_buf: Optional[list[str]] = None
        self.tool_calls: list[dict] = []

    def _emit_text(self, text: str, events: list) -> None:
        if not text:
            return
        if self.mode == "think":
            self.reasoning_parts.append(text)
            events.append(("reasoning", text))
        elif self.mode == "tool":
            if self.tool_buf is None:
                self.tool_buf = []
            self.tool_buf.append(text)
        elif self.mode == "text":
            self.content_parts.append(text)
            events.append(("content", text))

    def _flush_tool(self, events: list) -> None:
        if self.tool_buf is None:
            return
        payload = "".join(self.tool_buf).strip()
        self.tool_buf = None
        if not payload:
            return
        tc = _parse_tool_payload(payload)
        if tc is not None:
            self.tool_calls.append(tc)
            events.append(("tool_call", tc))
        else:
            self.content_parts.append(payload)
            events.append(("content", payload))

    def _handle_marker(self, tag: str, events: list) -> None:
        if tag == "<|content_thinking|>":
            self._flush_tool(events)
            self.mode = "think"
        elif tag == "<|content_text|>":
            self._flush_tool(events)
            self.mode = "text"
        elif tag in ("<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>"):
            self._flush_tool(events)
            self.mode = "tool"
            self.tool_buf = []
        elif tag in ("<|message_model|>", "<|message_user|>", "<|message_system|>",
                     "<|message_tool|>", "<|end_message|>"):
            self._flush_tool(events)
            self.mode = "header"
        elif tag == "<|content_model_end_sampling|>":
            self._flush_tool(events)
        # <|end_turn|>, <|unused_200011|>: no-op

    def feed(self, text: str) -> list:
        events: list = []
        if not text:
            return events
        self.buf += text
        while True:
            best_pos = None
            best_tag = None
            for m in MARKERS:
                idx = self.buf.find(m)
                if idx != -1 and (best_pos is None or idx < best_pos):
                    best_pos = idx
                    best_tag = m
            if best_tag is not None:
                if best_pos > 0:
                    self._emit_text(self.buf[:best_pos], events)
                self.buf = self.buf[best_pos + len(best_tag):]
                self._handle_marker(best_tag, events)
                continue
            hold = 0
            max_check = min(len(self.buf), MAX_MARKER_LEN - 1)
            for k in range(max_check, 0, -1):
                suffix = self.buf[-k:]
                if any(m.startswith(suffix) for m in MARKERS):
                    hold = k
                    break
            if hold < len(self.buf):
                cut = len(self.buf) - hold
                emit = self.buf[:cut]
                self.buf = self.buf[cut:]
                self._emit_text(emit, events)
            break
        return events

    def finish(self) -> list:
        events: list = []
        if self.buf:
            text = self.buf
            self.buf = ""
            self._emit_text(text, events)
        self._flush_tool(events)
        return events


class StopFilter:
    """Streaming stop-string filter with a hold-back buffer."""

    def __init__(self, stops: Optional[Iterable[str]] = None):
        self.stops = [s for s in (stops or []) if isinstance(s, str) and s]
        self.hold = max((len(s) for s in self.stops), default=0) - 1
        if self.hold < 0:
            self.hold = 0
        self.pending = ""
        self.stopped = False
        self.stop_hit: Optional[str] = None
        self.out_parts: list[str] = []

    def feed(self, text: str) -> list[str]:
        emitted: list[str] = []
        if not text or self.stopped:
            return emitted
        self.pending += text
        best_pos = None
        best_stop = None
        for s in self.stops:
            idx = self.pending.find(s)
            if idx != -1 and (best_pos is None or idx < best_pos):
                best_pos = idx
                best_stop = s
        if best_pos is not None:
            out = self.pending[:best_pos]
            self.pending = ""
            self.stopped = True
            self.stop_hit = best_stop
            if out:
                self.out_parts.append(out)
                emitted.append(out)
            return emitted
        if self.hold == 0:
            out = self.pending
            self.pending = ""
        elif len(self.pending) > self.hold:
            cut = len(self.pending) - self.hold
            out = self.pending[:cut]
            self.pending = self.pending[cut:]
        else:
            out = ""
        if out:
            self.out_parts.append(out)
            emitted.append(out)
        return emitted

    def finish(self) -> list[str]:
        if self.stopped:
            self.pending = ""
            return []
        out = self.pending
        self.pending = ""
        if out:
            self.out_parts.append(out)
            return [out]
        return []

    def value(self) -> str:
        return "".join(self.out_parts)


class RepeatGuard:
    """Detect consecutive identical n-gram blocks for loop breaking."""

    @staticmethod
    def repeated(ids: list[int], ngram: int, repeats: int) -> bool:
        n = int(ngram)
        r = int(repeats)
        if n <= 0 or r <= 1:
            return False
        total = n * r
        if len(ids) < total:
            return False
        base = len(ids) - total
        block = ids[base:base + n]
        for i in range(1, r):
            start = base + i * n
            if ids[start:start + n] != block:
                return False
        return True


class Generator:
    def __init__(self, engine: NativeEngine, tok: NeutrinoTokenizer):
        self.engine = engine
        self.tok = tok
        self._lock = threading.Lock()
        self.held: Optional[list[int]] = None       # tokens the engine has seen since the last reset
        self.saved_prompt: Optional[list[int]] = None  # prompt-end snapshot tokens
        self.saved_logits: Optional[np.ndarray] = None
        self.failed: Optional[str] = None           # set once the engine has failed, never cleared

    def _call(self, method, *args, **kwargs):
        try:
            return method(*args, **kwargs)
        except Exception as e:
            self.failed = str(e) or type(e).__name__
            raise

    def generate_stream(self, messages: list[dict], *, reasoning_effort: Any = "medium",
                        enable_thinking: Optional[bool] = None, max_tokens: int = 512,
                        temperature: float = 0.6, top_p: float = 0.95, seed: Optional[int] = None,
                        tools: Optional[list] = None, thinking_budget: Optional[int] = None,
                        stop: Optional[list[str]] = None,
                        prompt_override: Optional[tuple[list[int], str]] = None,
                        cancel: Any = None, raw_events: bool = False) -> Iterator[dict]:
        """Generate tokens and yield streaming events live.

        Events:
          {"type": "delta", "field": "reasoning_content"|"content", "text": str}
          {"type": "tool_call", "index": int, "tool_call": {...}}
          {"type": "raw_delta", "text": str}  (only when raw_events=True)
          {"type": "done", "result": GenResult, "stats": {...}}
        """
        with self._lock:
            if prompt_override is not None:
                prompt_ids, prompt_text = prompt_override
                prompt_ids = list(prompt_ids)
            else:
                prompt_ids, prompt_text = self.tok.encode_messages(
                    messages, reasoning_effort, tools, enable_thinking)
            if not prompt_ids:
                raise ValueError("empty prompt")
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
            if self.failed:                         # even reset() may hang on a lost GPU
                raise RuntimeError(f"the engine has failed: {self.failed}")
            held, self.held = self.held, None       # stays None if this request fails half way
            has_snap_api = (hasattr(self.engine, "save_state")
                            and hasattr(self.engine, "restore_state")
                            and hasattr(self.engine, "has_saved_state"))
            restored_snapshot = False
            cached = 0
            last_logits = None
            if held and len(held) < len(prompt_ids) and prompt_ids[:len(held)] == held:
                # The live engine state already contains this whole prefix.
                cached = len(held)
                held = list(held)
            else:
                if (has_snap_api and self.saved_prompt is not None and self.saved_logits is not None
                        and self.engine.has_saved_state()
                        and len(self.saved_prompt) <= len(prompt_ids)
                        and prompt_ids[:len(self.saved_prompt)] == self.saved_prompt):
                    # Restore the prompt-end snapshot (e.g. a new turn that shares the
                    # previous system+tools+first user turn but diverges later).
                    try:
                        self.engine.restore_state()
                        restored_snapshot = True
                        cached = len(self.saved_prompt)
                        held = list(self.saved_prompt)
                        if len(prompt_ids) == cached:
                            last_logits = self.saved_logits.copy()
                    except Exception:
                        restored_snapshot = False
                        cached = 0
                        held = []
                        last_logits = None
                if not restored_snapshot:
                    held = []
                    self._call(self.engine.reset)
                    self.saved_prompt = None
                    self.saved_logits = None
                    cached = 0
            if _is_cancelled(cancel):
                raise GenerationCancelled()
            t0 = beat = time.perf_counter()
            if last_logits is None:
                for i, tid in enumerate(prompt_ids[cached:], cached):
                    last_logits = self._call(self.engine.step, tid, want_logits=(i == len(prompt_ids) - 1))
                    held.append(tid)
                    if _is_cancelled(cancel):
                        raise GenerationCancelled()
                    if time.perf_counter() - beat > 5.0:
                        beat = time.perf_counter()
                        yield {"type": "progress"}
            else:
                held = list(prompt_ids)
            t1 = time.perf_counter()
            # Save the prompt-end state before decoding so later turns can reuse it.
            # Saving is an optimization: a failure (e.g. temporary OOM) must not poison
            # the engine; a real device error still surfaces on the next decode step.
            if has_snap_api and not (restored_snapshot and cached == len(prompt_ids)):
                try:
                    self.engine.save_state()
                    self.saved_prompt = list(prompt_ids)
                    self.saved_logits = last_logits.copy()
                except Exception:
                    self.saved_prompt = None
                    self.saved_logits = None

            generated: list[int] = []
            forced_queue: list[int] = []
            forced_summary = False
            repetition_stopped = False
            think_open = False
            think_done = False
            think_len = 0
            finish_reason = "stop"
            stopped_by_stop = False
            repeat_think_used = False
            parser = IncrementalParser(initial_mode_from_prompt(prompt_text))
            decoder = IncrementalDecoder(self.tok)
            stop_filter = StopFilter(stop)
            tool_index = 0

            def transform(parsed_events: list) -> list[dict]:
                nonlocal stop_hit, tool_index
                out: list[dict] = []
                for kind, payload in parsed_events:
                    if kind == "reasoning" and payload:
                        out.append({"type": "delta", "field": "reasoning_content", "text": payload})
                    elif kind == "content" and payload:
                        for piece in stop_filter.feed(payload):
                            if piece:
                                out.append({"type": "delta", "field": "content", "text": piece})
                        if stop_filter.stopped:
                            stop_hit = True
                    elif kind == "tool_call":
                        out.append({"type": "tool_call", "index": tool_index, "tool_call": payload})
                        tool_index += 1
                return out

            stop_hit = False
            raw_stops = [s for s in stop or [] if s] if raw_events else []
            raw_keep, raw_tail = max(map(len, raw_stops), default=0), ""
            t_decode0 = time.perf_counter()
            logits = last_logits
            while len(generated) < max_tokens:
                if _is_cancelled(cancel):
                    raise GenerationCancelled()
                if forced_queue:
                    tok_id = forced_queue.pop(0)
                else:
                    try:
                        tok_id = sample_logits(logits, temperature, top_p, rng)
                    except Exception as e:
                        self.failed = str(e) or type(e).__name__
                        raise
                if tok_id in EOS_IDS:
                    finish_reason = "stop"
                    break
                generated.append(tok_id)
                delta = decoder.add(tok_id)
                if raw_events and delta:
                    yield {"type": "raw_delta", "text": delta}
                    if raw_stops:
                        raw_tail = (raw_tail + delta)[-(raw_keep + len(delta)):]
                        stop_hit = stop_hit or any(s in raw_tail for s in raw_stops)
                if delta:
                    for ev in transform(parser.feed(delta)):
                        yield ev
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
                if stop_hit:
                    stopped_by_stop = True
                    finish_reason = "stop"
                    break
                if (not forced_queue and parser.mode == "text"
                        and RepeatGuard.repeated(generated, 16, 4)):
                    repetition_stopped = True
                    finish_reason = "length"    # cut off, not finished
                    break
                if len(generated) >= max_tokens:
                    finish_reason = "length"
                    break
                if think_open and not think_done and not forced_queue:
                    budget_hit = (budget == 0 and thinking_budget is not None) or (budget > 0 and think_len >= budget)
                    repeat_hit = (not repeat_think_used
                                  and RepeatGuard.repeated(generated, 8, 4))
                    if (budget_hit or repeat_hit) and len(generated) + 4 < max_tokens:
                        if repeat_hit:
                            repeat_think_used = True
                        forced_summary = True
                        nudge = self.tok.tok.encode(
                            "\n\nTime to summarize and give the final answer.",
                            add_special_tokens=False).ids
                        forced_queue.extend(nudge + [200010, 200001, 200004])
                        think_open = False
                        think_done = True
                if _is_cancelled(cancel):
                    raise GenerationCancelled()
                logits = self._call(self.engine.step, tok_id, want_logits=True)
                held.append(tok_id)
            else:
                finish_reason = "length"

            # Decode any held trailing bytes, then flush parser and stop buffer.
            tail = decoder.finish()
            if tail:
                if raw_events:
                    yield {"type": "raw_delta", "text": tail}
                for ev in transform(parser.feed(tail)):
                    yield ev
            for ev in transform(parser.finish()):
                yield ev
            for piece in stop_filter.finish():
                if piece:
                    yield {"type": "delta", "field": "content", "text": piece}
            if stop_filter.stopped and not stop_hit:
                stop_hit = True
                if not stopped_by_stop and finish_reason == "stop":
                    finish_reason = "stop"
            if (len(generated) >= max_tokens and finish_reason == "stop"
                    and not stopped_by_stop and not repetition_stopped):
                finish_reason = "length"
            raw = self.tok.decode(generated, skip_special=False)
            content = stop_filter.value()
            reasoning = "".join(parser.reasoning_parts)
            tool_calls = parser.tool_calls
            if tool_calls:
                finish_reason = "tool_calls"
            t_decode1 = time.perf_counter()
            prefill_s = t1 - t0
            decode_s = t_decode1 - t_decode0
            n_dec = len(generated)
            result = GenResult(
                content=content,
                reasoning_content=reasoning,
                raw=raw,
                generated_ids=generated,
                finish_reason=finish_reason,
                prompt_tokens=len(prompt_ids),
                completion_tokens=n_dec,
                prefill_s=prefill_s,
                decode_s=decode_s,
                prefill_tps=((len(prompt_ids) - cached) / prefill_s) if prefill_s > 0 else 0.0,
                decode_tps=(n_dec / decode_s) if decode_s > 0 else 0.0,
                thinking_budget=budget,
                forced_summary=forced_summary,
                tool_calls=tool_calls,
                repetition_stopped=repetition_stopped,
                cached_tokens=cached,
            )
            stats = {
                "prompt_tokens": result.prompt_tokens,
                "prefill_new_tokens": result.prompt_tokens - cached,
                "completion_tokens": result.completion_tokens,
                "prefill_s": prefill_s,
                "decode_s": decode_s,
                "prefill_tok_s": result.prefill_tps,
                "decode_tok_s": result.decode_tps,
                "thinking_budget": budget,
                "forced_summary": forced_summary,
                "repetition_stopped": repetition_stopped,
                "spec_active": False,
                "cache_source": ("prompt_state" if restored_snapshot
                                 else ("previous_turn" if cached else "cold")),
            }
            self.held = held
            yield {"type": "done", "result": result, "stats": stats}

    def generate(self, messages: list[dict], *, reasoning_effort: Any = "medium",
                 enable_thinking: Optional[bool] = None, max_tokens: int = 512,
                 temperature: float = 0.6, top_p: float = 0.95, seed: Optional[int] = None,
                 tools: Optional[list] = None, thinking_budget: Optional[int] = None,
                 stop: Optional[list[str]] = None,
                 prompt_override: Optional[tuple[list[int], str]] = None,
                 cancel: Any = None) -> GenResult:
        result = None
        for ev in self.generate_stream(
                messages, reasoning_effort=reasoning_effort, enable_thinking=enable_thinking,
                max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=seed,
                tools=tools, thinking_budget=thinking_budget, stop=stop,
                prompt_override=prompt_override, cancel=cancel):
            if ev.get("type") == "done":
                result = ev["result"]
        if result is None:
            raise RuntimeError("generation produced no result")
        return result


# ---------------------------------------------------------------------------
# Request validation helpers
# ---------------------------------------------------------------------------

def _reject_json_constant(name: str):
    raise ValueError(f"invalid JSON constant: {name}")


def validate_json_value(obj: Any, depth: int = 0) -> None:
    """Reject NaN/Infinity and strings that cannot be encoded as strict UTF-8."""
    if depth > 64:
        raise ValueError("JSON nesting too deep")
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("non-finite JSON number")
    elif isinstance(obj, str):
        try:
            obj.encode("utf-8", "strict")
        except UnicodeEncodeError:
            raise ValueError("invalid Unicode surrogate in JSON string")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError("JSON object key must be a string")
            validate_json_value(k, depth + 1)
            validate_json_value(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            validate_json_value(v, depth + 1)

def _is_int_value(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number_value(v: Any) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(float(v)))


def validate_effort(effort: Any, default: Any = "medium") -> Any:
    if effort is None:
        effort = default
    if isinstance(effort, bool):
        raise APIError(400, "reasoning_effort must be a string or number in [0, 0.99]",
                       param="reasoning_effort")
    if isinstance(effort, (int, float)):
        v = float(effort)
        if not math.isfinite(v) or v < 0.0 or v > 0.99:
            raise APIError(400, "reasoning_effort must be in [0, 0.99]",
                           param="reasoning_effort")
        return effort
    if isinstance(effort, str):
        key = effort.strip().lower()
        if key not in _EFFORT:
            allowed = "|".join(_EFFORT.keys())
            raise APIError(400, f"unknown reasoning_effort {effort!r}; expected {allowed} or 0..0.99",
                           param="reasoning_effort")
        return key
    raise APIError(400, "reasoning_effort must be a string or number in [0, 0.99]",
                   param="reasoning_effort")


def validate_messages(messages: Any) -> list[dict]:
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "messages must be a non-empty list", param="messages")
    if len(messages) > MAX_MESSAGES:
        raise APIError(400, f"too many messages (limit {MAX_MESSAGES})", param="messages")
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise APIError(400, f"messages[{i}] must be an object", param="messages")
        role = m.get("role")
        if not isinstance(role, str) or role not in VALID_ROLES:
            raise APIError(400, f"invalid message role: {role!r}", param=f"messages[{i}].role")
        content = m.get("content")
        tool_calls = m.get("tool_calls")
        if content is None:
            if not (role == "assistant" and isinstance(tool_calls, list) and tool_calls):
                raise APIError(400, f"messages[{i}].content is required for role {role!r}",
                               param=f"messages[{i}].content")
        elif isinstance(content, str):
            pass
        elif isinstance(content, list):
            norm_parts = []
            for j, part in enumerate(content):
                if isinstance(part, str):
                    norm_parts.append(part)
                    continue
                if not isinstance(part, dict):
                    raise APIError(400, f"messages[{i}].content[{j}] must be a string or object",
                                   param="messages")
                ptype = part.get("type")
                if ptype in ("text", "input_text"):
                    if not isinstance(part.get("text"), str):
                        raise APIError(400, f"messages[{i}].content[{j}].text must be a string",
                                       param="messages")
                    norm_parts.append(part)
                elif ptype == "output_text":
                    if not isinstance(part.get("text"), str):
                        raise APIError(400, f"messages[{i}].content[{j}].text must be a string",
                                       param="messages")
                    norm_parts.append({"type": "text", "text": part["text"]})
                elif ptype == "refusal":
                    if not isinstance(part.get("refusal"), str):
                        raise APIError(400, f"messages[{i}].content[{j}].refusal must be a string",
                                       param="messages")
                    norm_parts.append({"type": "text", "text": part["refusal"]})
                else:
                    raise APIError(400,
                        f"messages[{i}].content[{j}].type must be 'text', 'input_text', 'output_text', or 'refusal'",
                        param="messages")
            if norm_parts != content:
                m = dict(m)
                m["content"] = norm_parts
                messages = list(messages)
                messages[i] = m
        else:
            raise APIError(400, "unsupported message content", param="messages")
        if tool_calls is not None:
            if not isinstance(tool_calls, list):
                raise APIError(400, f"messages[{i}].tool_calls must be a list", param="messages")
            for j, tc in enumerate(tool_calls):
                if not isinstance(tc, dict):
                    raise APIError(400, f"messages[{i}].tool_calls[{j}] must be an object",
                                   param="messages")
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    raise APIError(400, f"messages[{i}].tool_calls[{j}].function must be an object",
                                   param="messages")
                if not isinstance(fn.get("name"), str) or not fn["name"]:
                    raise APIError(400, f"messages[{i}].tool_calls[{j}].function.name must be a non-empty string",
                                   param="messages")
    return messages


def validate_stop(stop: Any) -> Optional[list[str]]:
    if stop is None:
        return None
    if isinstance(stop, str):
        out = [stop] if stop else []
    elif isinstance(stop, list):
        out = []
        for s in stop:
            if not isinstance(s, str):
                raise APIError(400, "stop must be a string or a list of strings", param="stop")
            out.append(s)
    else:
        raise APIError(400, "stop must be a string or a list of strings", param="stop")
    if len(out) > MAX_STOPS:
        raise APIError(400, f"too many stop sequences (limit {MAX_STOPS})", param="stop")
    if any(len(x) > MAX_STOP_CHARS for x in out):
        raise APIError(400, f"stop sequence too long (limit {MAX_STOP_CHARS} chars)", param="stop")
    return out


def validate_seed(seed: Any) -> Optional[int]:
    if seed is None:
        return None
    if not _is_int_value(seed):
        raise APIError(400, "seed must be an integer", param="seed")
    return int(seed) % (2 ** 32)


def _validate_sampling(req: dict) -> tuple[float, float]:
    temp = req.get("temperature", 0.6)
    if not _is_number_value(temp) or not (0.0 <= float(temp) <= 2.0):
        raise APIError(400, "temperature must be a number in [0, 2]", param="temperature")
    top_p = req.get("top_p", 0.95)
    if not _is_number_value(top_p) or not (0.0 <= float(top_p) <= 1.0):
        raise APIError(400, "top_p must be a number in [0, 1]", param="top_p")
    return float(temp), float(top_p)


def _validate_stream_options(req: dict) -> bool:
    so = req.get("stream_options")
    if so is None:
        return False
    if not isinstance(so, dict):
        raise APIError(400, "stream_options must be an object", param="stream_options")
    include_usage = so.get("include_usage", False)
    if not isinstance(include_usage, bool):
        raise APIError(400, "stream_options.include_usage must be a boolean",
                       param="stream_options")
    return include_usage


def _validate_model_field(req: dict) -> None:
    if "model" in req and req["model"] is not None:
        if not isinstance(req["model"], str) or not req["model"]:
            raise APIError(400, "model must be a non-empty string", param="model")


def _validate_stream(req: dict) -> bool:
    stream = req.get("stream", False)
    if not isinstance(stream, bool):
        raise APIError(400, "stream must be a boolean", param="stream")
    return stream


def _validate_optional_bool(req: dict, name: str) -> None:
    if name in req and req[name] is not None and not isinstance(req[name], bool):
        raise APIError(400, f"{name} must be a boolean", param=name)


def _validate_n(req: dict) -> None:
    if "n" in req and req["n"] is not None:
        if not _is_int_value(req["n"]) or req["n"] != 1:
            raise APIError(400, "only n=1 is supported", param="n")


def _validate_stop_stream(req: dict):
    return validate_stop(req.get("stop")), _validate_stream(req), _validate_stream_options(req)


def _gen_fields(max_tokens: int, temp: float, top_p: float, seed, stop, stream: bool,
                include_usage: bool) -> dict:
    return {
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "seed": seed,
        "stop": stop,
        "stream": stream,
        "include_usage": include_usage,
    }


def validate_tools(tools: Any, tool_choice: Any) -> tuple[Optional[list], Optional[Any]]:
    tool_names: set[str] = set()
    if tools is not None:
        if not isinstance(tools, list):
            raise APIError(400, "tools must be a list", param="tools")
        if len(tools) > MAX_TOOLS:
            raise APIError(400, f"too many tools (limit {MAX_TOOLS})", param="tools")
        for i, t in enumerate(tools):
            if not isinstance(t, dict):
                raise APIError(400, f"tools[{i}] must be an object", param="tools")
            typ = t.get("type", "function")
            if typ != "function":
                raise APIError(400, f"unsupported tool type: {typ!r}", param="tools")
            if "function" in t:
                fn = t.get("function")
                if not isinstance(fn, dict):
                    raise APIError(400, f"tools[{i}].function must be an object", param="tools")
            else:
                fn = t
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                raise APIError(400, f"tools[{i}] requires a non-empty function name", param="tools")
            if len(name) > MAX_TOOL_NAME_CHARS:
                raise APIError(400, f"tools[{i}] function name too long (limit {MAX_TOOL_NAME_CHARS})", param="tools")
            if name in tool_names:
                raise APIError(400, f"duplicate tool name: {name!r}", param="tools")
            tool_names.add(name)
            desc = fn.get("description")
            if desc is not None and not isinstance(desc, str):
                raise APIError(400, f"tools[{i}].description must be a string", param="tools")
            if isinstance(desc, str) and len(desc) > MAX_TOOL_DESC_CHARS:
                raise APIError(400, f"tools[{i}].description too long (limit {MAX_TOOL_DESC_CHARS})", param="tools")
            params = fn.get("parameters")
            if params is not None and not isinstance(params, dict):
                raise APIError(400, f"tools[{i}].parameters must be an object", param="tools")
    effective_tools = tools if tools else None
    if tool_choice is not None:
        if isinstance(tool_choice, str):
            if tool_choice not in ALLOWED_TOOL_CHOICES:
                raise APIError(400, "tool_choice must be one of none, auto, required, or a named tool",
                               param="tool_choice")
            if tool_choice == "required" and effective_tools is None:
                raise APIError(400, "tool_choice 'required' requires tools to be provided", param="tool_choice")
            if tool_choice == "none":
                effective_tools = None
        elif isinstance(tool_choice, dict):
            if tool_choice.get("type") != "function":
                raise APIError(400, "named tool_choice must have type 'function'", param="tool_choice")
            fn = tool_choice.get("function")
            if isinstance(fn, dict):
                name = fn.get("name")
            else:
                name = tool_choice.get("name")
            if not isinstance(name, str) or not name:
                raise APIError(400, "named tool_choice requires a function name", param="tool_choice")
            if effective_tools is None:
                raise APIError(400, "tool_choice requires tools to be provided", param="tool_choice")
            if name not in tool_names:
                raise APIError(400, f"tool_choice names unknown tool: {name!r}", param="tool_choice")
        else:
            raise APIError(400, "tool_choice must be one of none, auto, required, or a named tool",
                           param="tool_choice")
    return effective_tools, tool_choice


def _validate_max_tokens(req: dict, default: int, ceiling: Optional[int]) -> int:
    if "max_tokens" in req:
        raw = req["max_tokens"]
    elif "max_completion_tokens" in req:
        raw = req["max_completion_tokens"]
    else:
        raw = default
    if not _is_int_value(raw) or raw < 1:
        raise APIError(400, "max_tokens must be a positive integer", param="max_tokens")
    val = int(raw)
    if ceiling is not None:
        val = min(val, int(ceiling))
    return max(1, val)


def validate_chat_request(req: dict, *, default_effort: Any = "medium",
                          default_max_tokens: int = 512,
                          max_tokens_ceiling: Optional[int] = None) -> dict:
    if not isinstance(req, dict):
        raise APIError(400, "request body must be a JSON object")
    _validate_model_field(req)
    messages = validate_messages(req.get("messages"))
    max_tokens = _validate_max_tokens(req, default_max_tokens, max_tokens_ceiling)
    temp, top_p = _validate_sampling(req)
    seed = validate_seed(req.get("seed"))
    reasoning = req.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, dict):
        raise APIError(400, "reasoning must be an object", param="reasoning")
    if "reasoning_effort" in req:
        effort_raw = req.get("reasoning_effort")
    elif isinstance(reasoning, dict) and "effort" in reasoning:
        effort_raw = reasoning.get("effort")
    else:
        effort_raw = default_effort
    effort = validate_effort(effort_raw, default_effort)
    enable_thinking = req.get("enable_thinking")
    ctk = req.get("chat_template_kwargs")
    if ctk is not None and not isinstance(ctk, dict):
        raise APIError(400, "chat_template_kwargs must be an object", param="chat_template_kwargs")
    if isinstance(ctk, dict) and "enable_thinking" in ctk and "enable_thinking" not in req:
        enable_thinking = ctk.get("enable_thinking")
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise APIError(400, "enable_thinking must be a boolean", param="enable_thinking")
    thinking_budget = req.get("thinking_budget")
    if thinking_budget is not None:
        if not _is_int_value(thinking_budget) or thinking_budget < 0:
            raise APIError(400, "thinking_budget must be a non-negative integer",
                           param="thinking_budget")
        thinking_budget = int(thinking_budget)
    tools, tool_choice = validate_tools(req.get("tools"), req.get("tool_choice"))
    stop, stream, include_usage = _validate_stop_stream(req)
    _validate_n(req)
    for pen in ("presence_penalty", "frequency_penalty"):
        if pen in req and req[pen] is not None:
            if not _is_number_value(req[pen]):
                raise APIError(400, f"{pen} must be a number", param=pen)
            if float(req[pen]) != 0.0:
                raise APIError(400, f"{pen} is not supported (only 0)", param=pen,
                               code="unsupported_parameter")
    if req.get("logit_bias"):
        raise APIError(400, "logit_bias is not supported", param="logit_bias", code="unsupported_parameter")
    if req.get("top_logprobs") not in (None, 0):
        raise APIError(400, "top_logprobs is not supported", param="top_logprobs", code="unsupported_parameter")
    _validate_optional_bool(req, "parallel_tool_calls")
    if "logprobs" in req and req["logprobs"] not in (None, False, 0):
        raise APIError(400, "logprobs is not supported", param="logprobs", code="unsupported_parameter")
    return {
        "messages": messages,
        "effort": effort,
        "enable_thinking": enable_thinking,
        "tools": tools,
        "tool_choice": tool_choice,
        "thinking_budget": thinking_budget,
        **_gen_fields(max_tokens, temp, top_p, seed, stop, stream, include_usage),
    }


def validate_completions_request(req: dict, *, default_max_tokens: int = 16,
                                 max_tokens_ceiling: Optional[int] = None) -> dict:
    if not isinstance(req, dict):
        raise APIError(400, "request body must be a JSON object")
    _validate_model_field(req)
    prompt = req.get("prompt")
    if isinstance(prompt, list):
        if len(prompt) == 1 and isinstance(prompt[0], str):
            prompt = prompt[0]
        else:
            raise APIError(400, "prompt must be a string or a single-element list of strings",
                           param="prompt")
    if not isinstance(prompt, str):
        raise APIError(400, "prompt must be a string", param="prompt")
    if req.get("echo"):
        raise APIError(400, "echo is not supported", param="echo")
    if req.get("suffix") is not None:
        raise APIError(400, "suffix is not supported", param="suffix")
    _validate_n(req)
    max_tokens = _validate_max_tokens(req, default_max_tokens, max_tokens_ceiling)
    temp, top_p = _validate_sampling(req)
    seed = validate_seed(req.get("seed"))
    stop, stream, include_usage = _validate_stop_stream(req)
    return {"prompt": prompt,
            **_gen_fields(max_tokens, temp, top_p, seed, stop, stream, include_usage)}


def validate_responses_request(req: dict, *, default_effort: Any = "medium",
                               default_max_tokens: int = 512,
                               max_tokens_ceiling: Optional[int] = None) -> dict:
    if not isinstance(req, dict):
        raise APIError(400, "request body must be a JSON object")
    _validate_model_field(req)
    stream = _validate_stream(req)
    instructions = req.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise APIError(400, "instructions must be a string", param="instructions")
    for unsupported in ("previous_response_id", "conversation"):
        if req.get(unsupported) is not None:
            raise APIError(400, f"{unsupported} is not supported", param=unsupported,
                           code="unsupported_parameter")
    if req.get("store") not in (None, False):
        raise APIError(400, "store is not supported", param="store", code="unsupported_parameter")
    if req.get("truncation") not in (None, "disabled"):
        raise APIError(400, "truncation is not supported", param="truncation", code="unsupported_parameter")
    _validate_optional_bool(req, "parallel_tool_calls")
    text_cfg = req.get("text")
    if text_cfg is not None:
        if not isinstance(text_cfg, dict):
            raise APIError(400, "text must be an object", param="text")
        fmt = text_cfg.get("format")
        if fmt is not None and (not isinstance(fmt, dict) or fmt.get("type") not in (None, "text")):
            raise APIError(400, "only text.format type 'text' is supported", param="text.format",
                           code="unsupported_parameter")
    messages = None
    if "messages" in req:
        messages = req["messages"]
    elif "input" in req:
        inp = req["input"]
        if isinstance(inp, str):
            messages = [{"role": "user", "content": inp}]
        elif isinstance(inp, list):
            messages = []
            for idx, item in enumerate(inp):
                if isinstance(item, str):
                    messages.append({"role": "user", "content": item})
                elif isinstance(item, dict):
                    typ = item.get("type")
                    if typ in (None, "message"):
                        messages.append({"role": item.get("role"), "content": item.get("content")})
                    elif typ == "function_call":
                        call_id = item.get("call_id")
                        name = item.get("name")
                        args = item.get("arguments")
                        if not isinstance(call_id, str) or not call_id:
                            raise APIError(400, "function_call requires a non-empty call_id", param="input")
                        if not isinstance(name, str) or not name:
                            raise APIError(400, "function_call requires a non-empty name", param="input")
                        if not isinstance(args, str):
                            raise APIError(400, "function_call arguments must be a JSON string", param="input")
                        call = {"id": call_id, "type": "function", "function": {
                            "name": name, "arguments": args}}
                        if messages and messages[-1].get("tool_calls"):     # several calls in one turn
                            messages[-1]["tool_calls"].append(call)
                        else:
                            messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
                    elif typ == "function_call_output":
                        call_id = item.get("call_id")
                        if not isinstance(call_id, str) or not call_id:
                            raise APIError(400, "function_call_output requires a non-empty call_id", param="input")
                        out_val = item.get("output")
                        if isinstance(out_val, list):
                            texts = []
                            for part in out_val:
                                if isinstance(part, str):
                                    texts.append(part)
                                elif isinstance(part, dict) and isinstance(part.get("text"), str):
                                    texts.append(part["text"])
                                else:
                                    raise APIError(400, "function_call_output list items must be text parts", param="input")
                            out_val = "".join(texts)
                        if not isinstance(out_val, str):
                            raise APIError(400, "function_call_output requires string output", param="input")
                        messages.append({"role": "tool", "tool_call_id": call_id,
                                         "content": out_val})
                    elif typ == "reasoning":
                        continue
                    else:
                        raise APIError(400, f"unsupported input item type: {typ!r}", param="input")
                else:
                    raise APIError(400, f"input[{idx}] must be a string or object", param="input")
        else:
            raise APIError(400, "input must be a string or a list of message items", param="input")
    else:
        raise APIError(400, "input or messages is required", param="input")
    messages = validate_messages(messages)
    if instructions:
        messages = [{"role": "system", "content": instructions}] + list(messages)
    tools_raw = req.get("tools")
    if tools_raw is not None:
        if not isinstance(tools_raw, list):
            raise APIError(400, "tools must be a list", param="tools")
        converted = []
        for i, t in enumerate(tools_raw):
            if not isinstance(t, dict):
                raise APIError(400, f"tools[{i}] must be an object", param="tools")
            if t.get("type") == "function" and "function" not in t and isinstance(t.get("name"), str):
                fn = {"name": t["name"]}
                if t.get("description") is not None:
                    fn["description"] = t["description"]
                if t.get("parameters") is not None:
                    fn["parameters"] = t["parameters"]
                converted.append({"type": "function", "function": fn})
            else:
                converted.append(t)
        tools_raw = converted
    chat_req: dict[str, Any] = {"messages": messages}
    for key in ("model", "temperature", "top_p", "seed", "stop", "thinking_budget",
                "enable_thinking", "chat_template_kwargs", "tools", "tool_choice",
                "reasoning", "reasoning_effort"):
        if key in req:
            chat_req[key] = req[key]
    if tools_raw is not None:
        chat_req["tools"] = tools_raw
    if "max_output_tokens" in req:
        chat_req["max_tokens"] = req["max_output_tokens"]
    elif "max_tokens" in req:
        chat_req["max_tokens"] = req["max_tokens"]
    parsed = validate_chat_request(
        chat_req, default_effort=default_effort,
        default_max_tokens=default_max_tokens,
        max_tokens_ceiling=max_tokens_ceiling)
    parsed["stream"] = stream
    parsed["include_usage"] = False
    parsed["instructions"] = instructions
    parsed["parallel_tool_calls"] = req.get("parallel_tool_calls", True)
    return parsed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def make_generator(args) -> tuple[NativeEngine, NeutrinoTokenizer, Generator]:
    tok = NeutrinoTokenizer()
    eng = NativeEngine(Path(args.weights), args.ctx, args.threads, Path(args.lib), backend=getattr(args, "backend", "auto"))
    print(f"[neutrino] backend={eng.backend}: {eng.backend_info}", file=sys.stderr, flush=True)
    return eng, tok, Generator(eng, tok)


def build_cli_messages(prompt: str, system: Optional[str] = None) -> list[dict]:
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


def resolve_cli_seed(seed: Optional[int]) -> int:
    if seed is not None:
        return int(seed)
    return int(np.random.default_rng().integers(0, 2**63 - 1))


def cmd_chat(args):
    eng, tok, gen = make_generator(args)
    seed = resolve_cli_seed(args.seed)
    print(f"seed {seed}", file=sys.stderr, flush=True)
    try:
        messages = build_cli_messages(args.prompt, getattr(args, "system", None))
        res = gen.generate(messages, reasoning_effort=args.effort, enable_thinking=False if args.no_thinking else None,
                           max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p,
                           seed=seed, thinking_budget=args.thinking_budget)
        if args.json:
            print(json.dumps({
                "content": res.content,
                "reasoning_content": res.reasoning_content,
                "finish_reason": res.finish_reason,
                "seed": seed,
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
class Metrics:
    """Thread-safe counters rendered in Prometheus text exposition format."""

    def __init__(self):
        self._lock = threading.Lock()
        self.requests: Counter = Counter()
        self.errors: Counter = Counter()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cancelled = 0

    def observe_request(self, method: str, endpoint: str, status: int) -> None:
        with self._lock:
            self.requests[(method, endpoint, str(status))] += 1

    def add_tokens(self, prompt: int, completion: int) -> None:
        with self._lock:
            self.prompt_tokens += int(prompt)
            self.completion_tokens += int(completion)

    def record_error(self, code: str) -> None:
        with self._lock:
            self.errors[str(code)] += 1

    def record_cancel(self) -> None:
        with self._lock:
            self.cancelled += 1

    def render(self, srv: "NeutrinoHTTPServer") -> str:
        def esc(v: str) -> str:
            return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

        with self._lock:
            requests = list(self.requests.items())
            errors = list(self.errors.items())
            pt = self.prompt_tokens
            ct = self.completion_tokens
            cancelled = self.cancelled
        with srv.active_lock:
            active = srv.active_generations
        lines = [
            "# HELP neutrino_requests_total Total HTTP requests handled.",
            "# TYPE neutrino_requests_total counter",
        ]
        for (method, endpoint, status), count in sorted(requests):
            lines.append(
                'neutrino_requests_total{method="%s",endpoint="%s",status="%s"} %d'
                % (esc(method), esc(endpoint), esc(status), count)
            )
        lines += [
            "# HELP neutrino_errors_total Total HTTP error responses by code.",
            "# TYPE neutrino_errors_total counter",
        ]
        for code, count in sorted(errors):
            lines.append('neutrino_errors_total{code="%s"} %d' % (esc(code), count))
        lines += [
            "# HELP neutrino_tokens_prompt_total Total prompt tokens processed.",
            "# TYPE neutrino_tokens_prompt_total counter",
            f"neutrino_tokens_prompt_total {pt}",
            "# HELP neutrino_tokens_completion_total Total completion tokens generated.",
            "# TYPE neutrino_tokens_completion_total counter",
            f"neutrino_tokens_completion_total {ct}",
            "# HELP neutrino_tokens_total Total prompt plus completion tokens.",
            "# TYPE neutrino_tokens_total counter",
            f"neutrino_tokens_total {pt + ct}",
            "# HELP neutrino_cancelled_requests_total Total cancelled generations.",
            "# TYPE neutrino_cancelled_requests_total counter",
            f"neutrino_cancelled_requests_total {cancelled}",
            "# HELP neutrino_requests_in_flight Active generations.",
            "# TYPE neutrino_requests_in_flight gauge",
            f"neutrino_requests_in_flight {active}",
            "# HELP neutrino_queue_timeout_seconds Queue wait timeout in seconds.",
            "# TYPE neutrino_queue_timeout_seconds gauge",
            f"neutrino_queue_timeout_seconds {srv.queue_timeout}",
            "# HELP neutrino_uptime_seconds Server uptime in seconds.",
            "# TYPE neutrino_uptime_seconds gauge",
            f"neutrino_uptime_seconds {time.time() - srv.started_at:.3f}",
            "",
        ]
        return "\n".join(lines)


class NeutrinoHTTPServer(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(self, addr, handler, *, gen: Generator, default_effort: Any,
                 default_max_tokens: int, api_key: Optional[str],
                 queue_timeout: float, cors_origin: str, log_json: bool,
                 max_body_bytes: int, max_new_ceiling: Optional[int],
                 client_timeout: float, max_request_threads: int = 32,
                 allowed_hosts: Iterable[str] = ()):
        self.gen = gen
        self.default_effort = default_effort
        self.default_max_tokens = default_max_tokens
        self.api_key = api_key
        self.queue_timeout = float(queue_timeout)
        self.cors_origin = cors_origin
        self.allowed_hosts = {h.strip().lower().rstrip(".") for h in allowed_hosts if h.strip()}
        self.log_json = bool(log_json)
        self.max_body_bytes = int(max_body_bytes)
        self.max_new_ceiling = max_new_ceiling
        self.client_timeout = float(client_timeout)
        self.max_request_threads = max(1, int(max_request_threads))
        self.request_slots = threading.BoundedSemaphore(self.max_request_threads)
        self.validation_slots = threading.BoundedSemaphore(
            min(self.max_request_threads, MAX_VALIDATION_THREADS))
        self.gate = threading.Semaphore(1)
        self.shutdown_event = threading.Event()
        self.active_cancels: set[threading.Event] = set()
        self.active_lock = threading.Lock()
        self.active_generations = 0
        self.idle: dict[socket.socket, float] = {}  # connection -> silent since
        self.idle_lock = threading.Lock()
        self.metrics = Metrics()
        self.started_at = time.time()
        super().__init__(addr, handler)

    def close_idle(self, min_age: float = 0.0, most: Optional[int] = None) -> bool:
        """Close connections that are not in the middle of a request, the most silent first."""
        now = time.monotonic()
        chosen: list[socket.socket] = []
        with self.idle_lock:
            items = sorted(((since, sock) for sock, since in self.idle.items()
                            if now - since >= min_age), key=lambda x: x[0])
            for _, sock in items:
                # A socket with unread bytes has started a new request: do not evict it.
                try:
                    readable, _, _ = select.select([sock], [], [], 0)
                    if readable:
                        self.idle.pop(sock, None)
                        continue
                except Exception:
                    self.idle.pop(sock, None)
                    continue
                self.idle.pop(sock, None)
                chosen.append(sock)
                if most is not None and len(chosen) >= most:
                    break
        for sock in chosen:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        return bool(chosen)

    def max_prompt_chars(self) -> int:
        max_seq = int(getattr(self.gen.engine, "max_seq", 1))
        per_tok = max(1, int(getattr(self.gen.tok, "max_token_bytes", 64)))
        return max(0, max_seq - 1) * per_tok

    def process_request(self, request, client_address):
        # When every slot is taken, the connection that has been silent longest makes room.
        if not (self.request_slots.acquire(blocking=False)
                or (self.close_idle(min_age=1.0, most=1) and self.request_slots.acquire(timeout=1.0))):
            try:
                body = (b'{"error":{"message":"too many concurrent requests",'
                        b'"type":"server_error","param":null,"code":"too_many_requests"}}')
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\n"
                                b"Content-Type: application/json; charset=utf-8\r\n"
                                b"Content-Length: " + str(len(body)).encode() +
                                b"\r\nConnection: close\r\n\r\n" + body)
            except Exception:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.request_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            try:
                self.request_slots.release()
            except ValueError:
                pass

    def register_cancel(self, ev: threading.Event) -> None:
        with self.active_lock:
            self.active_cancels.add(ev)

    def unregister_cancel(self, ev: threading.Event) -> None:
        with self.active_lock:
            self.active_cancels.discard(ev)

    def initiate_shutdown(self) -> None:
        with self.idle_lock:
            self.shutdown_event.set()
        with self.active_lock:
            cancels = list(self.active_cancels)
        for ev in cancels:
            ev.set()
        self.close_idle()


class NeutrinoHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"neutrino-linux/{VERSION}"
    _body_read = False
    sys_version = ""

    def setup(self):
        super().setup()
        try:
            self.connection.settimeout(self.server.client_timeout)
        except Exception:
            pass

    def finish(self):
        with self.server.idle_lock:
            self.server.idle.pop(self.connection, None)
        super().finish()

    def handle_one_request(self):
        # Mark the connection busy before http.server reads the next request line.
        with self.server.idle_lock:
            self.server.idle.pop(self.connection, None)
        super().handle_one_request()

    @staticmethod
    def _safe_request_id(raw: Optional[str]) -> str:
        if raw and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", raw):
            return raw
        return uuid.uuid4().hex[:16]

    def log_message(self, fmt, *a):
        # Request logging is done as one structured line per request in _dispatch.
        return

    def log_request(self, code="-", size="-"):
        return

    def send_response(self, code, message=None):
        self._status = int(code)
        self._headers_started = True
        super().send_response(code, message)
        # A body that was not read would be taken for the next request, so close the connection.
        if not self._body_read and self._request_has_body_framing():
            self.send_header("Connection", "close")     # http.server closes it when it sees this

    def _request_has_body_framing(self) -> bool:
        try:
            headers = getattr(self, "headers", None) or {}
            if headers.get_all("Transfer-Encoding"):
                return True
            cls = headers.get_all("Content-Length") or []
            if not cls:
                return False
            if len(cls) != 1 or "," in cls[0]:
                return True
            return cls[0].strip() not in ("", "0")
        except Exception:
            return True

    def _cors_headers(self):
        origin = self.server.cors_origin
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            if origin != "*":
                self.send_header("Vary", "Origin")

    def _check_site(self):
        """Refuse requests that a foreign web page makes through the user's browser."""
        hosts = self.headers.get_all("Host") or []
        if len(hosts) != 1 or not hosts[0].strip():
            raise APIError(400, "missing or duplicate Host header", "invalid_request_error",
                           param="Host", code="host_not_allowed")
        host = hosts[0].strip()
        if host.startswith("["):
            m = re.fullmatch(r"\[([0-9a-fA-F:.]+)\](?::(\d+))?", host)
            if not m:
                raise APIError(400, "invalid Host header", "invalid_request_error",
                               param="Host", code="host_not_allowed")
            name = m.group(1).lower()
            try:
                ipaddress.ip_address(name)
            except ValueError:
                raise APIError(400, "invalid Host header", "invalid_request_error",
                               param="Host", code="host_not_allowed")
        else:
            if ":" in host:
                name, port = host.rsplit(":", 1)
                if not port.isdigit():
                    raise APIError(400, "invalid Host header", "invalid_request_error",
                                   param="Host", code="host_not_allowed")
            else:
                name = host
            name = name.strip().rstrip(".").lower()
            if not name or not re.fullmatch(r"[a-z0-9.-]+", name):
                raise APIError(400, "invalid Host header", "invalid_request_error",
                               param="Host", code="host_not_allowed")
            try:
                ipaddress.ip_address(name)      # DNS rebinding needs a name, an address is safe
            except ValueError:
                if name != "localhost" and name not in self.server.allowed_hosts:
                    raise APIError(403, f"unknown Host {name!r}; start the server with --allowed-host to accept it",
                                   "permission_error", param="Host", code="host_not_allowed")
        origins = self.headers.get_all("Origin") or []
        if len(origins) > 1:
            raise APIError(403, "multiple Origin headers are not allowed", "permission_error",
                           param="Origin", code="origin_not_allowed")
        origin = origins[0].strip() if origins else None
        if origin and self.server.cors_origin not in ("*", origin):
            raise APIError(403, "this web origin is not allowed; see --cors-origin", "permission_error",
                           param="Origin", code="origin_not_allowed")

    @staticmethod
    def _json_bytes(obj: dict) -> bytes:
        try:
            return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "strict")
        except UnicodeEncodeError:
            return json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode("ascii")

    def _send_bytes(self, body: bytes, code: int, content_type: str,
                    headers: Optional[dict] = None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-ID", self._request_id)
        self._cors_headers()
        for k, v in (headers or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            self.close_connection = True

    def _send_json(self, obj: dict, code: int = 200, headers: Optional[dict] = None):
        self._send_bytes(self._json_bytes(obj), code, "application/json; charset=utf-8", headers)

    def _send_text(self, text: str, code: int = 200, content_type: str = "text/plain; charset=utf-8"):
        self._send_bytes(text.encode("utf-8"), code, content_type)

    def _send_api_error(self, e: APIError):
        self._extra["error_code"] = e.code or e.type
        self.server.metrics.record_error(e.code or str(e.status))
        self._send_json(
            {"error": {"message": e.message, "type": e.type, "param": e.param, "code": e.code}},
            e.status, e.headers)

    def _respond_or_close(self, e: APIError) -> None:
        if not self._headers_started:
            try:
                self._send_api_error(e)
            except Exception:
                self.close_connection = True
        else:
            self.close_connection = True

    def _shutdown_if_failed(self) -> None:
        if self.server.gen.failed and not self.server.shutdown_event.is_set():
            self.server.initiate_shutdown()
            threading.Thread(target=self.server.shutdown, daemon=True).start()

    def _start_sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Request-ID", self._request_id)
        self._cors_headers()
        self.end_headers()
        self.close_connection = True

    def _sse_comment(self) -> bool:
        """Keeps clients and proxies from giving up while a long prompt is read."""
        return self._sse_write(b": keep-alive\n\n")

    def _sse_send(self, obj: dict) -> bool:
        return self._sse_write(b"data: " + self._json_bytes(obj) + b"\n\n")

    def _sse_event(self, event_type: str, obj: dict) -> bool:
        return self._sse_write(b"event: " + event_type.encode("ascii") + b"\ndata: "
                               + self._json_bytes(obj) + b"\n\n")

    def _mark_cancelled(self) -> None:
        self._extra["cancelled"] = True
        if not getattr(self, "_cancel_recorded", False):
            self._cancel_recorded = True
            self.server.metrics.record_cancel()

    def _sse_write(self, data: bytes) -> bool:
        try:
            self.wfile.write(data)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            self._client_gone = True
            self._extra["client_disconnected"] = True
            self._mark_cancelled()
            self._cancel_event.set()
            self.close_connection = True
            return False

    def _sse_done(self) -> bool:
        return self._sse_write(b"data: [DONE]\n\n")

    def do_OPTIONS(self):
        self._dispatch("OPTIONS")

    def do_GET(self):
        self._dispatch("GET")

    def do_HEAD(self):
        self._dispatch("HEAD")

    def do_POST(self):
        self._dispatch("POST")

    def do_PUT(self):
        self._dispatch("PUT")

    def do_PATCH(self):
        self._dispatch("PATCH")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def _dispatch(self, method: str):
        self._req_start = time.monotonic()
        self._status = 0
        self._headers_started = False
        self._request_id = self._safe_request_id(self.headers.get("X-Request-ID"))
        self._extra: dict[str, Any] = {}
        self._endpoint = "unknown"
        self._path = self.path
        self._cancel_event = threading.Event()
        self._client_gone = False
        self._eof_probe_done = False
        self._body_read = False
        with self.server.idle_lock:
            self.server.idle.pop(self.connection, None)
        try:
            self._route(method)
        except ClientDisconnected:
            self._client_gone = True
            self._extra["client_disconnected"] = True
            self.close_connection = True
        except APIError as e:
            self._respond_or_close(e)
        except GenerationCancelled:
            self._mark_cancelled()
            self._respond_or_close(APIError(
                503, "generation cancelled", "server_error", code="cancelled"))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except Exception:
            traceback.print_exc(file=sys.stderr)
            # Stop taking new work before the client can observe the 500.
            self._shutdown_if_failed()
            if not self._headers_started:
                self._respond_or_close(APIError(
                    500, "internal server error", "server_error", code="internal_error"))
            else:
                self.server.metrics.record_error("internal_error")
                self._extra["error_code"] = "internal_error"
                self.close_connection = True
        finally:
            status = self._status or (499 if self._client_gone else 500)
            try:
                self.server.metrics.observe_request(method, self._endpoint, status)
            except Exception:
                pass
            self._log_request(method, status)
            self._shutdown_if_failed()
            with self.server.idle_lock:
                if self.server.shutdown_event.is_set() or self.close_connection:
                    self.close_connection = True
                else:
                    self.server.idle[self.connection] = time.monotonic()

    @staticmethod
    def _log_safe(value: Any) -> str:
        out = []
        for ch in str(value):
            o = ord(ch)
            if ch in ("\n", "\r", "\t") or o < 32 or o == 127:
                out.append(f"\\x{o:02x}")
            else:
                out.append(ch)
        return "".join(out)

    def _log_request(self, method: str, status: int):
        duration_ms = (time.monotonic() - self._req_start) * 1000.0
        try:
            if self.server.log_json:
                rec = {
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "level": "info",
                    "event": "request",
                    "request_id": self._request_id,
                    "method": method,
                    "path": self._path,
                    "endpoint": self._endpoint,
                    "status": status,
                    "duration_ms": round(duration_ms, 3),
                    "remote": self.client_address[0] if self.client_address else "",
                }
                rec.update(self._extra)
                sys.stderr.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            else:
                extra = " ".join(f"{self._log_safe(k)}={self._log_safe(v)}"
                                 for k, v in self._extra.items())
                line = (f"[neutrino] {self.client_address[0]} {method} {self._log_safe(self._path)} "
                        f"-> {status} {duration_ms:.1f}ms req={self._log_safe(self._request_id)}")
                if extra:
                    line += " " + extra
                sys.stderr.write(line + "\n")
            sys.stderr.flush()
        except Exception:
            pass

    def _route(self, method: str):
        path = self.path.split("?", 1)[0] or "/"
        if len(path) > 1 and path.endswith("/"):
            path = path[:-1]
        self._path = path
        self._check_site()
        if method == "OPTIONS":
            self._endpoint = "options"
            self.send_response(204)
            self._cors_headers()
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key, X-Request-ID")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if method in ("GET", "HEAD"):
            if path in ("/health", "/v1/health"):
                self._endpoint = "health"
            elif path == "/metrics":
                self._endpoint = "metrics"
            elif path in ("/v1/models", "/models"):
                self._endpoint = "models"
            elif path.startswith("/v1/models/") or path.startswith("/models/"):
                self._endpoint = "models"
            elif path == "/":
                self._endpoint = "root"
            else:
                self._endpoint = "unknown"
            if self._endpoint not in ("health", "metrics", "unknown"):
                self._check_auth()
            return self._get(path)
        if method == "POST":
            if path in ("/v1/chat/completions", "/chat/completions"):
                self._endpoint = "chat_completions"
            elif path in ("/v1/completions", "/completions"):
                self._endpoint = "completions"
            elif path in ("/v1/responses", "/responses"):
                self._endpoint = "responses"
            else:
                self._endpoint = "unknown"
            if self._endpoint == "unknown":
                raise APIError(404, "not found", "not_found_error", code="not_found")
            self._check_auth()
            return self._post(path)
        self._endpoint = "unknown"
        raise APIError(405, "method not allowed", "invalid_request_error", code="method_not_allowed")

    def _check_auth(self):
        key = self.server.api_key
        if not key:
            return
        auth = self.headers.get("Authorization", "")
        token = None
        if auth:
            parts = auth.split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                token = parts[1].strip()
        if token is None:
            token = self.headers.get("X-API-Key")
        try:
            auth_ok = bool(token) and hmac.compare_digest(
                str(token).encode("utf-8", "surrogatepass"),
                str(key).encode("utf-8", "surrogatepass"))
        except (UnicodeError, TypeError):
            auth_ok = False
        if not auth_ok:
            raise APIError(
                401, "invalid or missing API key", "authentication_error",
                code="invalid_api_key", headers={"WWW-Authenticate": "Bearer"})

    def _model_obj(self) -> dict:
        return {
            "id": MODEL_ID, "object": "model", "created": 0,
            "owned_by": "fermion-research", "context_window": self.server.gen.engine.max_seq,
        }

    def _get(self, path: str):
        srv = self.server
        gen = srv.gen
        if path in ("/health", "/v1/health"):
            with srv.active_lock:
                active = srv.active_generations
            self._send_json({
                "status": "error" if gen.failed else "ok", "error": gen.failed,
                "model": MODEL_ID, "backend": gen.engine.backend,
                "backend_info": gen.engine.backend_info,
                "context_window": gen.engine.max_seq,
                "version": VERSION,
                "uptime_s": round(time.time() - srv.started_at, 3),
                "active_generations": active,
                "queue_timeout": srv.queue_timeout,
            }, 503 if gen.failed else 200)
            return
        if path == "/metrics":
            self._send_text(srv.metrics.render(srv), 200,
                            "text/plain; version=0.0.4; charset=utf-8")
            return
        if path in ("/v1/models", "/models"):
            self._send_json({"object": "list", "data": [self._model_obj()]})
            return
        if path.startswith("/v1/models/") or path.startswith("/models/"):
            mid = path.rsplit("/", 1)[-1]
            if mid == MODEL_ID:
                self._send_json(self._model_obj())
            else:
                raise APIError(404, f"model not found: {mid}", "not_found_error",
                               code="model_not_found")
            return
        if path == "/":
            self._send_json({
                "name": "neutrino-linux", "version": VERSION, "model": MODEL_ID,
                "attribution": "Powered by Neutrino, Fermion Research",
                "endpoints": ["/v1/models", "/v1/chat/completions", "/v1/completions",
                              "/v1/responses", "/health", "/metrics"],
            })
            return
        raise APIError(404, "not found", "not_found_error", code="not_found")

    def _post(self, path: str):
        if path in ("/v1/chat/completions", "/chat/completions"):
            return self._chat_completions()
        if path in ("/v1/completions", "/completions"):
            return self._completions()
        if path in ("/v1/responses", "/responses"):
            return self._responses()
        raise APIError(404, "not found", "not_found_error", code="not_found")

    def _body_deadline(self) -> float:
        return time.monotonic() + max(1.0, float(self.server.client_timeout))

    def _set_read_deadline(self, deadline: float) -> None:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise APIError(408, "timed out reading request body", "timeout_error", code="timeout")
        try:
            self.connection.settimeout(min(float(self.server.client_timeout), max(0.01, rem)))
        except Exception:
            pass

    def _read_body_exact(self, remaining: int, deadline: float) -> bytes:
        out = bytearray()
        while remaining > 0:
            self._set_read_deadline(deadline)
            chunk = self.rfile.read1(min(65536, remaining))
            if not chunk:
                raise APIError(400, "incomplete request body", code="invalid_body")
            out.extend(chunk)
            remaining -= len(chunk)
        return bytes(out)

    def _read_line_limited(self, limit: int, deadline: float) -> bytes:
        self._set_read_deadline(deadline)
        line = self.rfile.readline(limit + 1)
        if len(line) > limit:
            raise APIError(400, "request body line too long", code="invalid_body")
        if time.monotonic() > deadline:
            raise APIError(408, "timed out reading request body", "timeout_error", code="timeout")
        return line

    def _read_body(self) -> bytes:
        body = self._read_whole_body()
        self._body_read = True
        return body

    def _read_whole_body(self) -> bytes:
        max_bytes = self.server.max_body_bytes
        deadline = self._body_deadline()

        def fail(msg: str, status: int = 400, code: str = "invalid_body", close: bool = True):
            if close:
                self.close_connection = True
            raise APIError(status, msg, code=code)

        te_list = self.headers.get_all("Transfer-Encoding") or []
        cl_list = self.headers.get_all("Content-Length") or []
        if len(te_list) > 1 or len(cl_list) > 1 or any("," in v for v in cl_list):
            fail("duplicate Content-Length/Transfer-Encoding headers")
        te_raw = te_list[0] if te_list else None
        cl_raw = cl_list[0] if cl_list else None
        if te_raw is not None and cl_raw is not None:
            fail("Transfer-Encoding and Content-Length cannot both be set")
        if te_raw is not None:
            if te_raw.strip().lower() != "chunked":
                fail("unsupported Transfer-Encoding (only chunked is supported)")
            data = bytearray()
            while True:
                line = self._read_line_limited(1024, deadline)
                if not line:
                    fail("incomplete chunked request body", close=False)
                if not line.endswith(b"\r\n"):
                    fail("malformed chunked request body")
                size_s = line[:-2].split(b";", 1)[0].strip()
                if not re.fullmatch(rb"[0-9A-Fa-f]{1,16}", size_s or b""):
                    fail("invalid chunked request body")
                size = int(size_s, 16)
                if size == 0:
                    total_trailer = 0
                    lines = 0
                    while True:
                        trailer = self._read_line_limited(2048, deadline)
                        if not trailer:
                            fail("incomplete chunked trailers", close=False)
                        total_trailer += len(trailer)
                        lines += 1
                        if total_trailer > 8192 or lines > 32:
                            fail("chunked trailers too large")
                        if trailer in (b"\r\n", b"\n"):
                            break
                        if not trailer.endswith(b"\r\n"):
                            fail("malformed chunked trailers")
                    break
                if len(data) + size > max_bytes:
                    fail(f"request body too large (limit {max_bytes} bytes)",
                         status=413, code="request_too_large")
                data.extend(self._read_body_exact(size, deadline))
                crlf = self._read_body_exact(2, deadline)
                if crlf != b"\r\n":
                    fail("malformed chunk terminator")
            return bytes(data)
        if cl_raw is None:
            return b""
        cl_s = cl_raw.strip()
        if not re.fullmatch(r"[0-9]{1,12}", cl_s or ""):
            fail("invalid Content-Length", code="invalid_content_length")
        n = int(cl_s)
        if n > max_bytes:
            fail(f"request body too large: {n} > {max_bytes} bytes",
                 status=413, code="request_too_large")
        if n == 0:
            return b""
        return self._read_body_exact(n, deadline)

    def _read_json(self) -> dict:
        try:
            raw = self._read_body()
        except TimeoutError:
            raise APIError(408, "timed out reading request body", "timeout_error", code="timeout")
        if not raw.strip():
            raise APIError(400, "invalid JSON body: empty body", code="invalid_json")
        try:
            text = raw.decode("utf-8")
            del raw
            try:
                obj = json.loads(text, parse_constant=_reject_json_constant)
            finally:
                del text
            validate_json_value(obj)
        except Exception as e:
            raise APIError(400, f"invalid JSON body: {e}", code="invalid_json")
        if not isinstance(obj, dict):
            raise APIError(400, "request body must be a JSON object", code="invalid_json")
        # null means "not set", as in the OpenAI API.
        obj = {k: v for k, v in obj.items() if v is not None}
        if obj.get("logprobs"):
            raise APIError(400, "logprobs is not supported", param="logprobs", code="unsupported_parameter")
        fmt = obj.get("response_format")
        if fmt is not None and (not isinstance(fmt, dict) or fmt.get("type") != "text"):
            raise APIError(400, "only response_format type text is supported", param="response_format",
                           code="unsupported_parameter")
        return obj

    @contextlib.contextmanager
    def _validation_slot(self):
        srv = self.server
        while not srv.validation_slots.acquire(timeout=0.25):
            if srv.shutdown_event.is_set():
                raise APIError(503, "server is shutting down", "server_error",
                               code="shutting_down")
        try:
            yield
        finally:
            srv.validation_slots.release()

    def _peek_socket_state(self) -> str:
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return "open"
            if self.connection.recv(1, socket.MSG_PEEK) == b"":
                return "eof"
            return "data"
        except (ConnectionResetError, BrokenPipeError):
            return "reset"
        except OSError as e:
            if e.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR):
                return "open"
            return "reset"
        except (ValueError, TypeError):
            return "reset"

    def _client_gone_while_queued(self) -> bool:
        """Detect a closed client while waiting for the generation gate.

        EOF alone can be a valid TCP half-close (shutdown(SHUT_WR)), so probe
        with one legal 1xx interim response and distinguish RST/EPIPE from a
        still-open reader. The socket error is checked without consuming any
        response data for a live half-closed client.
        """
        state = self._peek_socket_state()
        if state in ("reset", "open", "data"):
            return state == "reset"
        if self._eof_probe_done:
            try:
                return self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR) != 0
            except OSError:
                return True
        self._eof_probe_done = True
        try:
            self.connection.sendall(b"HTTP/1.1 100 Continue\r\n\r\n")
        except OSError:
            return True
        time.sleep(0.05)
        try:
            return self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR) != 0
        except OSError:
            return True

    def _acquire_generation(self):
        srv = self.server
        if srv.shutdown_event.is_set():
            raise APIError(503, "server is shutting down", "server_error", code="shutting_down")
        t0 = time.monotonic()
        ok = srv.gate.acquire(blocking=False)
        waited = False
        if not ok and srv.queue_timeout > 0:
            deadline = t0 + srv.queue_timeout
            while not ok:
                waited = True
                if srv.shutdown_event.is_set():
                    raise APIError(503, "server is shutting down", "server_error",
                                   code="shutting_down")
                if self._client_gone_while_queued():
                    self._client_gone = True
                    raise ClientDisconnected()
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                ok = srv.gate.acquire(timeout=min(rem, 0.2))
        if not ok:
            raise APIError(
                429, "server busy: timed out waiting for the generation queue",
                "rate_limit_error", code="queue_timeout", headers={"Retry-After": "1"})
        if waited and self._client_gone_while_queued():
            srv.gate.release()
            self._client_gone = True
            raise ClientDisconnected()
        with srv.active_lock:
            srv.active_generations += 1
        self._extra["queue_wait_ms"] = round((time.monotonic() - t0) * 1000.0, 1)

    def _release_generation(self):
        srv = self.server
        with srv.active_lock:
            srv.active_generations = max(0, srv.active_generations - 1)
        srv.gate.release()

    def _encode_chat_prompt(self, parsed: dict) -> tuple[list[int], str]:
        gen = self.server.gen
        max_seq = int(gen.engine.max_seq)
        if _prompt_text_chars(parsed["messages"], parsed["tools"]) > self.server.max_prompt_chars():
            raise APIError(
                400, f"context_length_exceeded: prompt input exceeds context window ({max_seq} tokens)",
                code="context_length_exceeded")
        try:
            ids, text = gen.tok.encode_messages(
                parsed["messages"], parsed["effort"], parsed["tools"],
                parsed["enable_thinking"])
        except APIError:
            raise
        except Exception as e:
            raise APIError(400, str(e), "invalid_request_error")
        if not ids:
            raise APIError(400, "prompt is empty", code="empty_prompt")
        if len(ids) >= gen.engine.max_seq:
            raise APIError(
                400, f"context_length_exceeded: prompt {len(ids)} >= ctx {gen.engine.max_seq}",
                code="context_length_exceeded")
        return ids, text

    def _cancel_checker(self):
        srv = self.server
        ev = self._cancel_event
        return lambda: ev.is_set() or srv.shutdown_event.is_set()

    def _parse_chat_body(self, validator):
        srv = self.server
        with self._validation_slot():
            req = self._read_json()
            parsed = validator(
                req, default_effort=srv.default_effort,
                default_max_tokens=srv.default_max_tokens,
                max_tokens_ceiling=srv.max_new_ceiling)
            return srv, req, parsed, self._encode_chat_prompt(parsed)

    def _generate_chat_stream(self, srv, parsed: dict, prompt_override):
        return srv.gen.generate_stream(
            parsed["messages"], reasoning_effort=parsed["effort"],
            enable_thinking=parsed["enable_thinking"],
            max_tokens=parsed["max_tokens"], temperature=parsed["temperature"],
            top_p=parsed["top_p"], seed=parsed["seed"], tools=parsed["tools"],
            thinking_budget=parsed["thinking_budget"], stop=parsed["stop"],
            prompt_override=prompt_override, cancel=self._cancel_checker())

    def _start_disconnect_monitor(self) -> threading.Event:
        """Detect a closed client socket while generation is running.

        A background thread peeks at the connection and sets the request cancel
        flag on EOF/reset. This also cancels long prefill when no SSE write has
        happened yet.
        """
        stop = threading.Event()
        sock = self.connection
        cancel = self._cancel_event

        def monitor():
            while not stop.is_set() and not cancel.is_set():
                try:
                    readable, _, _ = select.select([sock], [], [], 0.1)
                    if not readable:
                        continue
                    data = sock.recv(1, socket.MSG_PEEK)
                    if data == b"":
                        # FIN can be a valid TCP half-close from a reader that
                        # still expects the response; do not cancel. Genuine
                        # resets/write failures are detected by SSE writes or
                        # as ConnectionResetError below.
                        return
                    # Unexpected extra bytes (e.g. pipelined request): leave them
                    # unread and poll again later.
                    stop.wait(0.1)
                except (ConnectionResetError, BrokenPipeError):
                    self._extra["client_disconnected"] = True
                    cancel.set()
                    return
                except OSError as e:
                    if e.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR):
                        continue
                    self._extra["client_disconnected"] = True
                    cancel.set()
                    return
                except (ValueError, TypeError):
                    self._extra["client_disconnected"] = True
                    cancel.set()
                    return

        threading.Thread(target=monitor, daemon=True).start()
        return stop

    @contextlib.contextmanager
    def _generation_session(self):
        srv = self.server
        self._acquire_generation()
        srv.register_cancel(self._cancel_event)
        monitor_stop = self._start_disconnect_monitor()
        streams = []
        try:
            yield streams
        finally:
            for stream in streams:
                try:
                    stream.close()
                except Exception:
                    pass
            monitor_stop.set()
            srv.unregister_cancel(self._cancel_event)
            self._release_generation()

    def _stream_guard(self, run, error_sender=None, cancel_sender=None) -> None:
        try:
            run()
        except GenerationCancelled:
            self._mark_cancelled()
            self._cancel_event.set()
            if not self._client_gone:
                if cancel_sender is not None:
                    cancel_sender()
                else:
                    self._sse_send({"error": {
                        "message": "generation cancelled", "type": "server_error",
                        "param": None, "code": "cancelled",
                    }})
                    self._sse_done()
        except Exception:
            traceback.print_exc(file=sys.stderr)
            self._shutdown_if_failed()
            if not self._client_gone:
                self.server.metrics.record_error("generation_failed")
                self._extra["error_code"] = "generation_failed"
                if error_sender is not None:
                    error_sender()
                else:
                    self._sse_send({"error": {
                        "message": "generation failed", "type": "server_error",
                        "param": None, "code": "generation_failed",
                    }})
                    self._sse_done()

    def _sse_finish(self, cid: str, created: int, obj: str, final_choice: dict,
                    usage: dict, include_usage: bool) -> None:
        if not self._sse_send({
            "id": cid, "object": obj, "created": created, "model": MODEL_ID,
            "choices": [final_choice],
        }):
            return
        if include_usage and not self._sse_send({
            "id": cid, "object": obj, "created": created, "model": MODEL_ID,
            "choices": [], "usage": usage,
        }):
            return
        self._sse_done()

    def _collect_stream_result(self, gen_stream):
        result = None
        stats = None
        for ev in gen_stream:
            if ev.get("type") == "done":
                result = ev["result"]
                stats = ev.get("stats")
        if result is None:
            raise RuntimeError("generation produced no result")
        return result, stats

    def _record_result(self, result: GenResult, stats: Optional[dict] = None):
        self.server.metrics.add_tokens(result.prompt_tokens, result.completion_tokens)
        self._extra["prompt_tokens"] = result.prompt_tokens
        self._extra["completion_tokens"] = result.completion_tokens
        self._extra["finish_reason"] = result.finish_reason

    def _stats(self, result: GenResult, stats: Optional[dict] = None) -> dict:
        if stats:
            return stats
        return {
            "prompt_tokens": result.prompt_tokens,
            "prefill_new_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "prefill_s": result.prefill_s,
            "decode_s": result.decode_s,
            "prefill_tok_s": result.prefill_tps,
            "decode_tok_s": result.decode_tps,
            "thinking_budget": result.thinking_budget,
            "forced_summary": result.forced_summary,
            "repetition_stopped": result.repetition_stopped,
            "spec_active": False,
            "cache_source": "cold",
        }

    # ---- /v1/chat/completions ------------------------------------------------
    def _chat_completions(self):
        srv, _, parsed, prompt_override = self._parse_chat_body(validate_chat_request)
        self._extra["stream"] = parsed["stream"]
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        with self._generation_session() as streams:
            gen_stream = self._generate_chat_stream(srv, parsed, prompt_override)
            streams.append(gen_stream)
            if parsed["stream"]:
                self._stream_chat_completions(gen_stream, parsed, cid, created)
                return
            result, stats = self._collect_stream_result(gen_stream)
            self._record_result(result, stats)
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": result.content if result.content or not result.tool_calls else None,
            }
            if result.reasoning_content:
                msg["reasoning_content"] = result.reasoning_content
            if result.tool_calls:
                msg["tool_calls"] = result.tool_calls
            self._send_json({
                "id": cid, "object": "chat.completion", "created": created,
                "model": MODEL_ID, "system_fingerprint": None,
                "choices": [{"index": 0, "message": msg, "logprobs": None,
                             "finish_reason": result.finish_reason}],
                "usage": result.usage(),
                "fermion_stats": self._stats(result, stats),
            })

    def _stream_chat_completions(self, gen_stream, parsed: dict, cid: str, created: int):
        self._start_sse()
        initial = {
            "id": cid, "object": "chat.completion.chunk", "created": created,
            "model": MODEL_ID,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                         "finish_reason": None}],
        }
        if not self._sse_send(initial):
            return

        def run():
            result = None
            for ev in gen_stream:
                typ = ev.get("type")
                if typ == "delta":
                    text = ev.get("text", "")
                    if not text:
                        continue
                    field = ev.get("field", "content")
                    chunk = {
                        "id": cid, "object": "chat.completion.chunk", "created": created,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": {field: text}, "finish_reason": None}],
                    }
                    if not self._sse_send(chunk):
                        return
                elif typ == "tool_call":
                    tc = ev["tool_call"]
                    idx = int(ev.get("index", 0))
                    chunk = {
                        "id": cid, "object": "chat.completion.chunk", "created": created,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": {"tool_calls": [{
                            "index": idx, "id": tc["id"], "type": tc.get("type", "function"),
                            "function": tc["function"],
                        }]}, "finish_reason": None}],
                    }
                    if not self._sse_send(chunk):
                        return
                elif typ == "progress":
                    if not self._sse_comment():
                        return
                elif typ == "done":
                    result = ev["result"]
            if result is None:
                raise RuntimeError("generation produced no result")
            self._record_result(result)
            usage = result.usage()
            self._sse_finish(cid, created, "chat.completion.chunk",
                             {"index": 0, "delta": {},
                              "finish_reason": result.finish_reason},
                             usage, parsed.get("include_usage"))

        self._stream_guard(run)

    # ---- /v1/completions ------------------------------------------------------
    @staticmethod
    def _strip_markers(text: str) -> str:
        for mk in MARKERS:
            idx = text.find(mk)
            if idx != -1:
                text = text[:idx]
        return text

    def _completions(self):
        srv = self.server
        with self._validation_slot():
            req = self._read_json()
            parsed = validate_completions_request(
                req, default_max_tokens=16, max_tokens_ceiling=srv.max_new_ceiling)
            if len(parsed["prompt"]) > srv.max_prompt_chars():
                raise APIError(
                    400, f"context_length_exceeded: prompt input exceeds context window "
                         f"({srv.gen.engine.max_seq} tokens)",
                    param="prompt", code="context_length_exceeded")
            try:
                ids = srv.gen.tok.tok.encode(parsed["prompt"], add_special_tokens=False).ids
            except Exception as e:
                raise APIError(400, f"failed to tokenize prompt: {e}", param="prompt")
            if not ids:
                raise APIError(400, "prompt is empty", param="prompt", code="empty_prompt")
            if len(ids) >= srv.gen.engine.max_seq:
                raise APIError(
                    400, f"context_length_exceeded: prompt {len(ids)} >= ctx {srv.gen.engine.max_seq}",
                    code="context_length_exceeded")
        self._extra["stream"] = parsed["stream"]
        cid = "cmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        with self._generation_session() as streams:
            gen_stream = srv.gen.generate_stream(
                [], reasoning_effort="none", enable_thinking=False,
                max_tokens=parsed["max_tokens"], temperature=parsed["temperature"],
                top_p=parsed["top_p"], seed=parsed["seed"],
                prompt_override=(ids, parsed["prompt"]), stop=parsed["stop"],
                cancel=self._cancel_checker(), raw_events=True)
            streams.append(gen_stream)
            if parsed["stream"]:
                self._stream_completions(gen_stream, parsed, cid, created)
                return
            result, stats = self._collect_stream_result(gen_stream)
            self._record_result(result, stats)
            text = self._strip_markers(result.raw)
            stop_filter = StopFilter(parsed["stop"])
            pieces = stop_filter.feed(text) + stop_filter.finish()
            text = "".join(pieces)
            finish_reason = "stop" if stop_filter.stopped else result.finish_reason
            self._send_json({
                "id": cid, "object": "text_completion", "created": created,
                "model": MODEL_ID,
                "choices": [{"index": 0, "text": text, "logprobs": None,
                             "finish_reason": finish_reason}],
                "usage": result.usage(),
            })

    def _stream_completions(self, gen_stream, parsed: dict, cid: str, created: int):
        self._start_sse()
        user_stops = [s for s in (parsed["stop"] or []) if s]
        stop_filter = StopFilter(list(MARKERS) + user_stops)
        stopped_by_user = False

        def send_text(piece: str) -> bool:
            if not piece:
                return True
            return self._sse_send({
                "id": cid, "object": "text_completion", "created": created,
                "model": MODEL_ID,
                "choices": [{"index": 0, "text": piece, "logprobs": None,
                             "finish_reason": None}],
            })

        def run():
            nonlocal stopped_by_user
            result = None
            for ev in gen_stream:
                typ = ev.get("type")
                if typ == "raw_delta":
                    for piece in stop_filter.feed(ev.get("text", "")):
                        if not send_text(piece):
                            return
                    if stop_filter.stopped and stop_filter.stop_hit in user_stops:
                        stopped_by_user = True
                elif typ == "progress":
                    if not self._sse_comment():
                        return
                elif typ == "done":
                    result = ev["result"]
            if result is None:
                raise RuntimeError("generation produced no result")
            for piece in stop_filter.finish():
                if not send_text(piece):
                    return
            self._record_result(result)
            finish_reason = "stop" if stopped_by_user else result.finish_reason
            usage = result.usage()
            self._sse_finish(cid, created, "text_completion",
                             {"index": 0, "text": "", "logprobs": None,
                              "finish_reason": finish_reason},
                             usage, parsed.get("include_usage"))

        self._stream_guard(run)

    # ---- /v1/responses --------------------------------------------------------
    @staticmethod
    def _responses_usage(result: GenResult) -> dict:
        return {
            "input_tokens": result.prompt_tokens,
            "output_tokens": result.completion_tokens,
            "total_tokens": result.prompt_tokens + result.completion_tokens,
            "input_tokens_details": {"cached_tokens": result.cached_tokens,
                                     "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }

    @staticmethod
    def _response_object(rid: str, created: int, parsed: dict, req: dict, *,
                         status: str, output: list, output_text: str = "",
                         usage: Optional[dict] = None, incomplete_details=None,
                         error=None, fermion_stats: Optional[dict] = None,
                         reasoning_content: Optional[str] = None) -> dict:
        body: dict[str, Any] = {
            "id": rid, "object": "response", "created_at": created,
            "status": status, "error": error,
            "incomplete_details": incomplete_details,
            "instructions": parsed.get("instructions"),
            "model": MODEL_ID,
            "output": output,
            "output_text": output_text,
            "parallel_tool_calls": parsed.get("parallel_tool_calls", True),
            "tool_choice": parsed.get("tool_choice") or "auto",
            "tools": parsed.get("tools") or [],
            "max_output_tokens": parsed.get("max_tokens"),
            "previous_response_id": None,
            "store": False,
            "truncation": "disabled",
            "metadata": {},
            "reasoning": {"effort": parsed.get("effort", "medium"), "summary": None},
            "text": {"format": {"type": "text"}},
            "temperature": parsed.get("temperature"),
            "top_p": parsed.get("top_p"),
            "user": req.get("user") if isinstance(req.get("user"), str) else None,
            "usage": usage,
        }
        if fermion_stats is not None:
            body["fermion_stats"] = fermion_stats
        if reasoning_content:
            body["reasoning_content"] = reasoning_content
        return body

    def _responses(self):
        srv, req, parsed, prompt_override = self._parse_chat_body(validate_responses_request)
        self._extra["stream"] = parsed["stream"]
        rid = "resp_" + uuid.uuid4().hex[:24]
        created = int(time.time())
        with self._generation_session() as streams:
            gen_stream = self._generate_chat_stream(srv, parsed, prompt_override)
            streams.append(gen_stream)
            if parsed["stream"]:
                self._stream_responses(gen_stream, parsed, req, rid, created)
                return
            result, stats = self._collect_stream_result(gen_stream)
            self._record_result(result, stats)
            output = []
            if result.content or not result.tool_calls:
                output.append({
                    "id": "msg_" + uuid.uuid4().hex[:24], "type": "message",
                    "status": "completed", "role": "assistant",
                    "content": [{"type": "output_text", "text": result.content,
                                 "annotations": []}],
                })
            for tc in result.tool_calls:
                output.append({
                    "id": "fc_" + uuid.uuid4().hex[:24], "type": "function_call",
                    "status": "completed",
                    "arguments": tc["function"]["arguments"],
                    "call_id": tc["id"],
                    "name": tc["function"]["name"],
                })
            status = "incomplete" if result.finish_reason == "length" else "completed"
            body = self._response_object(
                rid, created, parsed, req, status=status, output=output,
                output_text=result.content,
                usage=self._responses_usage(result),
                incomplete_details=({"reason": "max_output_tokens"}
                                    if status == "incomplete" else None),
                fermion_stats=self._stats(result, stats),
                reasoning_content=result.reasoning_content or None,
            )
            self._send_json(body)

    def _stream_responses(self, gen_stream, parsed: dict, req: dict, rid: str, created: int):
        self._start_sse()
        seq = 0

        def emit(event_type: str, fields: dict) -> bool:
            nonlocal seq
            payload = {"type": event_type, "sequence_number": seq}
            payload.update(fields)
            seq += 1
            return self._sse_event(event_type, payload)

        initial = self._response_object(rid, created, parsed, req,
                                        status="in_progress", output=[])
        if not emit("response.created", {"response": initial}):
            return
        if not emit("response.in_progress", {"response": initial}):
            return

        output_items: list[tuple[int, dict]] = []
        next_output_index = 0
        reasoning_state: Optional[dict] = None
        message_state: Optional[dict] = None
        all_reasoning: list[str] = []

        def close_reasoning() -> bool:
            nonlocal reasoning_state
            st = reasoning_state
            if st is None:
                return True
            reasoning_state = None
            iid, idx, text = st["item_id"], st["output_index"], st["text"]
            part = {"type": "summary_text", "text": text}
            if not emit("response.reasoning_summary_text.done", {
                    "item_id": iid, "output_index": idx, "summary_index": 0, "text": text}):
                return False
            if not emit("response.reasoning_summary_part.done", {
                    "item_id": iid, "output_index": idx, "summary_index": 0, "part": part}):
                return False
            item = {"id": iid, "type": "reasoning", "status": "completed",
                    "summary": [part]}
            if not emit("response.output_item.done", {"output_index": idx, "item": item}):
                return False
            output_items.append((idx, item))
            return True

        def open_reasoning() -> Optional[dict]:
            nonlocal next_output_index, reasoning_state
            if reasoning_state is not None:
                return reasoning_state
            idx = next_output_index
            next_output_index += 1
            iid = "rs_" + uuid.uuid4().hex[:24]
            item = {"id": iid, "type": "reasoning", "status": "in_progress", "summary": []}
            st = {"item_id": iid, "output_index": idx, "text": ""}
            reasoning_state = st
            if not emit("response.output_item.added", {"output_index": idx, "item": item}):
                return None
            if not emit("response.reasoning_summary_part.added", {
                    "item_id": iid, "output_index": idx, "summary_index": 0,
                    "part": {"type": "summary_text", "text": ""}}):
                return None
            return st

        def open_message() -> Optional[dict]:
            nonlocal next_output_index, message_state
            if message_state is not None:
                return message_state
            idx = next_output_index
            next_output_index += 1
            iid = "msg_" + uuid.uuid4().hex[:24]
            item = {"id": iid, "type": "message", "status": "in_progress",
                    "role": "assistant", "content": []}
            st = {"item_id": iid, "output_index": idx, "text": ""}
            message_state = st
            if not emit("response.output_item.added", {"output_index": idx, "item": item}):
                return None
            if not emit("response.content_part.added", {
                    "item_id": iid, "output_index": idx, "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []}}):
                return None
            return st

        def close_message() -> bool:
            nonlocal message_state
            st = message_state
            if st is None:
                return True
            message_state = None
            iid, idx, text = st["item_id"], st["output_index"], st["text"]
            part = {"type": "output_text", "text": text, "annotations": []}
            if not emit("response.output_text.done", {
                    "item_id": iid, "output_index": idx, "content_index": 0, "text": text}):
                return False
            if not emit("response.content_part.done", {
                    "item_id": iid, "output_index": idx, "content_index": 0, "part": part}):
                return False
            item = {"id": iid, "type": "message", "status": "completed",
                    "role": "assistant", "content": [part]}
            if not emit("response.output_item.done", {"output_index": idx, "item": item}):
                return False
            output_items.append((idx, item))
            return True

        def emit_tool_call(tc: dict) -> bool:
            nonlocal next_output_index
            idx = next_output_index
            next_output_index += 1
            iid = "fc_" + uuid.uuid4().hex[:24]
            call_id = tc["id"]
            name = tc["function"]["name"]
            arguments = tc["function"]["arguments"]
            added = {"id": iid, "type": "function_call", "status": "in_progress",
                     "arguments": "", "call_id": call_id, "name": name}
            if not emit("response.output_item.added", {"output_index": idx, "item": added}):
                return False
            if not emit("response.function_call_arguments.delta", {
                    "item_id": iid, "output_index": idx, "delta": arguments}):
                return False
            if not emit("response.function_call_arguments.done", {
                    "item_id": iid, "output_index": idx, "arguments": arguments}):
                return False
            item = {"id": iid, "type": "function_call", "status": "completed",
                    "arguments": arguments, "call_id": call_id, "name": name}
            if not emit("response.output_item.done", {"output_index": idx, "item": item}):
                return False
            output_items.append((idx, item))
            return True

        def run():
            result = None
            stats = None
            for ev in gen_stream:
                typ = ev.get("type")
                if typ == "delta":
                    text = ev.get("text", "")
                    if not text:
                        continue
                    if ev.get("field", "content") == "reasoning_content":
                        st = open_reasoning()
                        if st is None:
                            return
                        st["text"] += text
                        all_reasoning.append(text)
                        if not emit("response.reasoning_summary_text.delta", {
                                "item_id": st["item_id"], "output_index": st["output_index"],
                                "summary_index": 0, "delta": text}):
                            return
                    else:
                        if not close_reasoning():
                            return
                        st = open_message()
                        if st is None:
                            return
                        st["text"] += text
                        if not emit("response.output_text.delta", {
                                "item_id": st["item_id"], "output_index": st["output_index"],
                                "content_index": 0, "delta": text}):
                            return
                elif typ == "tool_call":
                    if not close_reasoning():
                        return
                    if not emit_tool_call(ev["tool_call"]):
                        return
                elif typ == "done":
                    result = ev["result"]
                    stats = ev.get("stats")
                elif typ == "progress":
                    if not self._sse_comment():
                        return
            if result is None:
                raise RuntimeError("generation produced no result")
            if not close_reasoning():
                return
            if message_state is None and (result.content or not result.tool_calls):
                st = open_message()
                if st is None:
                    return
                if result.content and not st["text"]:
                    st["text"] = result.content
            if not close_message():
                return
            self._record_result(result, stats)
            output = [item for _, item in sorted(output_items, key=lambda pair: pair[0])]
            status = "incomplete" if result.finish_reason == "length" else "completed"
            final = self._response_object(
                rid, created, parsed, req, status=status, output=output,
                output_text=result.content,
                usage=self._responses_usage(result),
                incomplete_details=({"reason": "max_output_tokens"}
                                    if status == "incomplete" else None),
                fermion_stats=self._stats(result, stats),
                reasoning_content=(result.reasoning_content
                                   or ("".join(all_reasoning) or None)),
            )
            terminal = "response.completed" if status == "completed" else "response.incomplete"
            emit(terminal, {"response": final})

        def error_sender():
            emit("error", {
                "code": "generation_failed", "message": "generation failed", "param": None,
                "error": {"message": "generation failed", "type": "server_error",
                          "param": None, "code": "generation_failed"},
            })

        def cancel_sender():
            emit("error", {
                "code": "cancelled", "message": "generation cancelled", "param": None,
                "error": {"message": "generation cancelled", "type": "server_error",
                          "param": None, "code": "cancelled"},
            })

        self._stream_guard(run, error_sender=error_sender, cancel_sender=cancel_sender)


def make_server(gen: Generator, host: str, port: int, default_effort: Any = "medium",
                default_max_tokens: int = 512, *, api_key: Optional[str] = None,
                queue_timeout: float = DEFAULT_QUEUE_TIMEOUT,
                cors_origin: str = "", log_json: bool = False,
                max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
                max_new_ceiling: Optional[int] = None,
                client_timeout: float = 60.0,
                max_request_threads: int = 32,
                allowed_hosts: Iterable[str] = ()) -> NeutrinoHTTPServer:
    return NeutrinoHTTPServer(
        (host, port), NeutrinoHandler, gen=gen, default_effort=default_effort,
        default_max_tokens=default_max_tokens, api_key=api_key,
        queue_timeout=queue_timeout, cors_origin=cors_origin, log_json=log_json,
        max_body_bytes=max_body_bytes, max_new_ceiling=max_new_ceiling,
        client_timeout=client_timeout, max_request_threads=max_request_threads,
        allowed_hosts=allowed_hosts)


class ConfigError(Exception):
    pass


def _load_config(path: Path, explicit: bool) -> dict:
    if not path.exists():
        if explicit:
            raise ConfigError(f"config file not found: {path}")
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        raise ConfigError(f"failed to load config {path}: {e}")
    if not isinstance(data, dict):
        raise ConfigError(f"config {path} must be a TOML table")
    cfg: dict[str, Any] = {}
    section = data.get("server")
    if isinstance(section, dict):
        cfg.update(section)
    for k, v in data.items():
        if k != "server":
            cfg[k] = v
    unknown = sorted(set(cfg.keys()) - ALLOWED_CONFIG_KEYS)
    if unknown:
        raise ConfigError(f"unknown config key(s): {', '.join(unknown)}")
    return cfg


def _cfg_int(v: Any, name: str) -> int:
    if isinstance(v, bool):
        raise ConfigError(f"{name} must be an integer")
    try:
        return int(v)
    except Exception:
        raise ConfigError(f"{name} must be an integer")


def _cfg_float(v: Any, name: str) -> float:
    if isinstance(v, bool):
        raise ConfigError(f"{name} must be a number")
    try:
        out = float(v)
    except Exception:
        raise ConfigError(f"{name} must be a number")
    if not math.isfinite(out):
        raise ConfigError(f"{name} must be finite")
    return out


def _cfg_str(v: Any, name: str) -> str:
    if not isinstance(v, str):
        raise ConfigError(f"{name} must be a string")
    return v


def _pick(args, attr: str, env_key: Optional[str], cfg: dict, cfg_key: str,
          default: Any, conv) -> Any:
    v = getattr(args, attr, None)
    if v is not None:
        return conv(v, attr)
    if env_key is not None:
        env_val = os.environ.get(env_key)
        if env_val is not None and env_val != "":
            return conv(env_val, env_key)
    if cfg_key in cfg and cfg[cfg_key] is not None:
        return conv(cfg[cfg_key], cfg_key)
    return default


def resolve_settings(args) -> None:
    cli_cfg = getattr(args, "config", None)
    env_cfg = os.environ.get("NEUTRINO_CONFIG")
    if cli_cfg:
        path, explicit = Path(cli_cfg).expanduser(), True
    elif env_cfg:
        path, explicit = Path(env_cfg).expanduser(), True
    else:
        path, explicit = DEFAULT_CONFIG_PATH, False
    cfg = _load_config(path, explicit)
    cmd = getattr(args, "cmd", None)

    args.weights = str(_pick(args, "weights", "NEUTRINO_WEIGHTS", cfg, "weights",
                             str(runtime_default_weights()), _cfg_str))
    args.lib = str(_pick(args, "lib", "NEUTRINO_LIB", cfg, "lib",
                         str(runtime_default_lib()), _cfg_str))
    args.ctx = _pick(args, "ctx", None, cfg, "ctx", 8192, _cfg_int)
    if args.ctx < 2:
        raise ConfigError("ctx must be >= 2")
    args.threads = _pick(args, "threads", None, cfg, "threads", 4, _cfg_int)
    if args.threads < 1:
        raise ConfigError("threads must be >= 1")
    args.backend = _pick(args, "backend", None, cfg, "backend", "auto", _cfg_str)
    if args.backend not in ("cpu", "vulkan", "auto"):
        raise ConfigError("backend must be one of cpu, vulkan, auto")
    args.kv_mode = _pick(args, "kv_mode", "NEUTRINO_KV_MODE", cfg, "kv_mode", "k4v2", _cfg_str)
    if args.kv_mode not in ("k4v2", "fp16"):
        raise ConfigError("kv_mode must be one of k4v2, fp16")
    os.environ["N2_KV_MODE"] = args.kv_mode

    if cmd in ("chat", "serve"):
        effort_raw = _pick(args, "effort", None, cfg, "effort", "medium", _cfg_str)
        try:
            args.effort = validate_effort(effort_raw, "medium")
        except APIError as e:
            raise ConfigError(f"effort: {e.message}")
        args.max_tokens = _pick(args, "max_tokens", None, cfg, "max_tokens", 1024, _cfg_int)
        if args.max_tokens < 1:
            raise ConfigError("max_tokens must be >= 1")
    elif cmd == "bench":
        effort_raw = getattr(args, "effort", None) or "none"
        try:
            args.effort = validate_effort(effort_raw, "none")
        except APIError as e:
            raise ConfigError(f"effort: {e.message}")
        args.max_tokens = getattr(args, "max_tokens", None) or 32
        if args.max_tokens < 1:
            raise ConfigError("max_tokens must be >= 1")

    if cmd == "serve":
        args.host = _pick(args, "host", "NEUTRINO_HOST", cfg, "host", "127.0.0.1", _cfg_str)
        args.port = _pick(args, "port", "NEUTRINO_PORT", cfg, "port", 8000, _cfg_int)
        if not (1 <= args.port <= 65535):
            raise ConfigError("port must be in 1..65535")
        key_cli = getattr(args, "api_key", None)
        if key_cli is not None:
            api_key = key_cli if key_cli != "" else None
        else:
            env_key = os.environ.get("NEUTRINO_API_KEY")
            if env_key is not None:
                api_key = env_key if env_key != "" else None
            else:
                cfg_key = cfg.get("api_key")
                api_key = None if cfg_key in (None, "") else _cfg_str(cfg_key, "api_key")
        args.api_key = api_key
        args.queue_timeout = _pick(args, "queue_timeout", None, cfg, "queue_timeout",
                                   DEFAULT_QUEUE_TIMEOUT, _cfg_float)
        if args.queue_timeout < 0:
            raise ConfigError("queue_timeout must be >= 0")
        args.cors_origin = _pick(args, "cors_origin", None, cfg, "cors_origin", "", _cfg_str)
        args.allowed_host = getattr(args, "allowed_host", None) or cfg.get("allowed_hosts") or []
        if not (isinstance(args.allowed_host, list) and all(isinstance(h, str) for h in args.allowed_host)):
            raise ConfigError("allowed_hosts must be a list of strings")
        args.max_body_bytes = _pick(args, "max_body_bytes", None, cfg, "max_body_bytes",
                                    DEFAULT_MAX_BODY_BYTES, _cfg_int)
        if args.max_body_bytes < 1:
            raise ConfigError("max_body_bytes must be >= 1")
        raw_ceiling = getattr(args, "max_new_ceiling", None)
        if raw_ceiling is None and cfg.get("max_new_ceiling") is not None:
            raw_ceiling = _cfg_int(cfg["max_new_ceiling"], "max_new_ceiling")
        elif raw_ceiling is not None:
            raw_ceiling = _cfg_int(raw_ceiling, "max_new_ceiling")
        if raw_ceiling is not None and raw_ceiling < 1:
            raise ConfigError("max_new_ceiling must be >= 1")
        args.max_new_ceiling = raw_ceiling
        args.log_json = bool(getattr(args, "log_json", False))
        args.warmup = bool(getattr(args, "warmup", False))
        args.client_timeout = _pick(args, "client_timeout", None, cfg, "client_timeout",
                                    60.0, _cfg_float)
        if args.client_timeout <= 0:
            raise ConfigError("client_timeout must be > 0")
        args.max_request_threads = _pick(args, "max_request_threads", None, cfg,
                                         "max_request_threads", 32, _cfg_int)
        if not (1 <= args.max_request_threads <= 512):
            raise ConfigError("max_request_threads must be in 1..512")


def _warmup_generator(gen: Generator, tok: NeutrinoTokenizer) -> None:
    with gen._lock:
        try:
            ids = tok.tok.encode("Hi", add_special_tokens=False).ids
            tid = ids[0] if ids else 200028
            gen.engine.reset()
            gen.engine.step(tid, want_logits=True)
        finally:
            gen.engine.reset()


def cmd_serve(args):
    eng, tok, gen = make_generator(args)
    if getattr(args, "warmup", False):
        _warmup_generator(gen, tok)
        print("[neutrino] warmup complete", flush=True)
    srv = make_server(
        gen, args.host, args.port, args.effort, args.max_tokens,
        api_key=args.api_key, queue_timeout=args.queue_timeout,
        cors_origin=args.cors_origin, log_json=args.log_json,
        max_body_bytes=args.max_body_bytes, max_new_ceiling=args.max_new_ceiling,
        client_timeout=args.client_timeout,
        max_request_threads=getattr(args, "max_request_threads", 32),
        allowed_hosts=args.allowed_host)
    stop_requested = threading.Event()

    def handle_signal(signum, frame):
        if stop_requested.is_set():
            return
        stop_requested.set()
        try:
            sys.stderr.write(f"[neutrino] received signal {signum}, shutting down\n")
            sys.stderr.flush()
        except Exception:
            pass
        srv.initiate_shutdown()
        threading.Thread(target=srv.shutdown, daemon=True).start()

    old_int = old_term = None
    try:
        old_int = signal.signal(signal.SIGINT, handle_signal)
        old_term = signal.signal(signal.SIGTERM, handle_signal)
    except ValueError:
        pass
    try:
        print(f"[neutrino] serving {MODEL_ID} on http://{args.host}:{args.port}/v1 "
              f"(ctx={args.ctx}, threads={args.threads})", flush=True)
        srv.serve_forever(poll_interval=0.2)
    finally:
        srv.initiate_shutdown()
        if gen.failed:
            # Let systemd start a fresh process. Do not join handlers or free a lost GPU.
            sys.stderr.write(f"[neutrino] the engine has failed: {gen.failed}\n")
            sys.stderr.flush()
            os._exit(1)
        srv.server_close()
        if old_int is not None:
            try:
                signal.signal(signal.SIGINT, old_int)
            except Exception:
                pass
        if old_term is not None:
            try:
                signal.signal(signal.SIGTERM, old_term)
            except Exception:
                pass
        if gen.failed:
            # Let systemd start a fresh process. Freeing a lost GPU may hang, so leave at once.
            sys.stderr.write(f"[neutrino] the engine has failed: {gen.failed}\n")
            sys.stderr.flush()
            os._exit(1)
        if gen._lock.acquire(timeout=10.0):
            gen._lock.release()
            eng.close()
        else:
            sys.stderr.write("[neutrino] warning: generation still active at shutdown; "
                             "leaving engine allocated to avoid use-after-free\n")
            sys.stderr.flush()


def cmd_bench(args):
    eng, tok, gen = make_generator(args)
    seed = resolve_cli_seed(getattr(args, "seed", 0))
    print(f"seed {seed}", file=sys.stderr, flush=True)
    try:
        messages = build_cli_messages(args.prompt, getattr(args, "system", None))
        res = gen.generate(messages, reasoning_effort=args.effort, enable_thinking=False if args.no_thinking else None,
                           max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p,
                           seed=seed, thinking_budget=args.thinking_budget)
        if getattr(args, "json", False):
            print(json.dumps({
                "seed": seed,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "prefill_s": res.prefill_s,
                "prefill_tok_s": res.prefill_tps,
                "decode_s": res.decode_s,
                "decode_tok_s": res.decode_tps,
                "finish_reason": res.finish_reason,
                "content": res.content,
            }, ensure_ascii=False, indent=2))
        else:
            print(f"prefill: {res.prompt_tokens} tokens in {res.prefill_s:.3f}s -> {res.prefill_tps:.2f} tok/s")
            print(f"decode:  {res.completion_tokens} tokens in {res.decode_s:.3f}s -> {res.decode_tps:.2f} tok/s")
            print(f"seed: {seed}")
            print("finish:", res.finish_reason)
            print("answer:", res.content[:400].replace("\n", "\\n"))
    finally:
        eng.close()


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    def _split_lines(self, text, width):
        return textwrap.wrap(text, width, break_long_words=False, break_on_hyphens=False) or [""]


CLI_EPILOG = (
    "Config file: ~/.config/neutrino/config.toml (TOML keys: host, port, ctx, threads, "
    "backend, kv_mode, effort, max_tokens, api_key, queue_timeout, cors_origin, "
    "allowed_hosts, max_body_bytes, max_new_ceiling, client_timeout, max_request_threads, "
    "weights, lib; CLI flags override env override config).\n"
    "Environment: NEUTRINO_CONFIG, NEUTRINO_ROOT, NEUTRINO_WEIGHTS, NEUTRINO_LIB, "
    "NEUTRINO_API_KEY, NEUTRINO_PORT, NEUTRINO_HOST, NEUTRINO_KV_MODE, "
    "NEUTRINO_DEBUG=1 (print tracebacks for CLI errors).\n"
    "Powered by Neutrino, Fermion Research."
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="neutrino",
        description="Neutrino-2 native Linux frontend: OpenAI-compatible HTTP server and CLI.",
        formatter_class=_HelpFormatter,
        epilog=CLI_EPILOG,
    )
    p.add_argument("--version", action="version", version=VERSION_STRING)
    p.add_argument("--config", default=None, metavar="PATH",
                   help="config TOML path (default: ~/.config/neutrino/config.toml if present)")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="{chat,bench,serve}")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--version", action="version", version=VERSION_STRING)
    common.add_argument("--config", default=argparse.SUPPRESS, metavar="PATH",
                        help="config TOML path (default: ~/.config/neutrino/config.toml)")
    common.add_argument("--weights", default=None, metavar="PATH",
                        help=f"model weights path (env NEUTRINO_WEIGHTS; default {_help_default_weights()})")
    common.add_argument("--lib", default=None, metavar="PATH",
                        help=f"libneutrino_ffi.so path (env NEUTRINO_LIB; default {_help_default_lib()})")
    common.add_argument("--ctx", type=int, default=None, metavar="N",
                        help="KV context length (default 8192)")
    common.add_argument("--threads", type=int, default=None, metavar="N",
                        help="CPU worker threads (default 4)")
    common.add_argument("--backend", default=None, choices=["cpu", "vulkan", "auto"],
                        help="inference backend (default auto)")
    common.add_argument("--kv-mode", default=None, choices=["k4v2", "fp16"],
                        help="Vulkan KV cache mode: k4v2 compressed (default) or fp16 A/B "
                             "(env NEUTRINO_KV_MODE; fp16 global KV does not fit 131K on 14 GiB)")

    c = sub.add_parser("chat", parents=[common], formatter_class=_HelpFormatter,
                       epilog=CLI_EPILOG, help="run a single chat completion", description="Run a single chat completion.")
    c.add_argument("prompt", help="user prompt")
    c.add_argument("--system", default=None, metavar="TEXT",
                   help="system message prepended before identity normalization")
    c.add_argument("--effort", default=None,
                   help="reasoning effort: none|minimal|low|medium|high|xhigh|max (default medium)")
    c.add_argument("--max-tokens", type=int, default=None,
                   help="maximum new tokens (default 1024)")
    c.add_argument("--temperature", type=float, default=0.6, help="sampling temperature (default 0.6)")
    c.add_argument("--top-p", type=float, default=0.95, help="nucleus sampling top_p (default 0.95)")
    c.add_argument("--seed", type=int, default=None,
                   help="random seed (default: random; the seed used is printed to stderr and included in --json)")
    c.add_argument("--no-thinking", action="store_true", help="disable thinking/reasoning output")
    c.add_argument("--thinking-budget", type=int, default=None,
                   help="override thinking token budget before forcing a summary")
    c.add_argument("--show-thinking", action="store_true", help="print reasoning content before answer")
    c.add_argument("--stats", action="store_true", help="print timing stats to stderr")
    c.add_argument("--json", action="store_true", help="print a JSON result")
    c.set_defaults(func=cmd_chat)

    s = sub.add_parser("serve", parents=[common], formatter_class=_HelpFormatter,
                       epilog=CLI_EPILOG, help="run the OpenAI-compatible HTTP server",
                       description="Run the OpenAI-compatible HTTP API server.")
    s.add_argument("--host", default=None, help="bind address (default 127.0.0.1)")
    s.add_argument("--port", type=int, default=None,
                   help="listen port (env NEUTRINO_PORT; default 8000)")
    s.add_argument("--effort", default=None,
                   help="default reasoning effort (default medium)")
    s.add_argument("--max-tokens", type=int, default=None,
                   help="default max_tokens when omitted by client (default 1024)")
    s.add_argument("--api-key", default=None,
                   help="require Bearer API key (env NEUTRINO_API_KEY); empty disables")
    s.add_argument("--queue-timeout", type=float, default=None,
                   help="seconds a request waits for the single generation slot (default 120)")
    s.add_argument("--cors-origin", default=None,
                   help="web origin that may use the server from a browser, or * (default: none)")
    s.add_argument("--allowed-host", action="append", default=[],
                   help="host name clients may use besides localhost and IP addresses (repeatable)")
    s.add_argument("--log-json", action="store_true",
                   help="emit one JSON log line per request to stderr")
    s.add_argument("--max-body-bytes", type=int, default=None,
                   help="maximum request body size in bytes (default 33554432)")
    s.add_argument("--max-new-ceiling", type=int, default=None,
                   help="optional cap on client max_tokens/max_completion_tokens")
    s.add_argument("--client-timeout", type=float, default=None,
                   help="socket read/write timeout / body deadline in seconds (default 60)")
    s.add_argument("--max-request-threads", type=int, default=None,
                   help="maximum concurrent HTTP request handler threads (default 32)")
    s.add_argument("--warmup", action="store_true",
                   help="run one tiny model step before reporting ready")
    s.set_defaults(func=cmd_serve)

    b = sub.add_parser("bench", parents=[common], formatter_class=_HelpFormatter,
                       epilog=CLI_EPILOG, help="benchmark prefill/decode speed", description="Benchmark prefill/decode speed.")
    b.add_argument("prompt", nargs="?", default="What is 2+2? Answer with the number.")
    b.add_argument("--system", default=None, metavar="TEXT",
                   help="system message prepended before identity normalization")
    b.add_argument("--effort", default=None, help="reasoning effort (default none)")
    b.add_argument("--max-tokens", type=int, default=None, help="maximum new tokens (default 32)")
    b.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (default 0.0)")
    b.add_argument("--top-p", type=float, default=0.95, help="nucleus sampling top_p (default 0.95)")
    b.add_argument("--seed", type=int, default=0,
                   help="random seed (default 0; printed to stderr and included in --json)")
    b.add_argument("--no-thinking", action="store_true", help="disable thinking/reasoning output")
    b.add_argument("--thinking-budget", type=int, default=None,
                   help="override thinking token budget")
    b.add_argument("--json", action="store_true", help="print machine-readable JSON metrics")
    b.set_defaults(func=cmd_bench)
    return p


def main(argv: Optional[list[str]] = None):
    args = build_parser().parse_args(argv)
    try:
        resolve_settings(args)
        args.func(args)
    except ConfigError as e:
        print(f"neutrino: error: {e}", file=sys.stderr)
        sys.exit(2)
    except (RuntimeError, OSError, ValueError, APIError) as e:
        if os.environ.get("NEUTRINO_DEBUG") == "1":
            traceback.print_exc()
        else:
            msg = getattr(e, "message", None) or str(e) or type(e).__name__
            print(f"neutrino: error: {msg}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
