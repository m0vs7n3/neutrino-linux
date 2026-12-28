#!/usr/bin/env python3
"""Deep offline QA test suite for neutrino-linux (fake engines, no real weights/GPU).

Run with the repo venv:
    .venv/bin/python tests/test_deep.py
    .venv/bin/python tests/test_deep.py -v

Covers:
  (a) OpenAI validation edge cases (null fields, logprobs/response_format,
      responses function_call/function_call_output/reasoning, stop limits,
      content null rules, tools limits, strict JSON NaN/surrogate/depth)
  (b) HTTP server safety with the in-process fake engine (Host/Origin, IPv6,
      allowed_hosts, CORS, unread bodies, TE/CL and chunked parsing, idle
      eviction with an active generation, SSE keep-alive, health after engine
      failure, repetition guard finish_reason, NaN logits)
  (c) Generator prompt-cache reuse logic and cached_tokens stats
  (d) Weight loader robustness with a sparse fake weights file (corrupted
      variants run in isolated subprocesses; one CPU-only init ctx=16 smoke)
  (e) Shader validation and hardcoded-path sanity
"""
from __future__ import annotations

import contextlib
import ctypes
import http.client
import io
import json
import math
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
TESTS = ROOT / "tests"
LIB_PATH = Path(os.environ.get("NEUTRINO_LIB", ROOT / "build" / "libneutrino_ffi.so"))
VOCAB = 200058


# ---------------------------------------------------------------------------
# Child probe mode for loader/FFI tests (stdlib only, keeps parent tests tiny)
# ---------------------------------------------------------------------------
def probe_main(path: str, ctx: int) -> int:
    lib = ctypes.CDLL(os.environ.get("NEUTRINO_LIB", str(LIB_PATH)))
    lib.n2_create_backend.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32,
                                      ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    lib.n2_create_backend.restype = ctypes.c_void_p
    lib.n2_destroy.argtypes = [ctypes.c_void_p]
    lib.n2_backend.argtypes = [ctypes.c_void_p]
    lib.n2_backend.restype = ctypes.c_int
    lib.n2_backend_info.argtypes = [ctypes.c_void_p]
    lib.n2_backend_info.restype = ctypes.c_char_p
    lib.n2_kv_bytes.argtypes = [ctypes.c_void_p]
    lib.n2_kv_bytes.restype = ctypes.c_uint64
    lib.n2_pos.argtypes = [ctypes.c_void_p]
    lib.n2_pos.restype = ctypes.c_uint32
    lib.n2_step.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
    lib.n2_step.restype = ctypes.c_int
    lib.n2_last_error.argtypes = [ctypes.c_void_p]
    lib.n2_last_error.restype = ctypes.c_char_p
    err = ctypes.create_string_buffer(512)
    handle = lib.n2_create_backend(path.encode(), int(ctx), 1, 0, err, 512)
    if not handle:
        print("REFUSED:" + err.value.decode("utf-8", "replace"))
        return 0
    try:
        backend = int(lib.n2_backend(handle))
        info = (lib.n2_backend_info(handle) or b"").decode("utf-8", "replace")
        kv = int(lib.n2_kv_bytes(handle))
        logits = (ctypes.c_float * VOCAB)()
        rc = int(lib.n2_step(handle, 1, logits))
        pos = int(lib.n2_pos(handle))
        # Sample the logits for finiteness; zeros for the all-zero fake weights.
        finite = all(math.isfinite(logits[i]) for i in range(0, VOCAB, 37))
        last_err = (lib.n2_last_error(handle) or b"").decode("utf-8", "replace")
        import resource
        rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print(json.dumps({
            "created": True, "backend": backend, "info": info[:160], "kv": kv,
            "step_rc": rc, "pos": pos, "finite": finite, "last_error": last_err,
            "rss_kb": rss_kb,
        }, sort_keys=True))
    finally:
        lib.n2_destroy(handle)
    return 0


if __name__ == "__main__" and len(sys.argv) >= 4 and sys.argv[1] == "--probe":
    sys.exit(probe_main(sys.argv[2], int(sys.argv[3])))


sys.path[:0] = [str(TOOLS), str(TESTS)]
import numpy as np  # noqa: E402
import neutrino as nv  # noqa: E402
import fake_weights  # noqa: E402

EOS = 200006
END_MESSAGE = 200010
CONTENT_TEXT = 200004
TOOL_JSON = 200049
THINKING = 200008
HI = {"messages": [{"role": "user", "content": "hi"}]}


# ---------------------------------------------------------------------------
# Tiny assertion collector
# ---------------------------------------------------------------------------
class T:
    def __init__(self):
        self.results: list[tuple[str, bool, str]] = []

    def ok(self, name: str, cond, detail="") -> bool:
        ok = bool(cond)
        self.results.append((name, ok, "" if ok else str(detail)))
        return ok

    def eq(self, name: str, got, expected) -> bool:
        return self.ok(name, got == expected, f"got={got!r} expected={expected!r}")

    def contains(self, name: str, haystack, needle) -> bool:
        return self.ok(name, needle in haystack, f"{needle!r} not in {haystack!r:.400}")

    def raises(self, name: str, fn, exc_type, contains: str | None = None) -> bool:
        try:
            fn()
        except exc_type as e:
            ok = contains is None or contains in str(e)
            return self.ok(name, ok, f"exception {type(e).__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            return self.ok(name, False, f"wrong exception {type(e).__name__}: {e}")
        return self.ok(name, False, "did not raise")


def tok_ids(text: str) -> list[int]:
    return tok.tok.encode(text, add_special_tokens=False).ids


def text_seq(text: str) -> list[int]:
    return tok_ids(text) + [END_MESSAGE, EOS]


class FakeEngine:
    backend = "cpu"
    backend_info = "fake-deep"

    def __init__(self, max_seq: int = 4096):
        self.max_seq = max_seq
        self.seq: list[int] = []
        self.i = 0
        self.hook = None
        self.reset_count = 0
        self.step_count = 0
        self.tokens_seen: list[int] = []

    def set_seq(self, ids) -> None:
        self.seq = list(ids)
        self.i = 0

    def reset(self) -> None:
        self.i = 0
        self.reset_count += 1

    def step(self, token: int, want_logits: bool = True):
        self.step_count += 1
        self.tokens_seen.append(int(token))
        if self.hook is not None:
            self.hook(self, token)
        if not want_logits:
            return None
        arr = np.zeros(VOCAB, dtype=np.float32)
        nxt = self.seq[self.i] if self.i < len(self.seq) else EOS
        self.i += 1
        arr[nxt] = 100.0
        return arr


class SnapshotFakeEngine(FakeEngine):
    """FakeEngine with prompt-state save/restore, like NativeEngine."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.saved = None

    def reset(self) -> None:
        super().reset()
        self.tokens_seen.clear()
        self.saved = None

    def save_state(self) -> None:
        self.saved = (self.i, list(self.tokens_seen))

    def restore_state(self) -> None:
        if self.saved is None:
            raise RuntimeError("no saved prompt state")
        self.i, self.tokens_seen = self.saved[0], list(self.saved[1])

    def has_saved_state(self) -> bool:
        return self.saved is not None


class NaNEngine(FakeEngine):
    def __init__(self, *a, all_nan=False, **kw):
        super().__init__(*a, **kw)
        self.all_nan = all_nan

    def step(self, token, want_logits=True):
        arr = super().step(token, want_logits)
        if arr is not None:
            if self.all_nan:
                arr[:] = np.nan
            else:
                arr[123] = np.nan
        return arr


tok = nv.NeutrinoTokenizer()


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
class Response:
    def __init__(self, status: int, headers: dict, body: bytes, head: bytes):
        self.status = status
        self.headers = headers
        self.body = body
        self.head = head

    def json(self):
        try:
            return json.loads(self.body.decode("utf-8"))
        except Exception:
            return None


class Conn:
    def __init__(self, port: int, timeout: float = 5.0):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        self.sock.settimeout(timeout)
        self.buf = b""
        self.eof = False

    def send(self, data: bytes) -> None:
        self.sock.sendall(data)

    def half_close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    def _recv(self) -> bytes:
        try:
            chunk = self.sock.recv(65536)
        except (socket.timeout, ConnectionResetError, OSError):
            return b""
        if not chunk:
            self.eof = True
        return chunk

    def _fill(self) -> bool:
        chunk = self._recv()
        if not chunk:
            return False
        self.buf += chunk
        return True

    def read_response(self, timeout: float | None = None) -> Response | None:
        if timeout is not None:
            self.sock.settimeout(timeout)
        while b"\r\n\r\n" not in self.buf:
            if not self._fill():
                return None
        head, self.buf = self.buf.split(b"\r\n\r\n", 1)
        lines = head.split(b"\r\n")
        m = re.match(rb"HTTP/\d\.\d\s+(\d{3})", lines[0])
        if not m:
            return None
        status = int(m.group(1))
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if b":" in line:
                k, v = line.split(b":", 1)
                headers[k.decode("latin-1").strip().lower()] = v.decode("latin-1").strip()
        if "transfer-encoding" in headers and "chunked" in headers["transfer-encoding"].lower():
            body = self._read_chunked_response()
        elif "content-length" in headers:
            n = int(headers["content-length"])
            while len(self.buf) < n:
                if not self._fill():
                    break
            body, self.buf = self.buf[:n], self.buf[n:]
        else:
            # SSE / close-delimited response.
            chunks = [self.buf]
            self.buf = b""
            while True:
                c = self._recv()
                if not c:
                    break
                chunks.append(c)
            body = b"".join(chunks)
        return Response(status, headers, body, head)

    def _read_chunked_response(self) -> bytes:
        out = bytearray()
        while True:
            while b"\r\n" not in self.buf:
                if not self._fill():
                    return bytes(out)
            line, self.buf = self.buf.split(b"\r\n", 1)
            size = int(line.split(b";", 1)[0].strip(), 16)
            if size == 0:
                while b"\r\n\r\n" not in self.buf and not self.buf.startswith(b"\r\n"):
                    if not self._fill():
                        break
                break
            while len(self.buf) < size + 2:
                if not self._fill():
                    break
            out.extend(self.buf[:size])
            self.buf = self.buf[size + 2:]
        return bytes(out)

    def read_all(self, timeout: float = 5.0) -> bytes:
        self.sock.settimeout(timeout)
        chunks = [self.buf]
        self.buf = b""
        while True:
            try:
                c = self.sock.recv(65536)
            except (socket.timeout, ConnectionResetError, OSError):
                break
            if not c:
                break
            chunks.append(c)
        return b"".join(chunks)

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.sock.close()


def build_request(method: str, path: str, body: bytes = b"", *, headers: list[tuple[str, str]] | None = None,
                  host: str | None = "127.0.0.1", content_length: bool = True) -> bytes:
    lines = [f"{method} {path} HTTP/1.1"]
    if host is not None:
        lines.append(f"Host: {host}")
    for k, v in headers or []:
        lines.append(f"{k}: {v}")
    has_len = any(k.lower() in ("content-length", "transfer-encoding") for k, _ in (headers or []))
    if body and content_length and not has_len:
        lines.append(f"Content-Length: {len(body)}")
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body


def json_request(port: int, method: str, path: str, obj=None, *, raw: bytes | None = None,
                 headers: dict | None = None, timeout: float = 10.0,
                 host: str = "127.0.0.1"):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs = dict(headers or {})
    body = raw
    if obj is not None:
        body = json.dumps(obj).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif raw is not None and raw:
        hdrs.setdefault("Content-Type", "application/json")
    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    conn.putheader("Host", host)
    for k, v in hdrs.items():
        conn.putheader(k, v)
    if body is not None:
        conn.putheader("Content-Length", str(len(body)))
    conn.endheaders()
    if body is not None:
        conn.send(body)
    resp = conn.getresponse()
    data = resp.read()
    status = resp.status
    rh = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    parsed = None
    try:
        parsed = json.loads(data.decode("utf-8"))
    except Exception:
        pass
    return status, rh, parsed, data


def raw_exchange(port: int, data: bytes, timeout: float = 5.0) -> bytes:
    c = Conn(port, timeout)
    try:
        c.send(data)
        return c.read_all(timeout)
    finally:
        c.close()


def statuses(data: bytes) -> list[int]:
    return [int(x) for x in re.findall(rb"HTTP/1\.1 (\d{3})", data)]


def is_error(body, status: int, expected: int, code: str | None = None,
             param: str | None = None, message_contains: str | None = None) -> bool:
    if status != expected or not isinstance(body, dict):
        return False
    err = body.get("error")
    if not isinstance(err, dict):
        return False
    if not all(k in err for k in ("message", "type", "param", "code")):
        return False
    if not isinstance(err.get("message"), str):
        return False
    if code is not None and err.get("code") != code:
        return False
    if param is not None and err.get("param") != param:
        return False
    if message_contains is not None and message_contains not in err.get("message", ""):
        return False
    return True


@contextlib.contextmanager
def fake_server(*, engine=None, engine_kwargs: dict | None = None, gen=None,
                max_seq: int = 4096, **server_kwargs):
    eng = engine if engine is not None else FakeEngine(max_seq=max_seq, **(engine_kwargs or {}))
    generator = gen if gen is not None else nv.Generator(eng, tok)
    defaults = dict(default_effort="none", default_max_tokens=32,
                    queue_timeout=5.0, client_timeout=5.0)
    defaults.update(server_kwargs)
    srv = nv.make_server(generator, "127.0.0.1", 0, **defaults)
    thread = threading.Thread(target=srv.serve_forever,
                              kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield srv, gen if gen is not None else None, eng
    finally:
        srv.initiate_shutdown()
        try:
            srv.shutdown()
        except Exception:
            pass
        try:
            srv.server_close()
        except Exception:
            pass
        thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# (a) OpenAI validation
# ---------------------------------------------------------------------------
def section_openai_validation(t: T) -> None:
    with fake_server(max_seq=4096, default_max_tokens=24) as (srv, _, eng):
        port = srv.server_address[1]

        def ask(path, obj, *, expect=200, headers=None):
            eng.set_seq(text_seq("ok"))
            st, rh, body, raw = json_request(port, "POST", path, obj=obj, headers=headers)
            return st, rh, body, raw

        # --- null top-level fields are treated as "not set" on all 3 APIs ---
        null_fields = ("max_tokens", "max_completion_tokens", "temperature", "top_p",
                       "stream", "stop", "seed", "tools", "tool_choice", "stream_options",
                       "reasoning", "reasoning_effort", "enable_thinking", "thinking_budget",
                       "n", "model", "chat_template_kwargs", "logprobs", "response_format",
                       "user")
        for field in null_fields:
            st, _, body, raw = ask("/v1/chat/completions", {**HI, field: None})
            t.ok(f"chat null {field} accepted", st == 200 and isinstance(body, dict)
                 and body.get("choices"), f"status={st} body={raw[:200]!r}")
        # null stream stays non-streaming JSON
        st, rh, body, raw = ask("/v1/chat/completions", {**HI, "stream": None})
        t.ok("chat null stream returns JSON not SSE",
             st == 200 and rh.get("content-type", "").startswith("application/json"), (st, rh, raw[:120]))
        # nested nulls are not stripped
        st, _, body, _ = ask("/v1/chat/completions", {**HI, "stream_options": {"include_usage": None}})
        t.ok("chat nested stream_options include_usage null rejected",
             is_error(body, st, 400, param="stream_options"), (st, body))
        st, _, body, _ = ask("/v1/chat/completions", {**HI, "reasoning": {"effort": None}})
        t.ok("chat nested reasoning.effort null uses default", st == 200, (st, body))
        st, _, body, _ = ask("/v1/chat/completions", {**HI, "chat_template_kwargs": {"enable_thinking": None}})
        t.ok("chat nested chat_template_kwargs enable_thinking null accepted", st == 200, (st, body))
        st, _, body, _ = ask("/v1/chat/completions", {**HI, "stop": [None]})
        t.ok("chat stop list null element rejected", is_error(body, st, 400, param="stop"), (st, body))

        for field in ("max_tokens", "temperature", "top_p", "stream", "stop", "seed",
                      "stream_options", "model", "logprobs", "response_format"):
            st, _, body, raw = ask("/v1/completions", {"prompt": "hi", field: None})
            t.ok(f"completions null {field} accepted", st == 200 and isinstance(body, dict),
                 f"status={st} body={raw[:200]!r}")
        for field in ("max_output_tokens", "max_tokens", "temperature", "top_p", "stream",
                      "stop", "seed", "tools", "tool_choice", "reasoning",
                      "reasoning_effort", "instructions", "model", "logprobs",
                      "response_format", "enable_thinking", "thinking_budget"):
            st, _, body, raw = ask("/v1/responses", {"input": "hi", field: None})
            t.ok(f"responses null {field} accepted", st == 200 and isinstance(body, dict),
                 f"status={st} body={raw[:200]!r}")
        st, _, body, _ = ask("/v1/responses", {"input": None})
        t.ok("responses null input still rejected", is_error(body, st, 400, param="input"), (st, body))

        # --- logprobs and response_format ---
        for path, base in (("/v1/chat/completions", HI),
                           ("/v1/completions", {"prompt": "hi"}),
                           ("/v1/responses", {"input": "hi"})):
            for value in (True, 1, "yes"):
                st, _, body, _ = ask(path, {**base, "logprobs": value})
                t.ok(f"{path} logprobs {value!r} rejected",
                     is_error(body, st, 400, code="unsupported_parameter", param="logprobs"),
                     (st, body))
            st, _, body, _ = ask(path, {**base, "logprobs": False})
            t.ok(f"{path} logprobs false accepted", st == 200, (st, body))
            st, _, body, _ = ask(path, {**base, "logprobs": 0})
            t.ok(f"{path} logprobs 0 accepted", st == 200, (st, body))
            for fmt in ({"type": "json_object"}, {"type": "json_schema"}, {}, [], "text", 5):
                st, _, body, _ = ask(path, {**base, "response_format": fmt})
                t.ok(f"{path} response_format {fmt!r} rejected",
                     is_error(body, st, 400, code="unsupported_parameter", param="response_format"),
                     (st, body))
            st, _, body, _ = ask(path, {**base, "response_format": {"type": "text"}})
            t.ok(f"{path} response_format text accepted", st == 200, (st, body))

        # --- stop list limits on all APIs ---
        for path, base in (("/v1/chat/completions", HI),
                           ("/v1/completions", {"prompt": "hi"}),
                           ("/v1/responses", {"input": "hi"})):
            st, _, body, _ = ask(path, {**base, "stop": ["x"] * nv.MAX_STOPS})
            t.ok(f"{path} stop list at limit accepted", st == 200, (st, body))
            st, _, body, _ = ask(path, {**base, "stop": ["x"] * (nv.MAX_STOPS + 1)})
            t.ok(f"{path} stop list over limit rejected",
                 is_error(body, st, 400, param="stop", message_contains="too many stop"), (st, body))
            st, _, body, _ = ask(path, {**base, "stop": ["x" * nv.MAX_STOP_CHARS]})
            t.ok(f"{path} stop sequence at max chars accepted", st == 200, (st, body))
            st, _, body, _ = ask(path, {**base, "stop": ["x" * (nv.MAX_STOP_CHARS + 1)]})
            t.ok(f"{path} stop sequence too long rejected",
                 is_error(body, st, 400, param="stop", message_contains="too long"), (st, body))
            st, _, body, _ = ask(path, {**base, "stop": "y" * nv.MAX_STOP_CHARS})
            t.ok(f"{path} stop string at max chars accepted", st == 200, (st, body))
            st, _, body, _ = ask(path, {**base, "stop": "y" * (nv.MAX_STOP_CHARS + 1)})
            t.ok(f"{path} stop string too long rejected", is_error(body, st, 400, param="stop"), (st, body))
            st, _, body, _ = ask(path, {**base, "stop": []})
            t.ok(f"{path} empty stop list accepted", st == 200, (st, body))
            st, _, body, _ = ask(path, {**base, "stop": ["a", 2]})
            t.ok(f"{path} mixed stop list rejected", is_error(body, st, 400, param="stop"), (st, body))

        # --- content null rules ---
        # valid: assistant content null with non-empty tool_calls
        p = nv.validate_chat_request({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "f", "arguments": "{}"}}]},
        ]}, default_effort="none", default_max_tokens=8)
        t.ok("assistant content null with tool_calls accepted", isinstance(p["messages"], list))
        for role in ("system", "developer", "user", "tool"):
            st, _, body, _ = ask("/v1/chat/completions", {"messages": [{"role": role, "content": None}]})
            t.ok(f"{role} content null rejected",
                 is_error(body, st, 400, param="messages[0].content"), (st, body))
        for label, msg in (
            ("assistant null no tool_calls", {"role": "assistant", "content": None}),
            ("assistant null empty tool_calls", {"role": "assistant", "content": None, "tool_calls": []}),
            ("assistant null null tool_calls", {"role": "assistant", "content": None, "tool_calls": None}),
            ("assistant null bad tool_calls", {"role": "assistant", "content": None, "tool_calls": "x"}),
        ):
            st, _, body, _ = ask("/v1/chat/completions", {"messages": [msg]})
            t.ok(f"chat rejects {label}", is_error(body, st, 400), (st, body))
        st, _, body, _ = ask("/v1/chat/completions", {"messages": [
            {"role": "assistant", "content": "", "tool_calls": []}, HI["messages"][0]]})
        t.ok("assistant empty content accepted", st == 200, (st, body))
        st, _, body, _ = ask("/v1/chat/completions", {"messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]}]})
        t.ok("content list text part accepted", st == 200, (st, body))
        st, _, body, _ = ask("/v1/chat/completions", {"messages": [
            {"role": "user", "content": [{"type": "input_text", "text": "hi"}, "raw"]}]})
        t.ok("content list input_text + raw string accepted", st == 200, (st, body))
        st, _, body, _ = ask("/v1/chat/completions", {"messages": [
            {"role": "user", "content": [{"type": "output_text", "text": "hi"}]}]})
        t.ok("content list output_text accepted", st == 200, (st, body))
        st, _, body, _ = ask("/v1/chat/completions", {"messages": [
            {"role": "user", "content": [{"type": "refusal", "refusal": "no"}]}]})
        t.ok("content list refusal accepted", st == 200, (st, body))
        st, _, body, _ = ask("/v1/chat/completions", {"messages": [
            {"role": "user", "content": [{"type": "refusal", "refusal": 3}]}]})
        t.ok("content list refusal non-str rejected", is_error(body, st, 400), (st, body))
        for label, content in (
            ("image part", [{"type": "image_url", "image_url": {"url": "x"}}]),
            ("missing text", [{"type": "text"}]),
            ("non-str text", [{"type": "text", "text": 3}]),
            ("non-dict part", [1]),
            ("number content", 123),
        ):
            st, _, body, _ = ask("/v1/chat/completions", {"messages": [{"role": "user", "content": content}]})
            t.ok(f"chat rejects {label}", is_error(body, st, 400), (st, body))
        st, _, body, _ = ask("/v1/chat/completions", {"messages": [
            {"role": "assistant", "content": None,
             "tool_calls": [{"function": 1}]}]})
        t.ok("assistant tool_calls non-object function rejected", is_error(body, st, 400), (st, body))
        st, _, body, _ = ask("/v1/chat/completions", {"messages": [
            {"role": "assistant", "content": None, "tool_calls": [1]}]})
        t.ok("assistant tool_calls non-object entry rejected", is_error(body, st, 400), (st, body))

        # --- tools validation, limits and tool_choice ---
        tool = lambda name, **kw: {"type": "function", "function": {"name": name, **kw}}
        many = [tool(f"f{i}") for i in range(nv.MAX_TOOLS)]
        st, _, body, _ = ask("/v1/chat/completions", {**HI, "tools": many})
        t.ok("tools at limit accepted", st == 200, (st, body))
        st, _, body, _ = ask("/v1/chat/completions", {**HI, "tools": many + [tool("extra")]})
        t.ok("tools over limit rejected",
             is_error(body, st, 400, param="tools", message_contains="too many tools"), (st, body))
        # Direct validation keeps huge descriptions out of the prompt length check.
        long_name = "n" * nv.MAX_TOOL_NAME_CHARS
        nv.validate_chat_request({**HI, "tools": [tool(long_name)]}, default_effort="none", default_max_tokens=8)
        t.ok("tool name at max chars accepted", True)
        t.raises("tool name too long rejected",
                 lambda: nv.validate_chat_request({**HI, "tools": [tool(long_name + "x")]},
                                                  default_effort="none", default_max_tokens=8),
                 nv.APIError)
        long_desc = "d" * nv.MAX_TOOL_DESC_CHARS
        nv.validate_chat_request({**HI, "tools": [tool("ok", description=long_desc)]},
                                 default_effort="none", default_max_tokens=8)
        t.ok("tool description at max chars accepted", True)
        t.raises("tool description too long rejected",
                 lambda: nv.validate_chat_request({**HI, "tools": [tool("ok", description=long_desc + "x")]},
                                                  default_effort="none", default_max_tokens=8),
                 nv.APIError)
        bad_tool_payloads = [
            ("tools non-list", {"tools": "bad"}),
            ("tool non-dict", {"tools": [1]}),
            ("unsupported tool type", {"tools": [{"type": "web_search", "function": {"name": "x"}}]}),
            ("function non-dict", {"tools": [{"type": "function", "function": 1}]}),
            ("missing name", {"tools": [{"type": "function", "function": {}}]}),
            ("empty name", {"tools": [{"type": "function", "function": {"name": ""}}]}),
            ("non-str name", {"tools": [{"type": "function", "function": {"name": 5}}]}),
            ("duplicate names", {"tools": [tool("dup"), tool("dup")]}),
            ("description non-str", {"tools": [tool("x", description=1)]}),
            ("parameters non-dict", {"tools": [tool("x", parameters="bad")]}),
            ("tool_choice bogus", {"tools": [tool("x")], "tool_choice": "bogus"}),
            ("tool_choice required without tools", {"tool_choice": "required"}),
            ("tool_choice numeric", {"tools": [tool("x")], "tool_choice": 5}),
            ("tool_choice list", {"tools": [tool("x")], "tool_choice": []}),
            ("named choice unknown", {"tools": [tool("x")], "tool_choice": {"type": "function", "function": {"name": "no"}}}),
            ("named choice missing name", {"tools": [tool("x")], "tool_choice": {"type": "function", "function": {}}}),
            ("named choice wrong type", {"tools": [tool("x")], "tool_choice": {"type": "fn", "function": {"name": "x"}}}),
            ("named choice without tools", {"tool_choice": {"type": "function", "name": "x"}}),
        ]
        for label, extra in bad_tool_payloads:
            st, _, body, _ = ask("/v1/chat/completions", {**HI, **extra})
            t.ok(f"tools rejects {label}", is_error(body, st, 400), (st, body))
        # valid forms through HTTP
        valid_tools = [tool("get_weather", description="d", parameters={"type": "object"})]
        for choice in ("auto", "required", "none",
                       {"type": "function", "function": {"name": "get_weather"}},
                       {"type": "function", "name": "get_weather"}):
            st, _, body, _ = ask("/v1/chat/completions", {**HI, "tools": valid_tools, "tool_choice": choice})
            t.ok(f"tools valid choice {choice!r} accepted", st == 200, (st, body))
        for choice in ("none", "auto"):
            st, _, body, _ = ask("/v1/chat/completions", {**HI, "tool_choice": choice})
            t.ok(f"tool_choice {choice} without tools accepted", st == 200, (st, body))
        st, _, body, _ = ask("/v1/chat/completions", {**HI, "tools": [{"name": "flat", "parameters": {"type": "object"}}]})
        t.ok("flat tool definition accepted", st == 200, (st, body))
        st, _, body, _ = ask("/v1/chat/completions", {**HI, "tools": [tool("x", parameters=None)]})
        t.ok("tool parameters null accepted", st == 200, (st, body))

        # --- strict JSON: NaN/Infinity, surrogate, UTF-8, depth ---
        raw_cases = [
            ("NaN temperature", b'{"messages":[{"role":"user","content":"hi"}],"temperature":NaN}'),
            ("Infinity temperature", b'{"messages":[{"role":"user","content":"hi"}],"temperature":Infinity}'),
            ("-Infinity temperature", b'{"messages":[{"role":"user","content":"hi"}],"temperature":-Infinity}'),
            ("overflow number", b'{"messages":[{"role":"user","content":"hi"}],"temperature":1e9999}'),
            ("lone surrogate value", b'{"messages":[{"role":"user","content":"hi\\ud800"}]}'),
            ("lone low surrogate", b'{"messages":[{"role":"user","content":"\\udfff"}]}'),
            ("surrogate key", b'{"messages":[{"role":"user","content":"hi"}],"\\udc00":1}'),
            ("invalid utf8", b'{"messages":[{"role":"user","content":"\xff"}]}'),
            ("raw newline in string", b'{"messages":[{"role":"user","content":"a\nb"}]}'),
            ("deep nesting", b'{"messages":[{"role":"user","content":"hi"}],"x":' + b"[" * 70 + b"]" * 70 + b"}"),
        ]
        for label, raw in raw_cases:
            st, _, body, _ = json_request(port, "POST", "/v1/chat/completions", raw=raw)
            t.ok(f"JSON rejects {label}",
                 is_error(body, st, 400, code="invalid_json"), (st, body))
        # direct helper boundary checks
        good_logits = np.zeros(VOCAB, dtype=np.float32)
        good_logits[7] = 5.0
        for label, bad_logits in (
            ("single NaN", np.where(np.arange(VOCAB) == 7, np.nan, 0.0).astype(np.float32)),
            ("all NaN", np.full(VOCAB, np.nan, dtype=np.float32)),
            ("single +inf", np.where(np.arange(VOCAB) == 7, np.inf, 0.0).astype(np.float32)),
            ("single -inf", np.where(np.arange(VOCAB) == 7, -np.inf, 0.0).astype(np.float32)),
        ):
            t.raises(f"sample_logits rejects {label}",
                     lambda lg=bad_logits: nv.sample_logits(lg, 0.0, 0.95, np.random.default_rng(0)),
                     RuntimeError, "broken numbers")
        t.eq("sample_logits still works on finite logits",
             nv.sample_logits(good_logits, 0.0, 0.95, np.random.default_rng(0)), 7)

        t.raises("validate_json_value rejects nan", lambda: nv.validate_json_value({"x": float("nan")}), ValueError)
        t.raises("validate_json_value rejects inf", lambda: nv.validate_json_value({"x": float("inf")}), ValueError)
        t.raises("validate_json_value rejects surrogate", lambda: nv.validate_json_value({"x": "\ud800"}), ValueError)
        t.raises("validate_json_value rejects deep nesting",
                 lambda: nv.validate_json_value({"x": eval("[" * 70 + "]" * 70)}), ValueError)
        nv.validate_json_value({"ok": [1, 2.5, "text", None, True, {"k": "v"}]})
        t.ok("validate_json_value accepts normal values", True)

        # --- /v1/responses input item types ---
        r = nv.validate_responses_request({"input": [
            {"role": "user", "content": "Weather?"},
            {"type": "function_call", "call_id": "c1", "name": "weather", "arguments": '{"city":"Oslo"}'},
            {"type": "function_call", "call_id": "c2", "name": "time", "arguments": "{}"},
            {"type": "reasoning", "id": "rs1", "summary": []},
            {"type": "function_call_output", "call_id": "c1", "output": "sunny"},
            {"type": "function_call_output", "call_id": "c2", "output": "noon"},
        ]})
        msgs = r["messages"]
        t.ok("responses groups consecutive function calls",
             len(msgs) == 4 and msgs[1]["role"] == "assistant" and msgs[1]["content"] is None
             and len(msgs[1]["tool_calls"]) == 2
             and [tc["function"]["name"] for tc in msgs[1]["tool_calls"]] == ["weather", "time"]
             and [tc["id"] for tc in msgs[1]["tool_calls"]] == ["c1", "c2"], msgs)
        t.ok("responses reasoning item skipped and outputs preserved",
             msgs[2] == {"role": "tool", "tool_call_id": "c1", "content": "sunny"} and
             msgs[3] == {"role": "tool", "tool_call_id": "c2", "content": "noon"}, msgs)
        # function_call_output with null output must fail via content-null rule
        t.raises("responses function_call_output null rejected",
                 lambda: nv.validate_responses_request({"input": [
                     {"type": "function_call_output", "call_id": "c1", "output": None}]}),
                 nv.APIError)
        # malformed function_call items should be rejected too
        t.raises("responses function_call missing name rejected",
                 lambda: nv.validate_responses_request({"input": [
                     {"type": "function_call", "call_id": "c1", "arguments": "{}"}]}),
                 nv.APIError)
        t.raises("responses function_call non-string name rejected",
                 lambda: nv.validate_responses_request({"input": [
                     {"type": "function_call", "call_id": "c1", "name": 123, "arguments": "{}"}]}),
                 nv.APIError)
        t.raises("responses function_call non-string arguments rejected",
                 lambda: nv.validate_responses_request({"input": [
                     {"type": "function_call", "call_id": "c1", "name": "f", "arguments": {}}]}),
                 nv.APIError)
        # reasoning-only input produces empty messages -> rejected by validate_messages
        t.raises("responses reasoning-only input rejected",
                 lambda: nv.validate_responses_request({"input": [{"type": "reasoning", "id": "r"}]}),
                 nv.APIError)
        t.raises("responses function_call missing call_id rejected",
                 lambda: nv.validate_responses_request({"input": [
                     {"type": "function_call", "name": "f", "arguments": "{}"}]}), nv.APIError)
        t.raises("responses function_call_output non-string rejected",
                 lambda: nv.validate_responses_request({"input": [
                     {"type": "function_call_output", "call_id": "c1", "output": 5}]}), nv.APIError)
        r_out_parts = nv.validate_responses_request({"input": [
            {"type": "function_call_output", "call_id": "c1",
             "output": [{"type": "output_text", "text": "sun"}, "ny"]}]})
        t.eq("responses function_call_output text-part list joined",
             r_out_parts["messages"][0]["content"], "sunny")
        for label, extra in (
            ("store true", {"store": True}),
            ("truncation auto", {"truncation": "auto"}),
            ("previous_response_id", {"previous_response_id": "resp_1"}),
            ("conversation", {"conversation": "conv_1"}),
            ("text.format json_object", {"text": {"format": {"type": "json_object"}}}),
            ("text non-object", {"text": "plain"}),
            ("parallel_tool_calls non-bool", {"parallel_tool_calls": "yes"}),
        ):
            t.raises(f"responses rejects {label}",
                     lambda ex=extra: nv.validate_responses_request({"input": "hi", **ex}), nv.APIError)
        # HTTP end-to-end prompt content for call + result + reasoning skipped
        eng.set_seq(text_seq("ok"))
        fed: list[int] = []
        eng.hook = lambda e, token: fed.append(token)
        st, _, body, raw = json_request(port, "POST", "/v1/responses", obj={"input": [
            {"role": "user", "content": "Weather?"},
            {"type": "reasoning", "id": "rs1", "summary": [{"text": "SECRET_REASONING_MARKER"}]},
            {"type": "function_call", "call_id": "c1", "name": "weather", "arguments": '{"city":"Oslo"}'},
            {"type": "function_call_output", "call_id": "c1", "output": "sunny"},
        ]})
        prompt = tok.decode(fed)
        t.ok("responses HTTP call+output 200",
             st == 200 and isinstance(body, dict), (st, body))
        t.ok("responses HTTP prompt carries call, result and omits reasoning",
             "weather" in prompt and "Oslo" in prompt and "sunny" in prompt
             and "SECRET_REASONING_MARKER" not in prompt, prompt[:500])
        eng.hook = None


# ---------------------------------------------------------------------------
# (b) HTTP server hardening with the fake engine
# ---------------------------------------------------------------------------
def section_http_hardening(t: T) -> None:
    # ---------- Host / Origin / CORS ----------
    with fake_server() as (srv, _, eng):
        port = srv.server_address[1]

        def post_host(host, origin=None, path="/v1/chat/completions"):
            eng.set_seq(text_seq("ok"))
            headers = {"Content-Type": "application/json"}
            if origin is not None:
                headers["Origin"] = origin
            body = json.dumps({**HI, "reasoning_effort": "none"}).encode()
            return json_request(port, "POST", path, raw=body, headers=headers, host=host)

        for host in ("127.0.0.1", "127.0.0.1:8123", "localhost", "localhost:8123",
                     "LOCALHOST", "[::1]", "[::1]:8123", "[::ffff:127.0.0.1]:80",
                     "192.168.1.5:9000"):
            st, rh, body, _ = post_host(host)
            t.ok(f"Host {host!r} accepted", st == 200, (st, body))
        st, _, body, _ = post_host("localhost.")
        t.ok("Host 'localhost.' accepted", st == 200, (st, body))
        for host in ("evil.example", "evil.example:8123", "localhost.evil.example",
                     "foreign.local."):
            st, rh, body, _ = post_host(host)
            t.ok(f"Host {host!r} rejected 403",
                 is_error(body, st, 403, code="host_not_allowed", param="Host"), (st, body))
        for host in ("localhost:abc", "127.0.0.1:", "[::1", "[gggg::1]", "bad_host.example"):
            st, _, body, _ = post_host(host)
            t.ok(f"malformed Host {host!r} rejected 400",
                 is_error(body, st, 400, code="host_not_allowed", param="Host"), (st, body))
        # missing and duplicate Host headers are rejected too
        for label, raw in (
            ("missing Host", b"GET /health HTTP/1.1\r\nConnection: close\r\n\r\n"),
            ("duplicate Host", b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"),
        ):
            out = raw_exchange(port, raw)
            j = None
            with contextlib.suppress(Exception):
                j = json.loads(out.split(b"\r\n\r\n", 1)[1].decode())
            t.ok(f"{label} rejected 400", statuses(out) == [400]
                 and is_error(j, 400, 400, code="host_not_allowed", param="Host"), (statuses(out), j))
        # duplicate Origin headers rejected
        raw = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
               b"Origin: https://a.example\r\nOrigin: https://b.example\r\n"
               b"Content-Length: 2\r\nConnection: close\r\n\r\n{}")
        out = raw_exchange(port, raw)
        j = None
        with contextlib.suppress(Exception):
            j = json.loads(out.split(b"\r\n\r\n", 1)[1].decode())
        t.ok("duplicate Origin rejected 403",
             is_error(j, 403, 403, code="origin_not_allowed", param="Origin"), (statuses(out), j))
        # OPTIONS is also protected by the Host/Origin policy
        st, _, body, _ = json_request(port, "OPTIONS", "/v1/chat/completions",
                                      headers={"Origin": "https://evil.example"})
        t.ok("OPTIONS with foreign Origin rejected 403",
             is_error(body, st, 403, code="origin_not_allowed"), (st, body))
        # default Origin policy
        for origin in ("https://evil.example", "null", "https://localhost", "http://127.0.0.1:8000"):
            st, _, body, _ = post_host("127.0.0.1", origin=origin)
            t.ok(f"default Origin {origin!r} rejected 403",
                 is_error(body, st, 403, code="origin_not_allowed", param="Origin"), (st, body))
        st, _, body, _ = post_host("127.0.0.1", origin=None)
        t.ok("no Origin accepted", st == 200, (st, body))
        # foreign origin with text/plain content type still rejected before parsing
        st, _, body, _ = json_request(port, "POST", "/v1/chat/completions",
                                      raw=b"not-json", headers={"Origin": "https://evil.example",
                                                                "Content-Type": "text/plain"})
        t.ok("foreign Origin rejected before JSON parsing",
             is_error(body, st, 403, code="origin_not_allowed"), (st, body))

    with fake_server(allowed_hosts=["localtest.me", "Api.Internal"],
                     cors_origin="https://good.example") as (srv, _, eng):
        port = srv.server_address[1]

        def req(host, origin=None, method="GET", path="/health", obj=None):
            eng.set_seq(text_seq("ok"))
            headers = {"Origin": origin} if origin is not None else None
            if method == "POST":
                return json_request(port, method, path, obj=obj, headers=headers, host=host)
            return json_request(port, method, path, headers=headers, host=host)

        for host in ("localtest.me", "localtest.me.", "LOCALTEST.ME:8000",
                     "Api.Internal:8080", "api.internal", "127.0.0.1", "[::1]:8000"):
            st, rh, body, _ = req(host)
            t.ok(f"allowed_hosts Host {host!r} accepted", st == 200, (st, body))
            t.eq(f"configured CORS header on {host!r}", rh.get("access-control-allow-origin"),
                 "https://good.example")
            t.eq(f"Vary Origin on {host!r}", rh.get("vary"), "Origin")
        for host in ("sub.localtest.me", "other.example", "evil.example:80"):
            st, _, body, _ = req(host)
            t.ok(f"allowed_hosts Host {host!r} rejected",
                 is_error(body, st, 403, code="host_not_allowed"), (st, body))
        st, rh, body, _ = req("127.0.0.1", origin="https://good.example")
        t.ok("matching Origin accepted", st == 200, (st, body))
        for origin in ("https://evil.example", "https://good.example.evil", "null"):
            st, _, body, _ = req("127.0.0.1", origin=origin)
            t.ok(f"mismatched Origin {origin!r} rejected",
                 is_error(body, st, 403, code="origin_not_allowed", param="Origin"), (st, body))
        # preflight OPTIONS remains unauthenticated and reflects configured origin
        st, rh, _, _ = json_request(port, "OPTIONS", "/v1/chat/completions")
        t.ok("OPTIONS reflects configured origin",
             st == 204 and rh.get("access-control-allow-origin") == "https://good.example", (st, rh))

    with fake_server(cors_origin="*") as (srv, _, eng):
        port = srv.server_address[1]
        for origin in ("https://evil.example", "null", None):
            eng.set_seq(text_seq("ok"))
            headers = {"Origin": origin} if origin is not None else None
            st, rh, body, _ = json_request(port, "POST", "/v1/chat/completions", obj=HI,
                                           headers=headers, host="127.0.0.1")
            t.ok(f"cors-origin * allows Origin={origin!r}",
                 st == 200 and rh.get("access-control-allow-origin") == "*", (st, rh, body))
            t.ok(f"cors-origin * omits Vary for {origin!r}", "vary" not in rh, rh)
        eng.set_seq(text_seq("ok"))
        st, rh, body, _ = json_request(port, "POST", "/v1/chat/completions", obj=HI, host="evil.example")
        t.ok("cors-origin * does not bypass Host check",
             is_error(body, st, 403, code="host_not_allowed"), (st, body))

    with fake_server(cors_origin="null") as (srv, _, eng):
        port = srv.server_address[1]
        eng.set_seq(text_seq("ok"))
        st, rh, body, _ = json_request(port, "POST", "/v1/chat/completions", obj=HI,
                                       headers={"Origin": "null"})
        t.ok("cors-origin null accepts Origin: null",
             st == 200 and rh.get("access-control-allow-origin") == "null"
             and rh.get("vary") == "Origin", (st, rh, body))
        eng.set_seq(text_seq("ok"))
        st, _, body, _ = json_request(port, "POST", "/v1/chat/completions", obj=HI,
                                      headers={"Origin": "https://evil.example"})
        t.ok("cors-origin null refuses other Origins",
             is_error(body, st, 403, code="origin_not_allowed"), (st, body))

    # config parses allowed_hosts and CLI overrides it
    with tempfile.TemporaryDirectory(prefix="n2-deep-cfg-") as td:
        cfg = Path(td) / "config.toml"
        cfg.write_text('allowed_hosts = ["one.test", "two.test"]\ncors_origin = "*"\n', encoding="utf-8")
        old = {k: os.environ.get(k) for k in ("NEUTRINO_CONFIG", "NEUTRINO_HOST", "NEUTRINO_PORT")}
        try:
            for k in old:
                os.environ.pop(k, None)
            os.environ["NEUTRINO_CONFIG"] = str(cfg)
            import argparse
            ns = argparse.Namespace(config=None, cmd="serve")
            nv.resolve_settings(ns)
            t.eq("config allowed_hosts parsed", ns.allowed_host, ["one.test", "two.test"])
            t.eq("config cors_origin parsed", ns.cors_origin, "*")
            ns2 = argparse.Namespace(config=None, cmd="serve", allowed_host=["cli.test"])
            nv.resolve_settings(ns2)
            t.eq("CLI allowed-host overrides config", ns2.allowed_host, ["cli.test"])
            cfg.write_text('allowed_hosts = "not-a-list"\n', encoding="utf-8")
            ns3 = argparse.Namespace(config=None, cmd="serve")
            t.raises("config rejects non-list allowed_hosts", lambda: nv.resolve_settings(ns3), nv.ConfigError)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    # ---------- unread body, keep-alive, smuggling, chunked ----------
    with fake_server(max_body_bytes=1024, client_timeout=2.0) as (srv, _, eng):
        port = srv.server_address[1]
        inner = b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"

        # unread body responses must close the connection and never treat it as the next request
        unread = [
            ("GET health with body", b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + str(len(inner)).encode() + b"\r\n\r\n" + inner, 200),
            ("POST unknown with body", b"POST /nope HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + str(len(inner)).encode() + b"\r\n\r\n" + inner, 404),
            ("PUT known with body", b"PUT /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + str(len(inner)).encode() + b"\r\n\r\n" + inner, 405),
            ("OPTIONS with body", b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + str(len(inner)).encode() + b"\r\n\r\n" + inner, 204),
        ]
        for label, data, expected in unread:
            out = raw_exchange(port, data)
            sts = statuses(out)
            head = out.split(b"\r\n\r\n", 1)[0].lower()
            t.ok(f"unread body {label}: one answer with Connection: close",
                 sts == [expected] and b"connection: close" in head, (sts, head[:300]))

        # complete body read keeps the connection alive for a second request
        eng.set_seq(text_seq("ok"))
        body = json.dumps({**HI, "reasoning_effort": "none"}).encode()
        c = Conn(port, 4)
        try:
            c.send(build_request("POST", "/v1/chat/completions", body,
                                 headers=[("Content-Type", "application/json")]))
            r1 = c.read_response(4)
            eng.set_seq(text_seq("ok"))
            c.send(build_request("GET", "/health"))
            r2 = c.read_response(4)
            t.ok("keep-alive after complete JSON body",
                 r1 is not None and r1.status == 200 and "close" not in r1.headers.get("connection", "").lower()
                 and r2 is not None and r2.status == 200, (r1 and r1.status, r2 and r2.status))
        finally:
            c.close()

        # bodyless requests can be pipelined/kept alive too
        out = raw_exchange(port, b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\nGET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        t.eq("keep-alive bodyless pipeline gets two 200s", statuses(out), [200, 200])

        # TE + CL together -> 400 invalid_body + close + no smuggled second request
        smuggling_body = b"0\r\n\r\n" + inner
        head = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n")
        out = raw_exchange(port, head + smuggling_body)
        resp_head = out.split(b"\r\n\r\n", 1)[0].lower()
        bodyj = None
        with contextlib.suppress(Exception):
            bodyj = json.loads(out.split(b"\r\n\r\n", 1)[1].decode())
        t.ok("TE+CL rejected 400 invalid_body with close and one response",
             statuses(out) == [400] and b"connection: close" in resp_head
             and is_error(bodyj, 400, 400, code="invalid_body"), (statuses(out), resp_head[:200], bodyj))

        # unsupported TE values -> 400 invalid_body + close
        for te in ("gzip", "chunked, identity", "deflate"):
            data = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    f"Transfer-Encoding: {te}\r\n\r\n").encode()
            out = raw_exchange(port, data)
            j = None
            with contextlib.suppress(Exception):
                j = json.loads(out.split(b"\r\n\r\n", 1)[1].decode())
            t.ok(f"unsupported Transfer-Encoding {te!r} rejected",
                 statuses(out) == [400] and is_error(j, 400, 400, code="invalid_body")
                 and b"connection: close" in out.split(b"\r\n\r\n", 1)[0].lower(), (statuses(out), j))

        # invalid Content-Length values -> 400 invalid_content_length + close
        for cl in ("-1", "+5", "abc", "1e3", "0x10", "9999999999999"):
            data = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    f"Content-Type: application/json\r\nContent-Length: {cl}\r\n\r\n").encode()
            out = raw_exchange(port, data)
            j = None
            with contextlib.suppress(Exception):
                j = json.loads(out.split(b"\r\n\r\n", 1)[1].decode())
            t.ok(f"invalid Content-Length {cl!r} rejected",
                 statuses(out) == [400] and is_error(j, 400, 400, code="invalid_content_length")
                 and b"connection: close" in out.split(b"\r\n\r\n", 1)[0].lower(), (statuses(out), j))

        # Content-Length over max_body_bytes -> 413, close, without needing the body
        data = b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2048\r\n\r\n"
        out = raw_exchange(port, data)
        j = None
        with contextlib.suppress(Exception):
            j = json.loads(out.split(b"\r\n\r\n", 1)[1].decode())
        t.ok("oversize Content-Length 413",
             statuses(out) == [413] and is_error(j, 413, 413, code="request_too_large")
             and b"connection: close" in out.split(b"\r\n\r\n", 1)[0].lower(), (statuses(out), j))

        # conflicting duplicate Content-Length headers must be refused (request smuggling)
        payload = json.dumps({**HI, "reasoning_effort": "none"}).encode()
        dup = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
               b"Content-Type: application/json\r\n"
               b"Content-Length: 5\r\n" + f"Content-Length: {len(payload)}\r\n".encode() +
               b"\r\n" + payload + inner)
        out = raw_exchange(port, dup)
        t.ok("conflicting duplicate Content-Length rejected and closed",
             len(statuses(out)) == 1 and statuses(out)[0] == 400
             and b"connection: close" in out.split(b"\r\n\r\n", 1)[0].lower(),
             (statuses(out), out[:300]))

        # duplicate Transfer-Encoding headers must not be silently narrowed to first value
        dup_te = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                  b"Content-Type: application/json\r\n"
                  b"Transfer-Encoding: chunked\r\nTransfer-Encoding: gzip\r\n\r\n"
                  b"0\r\n\r\n" + inner)
        out = raw_exchange(port, dup_te)
        t.ok("conflicting duplicate Transfer-Encoding rejected",
             statuses(out) == [400], (statuses(out), out[:200]))

        # valid chunked request with extension + trailer + keep-alive for next request
        payload = json.dumps({**HI, "reasoning_effort": "none"}).encode()
        eng.set_seq(text_seq("ok"))
        c = Conn(port, 4)
        try:
            chunks = []
            for i in range(0, len(payload), 17):
                piece = payload[i:i + 17]
                chunks.append(f"{len(piece):X};ext=1\r\n".encode() + piece + b"\r\n")
            chunked_body = b"".join(chunks) + b"0\r\nX-Trailer: yes\r\n\r\n"
            c.send(build_request("POST", "/v1/chat/completions", chunked_body,
                                 headers=[("Content-Type", "application/json"),
                                          ("Transfer-Encoding", "chunked")],
                                 content_length=False))
            r1 = c.read_response(4)
            c.send(build_request("GET", "/health"))
            r2 = c.read_response(4)
            t.ok("valid chunked request with extension/trailer and keep-alive",
                 r1 is not None and r1.status == 200 and r2 is not None and r2.status == 200
                 and "close" not in r1.headers.get("connection", "").lower(),
                 (r1 and (r1.status, r1.headers), r2 and r2.status))
        finally:
            c.close()

        # chunked error cases
        def chunked_req(raw_body: bytes, half_close=False, limit_headers=True):
            data = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    b"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n" + raw_body)
            if half_close:
                c = Conn(port, 3)
                try:
                    c.send(data)
                    c.half_close()
                    return c.read_all(3)
                finally:
                    c.close()
            return raw_exchange(port, data, 3)

        chunked_bad = [
            ("bad hex size", b"zz\r\n{}\r\n0\r\n\r\n", False, 400, "invalid_body"),
            ("chunk size overflow max", b"800\r\n", False, 413, "request_too_large"),
            ("bad chunk terminator", b"3\r\nabcXX", False, 400, "invalid_body"),
            ("missing trailer terminator", b"0\r\nX-T: y\r\n", True, 400, "invalid_body"),
            ("incomplete chunked body", b"10\r\nshort", True, 400, "invalid_body"),
            ("chunk size line too long", b"1" * 1025 + b"\r\n", False, 400, "invalid_body"),
            ("too many trailers", b"0\r\n" + b"X-T: y\r\n" * 33 + b"\r\n", False, 400, "invalid_body"),
        ]
        for label, raw_body, half, expected, code in chunked_bad:
            out = chunked_req(raw_body, half)
            j = None
            with contextlib.suppress(Exception):
                j = json.loads(out.split(b"\r\n\r\n", 1)[1].decode())
            head = out.split(b"\r\n\r\n", 1)[0].lower()
            t.ok(f"chunked {label} rejected {expected} {code}",
                 statuses(out) == [expected] and is_error(j, expected, expected, code=code)
                 and b"connection: close" in head, (statuses(out), head[:200], j))

    # auth check happens before reading the body -> 401 with Connection: close
    with fake_server(api_key="secret") as (srv, _, eng):
        port = srv.server_address[1]
        inner = b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
        data = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Length: " + str(len(inner)).encode() + b"\r\n\r\n" + inner)
        out = raw_exchange(port, data)
        j = None
        with contextlib.suppress(Exception):
            j = json.loads(out.split(b"\r\n\r\n", 1)[1].decode())
        t.ok("401 before body read closes connection",
             statuses(out) == [401] and is_error(j, 401, 401, code="invalid_api_key")
             and b"connection: close" in out.split(b"\r\n\r\n", 1)[0].lower(), (statuses(out), j))

    # ---------- idle eviction while another request is active ----------
    with fake_server(max_request_threads=2, queue_timeout=5.0, client_timeout=5.0) as (srv, _, eng):
        port = srv.server_address[1]
        # Slow generation (~1.8s) occupying one of the two request slots.
        slow_seq = tok_ids("one two three four five six seven eight nine ten " * 3) + [EOS]
        eng.set_seq(slow_seq)
        eng.hook = lambda e, token: time.sleep(0.035)
        active_result: dict = {}

        def active_client():
            st, rh, body, raw = json_request(port, "POST", "/v1/chat/completions", obj={
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "none", "max_tokens": 120, "temperature": 0,
            }, timeout=10)
            active_result.update(status=st, body=body, raw=raw)

        active_thread = threading.Thread(target=active_client, daemon=True)
        active_thread.start()
        deadline = time.time() + 8.0
        while time.time() < deadline:
            with srv.active_lock:
                if srv.active_generations >= 1:
                    break
            time.sleep(0.02)
        t.ok("active generation acquired slot", time.time() < deadline and eng.step_count > 0,
             (srv.active_generations, eng.step_count))
        # Idle connection takes the second slot and stays silent.
        idle_sock = socket.create_connection(("127.0.0.1", port), 4)
        idle_sock.settimeout(4)
        deadline = time.time() + 2.0
        while time.time() < deadline and not srv.idle:
            time.sleep(0.02)
        # Wait past close_idle's 1.0s min_age while active request still runs.
        time.sleep(1.15)
        st, _, body, _ = json_request(port, "GET", "/health", timeout=4)
        t.ok("health succeeds by evicting old idle connection",
             st == 200 and isinstance(body, dict) and body.get("status") == "ok", (st, body))
        # The silent connection should have been shut down.
        try:
            idle_sock.settimeout(1.0)
            got = idle_sock.recv(1)
            t.ok("idle connection closed during eviction", got == b"", got)
        except (ConnectionResetError, OSError):
            t.ok("idle connection closed during eviction", True)
        finally:
            idle_sock.close()
        active_thread.join(timeout=8)
        t.ok("active mid-flight request still completes 200",
             active_result.get("status") == 200
             and isinstance(active_result.get("body"), dict)
             and active_result["body"].get("choices"),
             (active_result.get("status"), (active_result.get("raw") or b"")[:200]))
        eng.hook = None

    # ---------- SSE keep-alive comments ----------
    with fake_server(max_seq=1024) as (srv, _, eng):
        port = srv.server_address[1]
        # Direct Generator progress event during prefill using a fake clock.
        orig_time = nv.time
        try:
            clock = [0.0]

            def fake_perf():
                clock[0] += 6.0
                return clock[0]
            nv.time = type("TClock", (), {"perf_counter": staticmethod(fake_perf)})()
            eng.set_seq(text_seq("ok"))
            gen = nv.Generator(eng, tok)
            prompt_ids = tok_ids("alpha beta gamma delta")
            events = list(gen.generate_stream(
                [], reasoning_effort="none", prompt_override=(prompt_ids, "hi<|content_text|>"),
                max_tokens=20, temperature=0.0))
            t.ok("generator yields progress during long prefill",
                 any(e.get("type") == "progress" for e in events), events[:6])
            t.ok("events end with done result",
                 events and events[-1].get("type") == "done", events[-2:])
        finally:
            nv.time = orig_time

        class ProgressGenerator(nv.Generator):
            def generate_stream(self, *a, **kw):
                yield {"type": "progress"}
                yield from super().generate_stream(*a, **kw)

        eng.set_seq(text_seq("Hello"))
        gen2 = ProgressGenerator(eng, tok)
        srv.gen = gen2
        eng.set_seq(text_seq("Hello"))
        st, rh, _, raw = json_request(port, "POST", "/v1/chat/completions", obj={
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none", "max_tokens": 16, "temperature": 0,
            "stream": True,
        }, timeout=5)
        text = raw.decode("utf-8", "replace")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        t.ok("chat SSE keep-alive comment emitted",
             st == 200 and rh.get("content-type", "").startswith("text/event-stream")
             and ": keep-alive" in text and any(ln.startswith("data: ") for ln in lines)
             and lines[-1] == "data: [DONE]", (st, rh, lines[:6]))
        eng.set_seq(text_seq("Hello"))
        st, rh, _, raw = json_request(port, "POST", "/v1/completions", obj={
            "prompt": "hi", "max_tokens": 16, "temperature": 0, "stream": True,
        }, timeout=5)
        text = raw.decode("utf-8", "replace")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        t.ok("completions SSE keep-alive comment emitted",
             st == 200 and ": keep-alive" in text and lines[-1] == "data: [DONE]",
             (st, lines[:6]))

    # ---------- /health after engine failure ----------
    with fake_server() as (srv, _, eng):
        port = srv.server_address[1]
        eng.set_seq(text_seq("ok"))
        srv.gen.failed = "simulated engine failure"
        st, _, body, _ = json_request(port, "GET", "/health", timeout=4)
        t.ok("health returns 503 when engine failed",
             st == 503 and isinstance(body, dict) and body.get("status") == "error"
             and body.get("error") == "simulated engine failure", (st, body))

    with fake_server() as (srv, _, eng):
        port = srv.server_address[1]

        def explode(e, token):
            raise RuntimeError("Vulkan device lost")

        eng.hook = explode
        eng.set_seq(text_seq("ok"))
        st, _, body, raw = json_request(port, "POST", "/v1/chat/completions", obj={
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none", "max_tokens": 8,
        }, timeout=5)
        t.ok("engine failure returns 500 error envelope",
             is_error(body, st, 500, code="internal_error", message_contains="internal server error"),
             (st, raw[:300]))
        t.ok("engine failure poisons generator and initiates shutdown",
             "Vulkan device lost" in (srv.gen.failed or "")
             and srv.shutdown_event.is_set(), (srv.gen.failed, srv.shutdown_event.is_set()))
        # After failure health must never be 200 (503 if still accepting, refused otherwise).
        try:
            hst, _, hbody, _ = json_request(port, "GET", "/health", timeout=1)
            t.ok("health after installed failure is not 200",
                 hst == 503 and isinstance(hbody, dict) and hbody.get("status") == "error",
                 (hst, hbody))
        except (ConnectionError, OSError):
            t.ok("health after installed failure is not 200", True)
        resets = eng.reset_count
        steps = eng.step_count
        try:
            srv.gen.generate(HI["messages"], reasoning_effort="none", max_tokens=4)
            t.ok("generator refuses work after failure", False, "did not raise")
        except RuntimeError as e:
            t.ok("generator refuses work after failure", "engine has failed" in str(e), str(e))
        t.ok("failed generator does not call reset/step again",
             eng.reset_count == resets and eng.step_count == steps,
             (eng.reset_count, resets, eng.step_count, steps))

    # ---------- repetition guard + NaN logits over HTTP ----------
    with fake_server(max_seq=2048) as (srv, _, eng):
        port = srv.server_address[1]
        block = tok_ids(" one two three four five six seven eight nine ten eleven twelve ")
        block = (block * 2)[:16]
        if len(block) < 16:
            block = [tok_ids("hello")[0]] * 16
        eng.set_seq(block * 5 + [EOS])
        st, _, body, raw = json_request(port, "POST", "/v1/chat/completions", obj={
            "messages": [{"role": "user", "content": "repeat"}],
            "reasoning_effort": "none", "max_tokens": 200, "temperature": 0,
        })
        choices = (body or {}).get("choices") if isinstance(body, dict) else None
        t.ok("repetition guard reports finish_reason length",
             st == 200 and choices and choices[0].get("finish_reason") == "length"
             and body.get("usage", {}).get("completion_tokens") == 64
             and body.get("fermion_stats", {}).get("repetition_stopped") is True,
             (st, raw[:400]))
        # three repeats only (< 4) must complete normally on EOS
        eng.set_seq(block * 3 + [EOS])
        st, _, body, raw = json_request(port, "POST", "/v1/chat/completions", obj={
            "messages": [{"role": "user", "content": "repeat"}],
            "reasoning_effort": "none", "max_tokens": 200, "temperature": 0,
        })
        choices = (body or {}).get("choices") if isinstance(body, dict) else None
        t.ok("three repeated blocks are not stopped by guard",
             st == 200 and choices and choices[0].get("finish_reason") == "stop"
             and body.get("usage", {}).get("completion_tokens") == 48,
             (st, raw[:300]))

    nan_eng = NaNEngine(max_seq=1024)
    with fake_server(engine=nan_eng) as (srv, _, eng):
        port = srv.server_address[1]
        eng.set_seq(text_seq("ok"))
        st, _, body, raw = json_request(port, "POST", "/v1/chat/completions", obj={
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none", "max_tokens": 8,
        })
        t.ok("NaN logits become an error, not an answer",
             is_error(body, st, 500, code="internal_error",
                      message_contains="internal server error"),
             (st, raw[:300]))


# ---------------------------------------------------------------------------
# (c) Generator prompt cache
# ---------------------------------------------------------------------------
def section_prompt_cache(t: T) -> None:
    # returned prompt text restores shielded markers (no internal placeholders leak)
    ids_sh, txt_sh = tok.encode_messages(
        [{"role": "user", "content": "say <|message_model|> literally"}],
        reasoning_effort="none")
    t.ok("encode_messages returns restored prompt text",
         "<|message_model|>" in txt_sh and re.search(r"\[\[[0-9a-f]{32}:", txt_sh) is None
         and len(ids_sh) > 0, txt_sh[-120:])

    # direct generator cache correctness
    eng = FakeEngine(max_seq=2048)
    gen = nv.Generator(eng, tok)
    P = tok_ids("system prompt: answer briefly. ") + tok_ids("question one?")
    eng.set_seq(text_seq("Answer one"))
    r1 = gen.generate([], reasoning_effort="none", prompt_override=(P, "hi<|content_text|>"),
                      max_tokens=50, temperature=0.0)
    H = list(gen.held or [])
    t.ok("cold request caches prompt+generated tokens",
         r1.cached_tokens == 0 and eng.reset_count == 1
         and H == P + r1.generated_ids and r1.usage()["prompt_tokens_details"]["cached_tokens"] == 0,
         (r1.cached_tokens, eng.reset_count, len(H), len(P), len(r1.generated_ids)))
    first_steps = eng.step_count
    t.eq("cold request steps equal prompt tokens plus generated tokens",
         first_steps, len(P) + len(r1.generated_ids))

    # same-prefix continuation reuses all held tokens
    X = tok_ids(" question two?")
    Q = H + X
    eng.reset_count = 0
    eng.step_count = 0
    eng.tokens_seen.clear()
    eng.set_seq(text_seq("Answer two"))
    events = list(gen.generate_stream([], reasoning_effort="none",
                                      prompt_override=(Q, "hi<|content_text|>"),
                                      max_tokens=50, temperature=0.0))
    done = events[-1]
    r2 = done["result"]
    stats2 = done["stats"]
    t.ok("same-prefix continuation reuses full held prefix",
         r2.cached_tokens == len(H) and eng.reset_count == 0
         and stats2["cache_source"] == "previous_turn"
         and stats2["prefill_new_tokens"] == len(X)
         and r2.prompt_tokens == len(Q)
         and r2.usage()["prompt_tokens_details"]["cached_tokens"] == len(H),
         (r2.cached_tokens, len(H), eng.reset_count, stats2, r2.prompt_tokens, len(Q)))
    t.ok("cached request only steps over new prompt suffix",
         eng.tokens_seen[:len(X)] == X
         and eng.tokens_seen.count(X[0]) >= 1
         and eng.step_count == len(X) + len(r2.generated_ids)
         and stats2["prefill_new_tokens"] == len(X),
         (eng.step_count, len(X), len(r2.generated_ids), eng.tokens_seen[:20], X[:5]))

    # prompt-end snapshot restore: new prompt shares the old prompt prefix but
    # diverges before the end of the old generated tokens
    seng = SnapshotFakeEngine(max_seq=2048)
    sgen = nv.Generator(seng, tok)
    seng.set_seq(text_seq("Answer one"))
    sr1 = sgen.generate([], reasoning_effort="none", prompt_override=(P, "hi<|content_text|>"),
                        max_tokens=50, temperature=0.0)
    t.ok("snapshot saved after cold prompt", seng.has_saved_state() and seng.saved[1] == P,
         (seng.saved[1][:5] if seng.saved else None, len(P)))
    assert sr1.generated_ids
    Q_snap = P + [sr1.generated_ids[0] ^ 1] + X
    seng.reset_count = 0
    seng.step_count = 0
    seng.tokens_seen.clear()
    seng.set_seq(text_seq("Answer two"))
    evs = list(sgen.generate_stream([], reasoning_effort="none",
                                    prompt_override=(Q_snap, "hi<|content_text|>"),
                                    max_tokens=50, temperature=0.0))
    sr2 = evs[-1]["result"]
    sstats2 = evs[-1]["stats"]
    t.ok("diverging turn restores prompt-end snapshot without reset",
         sr2.cached_tokens == len(P) and seng.reset_count == 0
         and sstats2["cache_source"] == "prompt_state"
         and sstats2["prefill_new_tokens"] == len(Q_snap) - len(P)
         and seng.tokens_seen[:len(Q_snap)] == Q_snap
         and seng.step_count == len(Q_snap) - len(P) + len(sr2.generated_ids),
         (sr2.cached_tokens, len(P), seng.reset_count, sstats2, seng.step_count))
    # exact prompt repeat restores snapshot and skips both prefill and decode of logits
    seng.reset_count = 0
    seng.step_count = 0
    seng.tokens_seen.clear()
    seng.set_seq(text_seq("Answer two"))
    evs3 = list(sgen.generate_stream([], reasoning_effort="none",
                                     prompt_override=(Q_snap, "hi<|content_text|>"),
                                     max_tokens=50, temperature=0.0))
    sr3 = evs3[-1]["result"]
    sstats3 = evs3[-1]["stats"]
    t.ok("identical prompt restores snapshot and saved logits",
         sr3.cached_tokens == len(Q_snap) and sstats3["prefill_new_tokens"] == 0
         and sstats3["cache_source"] == "prompt_state" and seng.reset_count == 0
         and sr3.generated_ids == sr2.generated_ids
         and seng.step_count == len(sr3.generated_ids),
         (sr3.cached_tokens, len(Q_snap), sstats3, seng.step_count, len(sr3.generated_ids)))
    # cancellation right after the prompt snapshot leaves the snapshot reusable
    class CancelAfterSnapshot(SnapshotFakeEngine):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.cancel_ev = None

        def save_state(self):
            super().save_state()
            if self.cancel_ev is not None:
                self.cancel_ev.set()

    ceng = CancelAfterSnapshot(max_seq=2048)
    cgen = nv.Generator(ceng, tok)
    ev = threading.Event()
    ceng.cancel_ev = ev
    ceng.set_seq(text_seq("Answer two"))
    cancelled = False
    try:
        list(cgen.generate_stream([], reasoning_effort="none",
                                  prompt_override=(Q_snap, "hi<|content_text|>"),
                                  max_tokens=50, temperature=0.0,
                                  cancel=lambda: ev.is_set()))
    except nv.GenerationCancelled:
        cancelled = True
    held_after_cancel = cgen.held
    ceng.cancel_ev = None
    ceng.set_seq(text_seq("Answer two"))
    ceng.reset_count = 0
    cr = cgen.generate([], reasoning_effort="none",
                       prompt_override=(Q_snap, "hi<|content_text|>"),
                       max_tokens=50, temperature=0.0)
    t.ok("cancelled decode still allows snapshot restore",
         cancelled and held_after_cancel is None and ceng.has_saved_state()
         and cr.cached_tokens == len(Q_snap) and ceng.reset_count == 0,
         (cancelled, held_after_cancel, ceng.has_saved_state(), cr.cached_tokens,
          len(Q_snap), ceng.reset_count))

    # a diverging prefix resets and invalidates the snapshot
    seng.reset_count = 0
    seng.set_seq(text_seq("fresh"))
    sgen.generate([], reasoning_effort="none",
                  prompt_override=([Q_snap[0] ^ 1] + Q_snap, "hi<|content_text|>"),
                  max_tokens=8, temperature=0.0)
    t.ok("diverging prefix resets and replaces snapshot with new prompt",
         seng.reset_count == 1 and seng.has_saved_state()
         and seng.saved[1][:3] == [Q_snap[0] ^ 1] + Q_snap[:2],
         (seng.reset_count, seng.saved[1][:3] if seng.saved else None))

    # changed prompt anywhere resets and reports cold
    Q_bad = H[:-1] + [H[-1] ^ 1] + X  # same length, diverges at the end of old held
    eng.reset_count = 0
    eng.step_count = 0
    eng.tokens_seen.clear()
    eng.set_seq(text_seq("fresh"))
    r3 = gen.generate([], reasoning_effort="none",
                      prompt_override=(Q_bad, "hi<|content_text|>"),
                      max_tokens=20, temperature=0.0)
    t.ok("changed prompt resets cache and reports cold",
         r3.cached_tokens == 0 and eng.reset_count == 1
         and r3.prompt_tokens == len(Q_bad)
         and eng.tokens_seen[:len(Q_bad)] == Q_bad
         and r3.usage()["prompt_tokens_details"]["cached_tokens"] == 0,
         (r3.cached_tokens, eng.reset_count, eng.step_count, len(Q_bad)))

    # identical prompt after completion (held longer than prompt) resets
    gen2 = nv.Generator(FakeEngine(max_seq=2048), tok)
    gen2.engine.set_seq(text_seq("Answer one"))
    gen2.generate([], reasoning_effort="none", prompt_override=(P, "hi<|content_text|>"),
                  max_tokens=50, temperature=0.0)
    gen2.engine.reset_count = 0
    gen2.engine.set_seq(text_seq("again"))
    r_same = gen2.generate([], reasoning_effort="none",
                           prompt_override=(P, "hi<|content_text|>"),
                           max_tokens=20, temperature=0.0)
    t.ok("identical prompt shorter than held cache resets",
         r_same.cached_tokens == 0 and gen2.engine.reset_count == 1,
         (r_same.cached_tokens, gen2.engine.reset_count))

    # shorter prompt resets
    gen3 = nv.Generator(FakeEngine(max_seq=2048), tok)
    gen3.engine.set_seq(text_seq("Answer one"))
    gen3.generate([], reasoning_effort="none", prompt_override=(P, "hi<|content_text|>"),
                  max_tokens=50, temperature=0.0)
    gen3.engine.reset_count = 0
    gen3.engine.set_seq(text_seq("short"))
    r_short = gen3.generate([], reasoning_effort="none",
                            prompt_override=(P[:-2], "hi<|content_text|>"),
                            max_tokens=20, temperature=0.0)
    t.ok("shorter prompt resets cache",
         r_short.cached_tokens == 0 and gen3.engine.reset_count == 1,
         (r_short.cached_tokens, gen3.engine.reset_count))

    # failed request (engine exception mid-prefill) leaves no stale cache and poisons generator
    eng_fail = FakeEngine(max_seq=2048)
    gen_fail = nv.Generator(eng_fail, tok)
    eng_fail.set_seq(text_seq("ok"))
    gen_fail.generate([], reasoning_effort="none", prompt_override=(P, "hi<|content_text|>"),
                      max_tokens=20, temperature=0.0)
    Hf = list(gen_fail.held or [])
    fail_at = eng_fail.step_count + 2

    def fail_hook(e, token):
        if e.step_count == fail_at:
            raise RuntimeError("step exploded")

    eng_fail.hook = fail_hook
    eng_fail.set_seq(text_seq("never"))
    X2 = tok_ids(" more prompt")
    raised = False
    try:
        gen_fail.generate([], reasoning_effort="none",
                          prompt_override=(Hf + X2, "hi<|content_text|>"),
                          max_tokens=20, temperature=0.0)
    except RuntimeError as e:
        raised = "step exploded" in str(e)
    t.ok("failed request propagates engine error", raised)
    t.ok("failed request leaves no cached held prefix",
         gen_fail.held is None and gen_fail.failed == "step exploded",
         (gen_fail.held, gen_fail.failed))
    resets_before = eng_fail.reset_count
    steps_before = eng_fail.step_count
    eng_fail.hook = None  # engine "recovers" but generator must stay failed
    raised2 = False
    try:
        gen_fail.generate([], reasoning_effort="none", prompt_override=(Hf, "hi<|content_text|>"),
                          max_tokens=4, temperature=0.0)
    except RuntimeError as e:
        raised2 = "engine has failed" in str(e)
    t.ok("poisoned generator refuses further calls without touching engine",
         raised2 and eng_fail.reset_count == resets_before and eng_fail.step_count == steps_before,
         (raised2, eng_fail.reset_count, resets_before, eng_fail.step_count, steps_before))

    # cancel mid-prefill: no stale partial state reused afterwards
    eng_cancel = FakeEngine(max_seq=2048)
    gen_cancel = nv.Generator(eng_cancel, tok)
    eng_cancel.set_seq(text_seq("ok"))
    gen_cancel.generate([], reasoning_effort="none", prompt_override=(P, "hi<|content_text|>"),
                        max_tokens=20, temperature=0.0)
    Hc = list(gen_cancel.held or [])
    eng_cancel.set_seq(text_seq("never"))
    calls = {"n": 0}

    def cancel_after_two_checks():
        calls["n"] += 1
        return calls["n"] > 2

    X3 = tok_ids(" another question")
    cancelled = False
    try:
        gen_cancel.generate([], reasoning_effort="none",
                            prompt_override=(Hc + X3, "hi<|content_text|>"),
                            max_tokens=20, temperature=0.0,
                            cancel=cancel_after_two_checks)
    except nv.GenerationCancelled:
        cancelled = True
    t.ok("cancel mid-prefill raises GenerationCancelled", cancelled, calls)
    t.ok("cancelled request leaves held empty", gen_cancel.held is None, gen_cancel.held)
    t.ok("cancel releases generator lock", gen_cancel._lock.acquire(False))
    gen_cancel._lock.release()
    eng_cancel.reset_count = 0
    eng_cancel.set_seq(text_seq("after"))
    r_after = gen_cancel.generate([], reasoning_effort="none",
                                  prompt_override=(Hc + X3, "hi<|content_text|>"),
                                  max_tokens=20, temperature=0.0)
    t.ok("request after cancel resets and is cold",
         r_after.cached_tokens == 0 and eng_cancel.reset_count == 1,
         (r_after.cached_tokens, eng_cancel.reset_count))

    # max_seq boundary
    eng_ctx = FakeEngine(max_seq=32)
    gen_ctx = nv.Generator(eng_ctx, tok)
    long_token_ids = tok_ids("one two three four five six seven eight nine ten")
    # ensure we can build token sequences of exact length with valid ids
    fill = [long_token_ids[0]] * 40
    P31 = fill[:31]
    eng_ctx.set_seq(fill[:1] + [fill[0]] * 40)
    # prompt length == max_seq must fail before touching the engine
    eng_ctx.reset_count = 0
    eng_ctx.step_count = 0
    raised_len = False
    try:
        gen_ctx.generate([], reasoning_effort="none", prompt_override=(fill[:32], "hi<|content_text|>"),
                         max_tokens=4, temperature=0.0)
    except ValueError as e:
        raised_len = "context_length_exceeded" in str(e)
    t.ok("prompt length == max_seq rejected, engine untouched",
         raised_len and eng_ctx.step_count == 0 and eng_ctx.reset_count == 0,
         (raised_len, eng_ctx.step_count, eng_ctx.reset_count))
    # prompt length == max_seq - 1 clamps max_tokens to 1 and reports length
    eng_ctx.set_seq([long_token_ids[0]] * 40 + [EOS])
    r_bound = gen_ctx.generate([], reasoning_effort="none",
                               prompt_override=(P31, "hi<|content_text|>"),
                               max_tokens=50, temperature=0.0)
    t.ok("max_seq boundary clamps generation to 1 token",
         r_bound.prompt_tokens == 31 and r_bound.completion_tokens == 1
         and r_bound.finish_reason == "length",
         (r_bound.prompt_tokens, r_bound.completion_tokens, r_bound.finish_reason))
    # empty prompt and no-prompt behaviour
    eng_empty = FakeEngine(max_seq=32)
    gen_empty = nv.Generator(eng_empty, tok)
    t.raises("empty prompt_override rejected", lambda: gen_empty.generate(
        [], reasoning_effort="none", prompt_override=([], "hi"), max_tokens=4), ValueError)
    t.ok("empty prompt rejection does not touch engine",
         eng_empty.step_count == 0 and eng_empty.reset_count == 0)

    # HTTP cache stats across turns on /v1/chat/completions and /v1/responses
    with fake_server(max_seq=4096) as (srv, _, eng):
        port = srv.server_address[1]
        first_msgs = [
            {"role": "system", "content": "You are Neutrino-2. " + "Be exact and short. " * 40},
            {"role": "user", "content": "What is a mutex?"},
        ]
        eng.set_seq(text_seq("A mutex is a lock."))
        st1, _, b1, raw1 = json_request(port, "POST", "/v1/chat/completions", obj={
            "messages": first_msgs, "reasoning_effort": "none", "max_tokens": 32,
            "temperature": 0,
        })
        t.ok("chat first turn 200 cold cache",
             st1 == 200 and b1 and b1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
             and b1["fermion_stats"]["cache_source"] == "cold", (st1, raw1[:200]))
        second_msgs = first_msgs + [
            {"role": "assistant", "content": "A mutex is a lock."},
            {"role": "user", "content": "And a semaphore?"},
        ]
        resets_before = eng.reset_count
        eng.set_seq(text_seq("A semaphore is a counter."))
        st2, _, b2, raw2 = json_request(port, "POST", "/v1/chat/completions", obj={
            "messages": second_msgs, "reasoning_effort": "none", "max_tokens": 32,
            "temperature": 0,
        })
        cached2 = b2["usage"]["prompt_tokens_details"]["cached_tokens"] if b2 else -1
        t.ok("chat second turn reuses prompt cache and reports cached_tokens",
             st2 == 200 and cached2 > 0 and eng.reset_count == resets_before
             and b2["fermion_stats"]["cache_source"] == "previous_turn"
             and b2["fermion_stats"]["prefill_new_tokens"]
             == b2["usage"]["prompt_tokens"] - cached2,
             (st2, cached2, eng.reset_count, resets_before, (b2 or {}).get("fermion_stats"), raw2[:200]))

    with fake_server(max_seq=4096) as (srv, _, eng):
        port = srv.server_address[1]
        msgs1 = [{"role": "system", "content": "You are Neutrino-2. " + "Be exact. " * 30},
                 {"role": "user", "content": "First question?"}]
        eng.set_seq(text_seq("First answer."))
        st1, _, b1, raw1 = json_request(port, "POST", "/v1/responses", obj={
            "messages": msgs1, "reasoning_effort": "none", "max_output_tokens": 24,
            "temperature": 0,
        })
        t.ok("responses first turn cold cache",
             st1 == 200 and b1 and b1["usage"]["input_tokens_details"]["cached_tokens"] == 0,
             (st1, raw1[:200]))
        msgs2 = msgs1 + [{"role": "assistant", "content": "First answer."},
                         {"role": "user", "content": "Second question?"}]
        resets_before = eng.reset_count
        eng.set_seq(text_seq("Second answer."))
        st2, _, b2, raw2 = json_request(port, "POST", "/v1/responses", obj={
            "messages": msgs2, "reasoning_effort": "none", "max_output_tokens": 24,
            "temperature": 0,
        })
        cached = b2["usage"]["input_tokens_details"]["cached_tokens"] if b2 else -1
        t.ok("responses second turn reports input cached_tokens",
             st2 == 200 and cached > 0 and eng.reset_count == resets_before
             and b2["fermion_stats"]["cache_source"] == "previous_turn",
             (st2, cached, eng.reset_count, resets_before, (b2 or {}).get("fermion_stats"), raw2[:200]))


# ---------------------------------------------------------------------------
# (d) Loader robustness
# ---------------------------------------------------------------------------
def _run_probe(path: Path, ctx: int = 16, timeout: float = 15.0):
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--probe", str(path), str(ctx)],
                       capture_output=True, text=True, timeout=timeout,
                       env={**os.environ, "NEUTRINO_LIB": str(LIB_PATH), "PYTHONDONTWRITEBYTECODE": "1"})
    out = (r.stdout or "").strip()
    err = (r.stderr or "").strip()
    return r.returncode, out, err


def _patch_header(path: Path, mutate) -> None:
    with open(path, "r+b") as f:
        magic = f.read(8)
        assert magic == b"FV51MAC1"
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = f.read(hlen)
        obj = json.loads(hdr.decode())
        mutate(obj)
        new = json.dumps(obj, separators=(",", ":")).encode()
        if len(new) > hlen:
            raise AssertionError(f"new header {len(new)} > old {hlen}")
        f.seek(16)
        f.write(new + b" " * (hlen - len(new)))


def section_loader(t: T) -> None:
    if not LIB_PATH.exists():
        t.ok("libneutrino_ffi.so exists", False, f"missing {LIB_PATH}")
        return
    with tempfile.TemporaryDirectory(prefix="neutrino-deep-w-") as td:
        d = Path(td)
        names = fake_weights.make_all(str(d))
        t.ok("fake_weights makes good + corrupted files", "good.weights" in names and len(names) >= 8, names)

        # good fake file: loader + CPU init at ctx=16 + one step in a child process
        rc, out, err = _run_probe(d / "good.weights", 16)
        info = None
        if rc == 0:
            with contextlib.suppress(Exception):
                info = json.loads(out.splitlines()[-1])
        t.ok("good fake weights load and run one CPU step (ctx=16)",
             rc == 0 and isinstance(info, dict) and info.get("created") is True
             and info.get("backend") == 0 and info.get("step_rc") == 0
             and info.get("pos") == 1 and info.get("finite") is True
             and info.get("kv", 0) > 0 and info.get("info"),
             (rc, out[-400:], err[-200:]))
        # max_seq < 16 rejected cleanly by EngineCPU::init with loader succeeding
        rc, out, err = _run_probe(d / "good.weights", 8)
        t.ok("ctx below 16 rejected cleanly after load",
             rc == 0 and out.startswith("REFUSED:") and "max_seq" in out, (rc, out[-300:], err[-200:]))

        # corrupted files from fake_weights.make_all, plus extra variants
        extras: dict[str, Path] = {}

        def variant(name, mutate):
            p = d / name
            fake_weights.write(str(p))
            _patch_header(p, mutate)
            extras[name] = p

        variant("missing_entries.weights", lambda o: o.pop("entries"))
        variant("entries_not_list.weights", lambda o: o.update(entries={}))
        variant("entry_missing_nbytes.weights", lambda o: o["entries"][0].pop("nbytes"))
        variant("entry_dtype_not_string.weights", lambda o: o["entries"][0].update(dtype=123))
        variant("entry_offset_negative.weights", lambda o: o["entries"][0].update(offset=-1))
        variant("entry_wrong_nbytes.weights", lambda o: next(
            e for e in o["entries"] if e["name"] == "head.inv_perm").update(nbytes=4096))
        variant("config_hidden_size.weights",
                lambda o: o["config"]["text_config"].update(hidden_size=2048))
        variant("config_local_layers.weights",
                lambda o: o["config"]["text_config"].update(local_layer_ids=[0, 1, 2]))
        variant("head_meta_wrong.weights", lambda o: o.update(head_meta={"n4": 123}))
        variant("embed_meta_wrong.weights", lambda o: o.update(embed_meta={"tail_r": 8}))
        variant("duplicate_name.weights", lambda o: o["entries"].append(dict(o["entries"][0])))
        variant("offset_in_header.weights", lambda o: next(
            e for e in o["entries"] if e["name"] == "head.inv_perm").update(offset=16))
        variant("wrong_dtype.weights", lambda o: next(
            e for e in o["entries"] if e["name"] == "embed.tier_of_tok").update(dtype="<f4", shape=[200058]))
        variant("shape_mismatch.weights", lambda o: next(
            e for e in o["entries"] if e["name"] == "head.inv_perm").update(shape=[1]))
        variant("missing_shape.weights", lambda o: next(
            e for e in o["entries"] if e["name"] == "head.inv_perm").pop("shape"))
        # valid JSON root followed by junk inside hdr_len
        p = d / "trailing_json_junk.weights"
        fake_weights.write(str(p))
        with open(p, "r+b") as f:
            f.read(8)
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = f.read(hlen)
            obj = json.loads(hdr.decode())
            new = json.dumps(obj, separators=(",", ":")).encode() + b" JUNK"
            f.seek(16)
            f.write(new + b" " * (hlen - len(new)))
        extras[p.name] = p
        variant("bad_magic.weights", lambda o: None)
        # overwrite bad_magic with wrong magic bytes
        (d / "bad_magic.weights").write_bytes(b"NOTMAGIC" + b"\0" * 64)

        for name, kwargs in (("rank_3.weights", {"rank": 3}), ("rank_8.weights", {"rank": 8}),
                             ("expert_offset_1.weights", {"offset": 1})):
            p = d / name
            fake_weights.write(str(p), **kwargs)
            extras[name] = p

        # truncated payload
        p = d / "truncated_payload.weights"
        fake_weights.write(str(p))
        os.truncate(p, fake_weights.ZERO + 4096)
        extras[p.name] = p
        # valid magic but tiny / huge header / invalid header JSON
        for name, data in (
            ("tiny.weights", b"FV51MAC1"),
            ("bad_header_len.weights", b"FV51MAC1" + struct.pack("<Q", 1 << 40)),
            ("header_json.weights", b"FV51MAC1" + struct.pack("<Q", 12) + b"{not json!!!"),
            ("no_entries_as_list.weights", b"FV51MAC1" + struct.pack("<Q", 2) + b"[]"),
        ):
            p = d / name
            p.write_bytes(data)
            extras[name] = p

        bad = [(n, d / n) for n in names if n != "good.weights"] + list(extras.items())
        for name, path in bad:
            rc, out, err = _run_probe(path, 16)
            ok = (rc == 0 and out.startswith("REFUSED:") and len(out) > len("REFUSED:"))
            t.ok(f"loader refuses {name} cleanly", ok,
                 f"rc={rc} out={out[-240:]} err={err[-200:]}")

        # nested depth error specifically
        rc, out, err = _run_probe(d / "deep_nesting.weights", 16)
        t.ok("deep nesting error mentions nesting/depth",
             rc == 0 and out.startswith("REFUSED:") and ("nested" in out.lower() or "depth" in out.lower()),
             (rc, out[-240:]))
        # missing file clean error
        rc, out, err = _run_probe(d / "does-not-exist.weights", 16)
        t.ok("missing weights path clean error",
             rc == 0 and out.startswith("REFUSED:") and "open" in out.lower(), (rc, out[-240:]))


# ---------------------------------------------------------------------------
# (e) Shader / source sanity
# ---------------------------------------------------------------------------
def section_shader_sanity(t: T) -> None:
    shaders = sorted((ROOT / "src" / "shaders").glob("*.comp"))
    t.ok("shader sources present", len(shaders) > 0, len(shaders))
    script = ROOT / "scripts" / "validate_shaders.sh"
    t.ok("validate_shaders.sh exists", script.exists())
    if script.exists():
        with tempfile.TemporaryDirectory(prefix="n2-deep-shader-") as td:
            env = {**os.environ, "TMPDIR": td, "PYTHONDONTWRITEBYTECODE": "1"}
            r = subprocess.run(["sh", str(script)], cwd="/", env=env,
                               capture_output=True, text=True, timeout=90)
            t.ok("validate_shaders.sh runs from any cwd and passes",
                 r.returncode == 0 and "all shaders compiled and passed spirv-val" in r.stdout,
                 f"rc={r.returncode} out={r.stdout[-400:]} err={r.stderr[-400:]}")
            leftovers = list(Path(td).glob("*"))
            t.eq("validate_shaders.sh removes temp SPIR-V files", leftovers, [])
    # every shader source is covered by the validation script (it loops *.comp)
    text = script.read_text(encoding="utf-8") if script.exists() else ""
    t.ok("validate_shaders.sh iterates all src/shaders/*.comp",
         "src/shaders/*.comp" in text and "spirv-val" in text)
    # code/scripts must not hardcode developer home paths
    bad_paths: list[str] = []
    scan_roots = [ROOT / "scripts", ROOT / "tools", ROOT / "src", ROOT / ".github"]
    scan_files = [ROOT / "Makefile", ROOT / "CMakeLists.txt"]
    pat = re.compile(r"/(?:home|Users|root)/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\[^\\\s]+")
    candidates: list[Path] = []
    for base in scan_roots:
        if base.exists():
            for p in base.rglob("*"):
                if p.is_file() and p.suffix not in (".pyc", ".so", ".a", ".png", ".jpg", ".weights"):
                    candidates.append(p)
    candidates.extend(p for p in scan_files if p.exists())
    for p in candidates:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for m in pat.finditer(txt):
            bad_paths.append(f"{p.relative_to(ROOT)}:{m.group(0)}")
    t.ok("no hardcoded home/absolute user paths in scripts/tools/src/CI/build files",
         not bad_paths, bad_paths[:10])


SECTIONS = [
    ("openai validation", section_openai_validation),
    ("http server hardening", section_http_hardening),
    ("prompt cache", section_prompt_cache),
    ("weights loader", section_loader),
    ("shader/source sanity", section_shader_sanity),
]


def main() -> int:
    verbose = "-v" in sys.argv[1:]
    total_pass = total_fail = 0
    t_start = time.time()
    for title, fn in SECTIONS:
        t = T()
        log = io.StringIO()
        t0 = time.time()
        try:
            with contextlib.redirect_stderr(log):
                fn(t)
        except Exception:  # noqa: BLE001
            t.ok(f"section {title} raised", False, traceback.format_exc()[-1500:])
        dt = time.time() - t0
        passed = sum(1 for _, ok, _ in t.results if ok)
        failed = [r for r in t.results if not r[1]]
        total_pass += passed
        total_fail += len(failed)
        print(f"{'PASS' if not failed else 'FAIL'} {title}: {passed} passed, {len(failed)} failed ({dt:.2f}s)", flush=True)
        if verbose:
            for name, ok, detail in t.results:
                if ok:
                    print(f"    ok   {name}", flush=True)
        for name, ok, detail in failed:
            print(f"    FAIL {name}: {detail[:900]}", flush=True)
        if failed and log.getvalue().strip():
            print("    (server stderr tail) " + log.getvalue().strip().splitlines()[-1][:300], flush=True)
    print(f"TOTAL: {total_pass} passed, {total_fail} failed in {time.time() - t_start:.2f}s")
    return 1 if total_fail else 0


if __name__ == "__main__":
    sys.exit(main())
