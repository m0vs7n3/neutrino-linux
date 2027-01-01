"""Shared fakes and HTTP helpers for the offline test suites."""
from __future__ import annotations

import contextlib
import http.client
import json
import os
import re
import socket
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import neutrino as nv  # noqa: E402

EOS = 200006
END_MESSAGE = 200010
CONTENT_TEXT = 200004
TOOL_JSON = 200049
THINKING = 200008
VOCAB = 200058
_DEFAULT_TOK = None


def default_tok():
    global _DEFAULT_TOK
    if _DEFAULT_TOK is None:
        _DEFAULT_TOK = nv.NeutrinoTokenizer()
    return _DEFAULT_TOK


def tok_ids(a, b=None) -> list[int]:
    tok, text = (default_tok(), a) if b is None else (a, b)
    return tok.tok.encode(text, add_special_tokens=False).ids


def text_seq(a, b=None) -> list[int]:
    return (tok_ids(a) if b is None else tok_ids(a, b)) + [END_MESSAGE, EOS]


class FakeEngine:
    backend = "cpu"
    backend_info = "fake"

    def __init__(self, max_seq: int = 128):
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


def raw_exchange(port: int, data: bytes, timeout: float = 5.0) -> bytes:
    c = Conn(port, timeout)
    try:
        c.send(data)
        return c.read_all(timeout)
    finally:
        c.close()


def statuses(data: bytes) -> list[int]:
    return [int(x) for x in re.findall(rb"HTTP/1\.1 (\d{3})", data)]


def raw_json(out: bytes):
    with contextlib.suppress(Exception):
        return json.loads(out.split(b"\r\n\r\n", 1)[1].decode("utf-8"))
    return None


def http_request(port: int, method: str, path: str, obj=None, raw: bytes | None = None,
                 headers: dict | None = None, timeout: float = 10.0,
                 encode_chunked: bool = False, host: str | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs = dict(headers or {})
    body = raw
    if obj is not None:
        body = json.dumps(obj).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif raw is not None and raw:
        hdrs.setdefault("Content-Type", "application/json")
    if host is not None:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", host)
        for k, v in hdrs.items():
            conn.putheader(k, v)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders()
        if body is not None:
            conn.send(body)
    else:
        conn.request(method, path, body=body, headers=hdrs, encode_chunked=encode_chunked)
    resp = conn.getresponse()
    data = resp.read()
    status = resp.status
    rh = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return status, rh, data


def json_request(port: int, method: str, path: str, obj=None, *, raw: bytes | None = None,
                 headers: dict | None = None, timeout: float = 10.0,
                 host: str = "127.0.0.1"):
    status, rh, data = http_request(port, method, path, obj=obj, raw=raw,
                                    headers=headers, timeout=timeout, host=host)
    parsed = None
    try:
        parsed = json.loads(data.decode("utf-8"))
    except Exception:
        pass
    return status, rh, parsed, data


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


def is_error_envelope(status: int, body, expected_status: int, code: str | None = None) -> bool:
    return is_error(body, status, expected_status, code)


def sse_payloads(data: bytes) -> list[str] | None:
    text = data.decode("utf-8", "replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    if not all(ln.startswith("data: ") for ln in lines):
        return None
    return [ln[len("data: "):] for ln in lines]


@contextlib.contextmanager
def fake_server(tok=None, *, engine=None, engine_kwargs: dict | None = None, gen=None,
                max_seq: int = 128, **server_kwargs):
    tok = tok if tok is not None else default_tok()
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
        yield srv, eng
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

ENV_KEYS = ("NEUTRINO_CONFIG", "NEUTRINO_PORT", "NEUTRINO_HOST", "NEUTRINO_API_KEY",
            "NEUTRINO_WEIGHTS", "NEUTRINO_LIB")


def clean_env(extra: dict | None = None) -> dict:
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith("NEUTRINO_") and k not in ("PYTHONPATH", "PYTHONHOME")
    }
    env["PYTHONUNBUFFERED"] = "1"
    if extra:
        env.update(extra)
    return env


@contextlib.contextmanager
def patched_env(values: dict[str, str | None]):
    keys = set(ENV_KEYS) | set(values.keys())
    saved = {k: os.environ.get(k) for k in keys}
    try:
        for k in ENV_KEYS:
            os.environ.pop(k, None)
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

def sse_json_chunks(raw: bytes) -> list[dict]:
    payloads = sse_payloads(raw)
    if not payloads:
        raise AssertionError("SSE stream has no data payloads")
    if payloads[-1] != "[DONE]":
        raise AssertionError(f"SSE stream missing trailing [DONE]: got {payloads[-1]!r}")
    body = payloads[:-1]
    if "[DONE]" in body:
        raise AssertionError("SSE stream contains mid-stream [DONE]")
    return [json.loads(x) for x in body]


def chat_sse_summary(raw: bytes):
    content = ""
    reasoning = ""
    tool_deltas = []
    finish = None
    for c in sse_json_chunks(raw):
        choices = c.get("choices") or []
        if not choices:
            continue
        ch = choices[0]
        if ch.get("finish_reason"):
            finish = ch["finish_reason"]
        d = ch.get("delta") or {}
        content += d.get("content", "")
        reasoning += d.get("reasoning_content", "")
        tool_deltas.extend(d.get("tool_calls", []))
    return content, reasoning, tool_deltas, finish


def responses_sse_events(raw: bytes) -> list[dict]:
    """Parse named Responses SSE events (event: + data:) without [DONE]."""
    text = raw.decode("utf-8", "replace").replace("\r\n", "\n")
    events = []
    for block in text.split("\n\n"):
        lines = [ln for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        if all(ln.startswith(":") for ln in lines):
            continue
        name = None
        data_lines = []
        for ln in lines:
            if ln.startswith("event: "):
                if name is not None:
                    raise AssertionError("duplicate event field in SSE block")
                name = ln[len("event: "):]
            elif ln.startswith("data: "):
                data_lines.append(ln[len("data: "):])
            else:
                raise AssertionError(f"unexpected SSE line: {ln!r}")
        if name is None or len(data_lines) != 1:
            raise AssertionError(f"malformed Responses SSE block: {lines!r}")
        if data_lines[0] == "[DONE]":
            raise AssertionError("Responses SSE must not contain [DONE]")
        obj = json.loads(data_lines[0])
        if obj.get("type") != name:
            raise AssertionError(f"event name {name!r} != payload type {obj.get('type')!r}")
        events.append(obj)
    return events
