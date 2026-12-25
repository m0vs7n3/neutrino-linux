#!/usr/bin/env python3
"""Frontend HTTP server tests for tools/neutrino.py.

Fast validation/endpoint tests use a CPU server with a tiny context (ctx=128).
A real non-streaming generation and a live SSE streaming generation are also
tested unless NEUTRINO_SKIP_SLOW=1 is set (they take ~40s each on CPU).
"""
from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "neutrino.py"
SLOW_TIMEOUT = float(os.environ.get("NEUTRINO_TEST_TIMEOUT", "240"))
SKIP_SLOW = os.environ.get("NEUTRINO_SKIP_SLOW", "") in ("1", "true", "yes")


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def clean_env() -> dict:
    env = dict(os.environ)
    for k in ("NEUTRINO_API_KEY", "NEUTRINO_PORT", "NEUTRINO_HOST",
              "NEUTRINO_CONFIG", "NEUTRINO_WEIGHTS", "NEUTRINO_LIB"):
        env.pop(k, None)
    env["PYTHONUNBUFFERED"] = "1"
    return env


class ServerHandle:
    def __init__(self, proc: subprocess.Popen, port: int, log_path: Path, log_file):
        self.proc = proc
        self.port = port
        self.log_path = log_path
        self.log_file = log_file

    def stop(self, timeout: float = 20.0):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        try:
            self.log_file.flush()
            self.log_file.close()
        except Exception:
            pass
        return self.proc.returncode

    def log_text(self) -> str:
        try:
            self.log_file.flush()
        except Exception:
            pass
        try:
            return self.log_path.read_text(errors="replace")
        except Exception:
            return ""


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 60.0):
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            body = resp.read()
            conn.close()
            if resp.status == 200 and json.loads(body).get("status") == "ok":
                return
        except Exception as e:
            last_err = e
            time.sleep(0.1)
    raise RuntimeError(f"server did not become healthy: {last_err}")


def start_server(extra_args: list[str], port: int, tmpdir: Path, name: str) -> ServerHandle:
    log_path = tmpdir / f"server-{name}.log"
    log_file = open(log_path, "w+", encoding="utf-8")
    args = [sys.executable, str(SCRIPT), "serve", *extra_args]
    proc = subprocess.Popen(
        args, stdout=log_file, stderr=log_file, text=True, env=clean_env())
    try:
        wait_health(port, proc)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
        log_file.flush()
        log_file.seek(0)
        raise RuntimeError(f"server failed to start; log:\n{log_file.read()}")
    return ServerHandle(proc, port, log_path, log_file)


def request(port: int, method: str, path: str, obj=None, raw: bytes | None = None,
            headers: dict | None = None, timeout: float = 30.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    body = raw if raw is not None else (json.dumps(obj).encode("utf-8") if obj is not None else None)
    hdrs = dict(headers or {})
    if body is not None and raw is None:
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=body, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read()
    status = resp.status
    resp_headers = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return status, resp_headers, data


def json_request(port: int, method: str, path: str, obj=None, raw: bytes | None = None,
                 headers: dict | None = None, timeout: float = 30.0):
    status, rh, data = request(port, method, path, obj=obj, raw=raw, headers=headers,
                               timeout=timeout)
    parsed = None
    try:
        parsed = json.loads(data.decode("utf-8"))
    except Exception:
        pass
    return status, rh, parsed, data


def assert_error(test: unittest.TestCase, status: int, body: dict, expected_status: int,
                 code: str | None = None):
    test.assertEqual(status, expected_status, body)
    test.assertIsInstance(body, dict)
    test.assertIn("error", body)
    err = body["error"]
    test.assertIsInstance(err, dict)
    for key in ("message", "type", "param", "code"):
        test.assertIn(key, err)
    if code is not None:
        test.assertEqual(err["code"], code, err)


class FirstServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="neutrino-test-")
        cls.tmp = Path(cls.tmpdir.name)
        cls.empty_cfg = cls.tmp / "empty.toml"
        cls.empty_cfg.write_text("", encoding="utf-8")
        cls.port = free_port()
        cls.srv = start_server([
            "--config", str(cls.empty_cfg),
            "--backend", "cpu", "--ctx", "128", "--threads", "4",
            "--host", "127.0.0.1", "--port", str(cls.port),
        ], cls.port, cls.tmp, "first")

    @classmethod
    def tearDownClass(cls):
        code = cls.srv.stop()
        log = cls.srv.log_text()
        cls.tmpdir.cleanup()
        if code not in (0, None):
            raise RuntimeError(f"server exited with {code}\n{log}")

    def _post_chat(self, obj=None, raw=None, timeout=30.0):
        return json_request(self.port, "POST", "/v1/chat/completions", obj=obj, raw=raw,
                            timeout=timeout)

    def test_01_version_and_help(self):
        out = subprocess.check_output([sys.executable, str(SCRIPT), "--version"], text=True)
        self.assertEqual(out.strip(), "neutrino-linux 0.2.0")
        out2 = subprocess.check_output([sys.executable, str(SCRIPT), "serve", "--help"], text=True)
        for flag in ("--api-key", "--queue-timeout", "--warmup", "--max-new-ceiling",
                     "--log-json", "--port", "--config"):
            self.assertIn(flag, out2)
        out3 = subprocess.check_output([sys.executable, str(SCRIPT), "--help"], text=True)
        self.assertIn("{chat,bench,serve}", out3)

    def test_02_health_models_root(self):
        status, rh, body, _ = json_request(self.port, "GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["model"], "neutrino-2")
        self.assertEqual(body["backend"], "cpu")
        self.assertEqual(body["context_window"], 128)
        self.assertEqual(body["version"], "0.2.0")
        self.assertIn("x-request-id", rh)
        self.assertNotIn("access-control-allow-origin", rh)

        status, _, body, _ = json_request(self.port, "GET", "/v1/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")

        status, _, body, _ = json_request(self.port, "GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "list")
        self.assertEqual(body["data"][0]["id"], "neutrino-2")
        self.assertEqual(body["data"][0]["context_window"], 128)

        status, _, body, _ = json_request(self.port, "GET", "/models/neutrino-2")
        self.assertEqual(status, 200)
        self.assertEqual(body["id"], "neutrino-2")

        status, _, body, _ = json_request(self.port, "GET", "/v1/models/other")
        assert_error(self, status, body, 404, "model_not_found")

        status, _, body, _ = json_request(self.port, "GET", "/")
        self.assertEqual(status, 200)
        self.assertEqual(body["model"], "neutrino-2")
        self.assertIn("/v1/chat/completions", body["endpoints"])

        status, _, body, _ = json_request(self.port, "GET", "/no-such-endpoint")
        assert_error(self, status, body, 404, "not_found")

        status, _, body, _ = json_request(self.port, "PUT", "/v1/chat/completions")
        assert_error(self, status, body, 405, "method_not_allowed")

    def test_03_metrics(self):
        status, rh, text = request(self.port, "GET", "/metrics")
        self.assertEqual(status, 200)
        self.assertTrue(rh.get("content-type", "").startswith("text/plain"))
        text = text.decode()
        for needle in ("neutrino_requests_total", "neutrino_errors_total",
                       "neutrino_tokens_prompt_total", "neutrino_tokens_completion_total",
                       "neutrino_tokens_total", "# TYPE neutrino_requests_total counter"):
            self.assertIn(needle, text)

    def test_04_invalid_json(self):
        status, _, body, _ = self._post_chat(raw=b"{not valid json")
        assert_error(self, status, body, 400, "invalid_json")
        status, _, body, _ = self._post_chat(raw=b"[]")
        assert_error(self, status, body, 400, "invalid_json")
        status, _, body, _ = self._post_chat(raw=b"")
        assert_error(self, status, body, 400, "invalid_json")

    def test_05_chat_validation_fast(self):
        cases = [
            ({}, "messages"),
            ({"messages": []}, "messages"),
            ({"messages": "hi"}, "messages"),
            ({"messages": [{"role": "bogus", "content": "hi"}]}, "role"),
            ({"messages": [{"content": "hi"}]}, "role"),
            ({"messages": [{"role": "user", "content": 123}]}, "content"),
            ({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}, "max_tokens"),
            ({"messages": [{"role": "user", "content": "hi"}], "max_tokens": -1}, "max_tokens"),
            ({"messages": [{"role": "user", "content": "hi"}], "max_tokens": "5"}, "max_tokens"),
            ({"messages": [{"role": "user", "content": "hi"}], "max_tokens": True}, "max_tokens"),
            ({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1.5}, "max_tokens"),
            ({"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 0}, "max_tokens"),
            ({"messages": [{"role": "user", "content": "hi"}], "temperature": 2.1}, "temperature"),
            ({"messages": [{"role": "user", "content": "hi"}], "temperature": -0.1}, "temperature"),
            ({"messages": [{"role": "user", "content": "hi"}], "temperature": "0.5"}, "temperature"),
            ({"messages": [{"role": "user", "content": "hi"}], "temperature": True}, "temperature"),
            ({"messages": [{"role": "user", "content": "hi"}], "top_p": 1.1}, "top_p"),
            ({"messages": [{"role": "user", "content": "hi"}], "top_p": -0.1}, "top_p"),
            ({"messages": [{"role": "user", "content": "hi"}], "seed": "abc"}, "seed"),
            ({"messages": [{"role": "user", "content": "hi"}], "stop": 5}, "stop"),
            ({"messages": [{"role": "user", "content": "hi"}], "stop": ["ok", 2]}, "stop"),
            ({"messages": [{"role": "user", "content": "hi"}], "stream": "yes"}, "stream"),
            ({"messages": [{"role": "user", "content": "hi"}], "n": 2}, "n"),
            ({"messages": [{"role": "user", "content": "hi"}], "enable_thinking": "no"}, "enable_thinking"),
            ({"messages": [{"role": "user", "content": "hi"}], "thinking_budget": -1}, "thinking_budget"),
            ({"messages": [{"role": "user", "content": "hi"}], "thinking_budget": "10"}, "thinking_budget"),
            ({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "turbo"}, "reasoning_effort"),
            ({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": 1.5}, "reasoning_effort"),
            ({"messages": [{"role": "user", "content": "hi"}], "reasoning": "high"}, "reasoning"),
            ({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": "x"}, "chat_template_kwargs"),
            ({"messages": [{"role": "user", "content": "hi"}], "model": 7}, "model"),
        ]
        for payload, needle in cases:
            with self.subTest(payload=payload):
                status, _, body, _ = self._post_chat(payload)
                assert_error(self, status, body, 400)
                self.assertIn(needle, body["error"]["message"] + str(body["error"]["param"]))
        status, _, body, _ = self._post_chat({
            "messages": [{"role": "user", "content": "hi"}],
            "stream_options": {"include_usage": "yes"},
        })
        assert_error(self, status, body, 400)

    def test_06_context_overflow_and_tools_validation(self):
        long_msg = " ".join(["hello"] * 300)
        status, _, body, _ = self._post_chat({
            "messages": [{"role": "user", "content": long_msg}],
            "max_tokens": 4,
        })
        assert_error(self, status, body, 400, "context_length_exceeded")

        bad_tool_cases = [
            {"tools": "bad"},
            {"tools": [{"type": "function", "function": {}}]},
            {"tools": [{"type": "web_search", "function": {"name": "x"}}]},
            {"tools": [{"type": "function", "function": {"name": "x"}},
                       {"type": "function", "function": {"name": "x"}}]},
            {"tools": [{"type": "function", "function": {"name": "x", "parameters": "bad"}}]},
            {"tool_choice": "bogus"},
            {"tool_choice": "required"},
            {"tools": [{"type": "function", "function": {"name": "x"}}],
             "tool_choice": {"type": "function", "function": {"name": "missing"}}},
            {"tools": [{"type": "function", "function": {"name": "x"}}],
             "tool_choice": {"type": "function", "function": {}}},
        ]
        for extra in bad_tool_cases:
            payload = {"messages": [{"role": "user", "content": "hi"}], **extra}
            with self.subTest(extra=extra):
                status, _, body, _ = self._post_chat(payload)
                assert_error(self, status, body, 400)

        # Valid tools/tool_choice pass validation, then hit the context check
        # before any model generation happens.
        valid_tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }]
        for choice in ("auto", "required", "none",
                       {"type": "function", "function": {"name": "get_weather"}}):
            with self.subTest(choice=choice):
                status, _, body, _ = self._post_chat({
                    "messages": [{"role": "user", "content": long_msg}],
                    "tools": valid_tools,
                    "tool_choice": choice,
                    "max_tokens": 8,
                })
                assert_error(self, status, body, 400, "context_length_exceeded")

    def test_07_completions_and_responses_validation(self):
        for payload in [
            {},
            {"prompt": 123},
            {"prompt": ["a", "b"]},
            {"prompt": "", "max_tokens": 4},
            {"prompt": "hi", "max_tokens": 0},
            {"prompt": "hi", "max_tokens": "4"},
            {"prompt": "hi", "temperature": 5},
            {"prompt": "hi", "echo": True},
            {"prompt": "hi", "suffix": "x"},
            {"prompt": "hi", "stream": 1},
        ]:
            with self.subTest(payload=payload):
                status, _, body, _ = json_request(
                    self.port, "POST", "/v1/completions", obj=payload)
                assert_error(self, status, body, 400)
        status, _, body, _ = json_request(
            self.port, "POST", "/v1/completions",
            obj={"prompt": " ".join(["hello"] * 300), "max_tokens": 4})
        assert_error(self, status, body, 400, "context_length_exceeded")

        status, _, body, _ = json_request(self.port, "POST", "/v1/responses", obj={})
        assert_error(self, status, body, 400)
        status, _, body, _ = json_request(
            self.port, "POST", "/v1/responses", obj={"input": 123})
        assert_error(self, status, body, 400)
        status, _, body, _ = json_request(
            self.port, "POST", "/v1/responses", obj={"input": "hi", "stream": True})
        assert_error(self, status, body, 501, "not_implemented")
        status, _, body, _ = json_request(
            self.port, "POST", "/v1/responses",
            obj={"input": " ".join(["hello"] * 300), "max_output_tokens": 4})
        assert_error(self, status, body, 400, "context_length_exceeded")

    def test_08_body_too_large(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(32 * 1024 * 1024 + 100))
        conn.endheaders()
        resp = conn.getresponse()
        body = json.loads(resp.read().decode())
        status = resp.status
        conn.close()
        assert_error(self, status, body, 413, "request_too_large")

    def test_09_options_cors(self):
        status, rh, data = request(self.port, "OPTIONS", "/v1/chat/completions")
        self.assertEqual(status, 204)
        self.assertEqual(data, b"")
        self.assertNotIn("access-control-allow-origin", rh)
        self.assertIn("Authorization", rh.get("access-control-allow-headers", ""))

    @unittest.skipIf(SKIP_SLOW, "NEUTRINO_SKIP_SLOW=1")
    def test_50_real_nonstream_generation(self):
        t0 = time.monotonic()
        status, _, body, raw = self._post_chat({
            "model": "neutrino-2",
            "messages": [{"role": "user", "content": "What is 2+2? Answer with the number."}],
            "reasoning_effort": "none",
            "max_tokens": 8,
            "temperature": 0,
        }, timeout=SLOW_TIMEOUT)
        elapsed = time.monotonic() - t0
        self.assertEqual(status, 200, raw)
        self.assertEqual(body["object"], "chat.completion")
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertEqual(choice["message"]["content"].strip(), "4")
        usage = body["usage"]
        self.assertGreater(usage["prompt_tokens"], 20)
        self.assertGreaterEqual(usage["completion_tokens"], 1)
        self.assertEqual(usage["total_tokens"],
                         usage["prompt_tokens"] + usage["completion_tokens"])
        self.assertIn("fermion_stats", body)
        self.assertGreater(elapsed, 0)

        # Token metrics should have advanced.
        status, _, text = request(self.port, "GET", "/metrics")
        self.assertEqual(status, 200)
        metrics = text.decode()
        import re
        m = re.search(r"^neutrino_tokens_total (\d+)$", metrics, re.M)
        self.assertIsNotNone(m)
        self.assertGreater(int(m.group(1)), 0)

    @unittest.skipIf(SKIP_SLOW, "NEUTRINO_SKIP_SLOW=1")
    def test_51_live_sse_streaming(self):
        payload = {
            "model": "neutrino-2",
            "messages": [{"role": "user", "content": "What is 2+2? Answer with the number."}],
            "reasoning_effort": "none",
            "max_tokens": 8,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=SLOW_TIMEOUT)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode(),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertTrue(resp.getheader("Content-Type", "").startswith("text/event-stream"))
        raw_lines = []
        while True:
            line = resp.readline()
            if not line:
                break
            text = line.decode("utf-8").strip()
            if text:
                raw_lines.append(text)
        conn.close()

        self.assertTrue(raw_lines, "no SSE lines received")
        # SSE comments (": keep-alive") are allowed between events.
        self.assertTrue(all(line.startswith("data: ") or line.startswith(": ") for line in raw_lines),
                        raw_lines)
        data = [line[len("data: "):] for line in raw_lines if line.startswith("data: ")]
        self.assertEqual(data[-1], "[DONE]")
        chunks = [json.loads(x) for x in data[:-1]]
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(c.get("object") == "chat.completion.chunk" for c in chunks))

        first = chunks[0]
        self.assertEqual(first["choices"][0]["delta"].get("role"), "assistant")

        finish_idxs = [
            i for i, c in enumerate(chunks)
            if c.get("choices") and c["choices"][0].get("finish_reason") is not None
        ]
        self.assertTrue(finish_idxs, chunks)
        final_i = finish_idxs[-1]
        finish_chunk = chunks[final_i]
        self.assertEqual(finish_chunk["choices"][0]["finish_reason"], "stop")

        content = ""
        tool_calls = []
        for c in chunks[:final_i]:
            if not c.get("choices"):
                continue
            delta = c["choices"][0].get("delta", {})
            content += delta.get("content", "")
            tool_calls.extend(delta.get("tool_calls", []))
        self.assertEqual(content.strip(), "4")
        self.assertEqual(tool_calls, [])

        # include_usage emits a choices:[] usage chunk after the finish chunk.
        usage_chunks = [c for c in chunks[final_i + 1:] if c.get("choices") == []]
        self.assertEqual(len(usage_chunks), 1)
        usage = usage_chunks[0]["usage"]
        self.assertGreater(usage["prompt_tokens"], 20)
        self.assertGreaterEqual(usage["completion_tokens"], 1)
        self.assertEqual(usage["total_tokens"],
                         usage["prompt_tokens"] + usage["completion_tokens"])


class ConfigAuthCorsTests(unittest.TestCase):
    def test_config_auth_cors_warmup_log_json(self):
        with tempfile.TemporaryDirectory(prefix="neutrino-test2-") as td:
            tmp = Path(td)
            port = free_port()
            cfg = tmp / "config.toml"
            cfg.write_text(
                "\n".join([
                    'host = "127.0.0.1"',
                    f"port = {port}",
                    "ctx = 128",
                    "threads = 4",
                    'backend = "cpu"',
                    'effort = "none"',
                    "max_tokens = 16",
                    'api_key = "test-secret"',
                    "queue_timeout = 5",
                    'cors_origin = "https://example.test"',
                    "",
                ]), encoding="utf-8")
            srv = start_server([
                "--config", str(cfg), "--warmup", "--log-json",
                "--max-new-ceiling", "8", "--max-body-bytes", "4096",
            ], port, tmp, "second")
            try:
                # Health is unauthenticated, config host/port were applied.
                status, rh, body, _ = json_request(port, "GET", "/health")
                self.assertEqual(status, 200)
                self.assertEqual(body["context_window"], 128)
                self.assertEqual(body["backend"], "cpu")
                self.assertEqual(rh.get("access-control-allow-origin"), "https://example.test")

                status, _, body, _ = json_request(port, "GET", "/v1/models")
                assert_error(self, status, body, 401, "invalid_api_key")
                status, rh, body, _ = json_request(
                    port, "GET", "/v1/models", headers={"Authorization": "Bearer wrong"})
                assert_error(self, status, body, 401, "invalid_api_key")
                self.assertEqual(rh.get("www-authenticate"), "Bearer")
                status, _, body, _ = json_request(
                    port, "GET", "/v1/models",
                    headers={"Authorization": "Bearer test-secret"})
                self.assertEqual(status, 200)
                self.assertEqual(body["data"][0]["id"], "neutrino-2")
                status, _, body, _ = json_request(
                    port, "GET", "/v1/models", headers={"X-API-Key": "test-secret"})
                self.assertEqual(status, 200)

                # OPTIONS is unauthenticated and honors configured origin.
                status, rh, data = request(port, "OPTIONS", "/v1/chat/completions")
                self.assertEqual(status, 204)
                self.assertEqual(rh.get("access-control-allow-origin"), "https://example.test")

                # Configured max-body-bytes=4096 triggers 413 before JSON parsing.
                big = b'{"messages":[{"role":"user","content":"' + b"x" * 5000 + b'"}]}'
                status, _, body, _ = json_request(
                    port, "POST", "/v1/chat/completions", raw=big,
                    headers={"Authorization": "Bearer test-secret", "Content-Type": "application/json"})
                assert_error(self, status, body, 413, "request_too_large")

                # Auth is checked before JSON body parsing.
                status, _, body, _ = json_request(
                    port, "POST", "/v1/chat/completions", raw=b"{bad json")
                assert_error(self, status, body, 401, "invalid_api_key")
            finally:
                code = srv.stop()
            self.assertEqual(code, 0)
            log = srv.log_text()
            self.assertIn("warmup complete", log)
            json_lines = []
            for line in log.splitlines():
                line = line.strip()
                if line.startswith("{"):
                    try:
                        json_lines.append(json.loads(line))
                    except Exception:
                        pass
            self.assertTrue(any(r.get("event") == "request" and "status" in r
                                for r in json_lines), log)


class FakeEngine:
    max_seq = 128
    backend = "cpu"
    backend_info = "fake"

    def __init__(self):
        import numpy as np  # test-only dependency already in .venv
        self.np = np
        self.seq = []
        self.i = 0

    def set_seq(self, ids):
        self.seq = list(ids)
        self.i = 0

    def reset(self):
        self.i = 0


class FeatureTests(unittest.TestCase):
    """Fast tests against a fake engine (no model weights loaded)."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "tools"))
        import numpy as np
        import neutrino as nv
        cls.nv = nv
        cls.np = np
        cls.tok = nv.NeutrinoTokenizer()
        cls.fake = FakeEngine()

        def step(token, want_logits=True):
            if not want_logits:
                return None
            arr = np.zeros(nv.VOCAB_SIZE, dtype=np.float32)
            nxt = cls.fake.seq[cls.fake.i] if cls.fake.i < len(cls.fake.seq) else 200006
            cls.fake.i += 1
            arr[nxt] = 100.0
            return arr

        cls.fake.step = step
        cls.gen = nv.Generator(cls.fake, cls.tok)
        cls.srv = nv.make_server(
            cls.gen, "127.0.0.1", 0, default_effort="none", default_max_tokens=32,
            queue_timeout=5.0, client_timeout=10.0)
        cls.port = cls.srv.server_address[1]
        import threading
        cls.thread = threading.Thread(target=cls.srv.serve_forever,
                                      kwargs={"poll_interval": 0.05}, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.initiate_shutdown()
        cls.srv.shutdown()
        cls.srv.server_close()

    def _seq(self, text):
        return self.tok.tok.encode(text, add_special_tokens=False).ids + [200010, 200006]

    def test_01_responses_nonstream(self):
        self.fake.set_seq(self._seq("Hello"))
        status, _, body, raw = json_request(
            self.port, "POST", "/v1/responses",
            obj={"input": "hi", "max_output_tokens": 8})
        self.assertEqual(status, 200, raw)
        self.assertEqual(body["object"], "response")
        self.assertEqual(body["output_text"], "Hello")
        self.assertEqual(body["output"][0]["type"], "message")
        self.assertEqual(body["output"][0]["content"][0]["type"], "output_text")
        self.assertEqual(body["output"][0]["content"][0]["text"], "Hello")
        self.assertEqual(body["usage"]["input_tokens"] + body["usage"]["output_tokens"],
                         body["usage"]["total_tokens"])

    def test_02_chat_tool_call_stream(self):
        tool_json = '{"name":"get_weather","args":{"city":"Paris"}}'
        self.fake.set_seq([200049] + self.tok.tok.encode(tool_json, add_special_tokens=False).ids
                          + [200010, 200006])
        payload = {
            "messages": [{"role": "user", "content": "weather in Paris?"}],
            "tools": [{"type": "function", "function": {"name": "get_weather",
                                                        "parameters": {"type": "object"}}}],
            "tool_choice": "auto", "stream": True, "max_tokens": 64, "temperature": 0,
        }
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode(),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        lines = []
        while True:
            line = resp.readline()
            if not line:
                break
            text = line.decode().strip()
            if text:
                lines.append(text)
        conn.close()
        self.assertEqual(resp.status, 200)
        self.assertEqual(lines[-1], "data: [DONE]")
        chunks = [json.loads(x[len("data: "):]) for x in lines[:-1]]
        tool_deltas = []
        finish = None
        for c in chunks:
            if not c.get("choices"):
                continue
            ch = c["choices"][0]
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            d = ch.get("delta", {})
            if d.get("tool_calls"):
                tool_deltas.extend(d["tool_calls"])
        self.assertEqual(finish, "tool_calls")
        self.assertEqual(len(tool_deltas), 1)
        self.assertEqual(tool_deltas[0]["index"], 0)
        self.assertEqual(tool_deltas[0]["function"]["name"], "get_weather")
        self.assertEqual(tool_deltas[0]["function"]["arguments"], '{"city":"Paris"}')
        self.assertTrue(tool_deltas[0]["id"].startswith("call_"))

    def test_03_chat_stop_holdback_stream(self):
        self.fake.set_seq(self._seq("Hello world"))
        payload = {
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["lo w"], "stream": True, "max_tokens": 32, "temperature": 0,
        }
        status, rh, data = request(
            self.port, "POST", "/v1/chat/completions",
            obj=payload, raw=None, timeout=10)
        # request() serializes obj as JSON; response is SSE bytes.
        self.assertEqual(status, 200)
        lines = [ln for ln in data.decode().splitlines() if ln.startswith("data: ")]
        self.assertEqual(lines[-1], "data: [DONE]")
        chunks = [json.loads(x[len("data: "):]) for x in lines[:-1]]
        content = ""
        finish = None
        for c in chunks:
            if not c.get("choices"):
                continue
            ch = c["choices"][0]
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            content += ch.get("delta", {}).get("content", "")
        self.assertEqual(content, "Hel")
        self.assertEqual(finish, "stop")
        self.assertNotIn("lo w", data.decode())

    def test_04_generator_cancel(self):
        nv = self.nv
        fake = FakeEngine()
        seq = self.tok.tok.encode("Hello world", add_special_tokens=False).ids + [200010, 200006]

        def step(token, want_logits=True):
            if not want_logits:
                return None
            arr = self.np.zeros(nv.VOCAB_SIZE, dtype=self.np.float32)
            nxt = fake.seq[fake.i] if fake.i < len(fake.seq) else 200006
            fake.i += 1
            arr[nxt] = 100.0
            return arr

        fake.step = step
        fake.set_seq(seq)
        gen = nv.Generator(fake, self.tok)
        import threading
        cancel = threading.Event()
        it = gen.generate_stream(
            [{"role": "user", "content": "hi"}], reasoning_effort="none",
            enable_thinking=False, max_tokens=32, temperature=0, cancel=cancel)
        first = next(it)
        self.assertEqual(first["type"], "delta")
        cancel.set()
        with self.assertRaises(nv.GenerationCancelled):
            next(it)
        self.assertTrue(gen._lock.acquire(False))
        gen._lock.release()


if __name__ == "__main__":
    unittest.main(verbosity=2)
