#!/usr/bin/env python3
"""Pure-Python frontend tests (tokenizer, template rendering, output parsing)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from neutrino import (  # noqa: E402
    IncrementalParser,
    NeutrinoHandler,
    NeutrinoTokenizer,
    _parse_tool_payload,
    default_thinking_budget,
    parse_generated,
    sample_logits,
)

import numpy as np

tok = NeutrinoTokenizer()
ids, text = tok.encode_messages([{"role": "user", "content": "What is 2+2?"}], reasoning_effort="none")
assert len(ids) > 20
assert text.startswith("<|message_system|><|content_text|>You are Neutrino-2")
assert "<|content_text|>What is 2+2?<|end_message|><|message_model|><|content_text|>" in text
assert ids[-2:] == [200001, 200004]

ids2, text2 = tok.encode_messages([{"role": "user", "content": "hi"}], reasoning_effort="medium")
assert "Thinking effort level: 0.45" in text2 and ids2[-1] == 200010

raw = "<|message_model|><|content_thinking|>2+2=4.<|end_message|><|message_model|><|content_text|>The answer is 4.<|end_message|><|content_model_end_sampling|>"
c, r, tc = parse_generated(raw, "header")
assert c == "The answer is 4." and r == "2+2=4." and tc == []
c, r, tc = parse_generated("4<|end_message|><|content_model_end_sampling|>", "text")
assert c == "4" and r == "" and tc == []
raw_tool = '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>'
c, r, tc = parse_generated(raw_tool, "header")
assert c == "" and len(tc) == 1 and tc[0]["function"]["name"] == "get_weather"
assert tc[0]["function"]["arguments"] == '{"city":"Paris"}'
# Back-to-back tool blocks without a message boundary keep both calls.
raw_two_tools = ('<|message_model|><|content_invoke_tool_json|>{"name":"a","args":{"x":1}}'
                 '<|content_invoke_tool_json|>{"name":"b","args":{"y":2}}<|end_message|>')
c, r, tc = parse_generated(raw_two_tools, "header")
assert c == "" and r == "" and [t["function"]["name"] for t in tc] == ["a", "b"], tc

logits = np.array([0.0, 100.0, 1.0], dtype=np.float32)
assert sample_logits(logits, 0.0, 0.95, np.random.default_rng(0)) == 1
assert default_thinking_budget(4096, "medium", None) == 2048
assert default_thinking_budget(4096, "none", None) == 0
# _parse_tool_payload hardening: reject unnamed dicts, non-finite JSON constants, normalize null args.
assert _parse_tool_payload('{"args":{"x":1}}') is None
assert _parse_tool_payload('{"name":"","args":{}}') is None
assert _parse_tool_payload('{"name":"   ","args":{}}') is None
assert _parse_tool_payload('{"name":123,"args":{}}') is None
assert _parse_tool_payload('{"name":"f","args":{"x":NaN}}') is None
assert _parse_tool_payload('{"name":"f","args":{"x":Infinity}}') is None
tc_null = _parse_tool_payload('{"name":"ping","args":null}')
assert tc_null is not None and tc_null["function"] == {"name": "ping", "arguments": "{}"}, tc_null
tc_null2 = _parse_tool_payload('{"tool":"pong","arguments":null}')
assert tc_null2 is not None and tc_null2["function"] == {"name": "pong", "arguments": "{}"}, tc_null2

# IncrementalParser flushes tool_buf on content_text, content_thinking, and content_model_end_sampling.
for end_tag, expected_mode in (
    ("<|content_text|>", "text"),
    ("<|content_thinking|>", "think"),
    ("<|content_model_end_sampling|>", "tool"),
):
    ip = IncrementalParser("header")
    evs = ip.feed('<|content_invoke_tool_json|>{"name":"t","args":{"k":1}}' + end_tag)
    evs.extend(ip.finish())
    tcs = [v for k, v in evs if k == "tool_call"]
    assert len(tcs) == 1 and tcs[0]["function"]["name"] == "t", (end_tag, evs)
    assert ip.mode == expected_mode, (end_tag, ip.mode)

# _stream_guard sanitizes exceptions, logs traceback to stderr, and shuts down before emitting SSE.
import io as _io
import contextlib as _cl
from types import SimpleNamespace as _SN

_order = []
_sent = []
_errors = []


class _FakeHandler:
    _stream_guard = NeutrinoHandler._stream_guard
    _dispatch = NeutrinoHandler._dispatch
    _respond_or_close = NeutrinoHandler._respond_or_close
    _send_api_error = NeutrinoHandler._send_api_error

    def __init__(self, headers_started: bool = False):
        self._client_gone = False
        self._start_headers_in_route = headers_started
        self._headers_started = False
        self._extra = {}
        self._cancel_event = _SN(set=lambda: None)
        self.headers = {}
        self.path = "/boom"
        self.connection = object()
        self.close_connection = False
        self.server = _SN(
            idle_lock=_cl.nullcontext(),
            idle={},
            shutdown_event=_SN(is_set=lambda: False),
            metrics=_SN(
                record_error=lambda code: _errors.append(code),
                record_cancel=lambda: None,
                observe_request=lambda m, e, s: None,
            ),
        )

    def _safe_request_id(self, _):
        return "req-test"

    def _route(self, _):
        if self._start_headers_in_route:
            self._headers_started = True
        raise RuntimeError("boom-dispatch")

    def _send_json(self, obj, code=200, headers=None):
        self._status = code
        self._headers_started = True

    def _log_request(self, method, status):
        self._last_log = (method, status)

    def _shutdown_if_failed(self):
        _order.append("shutdown")

    def _sse_send(self, obj):
        _order.append("sse_send")
        _sent.append(obj)
        return True

    def _sse_done(self):
        _order.append("sse_done")
        return True


def _boom():
    raise RuntimeError("secret-internal-path:/root/key")


_stderr = _io.StringIO()
with _cl.redirect_stderr(_stderr):
    _FakeHandler()._stream_guard(_boom)
assert "secret-internal-path" in _stderr.getvalue(), "traceback missing from stderr"
assert _order == ["shutdown", "sse_send", "sse_done"], _order
assert _errors == ["generation_failed"], _errors
assert _sent == [{"error": {
    "message": "generation failed", "type": "server_error",
    "param": None, "code": "generation_failed",
}}], _sent

# _dispatch records internal_error exactly once both before and after _headers_started.
for _started in (False, True):
    _errors.clear()
    _order.clear()
    _h = _FakeHandler(headers_started=_started)
    with _cl.redirect_stderr(_io.StringIO()):
        _h._dispatch("GET")
    assert _errors == ["internal_error"], (_started, _errors)
    assert _order == ["shutdown", "shutdown"], (_started, _order)
    if _started:
        assert _h.close_connection is True
    else:
        assert _h._status == 500

print("frontend tests passed")
