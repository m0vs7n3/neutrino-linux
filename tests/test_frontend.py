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


# ---------------------------------------------------------------------------
# /v1/responses streaming (fake engine, offline)
# ---------------------------------------------------------------------------
import http.client as _http  # noqa: E402
import json as _json  # noqa: E402
import socket as _socket  # noqa: E402
import threading as _threading  # noqa: E402
import time as _time  # noqa: E402

sys.path.insert(0, str(ROOT / "tests"))
import neutrino as _nv  # noqa: E402
from test_support import (  # noqa: E402
    CONTENT_TEXT, END_MESSAGE, EOS, THINKING, TOOL_JSON, Conn, FakeEngine, build_request,
    fake_server, http_request, json_request, responses_sse_events, text_seq, tok_ids,
)


def _resp_stream(port, payload, timeout=10.0):
    status, rh, raw = http_request(port, "POST", "/v1/responses", obj=payload, timeout=timeout)
    assert status == 200, (status, raw[:400])
    assert rh.get("content-type", "").startswith("text/event-stream"), rh
    assert b"data: [DONE]" not in raw, raw[:400]
    return raw, responses_sse_events(raw)


def _check_common(events, *, status="completed"):
    assert len(events) >= 2
    assert [e["sequence_number"] for e in events] == list(range(len(events))), events
    assert events[0]["type"] == "response.created"
    assert events[1]["type"] == "response.in_progress"
    rid = events[0]["response"]["id"]
    assert rid.startswith("resp_")
    assert events[1]["response"]["id"] == rid
    assert events[0]["response"]["status"] == "in_progress"
    assert events[0]["response"]["output"] == []
    assert events[0]["response"]["object"] == "response"
    assert events[-1]["type"] == ("response.completed" if status == "completed"
                                  else "response.incomplete")
    final = events[-1]["response"]
    assert final["id"] == rid and final["status"] == status
    assert final["object"] == "response" and final["error"] is None
    return rid, final


# validation accepts stream and preserves sampling/limit fields
_rs = _nv.validate_responses_request({
    "input": [{"role": "user", "content": "hi"}],
    "instructions": "Be brief.",
    "stream": True,
    "max_output_tokens": 9,
    "temperature": 0.25,
    "top_p": 0.75,
    "stop": ["STOP"],
    "reasoning": {"effort": "low"},
})
assert _rs["stream"] is True and _rs["max_tokens"] == 9
assert _rs["temperature"] == 0.25 and _rs["top_p"] == 0.75
assert _rs["stop"] == ["STOP"] and _rs["instructions"] == "Be brief."
assert _nv.validate_responses_request({"input": "x"})["stream"] is False

# text streaming: event order, ids/indices, sequence numbers, usage, nonstream shape
with fake_server(max_seq=512, default_effort="none", default_max_tokens=32) as (srv, fake):
    port = srv.server_address[1]
    fake.set_seq(text_seq(tok, "Hello world"))
    raw, events = _resp_stream(port, {
        "input": "hi", "instructions": "Be kind.", "stream": True,
        "max_output_tokens": 16, "temperature": 0,
    })
    assert b"event: response.created\n" in raw and b"event: response.completed\n" in raw
    assert b"data: [DONE]" not in raw
    rid, final = _check_common(events)
    assert events[0]["response"]["instructions"] == "Be kind."
    types = [e["type"] for e in events]
    for needed in ("response.output_item.added", "response.content_part.added",
                   "response.output_text.delta", "response.output_text.done",
                   "response.content_part.done", "response.output_item.done",
                   "response.completed"):
        assert needed in types, (needed, types)
    added = next(e for e in events if e["type"] == "response.output_item.added")
    assert added["output_index"] == 0
    assert added["item"]["id"].startswith("msg_") and added["item"]["type"] == "message"
    assert added["item"]["status"] == "in_progress" and added["item"]["role"] == "assistant"
    item_id = added["item"]["id"]
    part_added = next(e for e in events if e["type"] == "response.content_part.added")
    assert part_added["item_id"] == item_id and part_added["output_index"] == 0
    assert part_added["content_index"] == 0
    assert part_added["part"] == {"type": "output_text", "text": "", "annotations": []}
    deltas = [e for e in events if e["type"] == "response.output_text.delta"]
    assert deltas and "".join(e["delta"] for e in deltas) == "Hello world"
    assert all(e["item_id"] == item_id and e["output_index"] == 0 and e["content_index"] == 0
               for e in deltas)
    done = next(e for e in events if e["type"] == "response.output_text.done")
    assert done["item_id"] == item_id and done["text"] == "Hello world"
    part_done = next(e for e in events if e["type"] == "response.content_part.done")
    assert part_done["item_id"] == item_id
    assert part_done["part"]["text"] == "Hello world"
    item_done = next(e for e in events if e["type"] == "response.output_item.done")
    assert item_done["output_index"] == 0 and item_done["item"]["id"] == item_id
    assert item_done["item"]["status"] == "completed"
    assert item_done["item"]["content"][0]["text"] == "Hello world"
    # completed response matches non-stream shape and carries usage
    assert final["output_text"] == "Hello world"
    assert [o["type"] for o in final["output"]] == ["message"]
    assert final["output"][0]["id"] == item_id
    assert final["output"][0]["content"][0]["text"] == "Hello world"
    usage = final["usage"]
    assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]
    assert usage["input_tokens"] > 0 and usage["output_tokens"] >= 1
    assert usage["input_tokens_details"]["cached_tokens"] == 0
    assert usage["output_tokens_details"]["reasoning_tokens"] == 0
    assert final["fermion_stats"]["completion_tokens"] == usage["output_tokens"]
    # nonstream response shape unchanged
    fake.set_seq(text_seq(tok, "Hello world"))
    st, _, body, rb = json_request(port, "POST", "/v1/responses", obj={
        "input": "hi", "instructions": "Be kind.", "max_output_tokens": 16, "temperature": 0,
    })
    assert st == 200, (st, rb)
    expected_keys = {
        "id", "object", "created_at", "status", "error", "incomplete_details",
        "instructions", "model", "output", "output_text", "parallel_tool_calls",
        "tool_choice", "tools", "max_output_tokens", "previous_response_id", "store",
        "truncation", "metadata", "reasoning", "text", "temperature", "top_p",
        "user", "usage", "fermion_stats",
    }
    assert expected_keys <= set(body) and body["id"].startswith("resp_")
    assert body["output_text"] == "Hello world" and body["status"] == "completed"
    assert body["output"][0]["content"][0]["text"] == "Hello world"
    assert body["usage"]["input_tokens_details"]["cache_write_tokens"] == 0

# reasoning/thinking path: reasoning summary events then message at next output index
with fake_server(max_seq=512, default_effort="none", default_max_tokens=32) as (srv, fake):
    port = srv.server_address[1]
    fake.set_seq([THINKING] + tok_ids(tok, "plan") + [END_MESSAGE, CONTENT_TEXT]
                 + tok_ids(tok, "Hello") + [EOS])
    _, events = _resp_stream(port, {
        "input": "hi", "stream": True, "max_output_tokens": 32,
        "temperature": 0, "reasoning_effort": "low",
    })
    _, final = _check_common(events)
    types = [e["type"] for e in events]
    for needed in ("response.reasoning_summary_part.added",
                   "response.reasoning_summary_text.delta",
                   "response.reasoning_summary_text.done",
                   "response.reasoning_summary_part.done"):
        assert needed in types, (needed, types)
    r_added = next(e for e in events if e["type"] == "response.output_item.added"
                   and e["item"]["type"] == "reasoning")
    assert r_added["output_index"] == 0 and r_added["item"]["id"].startswith("rs_")
    r_id = r_added["item"]["id"]
    r_deltas = [e for e in events if e["type"] == "response.reasoning_summary_text.delta"]
    assert "".join(e["delta"] for e in r_deltas) == "plan"
    assert all(e["item_id"] == r_id and e["output_index"] == 0 and e["summary_index"] == 0
               for e in r_deltas)
    r_done = next(e for e in events if e["type"] == "response.reasoning_summary_text.done")
    assert r_done["item_id"] == r_id and r_done["text"] == "plan"
    m_added = next(e for e in events if e["type"] == "response.output_item.added"
                   and e["item"]["type"] == "message")
    assert m_added["output_index"] == 1
    assert final["output_text"] == "Hello"
    assert [o["type"] for o in final["output"]] == ["reasoning", "message"]
    assert final["output"][0]["id"] == r_id
    assert final["output"][0]["summary"][0]["text"] == "plan"
    assert final["reasoning_content"] == "plan"

# tool call path: function_call item lifecycle matches non-stream output shape
with fake_server(max_seq=512, default_effort="none", default_max_tokens=32) as (srv, fake):
    port = srv.server_address[1]
    tool_json = '{"name":"get_weather","args":{"city":"Paris"}}'
    fake.set_seq([TOOL_JSON] + tok_ids(tok, tool_json) + [END_MESSAGE, EOS])
    _, events = _resp_stream(port, {
        "input": "weather?", "stream": True, "max_output_tokens": 64, "temperature": 0,
        "tools": [{"type": "function", "name": "get_weather",
                   "parameters": {"type": "object"}}],
        "tool_choice": "auto",
    })
    _, final = _check_common(events)
    added = next(e for e in events if e["type"] == "response.output_item.added")
    assert added["output_index"] == 0 and added["item"]["type"] == "function_call"
    assert added["item"]["status"] == "in_progress" and added["item"]["arguments"] == ""
    assert added["item"]["name"] == "get_weather"
    assert added["item"]["call_id"].startswith("call_")
    fc_id = added["item"]["id"]
    assert fc_id.startswith("fc_")
    adelta = next(e for e in events if e["type"] == "response.function_call_arguments.delta")
    assert adelta["item_id"] == fc_id and adelta["output_index"] == 0
    assert adelta["delta"] == '{"city":"Paris"}'
    adone = next(e for e in events if e["type"] == "response.function_call_arguments.done")
    assert adone["item_id"] == fc_id and adone["arguments"] == '{"city":"Paris"}'
    item_done = next(e for e in events if e["type"] == "response.output_item.done")
    assert item_done["item"]["id"] == fc_id and item_done["item"]["status"] == "completed"
    assert item_done["item"]["type"] == "function_call"
    assert final["output_text"] == ""
    assert [o["type"] for o in final["output"]] == ["function_call"]
    fc = final["output"][0]
    assert fc["id"] == fc_id and fc["name"] == "get_weather"
    assert fc["arguments"] == '{"city":"Paris"}' and fc["call_id"] == added["item"]["call_id"]

# max_output_tokens truncation -> response.incomplete; stop holdback respected
with fake_server(max_seq=512, default_effort="none", default_max_tokens=32) as (srv, fake):
    port = srv.server_address[1]
    fake.set_seq(text_seq(tok, "Hello world"))
    _, events = _resp_stream(port, {
        "input": "hi", "stream": True, "max_output_tokens": 1, "temperature": 0,
    })
    _, final = _check_common(events, status="incomplete")
    assert final["incomplete_details"] == {"reason": "max_output_tokens"}
    assert final["usage"]["output_tokens"] == 1
    assert "Hello world" != final["output_text"]
    fake.set_seq(text_seq(tok, "Hello world"))
    raw, events = _resp_stream(port, {
        "input": "hi", "stream": True, "max_output_tokens": 16, "temperature": 0,
        "stop": ["lo w"],
    })
    _, final = _check_common(events)
    deltas = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
    assert deltas == "Hel" and final["output_text"] == "Hel"
    assert "lo w" not in raw.decode("utf-8", "replace")

# prompt cache reused across a nonstream turn followed by a streaming turn
with fake_server(max_seq=4096, default_effort="none", default_max_tokens=32) as (srv, fake):
    port = srv.server_address[1]
    msgs1 = [{"role": "system", "content": "You are Neutrino-2. " + "Be exact. " * 30},
             {"role": "user", "content": "First question?"}]
    fake.set_seq(text_seq(tok, "First answer."))
    st1, _, b1, raw1 = json_request(port, "POST", "/v1/responses", obj={
        "messages": msgs1, "reasoning_effort": "none", "max_output_tokens": 24,
        "temperature": 0,
    })
    assert st1 == 200 and b1["usage"]["input_tokens_details"]["cached_tokens"] == 0, raw1[:200]
    msgs2 = msgs1 + [{"role": "assistant", "content": "First answer."},
                     {"role": "user", "content": "Second question?"}]
    resets_before = fake.reset_count
    fake.set_seq(text_seq(tok, "Second answer."))
    _, events = _resp_stream(port, {
        "messages": msgs2, "stream": True, "reasoning_effort": "none",
        "max_output_tokens": 24, "temperature": 0,
    })
    _, final = _check_common(events)
    assert final["usage"]["input_tokens_details"]["cached_tokens"] > 0
    assert fake.reset_count == resets_before
    assert final["fermion_stats"]["cache_source"] == "previous_turn"
    assert final["fermion_stats"]["prefill_new_tokens"] == (
        final["usage"]["input_tokens"] - final["usage"]["input_tokens_details"]["cached_tokens"])

# disconnect mid-stream cancels generation, releases slot, and next request succeeds
with fake_server(max_seq=512, default_effort="none", default_max_tokens=256,
                 queue_timeout=5.0, client_timeout=5.0) as (srv, fake):
    port = srv.server_address[1]
    fake.set_seq([tok_ids(tok, "a")[0]] * 400 + [EOS])
    fake.hook = lambda eng, token: _time.sleep(0.01)
    body = _json.dumps({"input": "stream forever", "stream": True,
                        "max_output_tokens": 256, "temperature": 0}).encode()
    raw_req = (b"POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\n"
               b"Content-Type: application/json\r\n"
               + f"Content-Length: {len(body)}\r\n".encode()
               + b"Connection: close\r\n\r\n" + body)
    sock = _socket.create_connection(("127.0.0.1", port), timeout=5)
    sock.sendall(raw_req)
    got = b""
    deadline = _time.monotonic() + 3
    while b"event: response.created" not in got and _time.monotonic() < deadline:
        try:
            chunk = sock.recv(4096)
        except _socket.timeout:
            break
        if not chunk:
            break
        got += chunk
    sock.close()
    assert b"event: response.created" in got, got[:200]
    deadline = _time.monotonic() + 5
    while _time.monotonic() < deadline:
        with srv.active_lock:
            active = srv.active_generations
        if active == 0 and srv.metrics.cancelled >= 1:
            break
        _time.sleep(0.05)
    with srv.active_lock:
        active = srv.active_generations
    assert srv.metrics.cancelled >= 1 and active == 0, (srv.metrics.cancelled, active)
    # reconnect works after cleanup
    fake.hook = None
    fake.set_seq(text_seq(tok, "ok"))
    _, events = _resp_stream(port, {"input": "again", "stream": True,
                                    "max_output_tokens": 8, "temperature": 0})
    _, final = _check_common(events)
    assert final["output_text"] == "ok"
    with srv.active_lock:
        assert srv.active_generations == 0

# single-slot queue: a second streaming request gets a 429 while the first runs
with fake_server(max_seq=512, default_effort="none", default_max_tokens=16,
                 queue_timeout=0.2, client_timeout=5.0) as (srv, fake):
    port = srv.server_address[1]
    fake.set_seq(text_seq(tok, "first"))
    entered = _threading.Event()
    release = _threading.Event()

    def _block(eng, token):
        if not entered.is_set():
            entered.set()
            release.wait(5.0)

    fake.hook = _block
    holder = {}

    def _first():
        try:
            holder["res"] = http_request(port, "POST", "/v1/responses", obj={
                "input": "first", "stream": True, "max_output_tokens": 8, "temperature": 0,
            }, timeout=10)
        except Exception as e:  # noqa: BLE001
            holder["err"] = f"{type(e).__name__}: {e}"

    t = _threading.Thread(target=_first)
    t.start()
    try:
        assert entered.wait(timeout=3.0)
        st, rh, body, _ = json_request(port, "POST", "/v1/responses", obj={
            "input": "second", "stream": True, "max_output_tokens": 8, "temperature": 0,
        })
        assert st == 429 and rh.get("retry-after") == "1", (st, rh, body)
        assert body["error"]["code"] == "queue_timeout", body
    finally:
        release.set()
        t.join(timeout=10)
    assert "res" in holder, holder
    st, rh, raw = holder["res"]
    assert st == 200 and b"event: response.completed" in raw

# engine error mid-stream becomes a sanitized SSE error event without [DONE]
with fake_server(max_seq=512, default_effort="none", default_max_tokens=32) as (srv, fake):
    port = srv.server_address[1]
    leak_value = "INTERNAL_PATH_/root/key"
    fake.set_seq(text_seq(tok, "ok"))

    def _explode(eng, token):
        raise RuntimeError(f"Vulkan device lost {leak_value}")

    fake.hook = _explode
    st, rh, raw = http_request(port, "POST", "/v1/responses", obj={
        "input": "hi", "stream": True, "max_output_tokens": 8, "temperature": 0,
    })
    assert st == 200 and rh.get("content-type", "").startswith("text/event-stream")
    text = raw.decode("utf-8", "replace")
    assert leak_value not in text and "Traceback" not in text
    assert "data: [DONE]" not in text
    events = responses_sse_events(raw)
    assert events[-1]["type"] == "error"
    err = events[-1]
    assert err["code"] == "generation_failed" and err["message"] == "generation failed"
    assert err["param"] is None and err["error"]["type"] == "server_error"
    assert err["error"]["code"] == "generation_failed"
    assert srv.gen.failed and srv.shutdown_event.is_set()

# ---------------------------------------------------------------------------
# Security hardening: prompt budget, validation concurrency, queued disconnect,
# half-close readers, and terminal cancellation events (fake engine, offline)
# ---------------------------------------------------------------------------
def _rss_kib():
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        return 0
    return 0


def _start_held_chat(port, content):
    holder = {}

    def run():
        try:
            holder["res"] = json_request(port, "POST", "/v1/chat/completions", obj={
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 4, "temperature": 0,
            }, timeout=10)
        except Exception as e:  # noqa: BLE001
            holder["err"] = f"{type(e).__name__}: {e}"

    t = _threading.Thread(target=run)
    t.start()
    return t, holder


# prompt-size budget rejects oversized input before Jinja/tokenization and no gate touch
with fake_server(tok=tok, max_seq=256, default_effort="none", default_max_tokens=8,
                 queue_timeout=5.0, client_timeout=5.0) as (srv, fake):
    port = srv.server_address[1]
    _orig_encode = tok.encode_messages
    _enc_calls = {"n": 0}

    def _counted_encode(*a, **kw):
        _enc_calls["n"] += 1
        return _orig_encode(*a, **kw)

    tok.encode_messages = _counted_encode
    try:
        big = "A" * (srv.max_prompt_chars() + 100)
        st, _, body, raw = json_request(port, "POST", "/v1/chat/completions", obj={
            "messages": [{"role": "user", "content": big}], "max_tokens": 4, "temperature": 0,
        })
        assert st == 400 and body["error"]["code"] == "context_length_exceeded", (st, raw[:300])
        st, _, body, raw = json_request(port, "POST", "/v1/completions", obj={
            "prompt": big, "max_tokens": 4, "temperature": 0,
        })
        assert st == 400 and body["error"]["code"] == "context_length_exceeded", (st, raw[:300])
        assert _enc_calls["n"] == 0 and fake.step_count == 0, (_enc_calls, fake.step_count)
        with srv.active_lock:
            assert srv.active_generations == 0
        fake.set_seq(text_seq(tok, "ok"))
        st, _, body, raw = json_request(port, "POST", "/v1/chat/completions", obj={
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "temperature": 0,
        })
        assert st == 200 and body["choices"][0]["message"]["content"] == "ok", (st, raw[:300])
        assert _enc_calls["n"] == 1
    finally:
        del tok.encode_messages

# concurrent validation is capped by MAX_VALIDATION_THREADS; no gate bypass
with fake_server(tok=tok, max_seq=2048, default_effort="none", default_max_tokens=4,
                 queue_timeout=10.0, client_timeout=5.0, max_request_threads=8) as (srv, fake):
    port = srv.server_address[1]
    _orig_encode = tok.encode_messages
    _lock = _threading.Lock()
    _state = {"active": 0, "max": 0, "calls": 0}

    def _slow_encode(*a, **kw):
        with _lock:
            _state["active"] += 1
            _state["calls"] += 1
            _state["max"] = max(_state["max"], _state["active"])
        _time.sleep(0.12)
        try:
            return _orig_encode(*a, **kw)
        finally:
            with _lock:
                _state["active"] -= 1

    tok.encode_messages = _slow_encode
    try:
        fake.set_seq(text_seq(tok, "ok"))
        _results = []
        _errors = []
        _bar = _threading.Barrier(8)

        def _worker(i):
            try:
                _bar.wait(timeout=5)
                st, _, body, _ = json_request(port, "POST", "/v1/chat/completions", obj={
                    "messages": [{"role": "user", "content": f"request {i}"}],
                    "max_tokens": 4, "temperature": 0,
                }, timeout=10)
                _results.append(st)
            except Exception as e:  # noqa: BLE001
                _errors.append(f"{type(e).__name__}: {e}")

        _threads = [_threading.Thread(target=_worker, args=(i,)) for i in range(8)]
        for _t in _threads:
            _t.start()
        for _t in _threads:
            _t.join(timeout=15)
        assert not _errors and _results == [200] * 8, (_errors, _results)
        assert _state["calls"] == 8 and 1 <= _state["max"] <= _nv.MAX_VALIDATION_THREADS, _state
        with srv.active_lock:
            assert srv.active_generations == 0
    finally:
        del tok.encode_messages

# oversized bodies rejected without queueing/tokenizing; RSS stays bounded under concurrency
with fake_server(tok=tok, max_seq=512, default_effort="none", default_max_tokens=8,
                 queue_timeout=10.0, client_timeout=5.0, max_request_threads=8) as (srv, fake):
    port = srv.server_address[1]
    _orig_encode = tok.encode_messages
    _enc_calls = {"n": 0}

    def _counted_encode2(*a, **kw):
        _enc_calls["n"] += 1
        return _orig_encode(*a, **kw)

    tok.encode_messages = _counted_encode2
    try:
        fake.set_seq(text_seq(tok, "ok"))
        _entered = _threading.Event()
        _release = _threading.Event()
        def _block(eng, token):
            if not _entered.is_set():
                _entered.set()
                _release.wait(10.0)

        fake.hook = _block
        _t, _first = _start_held_chat(port, "hold")
        try:
            assert _entered.wait(timeout=3.0)
            _big = _json.dumps({
                "messages": [{"role": "user", "content": "x" * (4 * 1024 * 1024)}],
                "max_tokens": 4, "temperature": 0,
            }).encode()
            _base_rss = _rss_kib()
            _peak = [_base_rss]
            _stop = _threading.Event()

            def _sample():
                while not _stop.is_set():
                    r = _rss_kib()
                    if r > _peak[0]:
                        _peak[0] = r
                    _time.sleep(0.01)

            _sampler = _threading.Thread(target=_sample, daemon=True)
            _sampler.start()
            _bar2 = _threading.Barrier(6)
            _big_res = []

            def _huge_worker():
                _bar2.wait(timeout=5)
                st, _, data = http_request(port, "POST", "/v1/chat/completions", raw=_big,
                                           headers={"Content-Type": "application/json"}, timeout=15)
                try:
                    code = _json.loads(data.decode())["error"]["code"]
                except Exception:
                    code = None
                _big_res.append((st, code))

            _threads = [_threading.Thread(target=_huge_worker) for _ in range(6)]
            for _t2 in _threads:
                _t2.start()
            for _t2 in _threads:
                _t2.join(timeout=20)
            _stop.set()
            _sampler.join(timeout=2)
            assert _big_res == [(400, "context_length_exceeded")] * 6, _big_res
            assert _enc_calls["n"] == 1, _enc_calls
            with srv.active_lock:
                assert srv.active_generations == 1
            if _base_rss and _peak[0]:
                assert _peak[0] - _base_rss < 256 * 1024, (_base_rss, _peak[0])
        finally:
            _release.set()
            _t.join(timeout=10)
        assert _first.get("res", (None,))[0] == 200, _first
    finally:
        del tok.encode_messages

# queued disconnect frees its handler slot promptly and never acquires generation gate
with fake_server(tok=tok, max_seq=512, default_effort="none", default_max_tokens=16,
                 queue_timeout=30.0, client_timeout=5.0, max_request_threads=2) as (srv, fake):
    port = srv.server_address[1]
    fake.set_seq(text_seq(tok, "first"))
    _entered = _threading.Event()
    _release = _threading.Event()
    def _block(eng, token):
        if not _entered.is_set():
            _entered.set()
            _release.wait(10.0)

    fake.hook = _block
    _t, _first = _start_held_chat(port, "first")
    try:
        assert _entered.wait(timeout=3.0)
        _body = _json.dumps({
            "messages": [{"role": "user", "content": "queued"}],
            "max_tokens": 4, "temperature": 0,
        }).encode()
        _c = Conn(port, 5)
        _c.send(build_request("POST", "/v1/chat/completions", _body,
                              headers=[("Content-Type", "application/json")]))
        _saw503 = False
        _deadline = _time.monotonic() + 3.0
        while _time.monotonic() < _deadline:
            _st, _, _, _ = json_request(port, "GET", "/health", timeout=2)
            if _st == 503:
                _saw503 = True
                break
            _time.sleep(0.02)
        assert _saw503, "queued request did not occupy the second handler slot"
        _t0 = _time.monotonic()
        _c.close()
        _freed = False
        _deadline = _time.monotonic() + 3.0
        while _time.monotonic() < _deadline:
            _st, _, _, _ = json_request(port, "GET", "/health", timeout=2)
            if _st == 200:
                _freed = True
                break
            _time.sleep(0.05)
        assert _freed and _time.monotonic() - _t0 < 3.0, "queued disconnect did not free slot promptly"
        with srv.active_lock:
            assert srv.active_generations == 1
    finally:
        _release.set()
        _t.join(timeout=10)
    assert _first.get("res", (None,))[0] == 200, _first

# active streaming half-close reader still receives the full response and is not cancelled
with fake_server(tok=tok, max_seq=512, default_effort="none", default_max_tokens=32,
                 queue_timeout=5.0, client_timeout=5.0) as (srv, fake):
    port = srv.server_address[1]
    fake.set_seq(text_seq(tok, "Hello"))
    _body = _json.dumps({
        "input": "hi", "stream": True, "max_output_tokens": 8, "temperature": 0,
    }).encode()
    _s = _socket.create_connection(("127.0.0.1", port), timeout=5)
    _s.settimeout(5)
    _s.sendall(b"POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\n"
               b"Content-Type: application/json\r\nContent-Length: "
               + str(len(_body)).encode() + b"\r\nConnection: close\r\n\r\n" + _body)
    _s.shutdown(_socket.SHUT_WR)
    _data = b""
    while True:
        try:
            _chunk = _s.recv(65536)
        except _socket.timeout:
            break
        if not _chunk:
            break
        _data += _chunk
    _s.close()
    assert _data.startswith(b"HTTP/1.1 200"), _data[:200]
    _head, _, _payload = _data.partition(b"\r\n\r\n")
    _events = responses_sse_events(_payload)
    assert _events[-1]["type"] == "response.completed", _events[-1]
    assert _events[-1]["response"]["output_text"] == "Hello", _events[-1]
    assert srv.metrics.cancelled == 0, srv.metrics.cancelled

# queued half-close reader is not misclassified as disconnected
with fake_server(tok=tok, max_seq=512, default_effort="none", default_max_tokens=4,
                 queue_timeout=10.0, client_timeout=5.0, max_request_threads=2) as (srv, fake):
    port = srv.server_address[1]
    fake.set_seq(text_seq(tok, "first"))
    _entered = _threading.Event()
    _release = _threading.Event()

    def _block(eng, token):
        if not _entered.is_set():
            _entered.set()
            _release.wait(10.0)

    fake.hook = _block
    _t, _first = _start_held_chat(port, "first")
    _conn = None
    try:
        assert _entered.wait(timeout=3.0)
        _body = _json.dumps({
            "messages": [{"role": "user", "content": "second"}],
            "max_tokens": 4, "temperature": 0,
        }).encode()
        _conn = _http.HTTPConnection("127.0.0.1", port, timeout=10)
        _conn.request("POST", "/v1/chat/completions", body=_body,
                      headers={"Content-Type": "application/json"})
        _conn.sock.shutdown(_socket.SHUT_WR)
        _time.sleep(0.5)
        _st, _, _, _ = json_request(port, "GET", "/health", timeout=2)
        assert _st == 503, f"half-closed queued request was cancelled or not occupying slot ({_st})"
    finally:
        _release.set()
        _t.join(timeout=10)
    try:
        _resp = _conn.getresponse()
        _data = _resp.read()
        assert _resp.status == 200, (_resp.status, _data[:300])
        assert _json.loads(_data.decode())["choices"][0]["message"]["content"] == "first"
    finally:
        if _conn is not None:
            _conn.close()
    assert _first.get("res", (None,))[0] == 200, _first

# genuine active cancellation (server shutdown) emits a terminal SSE error event
for _ep, _obj, _is_resp in (
    ("/v1/chat/completions",
     {"messages": [{"role": "user", "content": "stream"}], "stream": True,
      "max_tokens": 128, "temperature": 0}, False),
    ("/v1/responses",
     {"input": "stream", "stream": True, "max_output_tokens": 128, "temperature": 0}, True),
):
    with fake_server(tok=tok, max_seq=512, default_effort="none", default_max_tokens=128,
                     queue_timeout=5.0, client_timeout=5.0) as (srv, fake):
        port = srv.server_address[1]
        fake.set_seq([tok_ids(tok, "a")[0]] * 200 + [EOS])
        _entered = _threading.Event()

        def _slow(eng, token):
            _entered.set()
            _time.sleep(0.02)

        fake.hook = _slow
        _holder = {}

        def _do_req():
            try:
                _holder["res"] = http_request(port, "POST", _ep, obj=_obj, timeout=10)
            except Exception as e:  # noqa: BLE001
                _holder["err"] = f"{type(e).__name__}: {e}"

        _t = _threading.Thread(target=_do_req)
        _t.start()
        assert _entered.wait(timeout=3.0)
        srv.initiate_shutdown()
        _t.join(timeout=10)
        assert "res" in _holder, _holder
        _st, _rh, _raw = _holder["res"]
        assert _st == 200, (_st, _raw[:200])
        if _is_resp:
            _ev = responses_sse_events(_raw)
            assert _ev[-1]["type"] == "error" and _ev[-1]["code"] == "cancelled", _ev[-1]
        else:
            assert b'"code":"cancelled"' in _raw and _raw.rstrip().endswith(b"data: [DONE]"), _raw[-300:]
        assert srv.metrics.cancelled >= 1

print("frontend tests passed")
