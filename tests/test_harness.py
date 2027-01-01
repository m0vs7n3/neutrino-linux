#!/usr/bin/env python3
"""Self-contained offline swarm test harness for neutrino-linux.

Fast mode (default) never loads real model weights and never touches the GPU:
  * runs the existing C++/Python unit suites as subprocesses
  * imports tools/neutrino.py for pure-Python adversarial tests
    (validation, parser/decoder, stop filter, sampler, template, config, CLI)
  * boots the real HTTP server in-process against a tiny fake engine to cover
    auth, CORS, 413, validation envelopes, SSE ordering, metrics, queue
    timeout (429), cancellation, concurrency and all three API surfaces
  * reports portability findings (hardcoded home paths) without failing on
    pre-existing issues

Real-model / heavy suites are opt-in:
  --gpu           run ./build/test_graph <weights> and ./build/bench_graph
  --server-full   run tests/test_server.py with real weights
  --needle        run scripts/needle_test.py
  --full          all of the above

Default JSON report: build/test-report.json (override with --json PATH).
Exit status is nonzero if any requested/required suite fails.
"""
from __future__ import annotations

import argparse
import contextlib
import http.client
import importlib.util
import io
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
TESTS = ROOT / "tests"
SCRIPTS = ROOT / "scripts"
REPORT_DEFAULT = ROOT / "build" / "test-report.json"


def _reexec_with_venv_if_needed() -> None:
    """If the current interpreter lacks third-party deps, use the repo venv."""
    needed = ("numpy", "tokenizers", "jinja2")
    if all(importlib.util.find_spec(m) is not None for m in needed):
        return
    venv_py = ROOT / ".venv" / "bin" / "python"
    if venv_py.exists():
        try:
            same = Path(sys.executable).resolve() == venv_py.resolve()
        except OSError:
            same = False
        if not same:
            os.execv(str(venv_py), [str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]])


_reexec_with_venv_if_needed()

if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import numpy as np  # noqa: E402
import neutrino as nv  # noqa: E402
from test_support import (  # noqa: E402
    CONTENT_TEXT, END_MESSAGE, EOS, THINKING, TOOL_JSON, FakeEngine, chat_sse_summary,
    clean_env, http_request, is_error_envelope, json_request, patched_env,
    sse_json_chunks, sse_payloads, text_seq, tok_ids, fake_server,
)

PY = sys.executable
WEIGHTS = ROOT / "models" / "neutrino-2-mac.weights"


# ---------------------------------------------------------------------------
# Small suite/check framework
# ---------------------------------------------------------------------------
class Suite:
    def __init__(self, name: str, required: bool = True):
        self.name = name
        self.required = required
        self.checks: list[dict] = []
        self.status = "pass"
        self.duration_s = 0.0
        self.output = ""
        self.skip_reason: str | None = None
        self.error: str | None = None

    def check(self, name: str, cond: object, detail: object = "") -> bool:
        ok = bool(cond)
        self.checks.append({
            "name": name,
            "status": "pass" if ok else "fail",
            "detail": str(detail)[:600],
        })
        return ok

    def check_eq(self, name: str, got: object, expected: object) -> bool:
        return self.check(name, got == expected, f"got={got!r} expected={expected!r}")

    def check_err(self, name: str, fn, status: int = 400, param: str | None = None,
                  code: str | None = None) -> bool:
        try:
            fn()
        except nv.APIError as e:
            ok = (e.status == status and isinstance(e.message, str)
                  and (param is None or e.param == param)
                  and (code is None or e.code == code))
            return self.check(name, ok,
                              f"status={e.status} param={e.param!r} code={e.code!r} msg={e.message[:160]!r}")
        except Exception as e:  # noqa: BLE001
            return self.check(name, False, f"wrong exception {type(e).__name__}: {e}")
        return self.check(name, False, "did not raise APIError")

    def to_dict(self) -> dict:
        passed = sum(1 for c in self.checks if c["status"] == "pass")
        failed = sum(1 for c in self.checks if c["status"] == "fail")
        d = {
            "name": self.name,
            "status": self.status,
            "required": self.required,
            "duration_s": round(self.duration_s, 4),
            "checks_passed": passed,
            "checks_failed": failed,
            "checks": self.checks,
        }
        if self.skip_reason:
            d["skip_reason"] = self.skip_reason
        if self.output:
            d["output"] = self.output[-8000:]
        if self.error:
            d["error"] = self.error[-4000:]
        return d


def run_suite(suite: Suite, fn) -> None:
    t0 = time.perf_counter()
    try:
        fn(suite)
    except Exception as e:  # noqa: BLE001
        suite.check("suite completed without exception", False,
                    f"{type(e).__name__}: {e}")
        suite.error = traceback.format_exc()
    suite.duration_s = time.perf_counter() - t0
    if any(c["status"] == "fail" for c in suite.checks):
        suite.status = "fail"
    elif not suite.checks:
        suite.check("suite produced checks", False, "no checks recorded")
        suite.status = "fail"


def run_cmd(cmd: list[str], *, cwd: Path = ROOT, timeout: float = 120.0,
            env: dict | None = None) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, cwd=str(cwd), env=env or clean_env(), text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        return proc.returncode, proc.stdout, time.perf_counter() - t0
    except subprocess.TimeoutExpired as e:
        out = e.stdout if isinstance(e.stdout, str) else ""
        return 124, out + f"\n[harness] TIMEOUT after {timeout}s", time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Subprocess unit suites
# ---------------------------------------------------------------------------
def suite_binary(s: Suite, name: str, rel: str, timeout: float = 120.0,
                 expect: str | None = None) -> None:
    path = ROOT / rel
    if not path.exists():
        s.check(f"{rel} exists", False, "binary not built")
        return
    rc, out, dt = run_cmd([str(path)] if os.access(path, os.X_OK) else ["sh", str(path)],
                          timeout=timeout)
    s.output = out
    s.check(f"{rel} exits 0", rc == 0, f"rc={rc} elapsed={dt:.2f}s\n{out[-1200:]}")
    if expect:
        s.check(f"{rel} output contains {expect!r}", expect in out, out[-600:])


def suite_script(s: Suite, script_rel: str, timeout: float = 120.0,
                 expect: str | None = None) -> None:
    path = ROOT / script_rel
    if not path.exists():
        s.check(f"{script_rel} exists", False, "missing")
        return
    rc, out, dt = run_cmd([PY, str(path)], timeout=timeout)
    s.output = out
    s.check(f"{script_rel} exits 0", rc == 0, f"rc={rc} elapsed={dt:.2f}s\n{out[-1500:]}")
    if expect:
        s.check(f"{script_rel} output contains {expect!r}", expect in out, out[-600:])


# ---------------------------------------------------------------------------
# Pure-Python adversarial tests
# ---------------------------------------------------------------------------
def suite_adversarial(s: Suite) -> None:
    tok = nv.NeutrinoTokenizer()

    # ---- validate_chat_request -------------------------------------------
    parsed = nv.validate_chat_request({"messages": [{"role": "user", "content": "hi"}]})
    s.check_eq("chat defaults effort", parsed["effort"], "medium")
    s.check_eq("chat defaults max_tokens", parsed["max_tokens"], 512)
    s.check_eq("chat defaults temperature", parsed["temperature"], 0.6)
    s.check_eq("chat defaults top_p", parsed["top_p"], 0.95)
    s.check_eq("chat defaults stream", parsed["stream"], False)
    s.check_eq("chat defaults include_usage", parsed["include_usage"], False)
    s.check_eq("chat defaults stop", parsed["stop"], None)
    s.check_eq("chat defaults seed", parsed["seed"], None)
    s.check("chat defaults tools", parsed["tools"] is None and parsed["tool_choice"] is None)

    p = nv.validate_chat_request({
        "model": "neutrino-2",
        "messages": [
            {"role": "developer", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "hi"}, "raw"]},
            {"role": "assistant", "content": None, "tool_calls": [
                {"type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "content": "ok"},
        ],
        "max_tokens": 999,
        "temperature": 0,
        "top_p": 0.5,
        "seed": -1,
        "stop": "END",
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning": {"effort": "high"},
        "n": 1,
        "chat_template_kwargs": {"enable_thinking": False},
    }, default_max_tokens=32, max_tokens_ceiling=64)
    s.check_eq("chat ceiling clamps max_tokens", p["max_tokens"], 64)
    s.check_eq("chat seed negative wrapped", p["seed"], (2 ** 32) - 1)
    s.check_eq("chat stop string -> list", p["stop"], ["END"])
    s.check_eq("chat stream + usage", (p["stream"], p["include_usage"]), (True, True))
    s.check_eq("chat reasoning.effort used", p["effort"], "high")
    s.check_eq("chat_template_kwargs enable_thinking", p["enable_thinking"], False)
    s.check_eq("chat n=1 accepted", p["messages"][0]["role"], "developer")

    p2 = nv.validate_chat_request({
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 7,
        "reasoning": {"effort": "low"},
        "reasoning_effort": "max",
        "enable_thinking": True,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    s.check_eq("max_completion_tokens alias", p2["max_tokens"], 7)
    s.check_eq("reasoning_effort wins over reasoning.effort", p2["effort"], "max")
    s.check_eq("top-level enable_thinking wins over ctk", p2["enable_thinking"], True)

    p3 = nv.validate_chat_request({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 5, "max_completion_tokens": 9,
    })
    s.check_eq("max_tokens precedence over max_completion_tokens", p3["max_tokens"], 5)

    bad_chat = [
        ("not a dict", lambda: nv.validate_chat_request([]), None),
        ("empty messages", lambda: nv.validate_chat_request({"messages": []}), "messages"),
        ("messages non-list", lambda: nv.validate_chat_request({"messages": "hi"}), "messages"),
        ("message non-dict", lambda: nv.validate_chat_request({"messages": ["hi"]}), "messages"),
        ("missing role", lambda: nv.validate_chat_request({"messages": [{"content": "hi"}]}), "messages[0].role"),
        ("bad role", lambda: nv.validate_chat_request({"messages": [{"role": "bogus", "content": "x"}]}), "messages[0].role"),
        ("non-string role", lambda: nv.validate_chat_request({"messages": [{"role": 1, "content": "x"}]}), "messages[0].role"),
        ("bad content type", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": 123}]}), "messages"),
        ("bad content part", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": [1]}]}), "messages"),
        ("content part type non-str", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": [{"type": 2}]}]}), "messages"),
        ("bad tool_calls list", lambda: nv.validate_chat_request({"messages": [{"role": "assistant", "content": "", "tool_calls": "x"}]}), "messages"),
        ("bad tool_calls entry", lambda: nv.validate_chat_request({"messages": [{"role": "assistant", "content": "", "tool_calls": [1]}]}), "messages"),
        ("bad tool_calls function", lambda: nv.validate_chat_request({"messages": [{"role": "assistant", "content": "", "tool_calls": [{"function": 1}]}]}), "messages"),
        ("max_tokens 0", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "max_tokens": 0}), "max_tokens"),
        ("max_tokens negative", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "max_tokens": -1}), "max_tokens"),
        ("max_tokens bool", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "max_tokens": True}), "max_tokens"),
        ("max_tokens float", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "max_tokens": 1.0}), "max_tokens"),
        ("max_tokens string", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "max_tokens": "5"}), "max_tokens"),
        ("temperature too high", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "temperature": 2.01}), "temperature"),
        ("temperature negative", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "temperature": -0.01}), "temperature"),
        ("temperature nan", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "temperature": float("nan")}), "temperature"),
        ("temperature inf", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "temperature": float("inf")}), "temperature"),
        ("temperature bool", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "temperature": False}), "temperature"),
        ("temperature string", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "temperature": "0.5"}), "temperature"),
        ("top_p too high", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "top_p": 1.01}), "top_p"),
        ("top_p too low", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "top_p": -0.1}), "top_p"),
        ("top_p nan", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "top_p": float("nan")}), "top_p"),
        ("seed string", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "seed": "1"}), "seed"),
        ("seed float", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "seed": 1.5}), "seed"),
        ("seed bool", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "seed": True}), "seed"),
        ("stop int", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "stop": 5}), "stop"),
        ("stop mixed list", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "stop": ["a", 2]}), "stop"),
        ("stream non-bool", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "stream": 1}), "stream"),
        ("n=2", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "n": 2}), "n"),
        ("n=0", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "n": 0}), "n"),
        ("n bool", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "n": True}), "n"),
        ("enable_thinking non-bool", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "enable_thinking": "no"}), "enable_thinking"),
        ("thinking_budget negative", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "thinking_budget": -1}), "thinking_budget"),
        ("thinking_budget string", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "thinking_budget": "3"}), "thinking_budget"),
        ("reasoning non-dict", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "reasoning": "high"}), "reasoning"),
        ("reasoning_effort unknown", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "turbo"}), "reasoning_effort"),
        ("reasoning_effort too high", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": 1.0}), "reasoning_effort"),
        ("reasoning_effort bool", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": True}), "reasoning_effort"),
        ("reasoning_effort nan", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": float("nan")}), "reasoning_effort"),
        ("chat_template_kwargs non-dict", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": []}), "chat_template_kwargs"),
        ("model non-string", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "model": 7}), "model"),
        ("model empty", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "model": ""}), "model"),
        ("stream_options non-dict", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "stream_options": True}), "stream_options"),
        ("stream_options include_usage non-bool", lambda: nv.validate_chat_request({"messages": [{"role": "user", "content": "x"}], "stream_options": {"include_usage": 1}}), "stream_options"),
    ]
    for name, fn, param in bad_chat:
        s.check_err(f"chat rejects {name}", fn, 400, param)

    # validate_effort numeric/boundary/string handling
    for val in (0, 0.5, 0.99, "high", "MINIMAL"):
        try:
            expected = val if isinstance(val, (int, float)) else val.strip().lower()
            out = nv.validate_effort(val)
            s.check(f"validate_effort accepts {val!r}", out == expected, repr(out))
        except Exception as e:  # noqa: BLE001
            s.check(f"validate_effort accepts {val!r}", False, str(e))
    for val in (-0.01, 1.0, 2, "nope", "0.25", True, [], {}):
        s.check_err(f"validate_effort rejects {val!r}", lambda v=val: nv.validate_effort(v), 400, "reasoning_effort")
    s.check_eq("validate_effort None -> default", nv.validate_effort(None, "low"), "low")
    s.check_eq("validate_effort case-insensitive", nv.validate_effort(" HIGH "), "high")

    # tools validation
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "d",
        "parameters": {"type": "object", "properties": {}}}}]
    eff, choice = nv.validate_tools(tools, "auto")
    s.check("valid tools accepted", isinstance(eff, list) and len(eff) == 1 and choice == "auto")
    eff, choice = nv.validate_tools(tools, "none")
    s.check("tool_choice none clears tools", eff is None and choice == "none")
    eff, choice = nv.validate_tools(tools, {"type": "function", "function": {"name": "get_weather"}})
    s.check("named tool_choice accepted", eff is not None and choice["function"]["name"] == "get_weather")
    eff, choice = nv.validate_tools(tools, {"type": "function", "name": "get_weather"})
    s.check("named tool_choice top-level name accepted", eff is not None)
    flat = [{"name": "ping", "description": "flat", "parameters": {"type": "object"}}]
    eff, _ = nv.validate_tools(flat, "required")
    s.check("flat function tool accepted", eff is not None and len(eff) == 1)
    bad_tools = [
        ("tools non-list", "bad", None, "tools"),
        ("tool non-dict", [1], None, "tools"),
        ("unsupported tool type", [{"type": "web_search", "function": {"name": "x"}}], None, "tools"),
        ("function non-dict", [{"type": "function", "function": 1}], None, "tools"),
        ("missing name", [{"type": "function", "function": {}}], None, "tools"),
        ("empty name", [{"type": "function", "function": {"name": ""}}], None, "tools"),
        ("duplicate name", [{"type": "function", "function": {"name": "x"}},
                            {"type": "function", "function": {"name": "x"}}], None, "tools"),
        ("description non-str", [{"type": "function", "function": {"name": "x", "description": 1}}], None, "tools"),
        ("parameters non-dict", [{"type": "function", "function": {"name": "x", "parameters": "bad"}}], None, "tools"),
        ("tool_choice bogus", None, "bogus", "tool_choice"),
        ("tool_choice required without tools", None, "required", "tool_choice"),
        ("named choice without tools", None, {"type": "function", "function": {"name": "x"}}, "tool_choice"),
        ("named choice missing name", tools, {"type": "function", "function": {}}, "tool_choice"),
        ("named choice unknown name", tools, {"type": "function", "function": {"name": "nope"}}, "tool_choice"),
        ("named choice wrong type", tools, {"type": "fn", "function": {"name": "get_weather"}}, "tool_choice"),
        ("tool_choice non-str/dict", tools, 5, "tool_choice"),
    ]
    for name, t, c, param in bad_tools:
        s.check_err(f"tools rejects {name}", lambda t=t, c=c: nv.validate_tools(t, c), 400, param)

    # validate_stop / validate_seed edge cases
    s.check_eq("stop empty string", nv.validate_stop(""), [])
    s.check_eq("stop list preserves empties", nv.validate_stop(["", "x"]), ["", "x"])
    s.check_eq("stop None", nv.validate_stop(None), None)
    s.check_eq("seed large positive wrapped", nv.validate_seed(2 ** 32 + 5), 5)
    s.check_eq("seed zero", nv.validate_seed(0), 0)

    # ---- completions validation ------------------------------------------
    c = nv.validate_completions_request({"prompt": "hi"})
    s.check_eq("completions default max_tokens", c["max_tokens"], 16)
    s.check_eq("completions prompt single list", nv.validate_completions_request({"prompt": ["hi"]})["prompt"], "hi")
    s.check_eq("completions ceiling", nv.validate_completions_request({"prompt": "hi", "max_tokens": 99}, max_tokens_ceiling=10)["max_tokens"], 10)
    s.check_eq("completions stop list", nv.validate_completions_request({"prompt": "hi", "stop": ["a", "b"]})["stop"], ["a", "b"])
    bad_comp = [
        ("non-dict", []),
        ("missing prompt", {}),
        ("prompt int", {"prompt": 1}),
        ("prompt multi list", {"prompt": ["a", "b"]}),
        ("prompt empty list", {"prompt": []}),
        ("prompt list non-str", {"prompt": [1]}),
        ("echo true", {"prompt": "hi", "echo": True}),
        ("suffix", {"prompt": "hi", "suffix": "x"}),
        ("max_tokens 0", {"prompt": "hi", "max_tokens": 0}),
        ("max_tokens float", {"prompt": "hi", "max_tokens": 1.5}),
        ("temperature 5", {"prompt": "hi", "temperature": 5}),
        ("top_p 2", {"prompt": "hi", "top_p": 2}),
        ("stream int", {"prompt": "hi", "stream": 1}),
        ("seed bool", {"prompt": "hi", "seed": False}),
        ("stop int", {"prompt": "hi", "stop": 3}),
    ]
    for name, payload in bad_comp:
        s.check_err(f"completions rejects {name}", lambda p=payload: nv.validate_completions_request(p), 400)
    s.check_eq("completions empty prompt string passes validation",
               nv.validate_completions_request({"prompt": ""})["prompt"], "")

    # ---- responses validation --------------------------------------------
    r = nv.validate_responses_request({"input": "hello"})
    s.check_eq("responses input string", r["messages"], [{"role": "user", "content": "hello"}])
    s.check_eq("responses streaming disabled in parsed", r["stream"], False)
    r2 = nv.validate_responses_request({
        "input": ["a", {"role": "user", "content": "b"}, {"type": "message", "role": "assistant", "content": "c"}],
        "instructions": "Be terse.",
        "max_output_tokens": 11,
        "max_tokens": 22,
        "tools": [{"type": "function", "name": "ping", "description": "d", "parameters": {"type": "object"}}],
        "tool_choice": "auto",
    })
    s.check_eq("responses list input count", len(r2["messages"]), 4)
    s.check_eq("responses instructions prepended", r2["messages"][0], {"role": "system", "content": "Be terse."})
    s.check_eq("responses max_output_tokens precedence", r2["max_tokens"], 11)
    s.check("responses flat tool converted",
            r2["tools"][0]["type"] == "function" and r2["tools"][0]["function"]["name"] == "ping")
    s.check_eq("responses max_tokens fallback",
                nv.validate_responses_request({"input": "x", "max_tokens": 13})["max_tokens"], 13)
    s.check_eq("responses messages alias",
                nv.validate_responses_request({"messages": [{"role": "user", "content": "hi"}]})["messages"],
                [{"role": "user", "content": "hi"}])
    bad_resp = [
        ("non-dict", []),
        ("missing input", {}),
        ("input int", {"input": 123}),
        ("input bad item", {"input": [1]}),
        ("unsupported item type", {"input": [{"type": "image"}]}),
        ("instructions non-str", {"input": "hi", "instructions": 5}),
        ("stream non-bool", {"input": "hi", "stream": "yes"}),
        ("tools non-list", {"input": "hi", "tools": "x"}),
        ("tool non-dict", {"input": "hi", "tools": [1]}),
        ("max zero", {"input": "hi", "max_output_tokens": 0}),
    ]
    for name, payload in bad_resp:
        s.check_err(f"responses rejects {name}", lambda p=payload: nv.validate_responses_request(p), 400)
    rs = nv.validate_responses_request({"input": "x", "stream": True,
                                        "max_output_tokens": 7, "temperature": 0.2,
                                        "top_p": 0.8, "stop": ["END"]})
    s.check("responses streaming parsed", rs["stream"] is True, rs)
    s.check("responses streaming keeps sampling/limit fields", rs["max_tokens"] == 7
            and rs["temperature"] == 0.2 and rs["top_p"] == 0.8 and rs["stop"] == ["END"], rs)

    # ---- parser vs incremental parser ------------------------------------
    raw_reason = ("<|message_model|><|content_thinking|>2+2=4.<|end_message|>"
                  "<|message_model|><|content_text|>The answer is 4.<|end_message|>"
                  "<|content_model_end_sampling|>")
    raw_tool = ('<|message_model|><|content_invoke_tool_json|>'
                '{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>')
    raw_tool_text = ('<|content_invoke_tool_json|>{"tool":"lookup","arguments":"{\\"q\\":1}"}'
                     '<|end_message|>')
    raw_bad_tool = '<|content_invoke_tool_json|>not json<|end_message|>'
    raw_two_tools = ('<|message_model|><|content_invoke_tool_json|>{"name":"a","args":{"x":1}}'
                     '<|content_invoke_tool_json|>{"name":"b","args":{"y":2}}<|end_message|>')
    raw_plain_text = '4<|end_message|><|content_model_end_sampling|>'
    parse_cases = [
        ("reasoning+content", raw_reason, "header"),
        ("tool json", raw_tool, "header"),
        ("tool string args", raw_tool_text, "header"),
        ("invalid tool falls back to content", raw_bad_tool, "header"),
        ("two consecutive tool calls", raw_two_tools, "header"),
        ("plain text initial mode", raw_plain_text, "text"),
        ("no marker text", "plain output", "text"),
        ("header ignored text", "<|message_model|>ignored<|content_text|>shown", "header"),
    ]
    for cname, raw, mode in parse_cases:
        pc, pr, ptc = nv.parse_generated(raw, mode)

        def run_chunks(parts):
            ip = nv.IncrementalParser(mode)
            evs = []
            for part in parts:
                evs.extend(ip.feed(part))
            evs.extend(ip.finish())
            content = "".join(p for k, p in evs if k == "content")
            reasoning = "".join(p for k, p in evs if k == "reasoning")
            tools = [p for k, p in evs if k == "tool_call"]
            return content, reasoning, tools

        whole = run_chunks([raw])
        chars = run_chunks(list(raw))
        # char-by-char chunking + random-ish splits
        splits = [raw[i:i + 3] for i in range(0, len(raw), 3)]
        thirds = run_chunks(splits)
        for label, (ic, ir, itc) in (("whole", whole), ("chars", chars), ("split3", thirds)):
            ok = (ic == pc and ir == pr and len(itc) == len(ptc)
                  and all(a["function"] == b["function"] for a, b in zip(itc, ptc)))
            s.check(f"incremental parser {cname} [{label}]",
                    ok, f"inc=({ic!r},{ir!r},{[(t['function']) for t in itc]}) "
                        f"full=({pc!r},{pr!r},{[(t['function']) for t in ptc]})")
    # partial marker held back across feeds, then completed into a marker
    ip = nv.IncrementalParser("text")
    ev1 = ip.feed("hello <|content_te")
    s.check("incremental parser holds partial marker suffix",
            "".join(p for k, p in ev1 if k == "content") == "hello ",
            ev1)
    ev2 = ip.feed("xt|>world")
    s.check_eq("incremental parser completes split marker",
                "".join(p for k, p in ev2 if k == "content"), "world")
    # partial marker that never completes is flushed literally at finish
    ip2 = nv.IncrementalParser("text")
    p1 = ip2.feed("keep <|content_te")
    p2 = ip2.feed("XXXX")
    p3 = ip2.finish()
    s.check_eq("incremental parser flushes incomplete marker literally",
                "".join(p for k, p in p1 + p2 + p3 if k == "content"),
                "keep <|content_teXXXX")

    # ---- incremental decoder ---------------------------------------------
    dec = nv.IncrementalDecoder(tok)
    text = "héllo 🌍 世界 café 🚀 — done"
    ids = tok.tok.encode(text, add_special_tokens=False).ids
    pieces = []
    for tid in ids:
        piece = dec.add(tid)
        if "\ufffd" in piece:
            s.check(f"decoder add {tid} no replacement leak", False, repr(piece))
        pieces.append(piece)
    pieces.append(dec.finish())
    s.check("decoder add emitted no replacement leaks", all("\ufffd" not in p for p in pieces))
    s.check_eq("incremental decoder reconstructs utf-8 text", "".join(pieces), text)
    s.check_eq("incremental decoder matches full decode", dec.emitted, tok.decode(ids, skip_special=False))
    # byte-split emoji: encode bytes via individual tokenization of pieces of a surrogate-free string
    dec2 = nv.IncrementalDecoder(tok)
    emoji_ids = tok.tok.encode("🚀", add_special_tokens=False).ids
    s.check("emoji tokenizes", len(emoji_ids) >= 1)
    parts = [dec2.add(i) for i in emoji_ids] + [dec2.finish()]
    s.check_eq("emoji incremental decode complete", "".join(parts), "🚀")
    # special marker tokens decode literally when skip_special=False
    marker_ids = [200008] + tok.tok.encode("think", add_special_tokens=False).ids + [200010]
    dec3 = nv.IncrementalDecoder(tok)
    mparts = [dec3.add(i) for i in marker_ids] + [dec3.finish()]
    s.check("decoder preserves special markers",
            "".join(mparts) == tok.decode(marker_ids, skip_special=False), repr("".join(mparts)))

    # ---- StopFilter --------------------------------------------------------
    sf = nv.StopFilter(["lo w"])
    out = []
    for chunk in ["Hel", "lo wo", "rld"]:
        out.extend(sf.feed(chunk))
    out.extend(sf.finish())
    s.check_eq("stop filter holds back and stops", "".join(out), "Hel")
    s.check("stop filter stopped flag", sf.stopped and sf.stop_hit == "lo w")
    s.check_eq("stop filter value", sf.value(), "Hel")
    s.check_eq("stop filter ignores text after stop", sf.feed("more"), [])
    s.check_eq("stop filter finish after stop", sf.finish(), [])

    sf2 = nv.StopFilter(["bc", "abc"])
    out2 = []
    for ch in "xxabczz":
        out2.extend(sf2.feed(ch))
    out2.extend(sf2.finish())
    s.check_eq("stop filter earliest match wins", "".join(out2), "xx")
    s.check_eq("stop filter earliest stop_hit", sf2.stop_hit, "abc")

    sf3 = nv.StopFilter(["END"])
    out3 = []
    for ch in "abc END tail":
        out3.extend(sf3.feed(ch))
    out3.extend(sf3.finish())
    s.check_eq("stop filter stops mid-stream", "".join(out3), "abc ")

    sf4 = nv.StopFilter(["END"])
    out4 = sf4.feed("partial EN") + sf4.finish()
    s.check_eq("stop filter flushes holdback on finish", "".join(out4), "partial EN")
    s.check("stop filter not stopped", not sf4.stopped)

    sf5 = nv.StopFilter([])
    s.check_eq("stop filter empty emits immediately", "".join(sf5.feed("hello") + sf5.finish()), "hello")
    sf6 = nv.StopFilter(["abc"])
    s.check_eq("stop filter stop at start emits nothing", "".join(sf6.feed("abcdef") + sf6.finish()), "")
    s.check("stop filter stop at start stopped", sf6.stopped)
    sf7 = nv.StopFilter(["", "xy"])
    s.check_eq("stop filter ignores empty stop", "".join(sf7.feed("a") + sf7.feed("xy") + sf7.finish()), "a")

    # ---- sampler -----------------------------------------------------------
    logits = np.array([0.0, 100.0, 1.0, 2.0], dtype=np.float32)
    rng = np.random.default_rng(0)
    s.check_eq("temp=0 argmax", nv.sample_logits(logits, 0.0, 0.95, rng), 1)
    s.check_eq("temp<1e-5 argmax", nv.sample_logits(logits, 1e-6, 0.5, rng), 1)
    ties = np.array([3.0, 3.0, 1.0], dtype=np.float32)
    s.check_eq("temp=0 ties pick lowest index", nv.sample_logits(ties, 0.0, 1.0, rng), 0)
    wide = np.array([1000.0, 0.0, -1000.0], dtype=np.float32)
    s.check_eq("sampler numerically stable at extreme logits", nv.sample_logits(wide, 1.0, 0.95, np.random.default_rng(1)), 0)
    dist_logits = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    a = nv.sample_logits(dist_logits, 1.0, 0.9, np.random.default_rng(123))
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)
    seq_a = [nv.sample_logits(dist_logits, 1.0, 0.9, rng_a) for _ in range(50)]
    seq_b = [nv.sample_logits(dist_logits, 1.0, 0.9, rng_b) for _ in range(50)]
    s.check_eq("sampler seeded determinism", seq_a, seq_b)
    s.check_eq("sampler single first draw deterministic", a, seq_a[0])
    draws = [nv.sample_logits(dist_logits, 2.0, 1.0, np.random.default_rng(i)) for i in range(60)]
    s.check("sampler explores multiple candidates at high temp", len(set(draws)) > 1, set(draws))
    top1 = [nv.sample_logits(dist_logits, 2.0, 0.01, np.random.default_rng(i)) for i in range(20)]
    s.check("sampler top_p tiny picks argmax", set(top1) == {3}, set(top1))
    s.check("sampler result in range", all(0 <= x < len(dist_logits) for x in seq_a))

    # RepeatGuard
    s.check("RepeatGuard detects repeats", nv.RepeatGuard.repeated([1, 2] * 4, 2, 4))
    s.check("RepeatGuard rejects non-repeat", not nv.RepeatGuard.repeated([1, 2, 1, 3, 1, 2, 1, 3], 2, 4))
    s.check("RepeatGuard rejects short list", not nv.RepeatGuard.repeated([1, 2, 1, 2], 2, 4))
    s.check("RepeatGuard rejects n<=0/r<=1", not nv.RepeatGuard.repeated([1] * 10, 0, 2) and not nv.RepeatGuard.repeated([1] * 10, 2, 1))

    # default_thinking_budget
    s.check_eq("budget disabled", nv.default_thinking_budget(4096, "medium", False), 0)
    s.check_eq("budget effort none", nv.default_thinking_budget(4096, "none", None), 0)
    s.check_eq("budget medium 4096", nv.default_thinking_budget(4096, "medium", None), 2048)
    s.check_eq("budget small max_tokens", nv.default_thinking_budget(100, "high", None), 50)
    s.check_eq("budget numeric", nv.default_thinking_budget(4096, 0.0, None), 0)

    # GenResult usage
    gr = nv.GenResult("c", "r", "raw", [1, 2], "stop", 5, 2, 0.1, 0.2, 50.0, 10.0, 0)
    u = gr.usage()
    s.check_eq("GenResult usage totals", (u["prompt_tokens"], u["completion_tokens"], u["total_tokens"]), (5, 2, 7))
    s.check_eq("GenResult empty tool_calls default", gr.tool_calls, [])

    # APIError envelope fields
    err = nv.APIError(418, "teapot", "test_error", "param", "code_x", {"X-Test": "1"})
    s.check("APIError carries envelope fields",
            (err.status, err.message, err.type, err.param, err.code, err.headers.get("X-Test"))
            == (418, "teapot", "test_error", "param", "code_x", "1"))

    # ---- tokenizer/template ------------------------------------------------
    norm = nv.NeutrinoTokenizer.normalize_messages([
        {"role": "developer", "content": "Be terse."},
        {"role": "system", "content": "Extra system."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}},
            {"type": "function", "function": {"name": "g", "arguments": ""}},
            {"type": "function", "function": {"name": "h", "arguments": "not json"}},
            {"type": "function", "function": {"name": "i", "arguments": [1, 2]}},
        ]},
    ])
    s.check_eq("developer role normalized to system", norm[0]["role"], "system")
    s.check("identity injected once before terse system",
            norm[0]["content"].startswith(nv.DEFAULT_IDENTITY + "\n\nBe terse."), norm[0]["content"])
    s.check_eq("second system not identity-injected", norm[1]["content"], "Extra system.")
    s.check_eq("assistant null content -> empty string", norm[2]["content"], "")
    args_list = [tc["function"]["arguments"] for tc in norm[2]["tool_calls"]]
    s.check_eq("tool_call args parsed", args_list, [{"a": 1}, {}, {"raw": "not json"}, {"value": [1, 2]}])

    norm2 = nv.NeutrinoTokenizer.normalize_messages([
        {"role": "system", "content": "You are Neutrino-2."},
        {"role": "system", "content": "Second system."},
    ])
    s.check_eq("system mentioning model not rewritten", norm2[0]["content"], "You are Neutrino-2.")
    norm3 = nv.NeutrinoTokenizer.normalize_messages([{"role": "system", "content": "You are a pirate."}])
    s.check_eq("system starting with you are not rewritten", norm3[0]["content"], "You are a pirate.")
    norm4 = nv.NeutrinoTokenizer.normalize_messages([{"role": "system", "content": "  \n"}])
    s.check_eq("blank system not rewritten", norm4[0]["content"], "  \n")

    rendered = tok.render([{"role": "user", "content": "hi"}], reasoning_effort="none",
                          tools=[{"type": "function", "function": {"name": "get_weather"}}])
    s.check("template renders tool name", "get_weather" in rendered)
    s.check("template renders reasoning effort none", "Thinking effort level: 0" in rendered)
    ids_none, text_none = tok.encode_messages([{"role": "user", "content": "hi"}], reasoning_effort="none")
    s.check("encode_messages ends with end_turn+content_text for none", ids_none[-2:] == [200001, 200004], ids_none[-4:])
    ids_med, _ = tok.encode_messages([{"role": "user", "content": "hi"}], reasoning_effort="medium")
    s.check_eq("encode_messages medium ends with thinking marker", ids_med[-1], 200010)
    s.check_eq("template decode roundtrip", tok.decode(ids_none, skip_special=True).find("<|message_") >= 0, False)
    ids_disabled, text_disabled = tok.encode_messages(
        [{"role": "user", "content": "hi"}], reasoning_effort="high", enable_thinking=False)
    s.check("enable_thinking False forces effort none", "Thinking effort level: 0" in text_disabled)
    s.check("decode special markers literal",
            tok.decode([200004], skip_special=False) == "<|content_text|>")

    # ---- config loading / precedence --------------------------------------
    with tempfile.TemporaryDirectory(prefix="neutrino-harness-cfg-") as td:
        tmp = Path(td)
        cfg = tmp / "config.toml"
        cfg.write_text(
            'ctx = 256\nport = 9001\nbackend = "cpu"\nweights = "/tmp/w.weights"\n'
            'api_key = "cfg-secret"\n'
            '[server]\nport = 9002\nhost = "0.0.0.0"\nthreads = 2\n'
            'queue_timeout = 7.5\nmax_body_bytes = 4096\nmax_new_ceiling = 12\n',
            encoding="utf-8")
        s.check_eq("_load_config top-level overrides server section",
                   (lambda d: (d.get("port"), d.get("host"), d.get("ctx"), d.get("threads")))(nv._load_config(cfg, True)),
                   (9001, "0.0.0.0", 256, 2))

        with patched_env({}):
            a = argparse.Namespace(config=str(cfg), cmd="serve")
            nv.resolve_settings(a)
            s.check_eq("config values resolved",
                        (a.ctx, a.threads, a.backend, a.host, a.port),
                        (256, 2, "cpu", "0.0.0.0", 9001))
            s.check_eq("config api_key resolved", a.api_key, "cfg-secret")
            s.check_eq("config float/ceiling", (a.queue_timeout, a.max_body_bytes, a.max_new_ceiling), (7.5, 4096, 12))
            s.check_eq("config weights resolved", a.weights, "/tmp/w.weights")
            s.check_eq("config default lib", a.lib, str(nv.DEFAULT_LIB))

            # env overrides config
            with patched_env({"NEUTRINO_PORT": "9100", "NEUTRINO_API_KEY": "env-secret",
                              "NEUTRINO_WEIGHTS": "/tmp/env.weights"}):
                b = argparse.Namespace(config=str(cfg), cmd="serve")
                nv.resolve_settings(b)
                s.check_eq("env overrides config port", b.port, 9100)
                s.check_eq("env overrides config api_key", b.api_key, "env-secret")
                s.check_eq("env overrides config weights", b.weights, "/tmp/env.weights")

                # CLI overrides env
                c = argparse.Namespace(config=str(cfg), cmd="serve", port=9200,
                                       api_key="cli-secret", weights="/tmp/cli.weights")
                nv.resolve_settings(c)
                s.check_eq("CLI overrides env port", c.port, 9200)
                s.check_eq("CLI overrides env api_key", c.api_key, "cli-secret")
                s.check_eq("CLI overrides env weights", c.weights, "/tmp/cli.weights")

                # empty CLI api-key disables auth
                d = argparse.Namespace(config=str(cfg), cmd="serve", api_key="")
                nv.resolve_settings(d)
                s.check_eq("empty CLI api-key disables auth", d.api_key, None)

                # empty env api-key disables auth too
            with patched_env({"NEUTRINO_API_KEY": ""}):
                e = argparse.Namespace(config=str(cfg), cmd="serve")
                nv.resolve_settings(e)
                s.check_eq("empty env api-key disables auth", e.api_key, None)

            # NEUTRINO_CONFIG env selects explicit config
            with patched_env({"NEUTRINO_CONFIG": str(cfg)}):
                f = argparse.Namespace(config=None, cmd="serve")
                nv.resolve_settings(f)
                s.check_eq("NEUTRINO_CONFIG selects config", f.port, 9001)
            # explicit CLI config wins over NEUTRINO_CONFIG
            cfg2 = tmp / "config2.toml"
            cfg2.write_text("port = 9301\nctx = 64\n", encoding="utf-8")
            with patched_env({"NEUTRINO_CONFIG": str(cfg)}):
                g = argparse.Namespace(config=str(cfg2), cmd="serve")
                nv.resolve_settings(g)
                s.check_eq("CLI config wins over NEUTRINO_CONFIG", (g.port, g.ctx), (9301, 64))

            # bench defaults
            ab = argparse.Namespace(config=str(tmp / "empty.toml"), cmd="bench")
            (tmp / "empty.toml").write_text("", encoding="utf-8")
            nv.resolve_settings(ab)
            s.check_eq("bench defaults", (ab.effort, ab.max_tokens), ("none", 32))

        # default resolution with no config file
        empty_home_cfg = tmp / "absent.toml"
        with patched_env({}):
            h = argparse.Namespace(config=None, cmd="serve")
            # no explicit config; default path may exist on the machine, so just
            # check that resolving succeeds and basic types/invariants hold.
            nv.resolve_settings(h)
            s.check("default serve settings resolved offline",
                    1 <= h.port <= 65535 and h.ctx >= 2 and h.threads >= 1
                    and h.backend in ("cpu", "vulkan", "auto")
                    and h.effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max"))

            # config error cases
            s.check("missing explicit config raises ConfigError",
                    _raises_config(lambda: nv.resolve_settings(
                        argparse.Namespace(config=str(tmp / 'missing.toml'), cmd="serve"))))
            bad = tmp / "bad.toml"
            bad.write_text("port = [unterminated\n", encoding="utf-8")
            s.check("malformed TOML raises ConfigError",
                    _raises_config(lambda: nv.resolve_settings(
                        argparse.Namespace(config=str(bad), cmd="serve"))))

            def bad_cfg(text, **kw):
                p = tmp / "case.toml"
                p.write_text(text, encoding="utf-8")
                ns = argparse.Namespace(config=str(p), cmd="serve", **kw)
                return _raises_config(lambda: nv.resolve_settings(ns))

            error_cases = [
                ("ctx < 2", "ctx = 1\n", {}),
                ("threads < 1", "threads = 0\n", {}),
                ("unknown backend", 'backend = "tpu"\n', {}),
                ("port out of range", "port = 70000\n", {}),
                ("port zero", "port = 0\n", {}),
                ("negative queue_timeout", "queue_timeout = -1\n", {}),
                ("max_body_bytes zero", "max_body_bytes = 0\n", {}),
                ("client_timeout zero", "client_timeout = 0\n", {}),
                ("max_new_ceiling zero", "max_new_ceiling = 0\n", {}),
                ("bad effort", 'effort = "turbo"\n', {}),
                ("bad max_tokens", "max_tokens = 0\n", {}),
                ("api_key non-string", "api_key = 123\n", {}),
                ("bad bool int", "ctx = true\n", {}),
                ("non-finite float", "queue_timeout = nan\n", {}),
                ("cli port invalid", "", {"port": 99999}),
                ("cli ctx invalid", "", {"ctx": 0}),
                ("cli backend invalid", "", {"backend": "metal"}),
            ]
            for name, text, kw in error_cases:
                s.check(f"config rejects {name}", bad_cfg(text, **kw))

    # ---- CLI --version/--help (no model weights) --------------------------
    rc, out, _ = run_cmd([PY, str(TOOLS / "neutrino.py"), "--version"], timeout=30)
    s.check("CLI --version exit 0", rc == 0, f"rc={rc} out={out!r}")
    s.check_eq("CLI --version text", out.strip(), nv.VERSION_STRING)
    rc, out, _ = run_cmd([PY, str(TOOLS / "neutrino.py"), "serve", "--version"], timeout=30)
    s.check_eq("CLI serve --version text", out.strip(), nv.VERSION_STRING)
    rc, out, _ = run_cmd([PY, str(TOOLS / "neutrino.py"), "--help"], timeout=30)
    s.check("CLI --help lists subcommands", rc == 0 and all(x in out for x in ("chat", "bench", "serve")), out[:400])
    rc, out, _ = run_cmd([PY, str(TOOLS / "neutrino.py"), "serve", "--help"], timeout=30)
    flags = ("--api-key", "--queue-timeout", "--warmup", "--max-new-ceiling",
             "--log-json", "--port", "--config", "--max-body-bytes", "--client-timeout")
    s.check("CLI serve --help lists serve flags", rc == 0 and all(f in out for f in flags),
            [f for f in flags if f not in out])
    with tempfile.TemporaryDirectory(prefix="neutrino-harness-cli-") as td:
        tmp = Path(td)
        rc, out, _ = run_cmd([PY, str(TOOLS / "neutrino.py"), "serve",
                              "--config", str(tmp / "nope.toml")], timeout=30)
        s.check("CLI missing config exits 2", rc == 2 and "config file not found" in out,
                f"rc={rc} out={out[:300]!r}")

        def run_proc(argv, env=None):
            cmd = [str(a) for a in argv]
            if cmd[0].endswith(".py"):
                cmd.insert(0, PY)
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env or clean_env(),
                                  text=True, capture_output=True, timeout=30)
            return proc.returncode, proc.stdout, proc.stderr

        missing_w = tmp / "missing.weights"
        missing_l = tmp / "missing.so"
        rc, out, err = run_proc(
            [str(TOOLS / "neutrino.py"), "chat", "--lib", str(missing_l),
             "--weights", str(missing_w), "hi"])
        s.check("CLI missing lib exits 1 without traceback",
                rc == 1 and "neutrino: error:" in err and "cannot load native library" in err
                and "Traceback" not in err, f"rc={rc} err={err[:400]!r}")
        rc, out, err = run_proc(
            [str(TOOLS / "neutrino.py"), "chat", "--lib", str(missing_l),
             "--weights", str(missing_w), "hi"], env=clean_env({"NEUTRINO_DEBUG": "1"}))
        s.check("CLI NEUTRINO_DEBUG=1 shows traceback",
                rc == 1 and "Traceback" in err, f"rc={rc} err={err[:300]!r}")
        lib_so = ROOT / "build" / "libneutrino_ffi.so"
        if lib_so.exists():
            rc, out, err = run_proc(
                [str(TOOLS / "neutrino.py"), "chat", "--lib", str(lib_so),
                 "--weights", str(missing_w), "hi"])
            s.check("CLI missing weights exits 1 without traceback",
                    rc == 1 and "neutrino: error:" in err
                    and "failed to create engine" in err and "Traceback" not in err,
                    f"rc={rc} err={err[:400]!r}")

        # --help must work without weights/lib and reflect runtime env/defaults
        rc, out, err = run_proc(
            [str(TOOLS / "neutrino.py"), "chat", "--help"],
            env=clean_env({"NEUTRINO_WEIGHTS": str(missing_w), "NEUTRINO_LIB": str(missing_l)}))
        s.check("CLI --help works with absent weights/lib and shows runtime weights",
                rc == 0 and str(missing_w) in out and "--system" in out
                and "NEUTRINO_ROOT" in out and "cors_origin" in out and not err,
                f"rc={rc} out={out[:300]!r} err={err[:200]!r}")
        fake_root = tmp / "fake-root"
        rc, out, err = run_proc(
            [str(TOOLS / "neutrino.py"), "chat", "--help"],
            env=clean_env({"NEUTRINO_ROOT": str(fake_root)}))
        expected_w = str(fake_root / "models" / "neutrino-2-mac.weights")
        s.check("CLI --help weights default follows runtime NEUTRINO_ROOT",
                rc == 0 and expected_w in out and str(ROOT / "models") not in out,
                f"rc={rc} err={err[:200]!r} expected={expected_w!r}")

        bad_w = tmp / "bad.weights"
        bad_w.write_bytes(b"not a weights container")
        rc, out, err = run_proc([str(TOOLS / "inspect_weights.py"), str(bad_w)])
        s.check("inspect_weights bad file exits 2 without traceback",
                rc == 2 and "ERROR:" in err and "Traceback" not in err,
                f"rc={rc} err={err[:300]!r}")
        rc, out, err = run_proc([str(TOOLS / "inspect_weights.py"), str(missing_w)])
        s.check("inspect_weights missing file exits 2 cleanly",
                rc == 2 and "file not found" in err and "Traceback" not in err,
                f"rc={rc} err={err[:300]!r}")

        # CLI message construction / identity handling
        cli_msgs = nv.build_cli_messages("hi", "Be terse.")
        s.check_eq("CLI --system prepends system message",
                   cli_msgs, [{"role": "system", "content": "Be terse."},
                              {"role": "user", "content": "hi"}])
        s.check_eq("CLI messages without system are user-only",
                   nv.build_cli_messages("hi"), [{"role": "user", "content": "hi"}])
        default_render = tok.render(nv.build_cli_messages("hi"), reasoning_effort="none")
        explicit_id = tok.render(
            [{"role": "system", "content": nv.DEFAULT_IDENTITY},
             {"role": "user", "content": "hi"}], reasoning_effort="none")
        s.check_eq("chat default identity matches explicit bench identity",
                   default_render, explicit_id)
        custom_render = tok.render(nv.build_cli_messages("hi", "Be terse."), reasoning_effort="none")
        s.check("custom system gets default identity prefix",
                nv.DEFAULT_IDENTITY + "\n\nBe terse." in custom_render, custom_render[:200])
        override_render = tok.render(
            nv.build_cli_messages("hi", "You are Neutrino-2 acting as a pirate."),
            reasoning_effort="none")
        s.check("system mentioning Neutrino-2 is not rewritten",
                "You are Neutrino-2 acting as a pirate." in override_render
                and "a model by Fermion Research" not in override_render, override_render[:200])
        s.check("resolve_cli_seed preserves explicit seed", nv.resolve_cli_seed(7) == 7)
        auto_seed = nv.resolve_cli_seed(None)
        s.check("resolve_cli_seed generates non-negative seed", 0 <= auto_seed < 2**63, auto_seed)

        # chat/bench --json and seed surfacing with a fake generator
        empty_cfg = tmp / "empty.toml"
        empty_cfg.write_text("", encoding="utf-8")
        orig_make = nv.make_generator

        def fake_make_generator(args):
            fe = FakeEngine()
            fe.set_seq(text_seq(tok, "42"))
            fe.close = lambda: None
            return fe, tok, nv.Generator(fe, tok)

        nv.make_generator = fake_make_generator
        try:
            with patched_env({}):
                chat_args = nv.build_parser().parse_args(
                    ["chat", "--config", str(empty_cfg), "--seed", "7",
                     "--system", "You are Neutrino-2. Be terse.", "--no-thinking",
                     "--temperature", "0", "--max-tokens", "2", "--json", "hi"])
                nv.resolve_settings(chat_args)
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    chat_args.func(chat_args)
                chat_json = json.loads(out_buf.getvalue())
                s.check("chat --json includes seed",
                        chat_json.get("seed") == 7 and "usage" in chat_json, chat_json)
                s.check("chat prints seed to stderr", "seed 7" in err_buf.getvalue(),
                        err_buf.getvalue()[:200])

                bench_args = nv.build_parser().parse_args(
                    ["bench", "--config", str(empty_cfg), "--json", "hi"])
                nv.resolve_settings(bench_args)
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    bench_args.func(bench_args)
                bench_json = json.loads(out_buf.getvalue())
                keys = ("seed", "prompt_tokens", "completion_tokens", "prefill_s",
                        "prefill_tok_s", "decode_s", "decode_tok_s", "finish_reason")
                s.check("bench --json includes metrics and seed",
                        all(k in bench_json for k in keys) and bench_json["seed"] == 0,
                        bench_json)
                s.check("bench prints seed to stderr", "seed 0" in err_buf.getvalue(),
                        err_buf.getvalue()[:200])
        finally:
            nv.make_generator = orig_make

        # Native neutrino_cpu CLI (no weights needed for arg parsing/help)
        native = ROOT / "build" / "neutrino_cpu"
        if native.exists():
            rc, out, err = run_proc([str(native), "--help"])
            usage_bits = ("Usage: neutrino_cpu", "--weights", "--ctx", "--threads",
                          "--backend", "--tokens", "--bench", "--no-logits", "--version")
            s.check("native --help stdout exit 0",
                    rc == 0 and all(b in out for b in usage_bits) and not err,
                    f"rc={rc} out={out[:300]!r} err={err[:200]!r}")
            rc, out, err = run_proc([str(native), "--version"])
            s.check("native --version exit 0",
                    rc == 0 and out.strip().startswith("neutrino_cpu ") and not err,
                    f"rc={rc} out={out!r}")
            rc, out, err = run_proc([str(native), "--weights", str(missing_w)])
            s.check("native missing --tokens/--bench rejected before weights load",
                    rc == 2 and "--tokens" in err and "load failed" not in err,
                    f"rc={rc} err={err[:300]!r}")
            for args_list, needle in (
                (["--ctx", "abc", "--tokens", "1"], "invalid --ctx"),
                (["--ctx", "-1", "--tokens", "1"], "invalid --ctx"),
                (["--threads", "0", "--tokens", "1"], "invalid --threads"),
                (["--bench", "nope"], "invalid --bench"),
                (["--tokens", "1,abc"], "invalid --tokens"),
                (["--tokens", "1,"], "trailing comma"),
                (["--backend", "metal", "--tokens", "1"], "invalid --backend"),
                (["--weights"], "requires a value"),
                (["--bogus"], "unknown argument"),
            ):
                rc, out, err = run_proc(
                    [str(native), "--weights", str(missing_w), *args_list])
                s.check(f"native rejects {' '.join(args_list)}",
                        rc == 2 and needle in err, f"rc={rc} err={err[:200]!r}")
            rc, out, err = run_proc(
                [str(native), "--weights", str(missing_w), "--tokens", "1,2"])
            s.check("native valid args reach weights load",
                    rc == 1 and "load failed" in err and "Traceback" not in err,
                    f"rc={rc} err={err[:300]!r}")
        else:
            s.check("native CLI binary built (build/neutrino_cpu)", False,
                    "build/neutrino_cpu missing; build with cmake")


def _raises_config(fn) -> bool:
    try:
        fn()
    except nv.ConfigError:
        return True
    except Exception:  # noqa: BLE001
        return False
    return False


# ---------------------------------------------------------------------------
# Fake engine + HTTP helpers
# ---------------------------------------------------------------------------
def suite_http(s: Suite) -> None:
    log_buf = io.StringIO()
    with contextlib.redirect_stderr(log_buf):
        _suite_http_body(s)
    log_text = log_buf.getvalue()
    # Keep only the tail (and only if the suite failed) so the JSON report and
    # console stay compact; the server writes one log line per request.
    if s.status == "fail" or any(c["status"] == "fail" for c in s.checks):
        s.output = log_text[-3000:]


def _suite_http_body(s: Suite) -> None:
    tok = nv.NeutrinoTokenizer()

    # ================= main server: endpoints, APIs, SSE, metrics =========
    with fake_server(tok, default_effort="none", default_max_tokens=32,
                     queue_timeout=5.0, client_timeout=5.0) as (srv, fake):
        port = srv.server_address[1]

        # --- health / discovery / methods ---
        status, rh, body, _ = json_request(port, "GET", "/health")
        s.check("GET /health 200", status == 200 and isinstance(body, dict))
        s.check("health fields",
                body and body.get("status") == "ok" and body.get("model") == "neutrino-2"
                and body.get("backend") == "cpu" and body.get("context_window") == 128
                and body.get("version") == nv.VERSION
                and "x-request-id" in rh and "access-control-allow-origin" not in rh,
                body)
        status, _, body, _ = json_request(port, "GET", "/v1/health")
        s.check("GET /v1/health 200", status == 200 and body and body.get("status") == "ok")
        status, _, body, _ = json_request(port, "GET", "/v1/models")
        s.check("GET /v1/models list",
                status == 200 and body and body.get("object") == "list"
                and body["data"][0]["id"] == "neutrino-2"
                and body["data"][0]["context_window"] == 128, body)
        status, _, body, _ = json_request(port, "GET", "/models/neutrino-2")
        s.check("GET /models/neutrino-2", status == 200 and body and body.get("id") == "neutrino-2")
        status, _, body, _ = json_request(port, "GET", "/v1/models/other")
        s.check("unknown model 404 envelope", is_error_envelope(status, body, 404, "model_not_found"), body)
        status, _, body, _ = json_request(port, "GET", "/")
        s.check("GET / root", status == 200 and body and "/v1/chat/completions" in body.get("endpoints", []))
        status, _, body, _ = json_request(port, "GET", "/no-such-endpoint")
        s.check("unknown path 404 envelope", is_error_envelope(status, body, 404, "not_found"), body)
        status, _, body, _ = json_request(port, "PUT", "/v1/chat/completions")
        s.check("PUT known path 405 envelope", is_error_envelope(status, body, 405, "method_not_allowed"), body)
        status, _, body, _ = json_request(port, "POST", "/v1/unknown")
        s.check("POST unknown path 404 envelope", is_error_envelope(status, body, 404, "not_found"), body)
        status, rh, raw = http_request(port, "HEAD", "/health")
        s.check("HEAD /health 200 empty body", status == 200 and raw == b"" and "content-length" in rh,
                f"status={status} len={len(raw)}")
        status, rh, raw = http_request(port, "OPTIONS", "/v1/chat/completions")
        s.check("OPTIONS CORS 204",
                status == 204 and raw == b""
                and "access-control-allow-origin" not in rh
                and "Authorization" in rh.get("access-control-allow-headers", "")
                and "POST" in rh.get("access-control-allow-methods", ""), rh)

        # --- invalid JSON / validation envelopes ---
        for name, raw in (("malformed", b"{not valid json"), ("array", b"[]"),
                          ("empty", b""), ("whitespace", b"  \n")):
            status, _, body, _ = json_request(port, "POST", "/v1/chat/completions", raw=raw)
            s.check(f"invalid JSON ({name}) 400", is_error_envelope(status, body, 400, "invalid_json"), body)
        bad_payloads = [
            ("missing messages", {}, "messages"),
            ("empty messages", {"messages": []}, "messages"),
            ("bad role", {"messages": [{"role": "bogus", "content": "hi"}]}, "role"),
            ("content int", {"messages": [{"role": "user", "content": 123}]}, "content"),
            ("max_tokens 0", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}, "max_tokens"),
            ("temperature 3", {"messages": [{"role": "user", "content": "hi"}], "temperature": 3}, "temperature"),
            ("top_p 2", {"messages": [{"role": "user", "content": "hi"}], "top_p": 2}, "top_p"),
            ("seed str", {"messages": [{"role": "user", "content": "hi"}], "seed": "abc"}, "seed"),
            ("stop int", {"messages": [{"role": "user", "content": "hi"}], "stop": 5}, "stop"),
            ("stream str", {"messages": [{"role": "user", "content": "hi"}], "stream": "yes"}, "stream"),
            ("n=2", {"messages": [{"role": "user", "content": "hi"}], "n": 2}, "n"),
            ("effort unknown", {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "turbo"}, "reasoning_effort"),
            ("model int", {"messages": [{"role": "user", "content": "hi"}], "model": 7}, "model"),
            ("tools non-list", {"messages": [{"role": "user", "content": "hi"}], "tools": "bad"}, "tools"),
            ("tool_choice required no tools", {"messages": [{"role": "user", "content": "hi"}], "tool_choice": "required"}, "tool_choice"),
            ("stream_options bad", {"messages": [{"role": "user", "content": "hi"}], "stream_options": {"include_usage": "yes"}}, "stream_options"),
        ]
        for name, payload, needle in bad_payloads:
            status, _, body, _ = json_request(port, "POST", "/v1/chat/completions", obj=payload)
            ok = is_error_envelope(status, body, 400)
            if ok:
                msg = body["error"]["message"] + str(body["error"].get("param"))
                ok = needle in msg
            s.check(f"chat validation rejects {name}", ok, body)
        status, _, body, _ = json_request(port, "POST", "/v1/completions", obj={"prompt": "hi", "echo": True})
        s.check("completions echo 400 envelope", is_error_envelope(status, body, 400), body)
        status, _, body, _ = json_request(port, "POST", "/v1/completions", obj={"prompt": ["a", "b"]})
        s.check("completions multi-prompt 400", is_error_envelope(status, body, 400), body)
        status, _, body, _ = json_request(port, "POST", "/v1/responses", obj={})
        s.check("responses missing input 400", is_error_envelope(status, body, 400), body)
        fake.set_seq(text_seq(tok, "Hello"))
        status, rh, raw = http_request(port, "POST", "/v1/responses",
                                       obj={"input": "hi", "stream": True, "max_output_tokens": 8})
        s.check("responses stream 200 SSE",
                status == 200 and rh.get("content-type", "").startswith("text/event-stream")
                and b"event: response.created" in raw and b"event: response.completed" in raw
                and b"data: [DONE]" not in raw, (status, rh, raw[:300]))
        long_msg = " ".join(["hello"] * 300)
        status, _, body, _ = json_request(port, "POST", "/v1/chat/completions",
                                          obj={"messages": [{"role": "user", "content": long_msg}], "max_tokens": 4})
        s.check("chat context overflow 400",
                is_error_envelope(status, body, 400, "context_length_exceeded"), body)
        status, _, body, _ = json_request(port, "POST", "/v1/completions",
                                          obj={"prompt": long_msg, "max_tokens": 4})
        s.check("completions context overflow 400",
                is_error_envelope(status, body, 400, "context_length_exceeded"), body)

        # --- chat non-stream with reasoning + content ---
        fake.set_seq([THINKING] + tok_ids(tok, "plan") + [END_MESSAGE, CONTENT_TEXT]
                     + tok_ids(tok, "Hello") + [EOS])
        status, _, body, raw = json_request(port, "POST", "/v1/chat/completions", obj={
            "model": "neutrino-2",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32, "temperature": 0, "reasoning_effort": "none",
        })
        s.check("chat nonstream 200", status == 200, raw)
        if status == 200:
            ch = body["choices"][0]
            s.check("chat nonstream object/fields",
                    body.get("object") == "chat.completion" and body.get("model") == "neutrino-2"
                    and body.get("id", "").startswith("chatcmpl-")
                    and "fermion_stats" in body and body.get("system_fingerprint") is None, body)
            s.check_eq("chat nonstream content", ch["message"].get("content"), "Hello")
            s.check_eq("chat nonstream reasoning", ch["message"].get("reasoning_content"), "plan")
            s.check_eq("chat nonstream finish", ch["finish_reason"], "stop")
            usage = body["usage"]
            s.check("chat nonstream usage totals",
                    usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
                    and usage["completion_tokens"] >= 1, usage)

        # --- chat SSE ordering with reasoning, content, usage chunk ---
        fake.set_seq([THINKING] + tok_ids(tok, "plan") + [END_MESSAGE, CONTENT_TEXT]
                     + tok_ids(tok, "Hello world") + [EOS])
        payload = {
            "model": "neutrino-2",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
        }
        status, rh, raw = http_request(port, "POST", "/v1/chat/completions", obj=payload)
        s.check("chat SSE 200 + content-type",
                status == 200 and rh.get("content-type", "").startswith("text/event-stream"), rh)
        payloads = sse_payloads(raw)
        s.check("chat SSE every line data:", payloads is not None, raw[:300])
        if payloads:
            s.check_eq("chat SSE terminates with [DONE]", payloads[-1], "[DONE]")
            chunks = sse_json_chunks(raw)
            s.check("chat SSE chunks object",
                    all(c.get("object") == "chat.completion.chunk" for c in chunks), chunks[:2])
            s.check_eq("chat SSE first delta role", chunks[0]["choices"][0]["delta"].get("role"), "assistant")
            reasons = []
            content = ""
            finish_idx = None
            tool_deltas = []
            for i, c in enumerate(chunks):
                if not c.get("choices"):
                    continue
                ch = c["choices"][0]
                d = ch.get("delta", {})
                if d.get("reasoning_content"):
                    reasons.append(i)
                if d.get("content"):
                    content += d["content"]
                if d.get("tool_calls"):
                    tool_deltas.extend(d["tool_calls"])
                if ch.get("finish_reason") is not None:
                    finish_idx = i
                    s.check_eq("chat SSE finish_reason stop", ch["finish_reason"], "stop")
            s.check("chat SSE reasoning before content",
                    len(reasons) >= 1 and finish_idx is not None and max(reasons) < finish_idx,
                    f"reasoning_chunks={reasons} finish={finish_idx}")
            s.check_eq("chat SSE aggregated content", content, "Hello world")
            s.check_eq("chat SSE no tool calls", tool_deltas, [])
            if finish_idx is not None:
                after = chunks[finish_idx + 1:]
                usage_chunks = [c for c in after if c.get("choices") == []]
                s.check("chat SSE single usage chunk after finish",
                        len(usage_chunks) == 1 and len(after) == 1, after)
                if usage_chunks:
                    u = usage_chunks[0]["usage"]
                    s.check("chat SSE usage totals",
                            u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"], u)
                finish_chunk = chunks[finish_idx]
                s.check("chat SSE finish chunk has no nonstandard usage field",
                        "usage" not in finish_chunk["choices"][0]
                        and "usage" not in finish_chunk, finish_chunk)

        # --- chat SSE without include_usage: no extra choices:[] chunk ---
        fake.set_seq(text_seq(tok, "Hi"))
        status, _, raw = http_request(port, "POST", "/v1/chat/completions", obj={
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16, "temperature": 0, "stream": True,
        })
        payloads = sse_payloads(raw) or []
        chunks = sse_json_chunks(raw)
        s.check("chat SSE without include_usage has no empty choices chunk",
                status == 200 and payloads and payloads[-1] == "[DONE]"
                and all(c.get("choices") for c in chunks), [c.get("choices") for c in chunks])

        # --- max_tokens length finish ---
        fake.set_seq(text_seq(tok, "one two three four five six seven eight"))
        status, _, body, _ = json_request(port, "POST", "/v1/chat/completions", obj={
            "messages": [{"role": "user", "content": "count"}],
            "max_tokens": 3, "temperature": 0,
        })
        s.check("chat max_tokens length finish",
                status == 200 and body["choices"][0]["finish_reason"] == "length"
                and body["usage"]["completion_tokens"] == 3, body)

        # --- completions non-stream with stop ---
        fake.set_seq(tok_ids(tok, "Hello world") + [EOS])
        status, _, body, raw = json_request(port, "POST", "/v1/completions", obj={
            "prompt": "hi", "max_tokens": 16, "temperature": 0, "stop": ["world"],
        })
        s.check("completions nonstream 200", status == 200, raw)
        if status == 200:
            s.check("completions nonstream shape",
                    body.get("object") == "text_completion" and body.get("id", "").startswith("cmpl-")
                    and body["choices"][0]["text"] == "Hello " and "world" not in body["choices"][0]["text"]
                    and body["choices"][0]["finish_reason"] == "stop", body)

        # --- completions SSE with stop and marker stripping ---
        fake.set_seq(tok_ids(tok, "Hello world") + [EOS])
        status, rh, raw = http_request(port, "POST", "/v1/completions", obj={
            "prompt": "hi", "max_tokens": 16, "temperature": 0,
            "stop": ["world"], "stream": True, "stream_options": {"include_usage": True},
        })
        payloads = sse_payloads(raw)
        s.check("completions SSE 200", status == 200 and rh.get("content-type", "").startswith("text/event-stream"))
        s.check("completions SSE lines valid", payloads is not None, raw[:300])
        if payloads:
            s.check_eq("completions SSE [DONE]", payloads[-1], "[DONE]")
            chunks = [json.loads(x) for x in payloads[:-1]]
            text = ""
            finish = None
            usage_count = 0
            for c in chunks:
                if c.get("object") != "text_completion":
                    s.check("completions SSE object", False, c)
                if c.get("choices") == []:
                    usage_count += 1
                    continue
                ch = c["choices"][0]
                text += ch.get("text", "")
                if ch.get("finish_reason") is not None:
                    finish = ch["finish_reason"]
            s.check_eq("completions SSE text", text, "Hello ")
            s.check_eq("completions SSE finish stop", finish, "stop")
            s.check_eq("completions SSE usage chunk", usage_count, 1)
            s.check("completions SSE does not leak stop string", b"world" not in raw)

        # --- responses nonstream ---
        fake.set_seq(text_seq(tok, "Hello"))
        status, _, body, raw = json_request(port, "POST", "/v1/responses", obj={
            "input": "hi", "max_output_tokens": 8, "instructions": "Be kind.",
        })
        s.check("responses nonstream 200", status == 200, raw)
        if status == 200:
            s.check("responses nonstream shape",
                    body.get("object") == "response" and body.get("status") == "completed"
                    and body.get("output_text") == "Hello"
                    and body.get("output")[0]["type"] == "message"
                    and body["output"][0]["content"][0]["text"] == "Hello"
                    and body["usage"]["total_tokens"] == body["usage"]["input_tokens"] + body["usage"]["output_tokens"]
                    and body.get("error") is None, body)

        # --- tool calls: chat SSE + responses nonstream ---
        tool_json = '{"name":"get_weather","args":{"city":"Paris"}}'
        tool_seq = [TOOL_JSON] + tok_ids(tok, tool_json) + [END_MESSAGE, EOS]
        tool_payload = {
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": [{"type": "function", "function": {
                "name": "get_weather", "parameters": {"type": "object"}}}],
            "tool_choice": "auto", "stream": True, "max_tokens": 64, "temperature": 0,
        }
        fake.set_seq(tool_seq)
        status, _, raw = http_request(port, "POST", "/v1/chat/completions", obj=tool_payload)
        _, _, tool_deltas, finish = chat_sse_summary(raw)
        s.check("chat tool SSE finish tool_calls", finish == "tool_calls", finish)
        s.check("chat tool SSE delta shape",
                len(tool_deltas) == 1 and tool_deltas[0]["index"] == 0
                and tool_deltas[0]["id"].startswith("call_")
                and tool_deltas[0]["function"]["name"] == "get_weather"
                and tool_deltas[0]["function"]["arguments"] == '{"city":"Paris"}', tool_deltas)

        fake.set_seq(tool_seq)
        status, _, body, raw = json_request(port, "POST", "/v1/responses", obj={
            "input": "weather?",
            "tools": [{"type": "function", "name": "get_weather",
                       "parameters": {"type": "object"}}],
            "max_output_tokens": 32,
        })
        s.check("responses tool call 200", status == 200, raw)
        if status == 200:
            types = [o.get("type") for o in body.get("output", [])]
            fc = next((o for o in body["output"] if o.get("type") == "function_call"), None)
            s.check("responses tool output shape",
                    types == ["function_call"] and fc is not None
                    and fc["name"] == "get_weather"
                    and fc["arguments"] == '{"city":"Paris"}'
                    and fc["call_id"].startswith("call_"), body)

        # --- metrics reflect requests/tokens/errors ---
        status, rh, raw = http_request(port, "GET", "/metrics")
        text = raw.decode("utf-8", "replace")
        s.check("metrics 200 prometheus text",
                status == 200 and rh.get("content-type", "").startswith("text/plain")
                and "# TYPE neutrino_requests_total counter" in text, rh)
        m_tokens = re.search(r"^neutrino_tokens_total (\d+)$", text, re.M)
        s.check("metrics tokens advanced", m_tokens is not None and int(m_tokens.group(1)) > 0, m_tokens)
        s.check("metrics records invalid_json errors",
                re.search(r'^neutrino_errors_total\{code="invalid_json"\} \d+$', text, re.M) is not None,
                "\n".join(ln for ln in text.splitlines() if "errors_total" in ln))
        s.check("metrics requests labelled", 'neutrino_requests_total{method="POST",endpoint="chat_completions",status="200"}' in text)
        s.check("metrics in-flight gauge zero", "neutrino_requests_in_flight 0" in text)
        s.check("metrics cancellation counter present", "neutrino_cancelled_requests_total" in text)

        # --- concurrent clients ---
        fixed = text_seq(tok, "ok")
        fake.set_seq(fixed)
        results = []
        errors = []
        barrier = threading.Barrier(7)

        def worker():
            try:
                barrier.wait(timeout=5)
                st, _, bd, rw = json_request(port, "POST", "/v1/chat/completions", obj={
                    "messages": [{"role": "user", "content": "concurrent"}],
                    "max_tokens": 16, "temperature": 0,
                }, timeout=10)
                results.append((st, (bd or {}).get("choices", [{}])[0].get("message", {}).get("content")))
            except Exception as e:  # noqa: BLE001
                errors.append(f"{type(e).__name__}: {e}")

        threads = [threading.Thread(target=worker) for _ in range(7)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
        s.check("concurrent clients all succeed",
                not errors and len(results) == 7 and all(r == (200, "ok") for r in results),
                f"results={results} errors={errors}")
        with srv.active_lock:
            s.check_eq("no active generations after concurrent clients", srv.active_generations, 0)

        # --- generator-level cancellation + lock release ---
        fake_c = FakeEngine()
        fake_c.set_seq(text_seq(tok, "Hello world"))
        gen_c = nv.Generator(fake_c, tok)
        cancel = threading.Event()
        it = gen_c.generate_stream(
            [{"role": "user", "content": "hi"}], reasoning_effort="none",
            enable_thinking=False, max_tokens=32, temperature=0, cancel=cancel)
        first = next(it)
        s.check("generator cancel first event delta",
                first.get("type") == "delta" and bool(first.get("text")), first)
        cancel.set()
        try:
            next(it)
            s.check("generator raises GenerationCancelled", False, "no exception")
        except nv.GenerationCancelled:
            s.check("generator raises GenerationCancelled", True)
        s.check("generator lock released after cancel", gen_c._lock.acquire(False))
        gen_c._lock.release()

        # --- generator seeded determinism / temperature=0 argmax ---
        class MultiEngine:
            max_seq = 128
            backend = "cpu"
            backend_info = "fake-multi"

            def reset(self):  # noqa: D401
                pass

            def step(self, token, want_logits=True):
                if not want_logits:
                    return None
                arr = np.zeros(nv.VOCAB_SIZE, dtype=np.float32)
                for tid, val in ((100, 1.0), (101, 2.0), (102, 0.5), (103, 1.5)):
                    arr[tid] = val
                return arr

        def gen_ids(seed, temp, top_p=0.95, steps=20):
            eng = MultiEngine()
            g = nv.Generator(eng, tok)
            out = []
            for ev in g.generate_stream(
                    [{"role": "user", "content": "hi"}], reasoning_effort="none",
                    enable_thinking=False, max_tokens=steps, temperature=temp,
                    top_p=top_p, seed=seed):
                if ev.get("type") == "done":
                    out = ev["result"].generated_ids
            return out

        g1 = gen_ids(42, 1.0)
        g2 = gen_ids(42, 1.0)
        g3 = gen_ids(43, 1.0)
        s.check("generator seeded sequences equal", g1 == g2, (g1, g2))
        s.check("generator different seeds diverge", g1 != g3, (g1[:8], g3[:8]))
        greedy = gen_ids(1, 0.0, steps=10)
        s.check("generator temperature=0 always argmax", set(greedy) == {101}, set(greedy))

    # ================= cancellation on client disconnect ===================
    with fake_server(tok, max_seq=512, default_effort="none", default_max_tokens=256,
                     queue_timeout=5.0, client_timeout=5.0) as (srv, fake):
        port = srv.server_address[1]
        long_seq = [tok_ids(tok, "a")[0]] * 400 + [EOS]
        fake.set_seq(long_seq)

        def slow_hook(engine, token):
            time.sleep(0.01)

        fake.hook = slow_hook
        body = json.dumps({
            "messages": [{"role": "user", "content": "stream forever"}],
            "max_tokens": 256, "temperature": 0, "stream": True,
        }).encode()
        raw_req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n".encode()
            + b"Connection: close\r\n\r\n" + body)
        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        sock.sendall(raw_req)
        got = b""
        deadline = time.monotonic() + 3
        while b"data:" not in got and time.monotonic() < deadline:
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                break
            if not chunk:
                break
            got += chunk
        sock.close()
        s.check("disconnect test received initial SSE bytes", b"data:" in got, got[:200])
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with srv.active_lock:
                active = srv.active_generations
            if active == 0 and srv.metrics.cancelled >= 1:
                break
            time.sleep(0.05)
        with srv.active_lock:
            active = srv.active_generations
        s.check("client disconnect cancels generation", srv.metrics.cancelled >= 1,
                f"cancelled={srv.metrics.cancelled} active={active}")
        s.check_eq("active generations back to 0 after disconnect", active, 0)

    # ================= queue timeout (429) ==================================
    with fake_server(tok, default_effort="none", default_max_tokens=8,
                     queue_timeout=0.2, client_timeout=5.0) as (srv, fake):
        port = srv.server_address[1]
        fake.set_seq(text_seq(tok, "Hi"))
        release = threading.Event()
        entered = threading.Event()

        def block_hook(engine, token):
            if not entered.is_set():
                entered.set()
                release.wait(5.0)

        fake.hook = block_hook
        holder = {}

        def first_request():
            try:
                holder["res"] = json_request(port, "POST", "/v1/chat/completions", obj={
                    "messages": [{"role": "user", "content": "first"}],
                    "max_tokens": 8, "temperature": 0,
                }, timeout=10)
            except Exception as e:  # noqa: BLE001
                holder["err"] = f"{type(e).__name__}: {e}"

        t = threading.Thread(target=first_request)
        t.start()
        try:
            s.check("first request entered generation", entered.wait(timeout=3.0))
            t0 = time.monotonic()
            status, rh, body, _ = json_request(port, "POST", "/v1/chat/completions", obj={
                "messages": [{"role": "user", "content": "second"}],
                "max_tokens": 8, "temperature": 0,
            })
            dt = time.monotonic() - t0
            s.check("queued request gets 429 envelope",
                    is_error_envelope(status, body, 429, "queue_timeout"), body)
            s.check("429 carries Retry-After header", rh.get("retry-after") == "1", rh.get("retry-after"))
            s.check("429 returned promptly", 0.15 <= dt <= 2.5, f"elapsed={dt:.3f}s")
        finally:
            release.set()
            t.join(timeout=10)
        if "res" in holder:
            status, _, body, _ = holder["res"]
            s.check("first request completes after queue wait",
                    status == 200 and body["choices"][0]["message"]["content"] == "Hi",
                    holder.get("err") or body)
        else:
            s.check("first request completes after queue wait", False, holder.get("err", "no response"))
        with srv.active_lock:
            s.check_eq("queue server active generations returns to 0", srv.active_generations, 0)

    # ================= auth, CORS origin, body limits, ceiling ==============
    with fake_server(tok, default_effort="none", default_max_tokens=16,
                     api_key="s3cret", queue_timeout=2.0, cors_origin="https://example.test",
                     max_body_bytes=2048, max_new_ceiling=8, client_timeout=5.0) as (srv, fake):
        port = srv.server_address[1]
        auth = {"Authorization": "Bearer s3cret"}

        status, rh, body, _ = json_request(port, "GET", "/health")
        s.check("auth: health unauthenticated", status == 200, body)
        s.check("auth: custom CORS origin", rh.get("access-control-allow-origin") == "https://example.test"
                and rh.get("vary") == "Origin", rh)
        status, _, _, _ = json_request(port, "GET", "/metrics")
        s.check("auth: metrics unauthenticated", status == 200)

        status, rh, body, _ = json_request(port, "GET", "/v1/models")
        s.check("auth: missing key 401 envelope",
                is_error_envelope(status, body, 401, "invalid_api_key")
                and rh.get("www-authenticate") == "Bearer"
                and rh.get("access-control-allow-origin") == "https://example.test", body)
        status, _, body, _ = json_request(port, "GET", "/v1/models",
                                          headers={"Authorization": "Bearer wrong"})
        s.check("auth: wrong bearer 401", is_error_envelope(status, body, 401, "invalid_api_key"), body)
        status, _, body, _ = json_request(port, "GET", "/v1/models",
                                          headers={"Authorization": "Basic s3cret"})
        s.check("auth: non-bearer scheme 401", is_error_envelope(status, body, 401, "invalid_api_key"), body)
        status, _, body, _ = json_request(port, "GET", "/v1/models", headers=auth)
        s.check("auth: bearer accepted", status == 200 and body["data"][0]["id"] == "neutrino-2")
        status, _, body, _ = json_request(port, "GET", "/v1/models", headers={"X-API-Key": "s3cret"})
        s.check("auth: X-API-Key accepted", status == 200 and body["data"][0]["id"] == "neutrino-2")
        # case-insensitive bearer scheme
        status, _, body, _ = json_request(port, "GET", "/v1/models",
                                          headers={"Authorization": "bearer s3cret"})
        s.check("auth: lowercase bearer accepted", status == 200)
        # OPTIONS is unauthenticated
        status, rh, raw = http_request(port, "OPTIONS", "/v1/chat/completions")
        s.check("auth: OPTIONS unauthenticated custom origin",
                status == 204 and raw == b""
                and rh.get("access-control-allow-origin") == "https://example.test", rh)
        # auth checked before JSON parsing (Connection: close avoids unread-body noise)
        status, _, body, _ = json_request(port, "POST", "/v1/chat/completions", raw=b"{bad json",
                                          headers={"Connection": "close"})
        s.check("auth: checked before body parsing", is_error_envelope(status, body, 401, "invalid_api_key"), body)
        # auth checked before body size / content validation
        status, _, body, _ = json_request(port, "POST", "/v1/chat/completions", raw=b"x" * 5000,
                                          headers={"Connection": "close"})
        s.check("auth: checked before body size", is_error_envelope(status, body, 401, "invalid_api_key"), body)

        # 413 via advertised Content-Length over limit
        big = b'{"messages":[{"role":"user","content":"' + b"x" * 3000 + b'"}]}'
        status, _, body, _ = json_request(port, "POST", "/v1/chat/completions", raw=big,
                                          headers={**auth, "Content-Type": "application/json"})
        s.check("custom max-body-bytes returns 413", is_error_envelope(status, body, 413, "request_too_large"), body)
        # huge declared Content-Length is rejected without sending a body
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Authorization", "Bearer s3cret")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(32 * 1024 * 1024))
        conn.endheaders()
        resp = conn.getresponse()
        raw_body = resp.read()
        st = resp.status
        conn.close()
        try:
            parsed_big = json.loads(raw_body.decode())
        except Exception:  # noqa: BLE001
            parsed_big = None
        s.check("huge Content-Length rejected 413", is_error_envelope(st, parsed_big, 413, "request_too_large"),
                f"status={st} body={raw_body[:200]}")

        # chunked transfer accepted
        chat_body = json.dumps({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4, "temperature": 0,
        }).encode()
        fake.set_seq(text_seq(tok, "Hi"))
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/v1/chat/completions", body=iter([chat_body[:10], chat_body[10:]]),
                     headers={**auth, "Content-Type": "application/json"}, encode_chunked=True)
        resp = conn.getresponse()
        chunked_raw = resp.read()
        chunked_status = resp.status
        conn.close()
        try:
            chunked_json = json.loads(chunked_raw.decode())
        except Exception:  # noqa: BLE001
            chunked_json = None
        s.check("valid chunked request accepted",
                chunked_status == 200 and isinstance(chunked_json, dict)
                and chunked_json.get("choices", [{}])[0].get("message", {}).get("content") == "Hi",
                f"status={chunked_status} body={chunked_raw[:200]}")

        # malformed chunked body -> 400 invalid_body
        raw_bad_chunk = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\nAuthorization: Bearer s3cret\r\n"
            b"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n"
            b"Connection: close\r\n\r\nZZ\r\n")
        sock = socket.create_connection(("127.0.0.1", port), timeout=3)
        sock.sendall(raw_bad_chunk)
        resp_raw = b""
        try:
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                resp_raw += chunk
        except socket.timeout:
            pass
        sock.close()
        head, _, body_part = resp_raw.partition(b"\r\n\r\n")
        bad_status = None
        m = re.match(rb"HTTP/1\.\d+\s+(\d+)", head)
        if m:
            bad_status = int(m.group(1))
        try:
            bad_json = json.loads(body_part.decode())
        except Exception:  # noqa: BLE001
            bad_json = None
        s.check("malformed chunked request 400 invalid_body",
                is_error_envelope(bad_status, bad_json, 400, "invalid_body"),
                f"status={bad_status} body={body_part[:200]!r}")

        # server still healthy after 413/400
        status, _, body, _ = json_request(port, "GET", "/v1/models", headers=auth)
        s.check("server healthy after rejected bodies", status == 200, body)

        # max_new_ceiling clamps generation length
        fake.set_seq(text_seq(tok, "one two three four five six seven eight nine ten"))
        status, _, body, raw = json_request(port, "POST", "/v1/chat/completions", obj={
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1000, "temperature": 0,
        }, headers=auth)
        s.check("max_new_ceiling clamps max_tokens",
                status == 200 and body["usage"]["completion_tokens"] <= 8
                and body["choices"][0]["finish_reason"] == "length", body)


# ---------------------------------------------------------------------------
# Portability scan
# ---------------------------------------------------------------------------
def suite_portability(s: Suite, report: dict) -> None:
    findings = []
    needle = "/home/"
    patterns = ["scripts/*.sh", "scripts/*.py", "tests/*.cpp", "tests/*.py", "tools/*.py"]
    for pat in patterns:
        for p in sorted(ROOT.glob(pat)):
            if p.name == "test_harness.py":
                continue
            try:
                lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for i, line in enumerate(lines, 1):
                if needle in line:
                    findings.append({
                        "severity": "warning",
                        "file": str(p.relative_to(ROOT)),
                        "line": i,
                        "issue": "hardcoded absolute home path",
                        "text": line.strip()[:160],
                    })
    report["portability"] = findings
    s.check("portability scan completed", True, f"{len(findings)} hardcoded home path finding(s)")
    wrapper = SCRIPTS / "swarm_test.sh"
    if s.check("scripts/swarm_test.sh exists", wrapper.exists()):
        wtext = wrapper.read_text(encoding="utf-8")
        s.check("swarm_test.sh has no hardcoded home path", needle not in wtext)
        s.check("swarm_test.sh is executable", os.access(wrapper, os.X_OK),
                oct(wrapper.stat().st_mode & 0o777))
        proc = subprocess.run(["sh", "-n", str(wrapper)], capture_output=True, text=True)
        s.check("swarm_test.sh passes sh -n", proc.returncode == 0, proc.stderr[:300])
        s.check("swarm_test.sh invokes harness with forwarded args",
                'tests/test_harness.py "$@"' in wtext)
    # report-only informational checks for repo tooling hygiene
    for name, cond, detail in (
        ("scripts/verify_all.sh has no hardcoded home path",
         not any(f["file"] == "scripts/verify_all.sh" for f in findings),
         "reported above; not failing fast mode"),
        ("scripts/install_local.sh has no hardcoded home path",
         not any(f["file"] == "scripts/install_local.sh" for f in findings),
         "reported above; not failing fast mode"),
    ):
        s.check(name, True, detail if not cond else "ok")


# ---------------------------------------------------------------------------
# Optional heavy suites
# ---------------------------------------------------------------------------
def suite_gpu(s: Suite) -> None:
    graph = ROOT / "build" / "test_graph"
    bench = ROOT / "build" / "bench_graph"
    if not s.check("build/test_graph exists", graph.exists()):
        return
    rc, out, dt = run_cmd([str(graph), str(WEIGHTS)], timeout=900)
    s.output += f"$ test_graph\n{out[-3000:]}\n"
    s.check("test_graph exits 0", rc == 0, f"rc={rc} elapsed={dt:.1f}s\n{out[-1200:]}")
    if not s.check("build/bench_graph exists", bench.exists()):
        return
    rc2, out2, dt2 = run_cmd([str(bench), "1024", "0", "2"], timeout=900)
    s.output += f"$ bench_graph 1024 0 2\n{out2[-3000:]}\n"
    s.check("bench_graph brief exits 0", rc2 == 0, f"rc={rc2} elapsed={dt2:.1f}s\n{out2[-1200:]}")


def suite_needle(s: Suite) -> None:
    script = SCRIPTS / "needle_test.py"
    if not s.check("scripts/needle_test.py exists", script.exists()):
        return
    rc, out, dt = run_cmd([PY, str(script)], timeout=1800)
    s.output = out[-6000:]
    s.check("needle_test exits 0", rc == 0, f"rc={rc} elapsed={dt:.1f}s\n{out[-1500:]}")


def suite_server_full(s: Suite) -> None:
    rc, out, dt = run_cmd([PY, str(ROOT / "tests" / "test_server.py")], timeout=1800)
    s.output = out[-6000:]
    s.check("tests/test_server.py exits 0", rc == 0, f"rc={rc} elapsed={dt:.1f}s\n{out[-1500:]}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def print_summary(suites: list[Suite], report_path: Path, report: dict) -> None:
    print("\n== swarm test summary ==")
    header = f"{'SUITE':<22} {'STATUS':<7} {'TIME':>8} {'CHECKS':>14}  DETAIL"
    print(header)
    print("-" * len(header))
    for s in suites:
        passed = sum(1 for c in s.checks if c["status"] == "pass")
        failed = sum(1 for c in s.checks if c["status"] == "fail")
        checks = f"{passed} ok, {failed} fail"
        if s.status == "skip":
            detail = s.skip_reason or "skipped"
        elif s.status == "fail":
            bad = next((c["name"] for c in s.checks if c["status"] == "fail"), "exception")
            detail = bad
        else:
            detail = "ok"
        print(f"{s.name:<22} {s.status.upper():<7} {s.duration_s:>7.2f}s {checks:>14}  {detail[:80]}")
    summary = report["summary"]
    print(f"\nTotals: {summary['passed']} passed, {summary['failed']} failed, "
          f"{summary['skipped']} skipped in {summary['duration_s']:.2f}s")
    findings = report.get("portability", [])
    if findings:
        print(f"\nPortability findings (report-only, {len(findings)}):")
        for f in findings:
            print(f"  - {f['file']}:{f['line']}: {f['issue']}: {f['text']}")
    failures = [s for s in suites if s.status == "fail"]
    if failures:
        print("\nFailure details:")
        for s in failures:
            print(f"\n[{s.name}]")
            if s.error:
                print(s.error.rstrip())
            for c in s.checks:
                if c["status"] == "fail":
                    print(f"  FAIL {c['name']}: {c['detail']}")
            if s.output and not s.error:
                tail = "\n".join(s.output.strip().splitlines()[-15:])
                if tail:
                    print(f"  output tail:\n{tail}")
    print(f"\nJSON report: {report_path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline swarm test harness for neutrino-linux")
    ap.add_argument("--json", default=str(REPORT_DEFAULT), metavar="PATH",
                    help=f"write JSON report here (default: {REPORT_DEFAULT})")
    ap.add_argument("--gpu", action="store_true",
                    help="run real-weight GPU graph test and brief graph benchmark")
    ap.add_argument("--server-full", action="store_true",
                    help="run tests/test_server.py with real weights (slow)")
    ap.add_argument("--needle", action="store_true",
                    help="run scripts/needle_test.py (real model, long)")
    ap.add_argument("--full", action="store_true",
                    help="enable --gpu, --server-full and --needle")
    ap.add_argument("--skip-subprocess", action="store_true",
                    help="skip test_kernels/test_frontend/test_fuzz subprocess suites")
    args = ap.parse_args(argv)

    if args.full:
        args.gpu = args.server_full = args.needle = True

    suites: list[Suite] = []
    report: dict = {}

    # --- subprocess unit suites ---
    for name, fn in (
        ("unit_kernels", lambda s: suite_binary(s, "test_kernels", "build/test_kernels",
                                                expect="all synthetic kernel tests passed")),
        ("unit_frontend", lambda s: suite_script(s, "tests/test_frontend.py",
                                                 expect="frontend tests passed")),
        ("unit_fuzz", lambda s: suite_script(s, "tests/test_fuzz.py",
                                             expect="FUZZ TESTS PASSED")),
    ):
        s = Suite(name, required=not args.skip_subprocess)
        suites.append(s)
        if args.skip_subprocess:
            s.status = "skip"
            s.skip_reason = "--skip-subprocess"
        else:
            run_suite(s, fn)

    # --- always-on offline suites ---
    for name, fn in (("adversarial_python", suite_adversarial),
                     ("http_fake_server", suite_http),
                     ("portability", lambda s: suite_portability(s, report))):
        s = Suite(name, required=True)
        suites.append(s)
        run_suite(s, fn)

    # --- optional real-model suites ---
    optional = [
        ("gpu_graph", "--gpu", args.gpu, suite_gpu),
        ("server_full", "--server-full", args.server_full, suite_server_full),
        ("needle", "--needle", args.needle, suite_needle),
    ]
    for name, flag, enabled, fn in optional:
        s = Suite(name, required=enabled)
        suites.append(s)
        if enabled:
            run_suite(s, fn)
        else:
            s.status = "skip"
            s.skip_reason = f"pass {flag} or --full to enable"

    total_duration = sum(s.duration_s for s in suites)
    summary = {
        "passed": sum(1 for s in suites if s.status == "pass"),
        "failed": sum(1 for s in suites if s.status == "fail"),
        "skipped": sum(1 for s in suites if s.status == "skip"),
        "duration_s": round(total_duration, 4),
        "fast_mode": not (args.gpu or args.server_full or args.needle),
    }
    report.update({
        "harness": "tests/test_harness.py",
        "version": nv.VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": ".",
        "python": os.path.basename(sys.executable),
        "flags": {
            "gpu": bool(args.gpu), "server_full": bool(args.server_full),
            "needle": bool(args.needle), "full": bool(args.full),
        },
        "summary": summary,
        "suites": [s.to_dict() for s in suites],
        "portability": report.get("portability", []),
    })
    report_path = Path(args.json)
    if not report_path.is_absolute():
        report_path = Path.cwd() / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    # keep committed reports free of machine-specific absolute paths
    report_text = report_text.replace(str(ROOT), "<repo>").replace(str(Path.home()), "~")
    report_path.write_text(report_text, encoding="utf-8")

    print_summary(suites, report_path, report)
    failed_required = any(s.status == "fail" and s.required for s in suites)
    return 1 if failed_required else 0


if __name__ == "__main__":
    raise SystemExit(main())
