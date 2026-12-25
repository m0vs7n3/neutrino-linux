#!/usr/bin/env python3
"""Fast hardening / validation tests (no model weights or GPU required)."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import neutrino as n  # noqa: E402


def expect_api_error(fn, needle=None):
    try:
        fn()
    except n.APIError as e:
        if needle is not None and needle not in str(e):
            raise AssertionError(f"expected {needle!r} in error, got {e}")
        return
    raise AssertionError("expected APIError")


def expect_config_error(fn, needle=None):
    try:
        fn()
    except n.ConfigError as e:
        if needle is not None and needle not in str(e):
            raise AssertionError(f"expected {needle!r} in config error, got {e}")
        return
    raise AssertionError("expected ConfigError")


def main():
    base = {"messages": [{"role": "user", "content": "hi"}]}
    # message content/part validation
    expect_api_error(lambda: n.validate_chat_request(
        {"messages": [{"role": "user", "content": None}]}, default_effort="none", default_max_tokens=8))
    expect_api_error(lambda: n.validate_chat_request(
        {"messages": [{"role": "system", "content": None}]}, default_effort="none", default_max_tokens=8))
    expect_api_error(lambda: n.validate_chat_request(
        {"messages": [{"role": "user", "content": [{"type": "image_url", "url": "x"}]}]},
        default_effort="none", default_max_tokens=8))
    expect_api_error(lambda: n.validate_chat_request(
        {"messages": [{"role": "user", "content": [{"type": "text"}]}]},
        default_effort="none", default_max_tokens=8))
    # assistant tool call with null content remains valid
    r = n.validate_chat_request({
        "messages": [{"role": "assistant", "content": None,
                      "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}],
    }, default_effort="none", default_max_tokens=8)
    assert r["max_tokens"] == 8
    # limits
    expect_api_error(lambda: n.validate_chat_request(
        {**base, "stop": ["x"] * (n.MAX_STOPS + 1)}, default_effort="none", default_max_tokens=8),
        "too many stop")
    expect_api_error(lambda: n.validate_chat_request(
        {**base, "stop": ["x" * (n.MAX_STOP_CHARS + 1)]}, default_effort="none", default_max_tokens=8),
        "stop sequence too long")
    expect_api_error(lambda: n.validate_chat_request(
        {"messages": [{"role": "user", "content": "hi"}] * (n.MAX_MESSAGES + 1)},
        default_effort="none", default_max_tokens=8), "too many messages")
    # JSON strictness
    for bad in ({"x": float("nan")}, {"x": float("inf")}, {"x": "\ud800"}, {"k" * 1: {"a": "\udfff"}}):
        try:
            n.validate_json_value(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"validate_json_value accepted {bad!r}")
    n.validate_json_value({"ok": [1, 2.5, "text", None, True]})
    # chunked/JSON parser constant rejection
    try:
        n.json.loads('{"x": NaN}', parse_constant=n._reject_json_constant)
    except ValueError:
        pass
    else:
        raise AssertionError("NaN JSON constant accepted")
    # config key validation and valid full config
    with tempfile.TemporaryDirectory(prefix="n2-sec-") as td:
        p = Path(td) / "bad.toml"
        p.write_text('api-key = "typo"\n', encoding="utf-8")
        expect_config_error(lambda: n._load_config(p, True), "unknown config key")
        p2 = Path(td) / "ok.toml"
        p2.write_text('host = "127.0.0.1"\nkv_mode = "fp16"\nmax_request_threads = 8\n', encoding="utf-8")
        cfg = n._load_config(p2, True)
        assert cfg["kv_mode"] == "fp16" and cfg["max_request_threads"] == 8
        expect_config_error(lambda: n._load_config(Path(td) / "missing.toml", True), "not found")
    # kv mode validation via settings resolver
    class Args:
        pass
    a = Args()
    a.config = None
    a.cmd = "chat"
    a.weights = None
    a.lib = None
    a.ctx = None
    a.threads = None
    a.backend = None
    a.kv_mode = "bogus"
    a.effort = None
    a.max_tokens = None
    expect_config_error(lambda: n.resolve_settings(a), "kv_mode")
    print("security hardening tests passed")


if __name__ == "__main__":
    main()
