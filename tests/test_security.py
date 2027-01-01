#!/usr/bin/env python3
"""Fast hardening / validation tests (no model weights or GPU required)."""
import os
import stat
import subprocess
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
    check_download_script()
    print("security hardening tests passed")


def check_download_script():
    script = ROOT / "scripts" / "download_weights.sh"
    sha = "08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2"
    with tempfile.TemporaryDirectory(prefix="n2-dl-") as td:
        td = Path(td)
        bin_dir = td / "bin"
        bin_dir.mkdir()
        curl_log = td / "curl.log"
        fake_curl = bin_dir / "curl"
        fake_curl.write_text(
            "#!/bin/sh\n"
            "out=\"\"\n"
            "while [ $# -gt 0 ]; do\n"
            "  if [ \"$1\" = \"-o\" ]; then shift; out=\"$1\"; fi\n"
            "  shift\n"
            "done\n"
            "echo curl-called >> \"${DL_LOG}\"\n"
            "printf 'partial-data' > \"$out\"\n"
            "stat -c '%a %n' \"$out\" >> \"${DL_STAT}\"\n"
            "if [ \"${FAKE_CURL_FAIL:-0}\" = 1 ]; then exit 22; fi\n"
            "exit 0\n", encoding="utf-8")
        fake_curl.chmod(0o755)
        good_sha = bin_dir / "sha256sum"
        env = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
               "DL_LOG": str(curl_log), "DL_STAT": str(td / "stat.log")}

        def run(dest):
            return subprocess.run(["sh", str(script), str(dest)], env=env,
                                  capture_output=True, text=True, timeout=15)

        # symlink destination is refused and target untouched
        models = td / "models"
        models.mkdir()
        target = td / "target.bin"
        target.write_bytes(b"keep-me")
        link = models / "neutrino-2-mac.weights"
        link.symlink_to(target)
        r = run(link)
        assert r.returncode != 0 and "symlink" in r.stderr.lower(), (r.returncode, r.stderr)
        assert target.read_bytes() == b"keep-me" and link.is_symlink()
        assert not curl_log.exists(), "curl ran for symlink destination"
        link.unlink()

        # non-regular destination (directory) is refused
        ddir = models / "dir.weights"
        ddir.mkdir()
        r = run(ddir)
        assert r.returncode != 0 and "non-regular" in r.stderr.lower(), (r.returncode, r.stderr)
        assert not curl_log.exists()

        # failed curl cleans temp file, no predictable .part, mode 0600
        dest = models / "neutrino-2-mac.weights"
        r = subprocess.run(["sh", str(script), str(dest)], timeout=15,
                           env={**env, "FAKE_CURL_FAIL": "1"},
                           capture_output=True, text=True)
        assert r.returncode != 0 and not dest.exists(), (r.returncode, r.stdout, r.stderr)
        stat_lines = (td / "stat.log").read_text().splitlines()
        assert len(stat_lines) == 1, stat_lines
        mode, tmp_name = stat_lines[0].split(" ", 1)
        assert mode == "600", mode
        assert Path(tmp_name).parent == models, tmp_name
        assert not tmp_name.endswith(".part"), tmp_name
        assert not Path(tmp_name).exists(), "temporary file left behind"
        assert list(models.iterdir()) == [ddir], list(models.iterdir())

        # checksum mismatch removes temp and leaves destination absent
        (td / "stat.log").unlink()
        r = run(dest)
        assert r.returncode != 0 and "sha256 mismatch" in r.stderr, (r.returncode, r.stderr)
        assert not dest.exists()
        assert not (td / "stat.log").read_text().splitlines()[0].split(" ", 1)[1] == str(dest)
        assert list(models.iterdir()) == [ddir], list(models.iterdir())

        # success path (fake curl + fake sha256sum): checksum then rename, mode 0600
        ddir.rmdir()
        good_sha.write_text(f"#!/bin/sh\nprintf '%s  %s\\n' '{sha}' \"$1\"\n", encoding="utf-8")
        good_sha.chmod(0o755)
        r = run(dest)
        assert r.returncode == 0, (r.stdout, r.stderr)
        assert dest.read_bytes() == b"partial-data" and stat.S_IMODE(dest.stat().st_mode) == 0o600
        assert sorted(p.name for p in models.iterdir()) == [dest.name], list(models.iterdir())


if __name__ == "__main__":
    main()
