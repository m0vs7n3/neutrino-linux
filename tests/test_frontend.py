#!/usr/bin/env python3
"""Pure-Python frontend tests (tokenizer, template rendering, output parsing)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from neutrino import NeutrinoTokenizer, parse_generated, sample_logits, default_thinking_budget  # noqa: E402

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
print("frontend tests passed")
