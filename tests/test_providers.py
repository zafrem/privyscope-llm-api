import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from privyscope_llm_api.config import LLMAPIConfig
from privyscope_llm_api.providers import ProviderError, make_provider

KEY = "sk-test-SECRET-1234567890"


class Server:
    """Records requests; replies with the queued (status, json) pairs."""

    def __init__(self, replies):
        outer = self
        self.requests, self.replies = [], list(replies)

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
                status, payload = outer.replies.pop(0)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def cfg(provider, url, **kw):
    return LLMAPIConfig(provider=provider, model="m1", consent=True, base_url=url, **kw)


OPENAI_OK = {"choices": [{"message": {"content": "Y"}, "logprobs": {"content": [
    {"token": "Y", "top_logprobs": [{"token": "Y", "logprob": -0.1}, {"token": "N", "logprob": -3.0}]}]}}],
    "usage": {"prompt_tokens": 40, "completion_tokens": 1}}


def test_openai_request_shape_and_parse():
    srv = Server([(200, OPENAI_OK)])
    try:
        ans = make_provider(cfg("openai", srv.url), KEY).ask("hello")
    finally:
        srv.close()
    r = srv.requests[0]
    assert r["path"] == "/chat/completions" and r["headers"]["authorization"] == f"Bearer {KEY}"
    assert r["body"]["max_completion_tokens"] == 4 and r["body"]["logprobs"] is True
    assert KEY not in json.dumps(r["body"]) and KEY not in r["path"]
    assert ans.logprobs == {"Y": -0.1, "N": -3.0} and (ans.prompt_tokens, ans.completion_tokens) == (40, 1)


def test_gemini_key_is_a_header_not_in_the_url():
    reply = {"candidates": [{"content": {"parts": [{"text": "N"}]},
             "logprobsResult": {"topCandidates": [{"candidates": [
                 {"token": "N", "logProbability": -0.2}, {"token": "Y", "logProbability": -2.0}]}]}}],
             "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 1}}
    srv = Server([(200, reply)])
    try:
        ans = make_provider(cfg("gemini", srv.url), KEY).ask("hello")
    finally:
        srv.close()
    r = srv.requests[0]
    assert r["path"] == "/models/m1:generateContent" and r["headers"]["x-goog-api-key"] == KEY
    assert KEY not in r["path"] and r["body"]["generationConfig"]["responseLogprobs"] is True
    assert ans.text == "N" and ans.logprobs["N"] == -0.2 and ans.prompt_tokens == 30


def test_claude_request_shape_and_hard_answer():
    srv = Server([(200, {"content": [{"type": "text", "text": "Y"}], "usage": {"input_tokens": 25, "output_tokens": 1}})])
    try:
        ans = make_provider(cfg("claude", srv.url), KEY).ask("hello")
    finally:
        srv.close()
    r = srv.requests[0]
    assert r["path"] == "/messages" and r["headers"]["x-api-key"] == KEY
    assert r["headers"]["anthropic-version"] == "2023-06-01" and r["body"]["max_tokens"] == 4
    assert ans.text == "Y" and ans.logprobs is None and ans.prompt_tokens == 25


def test_rejected_optional_fields_are_dropped_and_retried():
    srv = Server([(400, {"error": "logprobs is not supported with this model"}), (200, OPENAI_OK)])
    try:
        make_provider(cfg("openai", srv.url), KEY).ask("hello")
    finally:
        srv.close()
    assert "logprobs" in srv.requests[0]["body"] and "logprobs" not in srv.requests[1]["body"]


def test_error_messages_never_contain_the_key():
    srv = Server([(401, {"error": f"Incorrect API key provided: {KEY}"})])
    try:
        with pytest.raises(ProviderError) as err:
            make_provider(cfg("openai", srv.url), KEY).ask("hello")
    finally:
        srv.close()
    assert KEY not in str(err.value) and "***" in str(err.value) and "401" in str(err.value)


def test_unreachable_server_is_a_provider_error_without_the_key():
    with pytest.raises(ProviderError) as err:
        make_provider(cfg("claude", "http://127.0.0.1:1"), KEY).ask("hello")
    assert KEY not in str(err.value)


def test_empty_key_rejected():
    with pytest.raises(ProviderError):
        make_provider(cfg("claude", "http://x"), "")


CLAUDE_OK = {"content": [{"type": "text", "text": "Y"}], "usage": {"input_tokens": 25, "output_tokens": 1}}


def test_claude_turns_thinking_off_so_a_few_output_tokens_hold_the_answer():
    srv = Server([(200, CLAUDE_OK)])
    try:
        make_provider(cfg("claude", srv.url), KEY).ask("hello")
    finally:
        srv.close()
    assert srv.requests[0]["body"]["thinking"] == {"type": "disabled"}


def test_claude_model_that_cannot_disable_thinking_gets_room_and_low_effort():
    srv = Server([(400, {"error": {"message": "thinking.type.disabled is not supported for this model at any effort level"}}),
                  (200, CLAUDE_OK)])
    try:
        assert make_provider(cfg("claude", srv.url), KEY).ask("hello").text == "Y"
    finally:
        srv.close()
    retry = srv.requests[1]["body"]
    assert "thinking" not in retry and retry["max_tokens"] >= 1024 and retry["output_config"] == {"effort": "low"}


def test_rejected_fields_are_remembered_for_the_next_call():
    srv = Server([(400, {"error": {"message": "temperature is not supported"}}), (200, CLAUDE_OK), (200, CLAUDE_OK)])
    try:
        p = make_provider(cfg("claude", srv.url), KEY)
        p.ask("one")
        p.ask("two")
    finally:
        srv.close()
    assert len(srv.requests) == 3 and "temperature" not in srv.requests[2]["body"]
