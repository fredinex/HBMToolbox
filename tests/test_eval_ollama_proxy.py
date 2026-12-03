"""The eval harness's Ollama proxy: the model sees bare tool names, Claude Code the full ones."""

import http.server
import json
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts-mcp" / "eval"))
import ollama_proxy  # noqa: E402

TOOL = {"name": "mcp__hbmtoolbox__open_deck", "input_schema": {"type": "object"}}
CALL = {"type": "tool_use", "id": "t1", "name": "open_deck", "input": {"path": "a.k"}}


@pytest.fixture
def upstream():
    """A fake Ollama that answers every tool list with a call to its first tool, by the
    name it was given, and keeps the requests it saw."""
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append(request)
            call = dict(CALL, name=request["tools"][0]["name"])
            if request.get("stream"):
                events = [{"type": "message_start", "message": {"content": []}},
                          {"type": "content_block_start", "index": 0, "content_block": call},
                          {"type": "message_stop"}]
                data = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n"
                               for e in events).encode()
                kind = "text/event-stream"
            else:
                data = json.dumps({"content": [call], "stop_reason": "tool_use"}).encode()
                kind = "application/json"
            self.send_response(200)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url, stop = ollama_proxy.start(f"http://127.0.0.1:{server.server_address[1]}")
    yield url, seen
    stop()
    server.shutdown()
    server.server_close()


def post(url, body):
    request = urllib.request.Request(url + "/v1/messages?beta=true", json.dumps(body).encode(),
                                     {"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read().decode()


def test_the_model_sees_bare_names_in_tools_and_history(upstream):
    url, seen = upstream
    earlier = dict(CALL, name="mcp__hbmtoolbox__open_deck")
    post(url, {"tools": [TOOL], "messages": [
        {"role": "user", "content": "open a.k"},
        {"role": "assistant", "content": [earlier]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1"}]}]})
    assert seen[0]["tools"][0]["name"] == "open_deck"
    assert seen[0]["messages"][1]["content"][0]["name"] == "open_deck"


def test_claude_code_gets_the_full_name_back(upstream):
    url, _ = upstream
    answer = json.loads(post(url, {"tools": [TOOL], "messages": []}))
    assert answer["content"][0]["name"] == "mcp__hbmtoolbox__open_deck"


def test_claude_code_gets_the_full_name_back_when_streamed(upstream):
    url, _ = upstream
    stream = post(url, {"tools": [TOOL], "messages": [], "stream": True})
    starts = [json.loads(line[6:]) for line in stream.splitlines()
              if line.startswith("data: ") and "content_block_start" in line]
    assert starts[0]["content_block"]["name"] == "mcp__hbmtoolbox__open_deck"


def test_two_tools_with_one_bare_name_keep_their_prefix():
    body = {"tools": [{"name": "mcp__a__open"}, {"name": "mcp__b__open"}, {"name": "plain"}]}
    assert ollama_proxy.strip_request(body) == {}
    assert [t["name"] for t in body["tools"]] == ["mcp__a__open", "mcp__b__open", "plain"]
