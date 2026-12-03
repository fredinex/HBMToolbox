"""A local proxy between Claude Code and Ollama that hides MCP tool-name prefixes.

Claude Code names an MCP tool ``mcp__<server>__<tool>``. With names like that,
qwen3:8b behind Ollama's ``/v1/messages`` thinks, plans the call -- and ends its
turn without making it; the same request with the bare names gets the call every
time. So the proxy sends the model bare names (in the tool list and in the
earlier tool calls of the conversation) and puts the prefix back on the tool
calls it answers with. Everything else passes through unchanged.

    url, stop = start("http://localhost:11434")
    ...                                   # ANTHROPIC_BASE_URL=url
    stop()
"""

from __future__ import annotations

import http.server
import json
import threading
import urllib.error
import urllib.request

HOP_HEADERS = {"transfer-encoding", "content-length", "connection"}


def bare(name: str) -> str:
    """``mcp__hbmtoolbox__open_deck`` -> ``open_deck``; other names unchanged."""
    return name.split("__", 2)[2] if name.startswith("mcp__") and name.count("__") >= 2 else name


def strip_request(body: dict) -> dict[str, str]:
    """Rename the tools of a ``/v1/messages`` request to their bare names, in place;
    return the way back (bare -> full name). Two tools with one bare name keep theirs."""
    tools = body.get("tools") or []
    counts: dict[str, int] = {}
    for tool in tools:
        counts[bare(tool["name"])] = counts.get(bare(tool["name"]), 0) + 1
    back = {bare(t["name"]): t["name"] for t in tools
            if bare(t["name"]) != t["name"] and counts[bare(t["name"])] == 1}
    full = {v: k for k, v in back.items()}
    for tool in tools:
        tool["name"] = full.get(tool["name"], tool["name"])
    for message in body.get("messages") or []:
        if isinstance(message.get("content"), list):
            for block in message["content"]:
                if block.get("type") == "tool_use":
                    block["name"] = full.get(block["name"], block["name"])
    choice = body.get("tool_choice")
    if isinstance(choice, dict) and "name" in choice:
        choice["name"] = full.get(choice["name"], choice["name"])
    return back


def restore_message(message: dict, back: dict[str, str]) -> None:
    """Put the prefix back on the tool calls of a whole (non-streamed) answer."""
    for block in message.get("content") or []:
        if block.get("type") == "tool_use":
            block["name"] = back.get(block["name"], block["name"])


def restore_line(line: bytes, back: dict[str, str]) -> bytes:
    """Put the prefix back on a tool call opened in one server-sent-event line."""
    if not back or not line.startswith(b"data: ") or b'"tool_use"' not in line:
        return line
    event = json.loads(line[6:])
    block = event.get("content_block") or {}
    if block.get("type") != "tool_use":
        return line
    block["name"] = back.get(block["name"], block["name"])
    return b"data: " + json.dumps(event).encode()


def handler(upstream: str) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            back: dict[str, str] = {}
            if self.path.startswith("/v1/messages"):
                request = json.loads(body)
                back = strip_request(request)
                body = json.dumps(request).encode()
            self._forward("POST", body, back)

        def do_GET(self):
            self._forward("GET", None, {})

        def do_HEAD(self):
            self._forward("HEAD", None, {})

        def _forward(self, method: str, body: bytes | None, back: dict[str, str]):
            headers = {"content-type": self.headers.get("content-type") or "application/json"}
            request = urllib.request.Request(upstream + self.path, body, headers, method=method)
            try:
                response = urllib.request.urlopen(request, timeout=3600)
            except urllib.error.HTTPError as exc:
                response = exc
            self.send_response(response.status)
            for key, value in response.headers.items():
                if key.lower() not in HOP_HEADERS:
                    self.send_header(key, value)
            self.send_header("connection", "close")
            if "event-stream" in (response.headers.get("content-type") or ""):
                self.end_headers()
                for line in response:
                    self.wfile.write(restore_line(line.rstrip(b"\n"), back) + b"\n")
                    self.wfile.flush()
                return
            data = response.read()
            if back:
                try:
                    message = json.loads(data)
                    restore_message(message, back)
                    data = json.dumps(message).encode()
                except ValueError:
                    pass
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            if method != "HEAD":
                self.wfile.write(data)

    return Handler


def start(upstream: str) -> tuple[str, callable]:
    """Serve the proxy on a free local port in a daemon thread; return its URL and a stop."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler(upstream.rstrip("/")))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def stop():
        server.shutdown()
        server.server_close()

    return f"http://127.0.0.1:{server.server_address[1]}", stop
