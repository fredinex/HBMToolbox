"""Start the MCP server a task directory asks for -- for Antigravity (``agy``).

``agy`` reads its MCP servers from one global file, not from a per-session
config as ``claude --mcp-config`` does. ``run_eval.py --agy`` registers this
launcher there for the length of a run; each session's server is then the one
the ``mcp.json`` in the session's directory (the working directory, or
``$HBMTOOLBOX_EVAL_TASK``) names.
"""

import json
import os
from pathlib import Path

task = Path(os.environ.get("HBMTOOLBOX_EVAL_TASK") or Path.cwd())
server = json.loads((task / "mcp.json").read_text())["mcpServers"]["hbmtoolbox"]
os.environ.update(server.get("env", {}))
os.execv(server["command"], [server["command"], *server["args"]])
