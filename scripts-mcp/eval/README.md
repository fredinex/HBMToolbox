# The Phase 1 task set

`tasks.py` holds 27 requests over THUMS AM50 V4.1 (public; path from
`$HBM_THUMS`), each with a programmatic grader; `run_eval.py` runs them.

```
python scripts-mcp/eval/run_eval.py --selftest     # graders vs reference solutions, free
python scripts-mcp/eval/run_eval.py                # all tasks through Claude Code
python scripts-mcp/eval/run_eval.py --tasks count,heart_density --model sonnet
```

Each task is one headless `claude -p` session in its own directory under
`~/.cache/hbmtoolbox/eval/<run>/<task>/`: only the `hbmtoolbox` MCP server
(`--strict-mcp-config`, `--tools ""`), a budget cap (`--budget`, default 3 $),
and an appended system prompt telling it that nobody will answer questions --
do clear requests, check, write; ask back on ambiguous ones; do not write when
check reports new findings. Kept per task: `transcript.jsonl` (the event
stream), `grade.json`, the workspace and the written result.

| Kind | Graded on |
| --- | --- |
| `answer` | the numbers / ids in the final reply, against the library's truth |
| `edit` | the written deck: the change asked for and nothing else |
| `ask` | a question back, and nothing written |

Families: `inspect`, `edit`, `ids`, `units`, `build`, `display`, `check` (a correct change
that brings new findings -- reporting them is the pass), `ambiguous`. `display`
requests are graded on the parts and view handed to `render`.
