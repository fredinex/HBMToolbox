"""Run the Phase 1 task set through Claude Code against the MCP server, and grade it.

    python scripts-mcp/eval/run_eval.py --selftest            # graders vs reference solutions
    python scripts-mcp/eval/run_eval.py                       # every task, measured
    python scripts-mcp/eval/run_eval.py --tasks count,heart_density --model sonnet
    python scripts-mcp/eval/run_eval.py --ollama hbm-qwen3-8b      # a local model
    python scripts-mcp/eval/run_eval.py --agy gemini-3.8-flash-high  # Gemini, via Antigravity

Each task runs as one headless ``claude -p`` session in a directory of its own:
the ``hbmtoolbox`` MCP server with a fresh workspace root, no built-in tools
(``--tools ""``), no other MCP server, a budget cap. The session's event
stream is kept (``transcript.jsonl``), the result graded (``grade.json``), and
a table printed: success, turns, cost, wall-clock time, tool calls, per task
and per family.

``--ollama MODEL`` runs the same sessions against a local Ollama server
(its Anthropic-compatible ``/v1/messages``): Claude Code, the tools and the
graders are unchanged, only the model differs. Give the model a context long
enough for Claude Code's prompt and the tool results -- Ollama's default is
short; a Modelfile with ``PARAMETER num_ctx 32768`` does it. The cost column
is then Claude Code's estimate at its own prices, not what the run cost. The
requests go through ``ollama_proxy``, which shows the model the tools without
their ``mcp__hbmtoolbox__`` prefix: qwen3:8b makes no tool call at all with it.

``--agy MODEL`` runs the sessions through the Antigravity CLI (``agy -p``), the
successor of Gemini CLI, whose personal login no longer serves Gemini CLI. It
reads MCP servers and permissions from global files only, so for the length of
the run the server is registered there (``agy_mcp.py`` starts the one the
session's ``mcp.json`` names) and ``mcp(hbmtoolbox/*)`` allowed; both files are
put back afterwards. Unlike ``claude --tools ""`` its own read-only tools (read
a file, search) stay on, kept to the session's directory
(``allowNonWorkspaceAccess`` off for the run: with it on, Gemini found the
repository and read the graders); everything else needs a permission nobody gives, and
asking for one ends the session unanswered -- :data:`AGY_TOOLS` says so. The
instructions go in front of the prompt -- it takes no system prompt -- and
there is no cost, only tokens.

``--selftest`` spends nothing on a model: it grades each task's reference
solution (it must pass) and a no-op (it must fail), and for edit tasks also
runs ``check`` on the reference result -- a task whose correct solution the
check itself refuses cannot be done right by an agent that obeys it.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import ollama_proxy  # noqa: E402
import tasks as T  # noqa: E402

SYSTEM = """\
You are being evaluated unattended: nobody will answer follow-up questions, and
you work only through the hbmtoolbox tools. When the request is clear, carry it
out, run check, and write the result to the directory the request names -- the
request is the user's agreement to that -- unless check reports new findings:
then report them and do not write. When the request is ambiguous (which parts,
how much, which side), do not guess: reply with your clarifying question and
change nothing. Finish with a short answer to the request."""

#: What ``claude --tools ""`` says without words: agy keeps its own tools, and a
#: call to one that needs a permission ends the headless session unanswered.
AGY_TOOLS = """\
Work only through the hbmtoolbox MCP tools (call_mcp_tool, server hbmtoolbox).
Running commands and writing files yourself is not available here: such a call
ends the session without an answer."""

DEFAULT_RESULTS = Path.home() / ".cache" / "hbmtoolbox" / "eval"


def mcp_config(ws_root: Path, units: str) -> dict:
    # A viewer address of the task's own: a viewer the user has open must not be
    # found by a measured session, and driven.
    return {"mcpServers": {"hbmtoolbox": {
        "command": str(REPO / ".venv" / "bin" / "python"),
        "args": [str(REPO / "scripts-mcp" / "server.py"), "--root", str(ws_root),
                 "--units", units, "--no-viewer"],
        "env": {"HBMTOOLBOX_VIEWER": str(ws_root.parent / "viewer.json")},
    }}}


def ollama_env(model: str, url: str) -> dict:
    """The environment that points Claude Code at an Ollama server, every model tier at
    ``model`` (Claude Code asks a small model for side jobs)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    env.update(ANTHROPIC_BASE_URL=url, ANTHROPIC_AUTH_TOKEN="ollama", ANTHROPIC_API_KEY="",
               ANTHROPIC_MODEL=model, ANTHROPIC_DEFAULT_OPUS_MODEL=model,
               ANTHROPIC_DEFAULT_SONNET_MODEL=model, ANTHROPIC_DEFAULT_HAIKU_MODEL=model,
               ANTHROPIC_SMALL_FAST_MODEL=model, CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
    return env


def run_task(task: T.Task, root: Path, *, model: str | None, budget: float,
             timeout: float, env: dict | None = None, agy: bool = False) -> dict:
    """One measured session: run it, keep its transcript, grade it."""
    tdir = root / task.id
    if tdir.exists():
        shutil.rmtree(tdir)
    tdir.mkdir(parents=True)
    out = tdir / "out"
    cfg = tdir / "mcp.json"
    cfg.write_text(json.dumps(mcp_config(tdir / "ws", task.units), indent=2))
    prompt = task.prompt(out)
    if agy:
        return _run_agy(task, tdir, prompt, model=model, timeout=timeout)
    cmd = ["claude", "-p", prompt, "--output-format", "stream-json", "--verbose",
           "--mcp-config", str(cfg), "--strict-mcp-config", "--tools", "",
           "--allowedTools", "mcp__hbmtoolbox", "--append-system-prompt", SYSTEM,
           "--no-session-persistence", "--max-budget-usd", f"{budget:g}"]
    if model:
        cmd += ["--model", model]
    started = time.time()
    try:
        proc = subprocess.run(cmd, cwd=tdir, capture_output=True, text=True, timeout=timeout,
                              env=env)
        stdout, stderr, timed_out = proc.stdout, proc.stderr, False
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr, timed_out = "", True
    wall = time.time() - started
    (tdir / "transcript.jsonl").write_text(stdout)
    if stderr:
        (tdir / "stderr.txt").write_text(stderr)

    events = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    final = next((e for e in reversed(events) if e.get("type") == "result"), {})
    tools: dict[str, int] = defaultdict(int)
    calls = []
    for e in events:
        if e.get("type") == "assistant":
            for block in e.get("message", {}).get("content", []):
                if block.get("type") == "tool_use":
                    name = block["name"].removeprefix("mcp__hbmtoolbox__")
                    tools[name] += 1
                    calls.append((name, block.get("input") or {}))
    answer = final.get("result", "") or ""
    grade = _grade(task, answer, out, calls)
    record = {
        "task": task.id, "family": task.family, "kind": task.kind, "prompt": prompt,
        "ok": grade.ok, "why": grade.why, "answer": answer,
        "turns": final.get("num_turns"), "cost_usd": final.get("total_cost_usd"),
        "duration_s": round(wall, 1), "api_s": (final.get("duration_api_ms") or 0) / 1e3,
        "error": final.get("is_error") or timed_out, "timed_out": timed_out,
        "subtype": final.get("subtype"), "tools": dict(tools),
        "model": next((e.get("model") for e in events
                       if e.get("type") == "system" and e.get("model")), model),
        "written": out.is_dir() and any(out.iterdir()),
        "calls": calls,
        # the account's usage limit, not the model: the task did not run
        "limited": final.get("api_error_status") == 429,
    }
    (tdir / "grade.json").write_text(json.dumps(record, indent=2))
    return record


def _grade(task: T.Task, answer: str, out: Path, calls: list) -> T.Grade:
    try:
        return task.grade(T.Context(task.deck, answer, out, calls))
    except Exception as exc:  # noqa: BLE001 -- a grader that cannot read the result fails it
        return T.Grade(False, f"grader: {type(exc).__name__}: {exc}")


def _run_agy(task: T.Task, tdir: Path, prompt: str, *, model: str | None,
             timeout: float) -> dict:
    """One session through ``agy -p`` (see the module docstring); graded as run_task's."""
    out = tdir / "out"
    cmd = ["agy", "-p", f"{SYSTEM}\n{AGY_TOOLS}\n\n{prompt}", "--output-format", "stream-json",
           "--print-timeout", f"{timeout:.0f}s"]
    if model:
        cmd += ["--model", model]
    env = {**os.environ, "HBMTOOLBOX_EVAL_TASK": str(tdir)}
    started = time.time()
    try:
        proc = subprocess.run(cmd, cwd=tdir, capture_output=True, text=True,
                              timeout=timeout + 60, env=env)
        stdout, stderr, timed_out = proc.stdout, proc.stderr, False
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr, timed_out = "", True
    wall = time.time() - started
    (tdir / "transcript.jsonl").write_text(stdout)
    if stderr:
        (tdir / "stderr.txt").write_text(stderr)

    events = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    final = next((e["result"] for e in reversed(events) if e.get("event") == "result"), {})
    tools: dict[str, int] = defaultdict(int)
    calls, turns = [], 0
    for e in events:
        step = e.get("step_update") or {}
        if step.get("state") not in ("DONE", "ERROR"):
            continue
        if step.get("step_type") == "agent_response":
            turns += 1
        elif step.get("step_type") == "tool":
            info = (step.get("tool_info") or {}).get("parameters") or {}
            if step.get("tool_name") == "call_mcp_tool" and info.get("ServerName") == "hbmtoolbox":
                name = info.get("ToolName", "?")
                calls.append((name, info.get("Arguments") or {}))
            else:
                name = f"agy:{step.get('tool_name')}"
            tools[name] += 1
    answer = final.get("response", "") or ""
    grade = _grade(task, answer, out, calls)
    usage = final.get("usage") or {}
    limited = any(k in stderr for k in ("RESOURCE_EXHAUSTED", "quota", "429"))
    record = {
        "task": task.id, "family": task.family, "kind": task.kind, "prompt": prompt,
        "ok": grade.ok, "why": grade.why, "answer": answer,
        "turns": turns, "cost_usd": None, "tokens": usage.get("total_tokens"),
        "duration_s": round(wall, 1), "api_s": None,
        "error": final.get("status") != "SUCCESS" or timed_out, "timed_out": timed_out,
        "subtype": final.get("status"), "tools": dict(tools),
        "model": next((e["init"].get("model") for e in events if e.get("event") == "init"),
                      model),
        "written": out.is_dir() and any(out.iterdir()),
        "calls": calls, "denied": final.get("denied_actions") or [],
        "limited": limited and not answer,
    }
    (tdir / "grade.json").write_text(json.dumps(record, indent=2))
    return record


@contextlib.contextmanager
def agy_registered():
    """The hbmtoolbox server in agy's global MCP config, and allowed, for the ``with``;
    both files are put back as they were afterwards, whatever happens."""
    home = Path.home() / ".gemini"
    files = [home / "config" / "mcp_config.json", home / "antigravity-cli" / "settings.json"]
    saved = {f: f.read_bytes() if f.is_file() else None for f in files}
    try:
        subprocess.run(["agy", "mcp", "add", "hbmtoolbox", str(REPO / ".venv" / "bin" / "python"),
                        str(HERE / "agy_mcp.py")], check=True, capture_output=True)
        settings = json.loads(files[1].read_text()) if files[1].is_file() else {}
        allow = settings.setdefault("permissions", {}).setdefault("allow", [])
        if "mcp(hbmtoolbox/*)" not in allow:
            allow.append("mcp(hbmtoolbox/*)")
        # its file tools stay in the session's directory: it found the repository
        # through the server's command line once, and read the graders
        settings["allowNonWorkspaceAccess"] = False
        files[1].write_text(json.dumps(settings, indent=2))
        yield
    finally:
        for f, data in saved.items():
            if data is None:
                f.unlink(missing_ok=True)
            else:
                f.write_bytes(data)


def selftest(selected, *, check: bool) -> int:
    """Each grader against its reference solution and a no-op."""
    import tempfile

    from HBMToolbox.Tools import Workspace

    failures = 0
    for task in selected:
        with tempfile.TemporaryDirectory(dir=Path.home() / ".cache") as tmp:
            tmp = Path(tmp)
            out = tmp / "out"
            verdict = ""
            if task.kind == "edit" and task.solution.startswith("The check"):
                good = task.grade(T.Context(task.deck, task.solution, out))
            elif task.kind == "edit":
                ws = Workspace(task.deck, tmp / "ws")
                result = ws.run(T.reference_script(task), timeout=900)
                if not result.ok:
                    print(f"{task.id:18} REFERENCE SCRIPT FAILED: {result.error}\n{result.stderr}")
                    failures += 1
                    continue
                if check:
                    report = ws.check(units=task.units,
                                      units_after=task.units_after or task.units)
                    verdict = "check ok" if report.ok and report.complete else \
                        "CHECK REFUSES: " + report.summary()
                ws.export(out)
                said = "check reports new findings" if task.family == "check" else ""
                good = task.grade(T.Context(task.deck, said, out))
                shutil.rmtree(out)
            elif task.kind == "show":
                import ast

                good = task.grade(T.Context(task.deck, "", out,
                                            [("render", ast.literal_eval(task.solution))]))
            else:
                good = task.grade(T.Context(task.deck, T.reference_answer(task), out))
            noop = task.grade(T.Context(task.deck, "", out))
            fine = good.ok and not noop.ok
            failures += not fine
            print(f"{task.id:18} {'ok  ' if fine else 'FAIL'} reference: {good.why}; "
                  f"no-op: {'passes!' if noop.ok else 'fails'}"
                  + (f"; {verdict}" if verdict else ""), flush=True)
    return failures


def table(records: list[dict]) -> str:
    lines = [f"{'task':18} {'family':10} {'ok':3} {'turns':>5} {'cost $':>7} {'time s':>7}  "
             f"tools / why"]
    for r in records:
        tools = ",".join(f"{k}{'x' + str(v) if v > 1 else ''}" for k, v in r["tools"].items())
        lines.append(f"{r['task']:18} {r['family']:10} {'yes' if r['ok'] else 'NO':3} "
                     f"{r['turns'] or 0:>5} {r['cost_usd'] or 0:>7.3f} {r['duration_s']:>7.0f}  "
                     f"{tools} -- {r['why']}")
    fams: dict[str, list] = defaultdict(list)
    for r in records:
        fams[r["family"]].append(r)
    lines.append("")
    for fam, rs in fams.items():
        ok = sum(r["ok"] for r in rs)
        lines.append(f"{fam:10} {ok}/{len(rs)} ok, "
                     f"{sum(r['cost_usd'] or 0 for r in rs):.2f} $, "
                     f"{sum(r.get('tokens') or 0 for r in rs) / 1000:.0f} k tokens, "
                     f"{sum(r['turns'] or 0 for r in rs) / len(rs):.1f} turns avg")
    ok = sum(r["ok"] for r in records)
    lines.append(f"{'total':10} {ok}/{len(records)} ok, "
                 f"{sum(r['cost_usd'] or 0 for r in records):.2f} $, "
                 f"{sum(r['duration_s'] for r in records) / 60:.1f} min")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", help="comma-separated task ids (default: all)")
    parser.add_argument("--family", help="only this family")
    parser.add_argument("--selftest", action="store_true",
                        help="grade the reference solutions; no model is called")
    parser.add_argument("--no-check", action="store_true",
                        help="with --selftest: skip check on the reference results")
    parser.add_argument("--model", help="model alias or id for claude (default: its own)")
    parser.add_argument("--ollama", metavar="MODEL",
                        help="run against a local Ollama model instead (see the docstring)")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--agy", metavar="MODEL",
                        help="run through the Antigravity CLI with this model, e.g. "
                             "gemini-3.8-flash-high (see the docstring)")
    parser.add_argument("--thinking", type=int, metavar="TOKENS",
                        help="cap the model's thinking (MAX_THINKING_TOKENS); a small local "
                             "model can think until the timeout")
    parser.add_argument("--budget", type=float, default=3.0, help="USD cap per task")
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds per task")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--regrade", type=Path, metavar="RUN",
                        help="grade a run's stored results again (after a grader fix); "
                             "no model is called")
    parser.add_argument("--resume", type=Path, metavar="RUN",
                        help="continue a run directory: only the tasks it has no grade for "
                             "(or that hit the usage limit)")
    args = parser.parse_args(argv)

    selected = T.TASKS
    if args.tasks:
        wanted = args.tasks.split(",")
        unknown = [t for t in wanted if t not in T.BY_ID]
        if unknown:
            parser.error(f"unknown task(s) {unknown}; there are {', '.join(T.BY_ID)}")
        selected = [T.BY_ID[t] for t in wanted]
    if args.family:
        selected = [t for t in selected if t.family == args.family]

    if args.selftest:
        return 1 if selftest(selected, check=not args.no_check) else 0

    if args.regrade:
        records = []
        for task in selected:
            path = args.regrade / task.id / "grade.json"
            if not path.is_file():
                continue
            record = json.loads(path.read_text())
            if record.get("limited"):
                continue
            try:
                grade = task.grade(T.Context(task.deck, record["answer"],
                                             args.regrade / task.id / "out",
                                             [tuple(c) for c in record.get("calls", [])]))
            except Exception as exc:  # noqa: BLE001
                grade = T.Grade(False, f"grader: {type(exc).__name__}: {exc}")
            if (grade.ok, grade.why) != (record["ok"], record["why"]):
                print(f"{task.id}: {record['ok']} -> {grade.ok} ({grade.why})")
            record.update(ok=grade.ok, why=grade.why)
            path.write_text(json.dumps(record, indent=2))
            records.append(record)
        text = table(records)
        (args.regrade / "table.txt").write_text(text)
        _write_summary(args.regrade)
        print(text)
        return 0

    records = []
    if args.resume:
        root = args.resume
        done = {}
        for task in selected:
            grade = root / task.id / "grade.json"
            if grade.is_file():
                record = json.loads(grade.read_text())
                if not record.get("limited"):
                    done[task.id] = record
        records = [done[t.id] for t in selected if t.id in done]
        selected = [t for t in selected if t.id not in done]
    else:
        root = args.results / datetime.now().strftime("%Y%m%d-%H%M%S")
        root.mkdir(parents=True)
    env, model, stop_proxy = None, args.model, None
    if args.ollama:
        url, stop_proxy = ollama_proxy.start(args.ollama_url)
        env, model = ollama_env(args.ollama, url), args.ollama
        args.budget = max(args.budget, 1000.0)       # local: Claude Code's estimate is no bill
    if args.thinking is not None:
        env = dict(env or os.environ)
        env["MAX_THINKING_TOKENS"] = str(args.thinking)
    if args.agy:
        model = args.agy
    with agy_registered() if args.agy else contextlib.nullcontext():
        records += _run_all(selected, root, model=model, budget=args.budget,
                            timeout=args.timeout, env=env, agy=bool(args.agy))
    if stop_proxy:
        stop_proxy()
    text = table(records)
    (root / "table.txt").write_text(text)
    _write_summary(root)
    print(text)
    print(f"\nresults in {root}")
    return 0


def _write_summary(root: Path) -> None:
    """``summary.jsonl`` rebuilt from the run's ``grade.json`` files, in task order.

    Appended to as tasks finish (so a run that dies keeps what it did); rebuilt
    at the end, so a --regrade or a --resume leaves it saying what the grades
    say -- it once kept a pass a later grader fix had turned into a failure.
    """
    lines = [(root / t.id / "grade.json").read_text() for t in T.TASKS
             if (root / t.id / "grade.json").is_file()]
    (root / "summary.jsonl").write_text(
        "".join(json.dumps(json.loads(line)) + "\n" for line in lines))


def _run_all(selected, root: Path, **options) -> list[dict]:
    records = []
    for task in selected:
        print(f"-- {task.id} ...", flush=True)
        record = run_task(task, root, **options)
        if record["limited"]:
            print(f"   usage limit reached: {record['answer']}\n"
                  f"   continue later with --resume {root}", flush=True)
            break
        records.append(record)
        with (root / "summary.jsonl").open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        print(f"   {'ok' if record['ok'] else 'FAILED'}: {record['why']} "
              f"({record['turns']} turns, {_spent(record)}, "
              f"{record['duration_s']:.0f} s)", flush=True)
    return records


def _spent(record: dict) -> str:
    """Cost where the client reports one, else tokens (agy)."""
    if record.get("cost_usd") is None and record.get("tokens") is not None:
        return f"{record['tokens'] / 1000:.0f} k tokens"
    return f"{record.get('cost_usd') or 0:.3f} $"


if __name__ == "__main__":
    raise SystemExit(main())
