"""The process :class:`~HBMToolbox.Tools.runner.Workspace` runs a script in.

A module of its own, not part of ``runner``: ``HBMToolbox.Tools`` imports
``runner``, and running an already-imported module with ``python -m`` makes
runpy print a warning into every script's stderr.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _child(master: str, script: str, write_back: bool) -> int:
    """Read the deck, run the script with it bound, write it back. The exit status."""
    import traceback

    from HBMToolbox.malloc import tune_malloc

    tune_malloc()                         # under the run's memory cap: every MB counts
    from HBMToolbox import DynaParser, Tools
    from HBMToolbox.DynaParser.model import ids

    deck = DynaParser.read(master)
    # Compiled under its bare name: a traceback then says "script.py", line n
    # (the working directory is the run directory, so the source line is found).
    name = Path(script).name
    namespace = {"__name__": "__main__", "__file__": name, "deck": deck,
                 "DynaParser": DynaParser, "Tools": Tools, "ids": ids,
                 "DECK_PATH": master}
    with open(script, encoding="utf-8") as fh:
        code = compile(fh.read(), name, "exec")
    try:
        exec(code, namespace)
    except SystemExit as exc:
        if exc.code not in (None, 0):
            print(f"SystemExit: {exc.code}", file=sys.stderr)
            return 1
    except BaseException as exc:  # noqa: BLE001 -- everything is the script's failure
        # From the script's own frames on: the runner's frame is noise to a reader.
        traceback.print_exception(type(exc), exc, exc.__traceback__.tb_next)
        return 1
    if write_back:
        result = namespace.get("deck")
        if not isinstance(result, DynaParser.Deck):
            print(f"RuntimeError: `deck` is a {type(result).__name__} after the script, "
                  "not a Deck; nothing was written back", file=sys.stderr)
            return 1
        if result.includes is None:
            # A deck the script built anew (``deck = deck.reduce(...)``, a fresh
            # Deck) has no include tree: it becomes the whole version, one file.
            folder = Path(master).parent
            for old in folder.rglob("*"):
                if old.is_file():
                    old.unlink()
            result.write(master)
        else:
            result.write_structured(Path(master).parent)
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 4:
        raise SystemExit(_child(sys.argv[1], sys.argv[2], sys.argv[3] == "1"))
    sys.stderr.write("usage: python -m HBMToolbox.Tools._runner_child MASTER SCRIPT 0|1\n")
    raise SystemExit(2)
