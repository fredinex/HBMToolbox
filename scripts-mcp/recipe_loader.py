"""Find, describe and prepare the recipes in ``recipes/`` for a Workspace run.

A recipe is a reviewed, parameterised script: one file in ``recipes/`` that
defines ``run(deck, *, <parameters>)``. The file's first docstring line is what
``find`` searches and lists; the rest of the docstring is its help. The
recipe runs like any other script, through
:meth:`HBMToolbox.Tools.Workspace.run` -- :meth:`Recipe.code` turns a call into
the script text, so a recipe gets the same subprocess, limits, log and
versioning as code a model wrote.

This module is deliberately free of the MCP: the server calls ``find``,
``get`` and ``Recipe.code``; a person at a Python prompt can do the same::

    import recipe_loader as rl
    from HBMToolbox.Tools import Workspace

    ws = Workspace("model/main.k")
    print([r.line() for r in rl.find("thickness")])
    result = ws.run(rl.get("scale_thickness").code(parts=[2], factor=1.2))
"""

from __future__ import annotations

import ast
import inspect
import json
import runpy
from dataclasses import dataclass
from pathlib import Path

#: Where the recipes are.
DIRECTORY = Path(__file__).resolve().parent / "recipes"


@dataclass(frozen=True)
class Recipe:
    """One recipe file, read without running it."""

    name: str
    path: Path
    summary: str
    doc: str
    parameters: tuple[inspect.Parameter, ...]

    def signature(self) -> str:
        """``name(p1, p2=default, ...)`` -- the parameters a call takes."""
        params = [p.name if p.default is p.empty else f"{p.name}={p.default!r}"
                  for p in self.parameters]
        return f"{self.name}({', '.join(params)})"

    def line(self) -> str:
        """``signature -- summary``: what ``find`` lists."""
        return f"{self.signature()} -- {self.summary}"

    def short(self) -> str:
        """:meth:`line` for a list read whole: the required parameters, and the summary
        up to its first colon, bracket or comma that leaves a phrase standing."""
        names = [p.name for p in self.parameters if p.default is p.empty]
        more = ["..."] if len(names) < len(self.parameters) else []
        text = self.summary.rstrip(".")
        for cut in (": ", " (", ", "):
            at = text.find(cut, 20)
            text = text[:at] if at > 0 else text
        return f"{self.name}({', '.join(names + more)}) -- {text}"

    def help(self) -> str:
        """The signature and the whole docstring."""
        return f"{self.signature()}\n\n{self.doc}"

    def code(self, **params) -> str:
        """The script that runs this recipe with ``params`` in a Workspace.

        Raises
        ------
        TypeError
            A parameter the recipe does not take, or a required one missing.
        ValueError
            A value that is not plain JSON (numbers, strings, lists, dicts).
        """
        names = {p.name for p in self.parameters}
        unknown = sorted(set(params) - names)
        if unknown:
            raise TypeError(f"{self.name} takes no parameter {', '.join(unknown)}; "
                            f"it takes {self.signature()}")
        missing = [p.name for p in self.parameters
                   if p.default is p.empty and p.name not in params]
        if missing:
            raise TypeError(f"{self.name} needs {', '.join(missing)}; "
                            f"it takes {self.signature()}")
        try:
            payload = json.dumps(params)
        except TypeError as exc:
            raise ValueError(f"{self.name}: parameters must be plain JSON values ({exc})") from None
        return (f"# recipe {self.name}\n"
                "import json, runpy\n"
                f"_recipe = runpy.run_path({str(self.path)!r})\n"
                f"_result = _recipe['run'](deck, **json.loads({payload!r}))\n"
                # a recipe that builds a new deck (a sub-deck, say) returns it
                "if _result is not None:\n"
                "    deck = _result\n")


def load(path: Path) -> Recipe:
    """Read one recipe file's name, docstring and parameters.

    Parsed, not imported, so listing the recipes runs none of their code. The
    parameters come from ``run``'s keyword-only arguments; defaults must be
    literals.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    doc = ast.get_docstring(tree) or ""
    run = next((node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "run"), None)
    if run is None:
        raise ValueError(f"{path.name}: no run(deck, *, ...) function")
    args = run.args
    if [a.arg for a in args.args] != ["deck"] or args.vararg or args.kwarg:
        raise ValueError(f"{path.name}: run must be run(deck, *, <keyword-only parameters>)")
    params = []
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        value = inspect.Parameter.empty if default is None else ast.literal_eval(default)
        params.append(inspect.Parameter(arg.arg, inspect.Parameter.KEYWORD_ONLY,
                                        default=value))
    summary = doc.strip().splitlines()[0] if doc.strip() else ""
    if not summary:
        raise ValueError(f"{path.name}: the module docstring's first line is the summary")
    return Recipe(path.stem, path, summary, doc, tuple(params))


def recipes(directory: Path = DIRECTORY) -> dict[str, Recipe]:
    """Every recipe in ``directory``, by name (files starting with ``_`` are not recipes)."""
    return {p.stem: load(p) for p in sorted(Path(directory).glob("*.py"))
            if not p.name.startswith("_")}


def get(name: str, directory: Path = DIRECTORY) -> Recipe:
    """The recipe ``name``; :class:`KeyError` listing the names there are."""
    found = recipes(directory)
    if name not in found:
        raise KeyError(f"no recipe {name!r}; there are {', '.join(found)}")
    return found[name]


def find(query: str = "", directory: Path = DIRECTORY) -> list[Recipe]:
    """Recipes whose name or summary holds every word of ``query`` (case-insensitive).

    An empty query lists them all.
    """
    words = query.lower().split()
    return [r for r in recipes(directory).values()
            if all(w in f"{r.name} {r.summary}".lower() for w in words)]


def run_here(name: str, deck, **params):
    """Run a recipe on ``deck`` in this process -- for tests and a Python prompt.

    No subprocess, no limits, no log: :meth:`Recipe.code` with a Workspace is
    the way to run one on a model that matters.
    """
    recipe = get(name)
    recipe.code(**params)                         # the same parameter checks
    return runpy.run_path(str(recipe.path))["run"](deck, **params)
