"""Nothing in this repository imports Qt.

Qt's licence terms keep it out (Licensing.txt). Asserted rather than assumed, as
``test_no_vtk.py`` does for VTK: a machine that still has PySide6 installed
would run an import that crept back in without a murmur. By the syntax tree, not
by text -- the code says, in prose, what an earlier Qt window did.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_FORBIDDEN = {"PySide6", "PySide2", "PyQt5", "PyQt6", "shiboken6", "qtpy"}


def _python_files():
    for top in ("HBMToolbox", "scripts", "scripts-mcp", "tests"):
        for path in (ROOT / top).rglob("*.py"):
            # Generated one-file copies are rebuilt from the packages checked here.
            if path.name.startswith("hbm.") or "__pycache__" in path.parts:
                continue
            yield path


def _imported(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split(".")[0])
        elif (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "importorskip"
              and node.args and isinstance(node.args[0], ast.Constant)):
            names.add(str(node.args[0].value).split(".")[0])
    return names


def test_no_python_file_imports_qt():
    offenders = sorted(str(path.relative_to(ROOT)) for path in _python_files()
                       if _imported(path) & _FORBIDDEN)
    assert offenders == [], f"Qt imported by {offenders}"


def test_the_scan_sees_the_whole_tree():
    files = list(_python_files())
    assert len(files) > 100
    assert any(path.name == "scene.py" for path in files)
