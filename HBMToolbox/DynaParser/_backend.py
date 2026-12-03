"""Parser backend selection: pure-Python vs the optional Rust extension.

The compiled Rust backend (``_dynaparser_rs``) is
optional: when it is not built, or a Rust path raises, the Python path is used.
Selection priority (highest first):

1. an explicit ``backend=`` argument to ``read`` / ``write`` etc.,
2. the process-wide :func:`set_backend` override,
3. the ``HBMTOOLBOX_BACKEND`` environment variable,
4. the built-in default (:data:`_DEFAULT`).

A spec is ``"python"``, ``"rust"`` or ``"rust:strict"``. Plain ``"rust"`` falls
back to Python when the extension is missing; ``"rust:strict"`` raises instead
(used in tests/CI to make sure the Rust path is actually exercised).
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os

logger = logging.getLogger(__name__)

try:
    from . import _dynaparser_rs as _rust
except ImportError:
    _rust = None

#: Process-wide override set by :func:`set_backend`; ``None`` defers to env/default.
_override: str | None = None

#: Default backend (§9 migration). READ is ``"rust"``: the Rust reader passed the
#: conformance gate (P1/P2), and ``"rust"`` degrades to Python when the extension
#: is absent (:func:`resolve`) and the readers fall back to Python on any Rust
#: failure (see :func:`HBMToolbox.DynaParser.io.reader.read_string`). The WRITER
#: stays Python until it reproduces numpy's float repr (P3).
_DEFAULT = "rust"


def rust_available() -> bool:
    """Whether the compiled Rust backend imported successfully."""
    return _rust is not None


def rust_module():
    """The ``_dynaparser_rs`` module, or ``None`` when it is not built."""
    return _rust


def _normalise(spec: str) -> tuple[str, bool]:
    """Split a backend spec into ``(name, strict)``; validate it."""
    s = spec.strip().lower()
    strict = s.endswith(":strict")
    if strict:
        s = s[: -len(":strict")]
    if s not in ("python", "rust"):
        raise ValueError(
            f"unknown backend {spec!r}; use 'python', 'rust' or 'rust:strict'")
    return s, strict


def set_backend(name: str | None) -> None:
    """Set the process-wide backend override (``None`` clears it)."""
    if name is not None:
        _normalise(name)        # validate eagerly
    global _override
    _override = name


def get_backend() -> str:
    """The selected backend spec (before resolving availability)."""
    if _override is not None:
        return _override
    return os.environ.get("HBMTOOLBOX_BACKEND") or _DEFAULT


def resolve(explicit: str | None = None) -> tuple[str, bool]:
    """Resolve to ``("python" | "rust", strict)`` by the priority order.

    A request for ``"rust"`` when the extension is unavailable degrades to
    ``"python"`` unless ``strict`` (which raises).
    """
    spec = explicit if explicit is not None else get_backend()
    name, strict = _normalise(spec)
    if name == "rust" and not rust_available():
        if strict:
            raise RuntimeError(
                "backend 'rust:strict' requested but _dynaparser_rs is not built "
                "(run rust/build.sh)")
        logger.debug("Rust backend requested but unavailable; using Python")
        return "python", False
    return name, strict


#: The backend resolved for the current operation (set by :func:`use`). The hot
#: paths (e.g. TableBody.parse) read this rather than re-resolving, so a per-call
#: ``read(..., backend=...)`` flows down without threading it through signatures.
_active = contextvars.ContextVar("dynaparser_active_backend", default=None)


def active() -> str:
    """The backend in effect right now: the :func:`use` context, else the default."""
    current = _active.get()
    return current if current is not None else resolve()[0]


@contextlib.contextmanager
def use(spec: str | None = None):
    """Run a block with ``spec`` resolved and active (see :func:`active`)."""
    name, strict = resolve(spec)
    token = _active.set(name)
    try:
        yield name, strict
    finally:
        _active.reset(token)
