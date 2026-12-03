"""Stamp new nodal coordinates into a keyword file without reparsing it.

:func:`merge_coordinates` copies a deck file line by line and rewrites only the
``*NODE`` cards whose id appears in a ``{nid: (x, y, z)}`` mapping. Everything
else -- keyword order, comments, spacing, unsupported keywords, trailing
constraint fields, the line endings -- is passed through byte for byte, so the
output differs from the input in exactly the coordinates that were replaced.

Use this when only the geometry moves and the file must otherwise stay as it
was (a morphed or smoothed variant of a delivered model). When the deck is
parsed anyway, :meth:`Geometry.overlay
<HBMToolbox.DynaParser.model.geometry.Geometry.overlay>` does the same stamping
on an in-memory deck.

``*INCLUDE`` children are *not* followed: one file in, one file out. Stamp each
include file that holds nodes separately.
"""

from __future__ import annotations

import os

from . import formats
from .reader import _detect_long

__all__ = ["merge_coordinates", "merge_coordinates_text"]


def _is_node_keyword(line: str) -> bool:
    """True for a ``*NODE`` keyword line (not ``*NODE_THICKNESS`` and friends)."""
    tokens = line.strip().upper().split()
    return bool(tokens) and tokens[0] == "*NODE"


def _coordinate_map(coordinates) -> dict[int, tuple[float, float, float]]:
    """Normalise the user mapping to ``{int nid: (x, y, z)}``."""
    out = {}
    for nid, xyz in coordinates.items():
        values = [float(v) for v in xyz]
        if len(values) != 3:
            raise ValueError(f"node {nid}: expected 3 coordinates, got {len(values)}")
        out[int(nid)] = (values[0], values[1], values[2])
    return out


def _replace_fixed(line: str, xyz, id_width: int, coord_width: int) -> str:
    """Rewrite the X/Y/Z columns of a fixed-width ``*NODE`` line."""
    head = line[:id_width]
    tail = line[id_width + 3 * coord_width:]        # TC/RC (and anything past them)
    body = "".join(formats.fit_float(v, coord_width).rjust(coord_width) for v in xyz)
    return head + body + tail


def _replace_free(line: str, xyz) -> str:
    """Rewrite the X/Y/Z tokens of a free-format (comma-separated) ``*NODE`` line."""
    tokens = formats.split_free(line)
    tokens += ["0.0"] * (4 - len(tokens))           # short card: pad to NID,X,Y,Z
    tokens[1:4] = [repr(v) for v in xyz]
    return ",".join(tokens)


def merge_coordinates_text(text: str, coordinates, *, missing: str = "ignore"):
    """Stamp ``coordinates`` into deck ``text``; return ``(new_text, replaced)``.

    The in-memory form of :func:`merge_coordinates` -- see there for the
    parameters. ``replaced`` counts the rewritten ``*NODE`` lines (a node id
    listed in several ``*NODE`` blocks is rewritten in each of them).
    """
    if missing not in ("ignore", "raise"):
        raise ValueError(f"missing must be 'ignore' or 'raise', got {missing!r}")
    wanted = _coordinate_map(coordinates)
    if not wanted:
        return text, 0

    scale = 2 if _detect_long(text) else 1
    id_width, coord_width = 8 * scale, 16 * scale

    out, replaced, seen, in_node = [], 0, set(), False
    for raw in text.splitlines(keepends=True):
        line = raw.rstrip("\n")
        ending = raw[len(line):]
        line, cr = (line[:-1], "\r") if line.endswith("\r") else (line, "")

        if line.startswith("*"):
            in_node = _is_node_keyword(line)
        elif in_node and not line.startswith("$"):
            if not line.strip():
                in_node = False                     # a blank line ends the node list
            else:
                nid = _node_id(line, id_width)
                xyz = wanted.get(nid) if nid is not None else None
                if xyz is not None:
                    line = (_replace_free(line, xyz) if formats.is_free_format(line)
                            else _replace_fixed(line, xyz, id_width, coord_width))
                    seen.add(nid)
                    replaced += 1
        out.append(line + cr + ending)

    if missing == "raise" and len(seen) != len(wanted):
        absent = sorted(set(wanted) - seen)
        raise KeyError(f"{len(absent)} node id(s) not found in the file: "
                       f"{absent[:10]}{' ...' if len(absent) > 10 else ''}")
    return "".join(out), replaced


def _node_id(line: str, id_width: int) -> int | None:
    """The node id of a ``*NODE`` data line, or None if it does not parse."""
    field = (formats.split_free(line)[0] if formats.is_free_format(line)
             else line[:id_width])
    try:
        return int(field)
    except ValueError:
        return None


def merge_coordinates(source: str | os.PathLike[str], coordinates,
                      destination: str | os.PathLike[str], *,
                      missing: str = "ignore") -> int:
    """Copy ``source`` to ``destination``, replacing the coordinates of ``coordinates``.

    Parameters
    ----------
    source : path
        The keyword file to read. It is streamed line by line, never parsed, so
        unsupported keywords and hand-made formatting survive untouched.
    coordinates : mapping
        ``{node_id: (x, y, z)}``. The values may be any 3-element sequence
        (tuple, list, numpy array). Node ids not present in the file are
        ignored (see ``missing``); ``*NODE`` cards not listed here are copied
        verbatim, keeping their original number formatting.
    destination : path
        The file to write. Overwritten if it exists.
    missing : {'ignore', 'raise'}
        What to do when the mapping names node ids the file does not define:
        ``'ignore'`` (default) stamps the rest, ``'raise'`` raises ``KeyError``.

    Returns
    -------
    int
        The number of ``*NODE`` lines rewritten.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> tmp = pathlib.Path(tempfile.mkdtemp())
    >>> _ = (tmp / "in.k").write_text(
    ...     "*KEYWORD\\n*NODE\\n       1             0.0             0.0"
    ...     "             0.0\\n*END\\n")
    >>> merge_coordinates(tmp / "in.k", {1: (1.0, 2.0, 3.0)}, tmp / "out.k")
    1
    >>> print((tmp / "out.k").read_text().splitlines()[2])
           1             1.0             2.0             3.0
    """
    with open(source, encoding="utf-8", newline="") as handle:   # keep CRLF as-is
        text = handle.read()
    merged, replaced = merge_coordinates_text(text, coordinates, missing=missing)
    with open(destination, "w", encoding="utf-8", newline="") as handle:
        handle.write(merged)
    return replaced
