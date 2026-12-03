"""A picture of a deck, drawn offscreen -- a viewer without the window.

The steps a viewer takes to show a
model -- :func:`.model.build`, :func:`.surface.extract`, :class:`.Scene`,
a standard view framed on what is shown -- drawn into an
:class:`~.offscreen.OffscreenContext` and returned as a PNG. It is how a
client with no window (an agent in Claude Code or Copilot, a report, a CI job)
puts a model in front of a person, and how a model that reads images looks at
its own result: "the ribs I selected are on the left, not the right" is
visible in a picture long before it is in a part table.

What it can show:

* **parts** -- only these, or all of them;
* **ghost_rest** -- the other parts faded to a shell around the chosen ones
  (``False`` leaves them out, and reads only the chosen parts' mesh);
* **colour_by** -- ``"part"`` (the deck's PRIMER colours) or
  ``"material"`` (one colour per material, to see what shares one);
* **highlight** -- parts drawn in gold over everything else;
* **labels** -- each shown part's id at its centre, so a colour in the picture
  can be named; ``None`` labels up to 40 parts;
* **view** -- ``iso``, ``front``, ``back``, ``left``, ``right``, ``top``,
  ``bottom``;
* **fringe** -- a value per element (an
  :class:`~HBMToolbox.Tools.fields.ElementField`, e.g. the shell thickness)
  drawn as a banded fringe with its legend; shown cells without a value are
  ghosted, so the solids round a shell do not hide it. ``fringe_range`` fixes
  the legend's ends.

Typical use::

    from HBMToolbox.GlView.snapshot import render

    shot = render(deck, parts=[88000002, 88000003], view="front")
    Path("frontal.png").write_bytes(shot.png)
    print(shot.legend())

PyOpenGL is an extra; where the environment has none, an application borrows
the distribution's first (:mod:`.system_packages`) -- the command line does.
The context is EGL: an application calls ``platform.align("egl")`` before
anything imports ``OpenGL`` (the command line does), or PyOpenGL takes GLX
from an X11 session and finds no context.

Command line (the MCP server's ``render`` tool runs this in a subprocess)::

    python -m HBMToolbox.GlView.snapshot model.k out.png --parts 5,7 --view front
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .._arrays import sorted_unique
from .camera import STANDARD_VIEWS

#: Label every shown part up to this many; beyond it the picture is all numbers.
LABEL_LIMIT = 40

#: Highlight colour (the viewer's own gold).
GOLD = (230, 170, 20)


@dataclass
class Snapshot:
    """A rendered picture and what is in it."""

    png: bytes
    width: int
    height: int
    view: str
    shown: list = field(default_factory=list)      # (pid, title, rgb) of the parts drawn solid
    ghosted: int = 0                               # parts faded to a shell
    missing: list = field(default_factory=list)    # asked-for parts the deck has not
    colour_by: str = "part"
    fringe: tuple | None = None                    # (name, unit, low, high, cells with a value)

    def legend(self, limit: int = 60) -> str:
        """What the picture shows, one part per line with its colour."""
        head = (f"{self.width}x{self.height} {self.view} view, {len(self.shown)} part(s) "
                f"shown, coloured by {self.colour_by}")
        if self.ghosted:
            head += f", {self.ghosted} other part(s) ghosted"
        lines = [head]
        if self.fringe is not None:
            name, unit, low, high, count = self.fringe
            lines.append(f"fringe: {name}{f' [{unit}]' if unit else ''} from {low:.4g} "
                         f"(blue) to {high:.4g} (red) on {count} element(s); the rest "
                         "without a value, ghosted")
        lines += [f"  {pid} {title} #{r:02x}{g:02x}{b:02x}"
                  for pid, title, (r, g, b) in self.shown[:limit]]
        if len(self.shown) > limit:
            lines.append(f"  ... {len(self.shown) - limit} more")
        if self.missing:
            lines.append(f"not in the deck: {', '.join(map(str, self.missing))}")
        return "\n".join(lines)


def render(deck, *, parts=None, ghost_rest: bool = True, view: str = "iso",
           colour_by: str = "part", highlight=None, labels: bool | None = None,
           width: int = 1024, height: int = 768, mesh: bool = False,
           fringe=None, fringe_range=None) -> Snapshot:
    """Draw ``deck`` offscreen; return a :class:`Snapshot` (see the module docstring).

    Raises :class:`~.offscreen.OffscreenError` where no GL context can be
    made, and ``ValueError`` for an unknown view or colouring, or when none
    of ``parts`` is in the deck.
    """
    from . import model as model_mod
    from . import png, text
    from . import surface as surface_mod
    from .offscreen import OffscreenContext
    from .scene import Scene

    if view not in STANDARD_VIEWS:
        raise ValueError(f"unknown view {view!r}; views: {', '.join(STANDARD_VIEWS)}")
    if colour_by not in ("part", "material"):
        raise ValueError(f"colour_by is 'part' or 'material', not {colour_by!r}")
    all_pids = {p.pid for p in deck.parts}
    wanted = None if parts is None else [int(p) for p in parts]
    missing = [] if wanted is None else [p for p in wanted if p not in all_pids]
    chosen = None if wanted is None else [p for p in wanted if p in all_pids]
    if chosen is not None and not chosen:
        raise ValueError(f"none of the parts {wanted} is in the deck")

    # Read only what is drawn when the rest is not wanted at all -- on a body
    # model that is most of the time it takes.
    only = chosen if (chosen is not None and not ghost_rest) else None
    model = model_mod.build(deck, part_ids=only)
    surface = surface_mod.extract(model)
    solid = (np.ones(model.n_cells, dtype=bool) if chosen is None
             else np.isin(model.cell_pid, np.asarray(chosen)))

    titles = {p.pid: (p.title or "").strip() for p in deck.parts}
    colours = dict(model.part_rgb)
    if colour_by == "material":
        by_mid: dict[int, tuple[int, int, int]] = {}
        for pid, mid in model_mod.part_materials(deck).items():
            by_mid.setdefault(mid, model_mod._fallback_rgb(len(by_mid)))
            colours[pid] = by_mid[mid]

    shown_pids = sorted(set(sorted_unique(model.cell_pid[solid]).tolist()))
    values = None
    if fringe is not None:
        from .field import per_cell

        values = per_cell(model, fringe.families)
        values[~solid] = np.nan
    with OffscreenContext(width, height) as ctx:
        scene = Scene(picking=False)
        scene.initialise()
        scene.set_model(model, surface)
        scene.show_edges = bool(mesh)
        if colour_by == "material":
            for pid in shown_pids:
                scene.set_colour(scene.cells_of_part(pid), colours[pid])
        ghost = ~solid if (chosen is not None and ghost_rest) else np.zeros_like(solid)
        fringe_info = None
        if values is not None:
            valued = np.isfinite(values)
            if valued.any():
                low, high = (fringe_range if fringe_range is not None else (None, None))
                low, high = scene.set_field(values, low, high)
                fringe_info = (fringe.name, fringe.unit, low, high, int(valued.sum()))
            ghost |= solid & ~valued
        if ghost.any():
            scene.set_ghost(np.flatnonzero(ghost))
        if highlight:
            gold = np.flatnonzero(np.isin(model.cell_pid, np.asarray(
                [int(p) for p in highlight])))
            if gold.size:
                scene.set_highlight(gold)
        scene.camera.set_standard_view(view)
        scene.camera.frame(_bounds(model, solid), aspect=width / height)
        ctx.bind()
        scene.draw(width, height)
        image = ctx.read().copy()
        if labels or (labels is None and len(shown_pids) <= LABEL_LIMIT):
            _label(image, scene.camera, model, solid, shown_pids, width, height, text)
        scene.delete()

    return Snapshot(png=png.encode(image), width=width, height=height, view=view,
                    shown=[(pid, titles.get(pid, ""), tuple(colours.get(pid, (160,) * 3)))
                           for pid in shown_pids],
                    ghosted=0 if chosen is None or not ghost_rest
                    else len(set(sorted_unique(model.cell_pid[~solid]).tolist())),
                    missing=missing, colour_by=colour_by, fringe=fringe_info)


def _bounds(model, cells: np.ndarray) -> np.ndarray:
    """The bounding box of the nodes of ``cells`` (the whole model if none)."""
    return model.bounds(cells)


def _cell_points(model, cells: np.ndarray) -> np.ndarray:
    """Point indices used by the masked cells."""
    conn = model.conn
    offsets = model.offsets
    idx = np.flatnonzero(cells)
    starts, ends = offsets[idx], offsets[idx + 1]
    lengths = ends - starts
    flat = np.repeat(starts, lengths) + (np.arange(lengths.sum())
                                         - np.repeat(np.cumsum(lengths) - lengths, lengths))
    return sorted_unique(conn[flat])


def _label(image, camera, model, solid, pids, width, height, text) -> None:
    """Write each part's id at the projected centre of its nodes, on a white box.

    Layers of one bone (a solid core and its two cortical shells) share a
    centre, so a label that would cover one already placed moves down (or up)
    until it does not.
    """
    placed: list[tuple[int, int, int, int]] = []
    pad = 3
    for pid in pids:
        cells = solid & (model.cell_pid == pid)
        pts = model.points[_cell_points(model, cells)]
        x, y, _ = camera.project(pts.mean(axis=0, keepdims=True), width, height)
        glyphs = text.render([str(pid)], scale=2, align="left")
        h, w = glyphs.shape[:2]
        left = int(round(float(x[0]))) - w // 2
        centre = int(round(float(y[0]))) - h // 2
        step = h + 2 * pad + 1
        for k in range(0, 40):
            top = centre + (k + 1) // 2 * step * (1 if k % 2 else -1) if k else centre
            box = (left - pad, top - pad, left + w + pad, top + h + pad)
            if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3]
                       for b in placed):
                break
        placed.append(box)
        x0, y0 = max(box[0], 0), max(box[1], 0)
        x1, y1 = min(box[2], width), min(box[3], height)
        if y0 >= y1 or x0 >= x1:
            continue
        image[y0:y1, x0:x1] = (255 * 0.85 + image[y0:y1, x0:x1] * 0.15).astype(np.uint8)
        gy0, gx0 = max(top, 0), max(left, 0)
        gy1, gx1 = min(top + h, height), min(left + w, width)
        if gy0 >= gy1 or gx0 >= gx1:
            continue
        g = glyphs[gy0 - top:gy1 - top, gx0 - left:gx1 - left]
        alpha = g[..., 3:4] / 255.0
        region = image[gy0:gy1, gx0:gx1].astype(float)
        image[gy0:gy1, gx0:gx1] = (region * (1 - alpha) + g[..., :3] * alpha).astype(np.uint8)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("deck", help="master keyword file")
    parser.add_argument("output", help="PNG to write")
    parser.add_argument("--parts", help="comma-separated part ids (default: all)")
    parser.add_argument("--no-ghost", action="store_true",
                        help="leave the other parts out instead of ghosting them")
    parser.add_argument("--view", default="iso", choices=list(STANDARD_VIEWS))
    parser.add_argument("--colour-by", default="part", choices=["part", "material"])
    parser.add_argument("--highlight", help="comma-separated part ids drawn in gold")
    parser.add_argument("--labels", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--size", default="1024x768", help="WIDTHxHEIGHT")
    parser.add_argument("--mesh", action="store_true", help="draw element edges")
    parser.add_argument("--fringe", help="a value per element to draw as a fringe: an .npz "
                        "HBMToolbox.Tools.ElementField.save wrote")
    parser.add_argument("--fringe-range", help="LOW,HIGH: the fringe's ends (default: the "
                        "values' own)")
    parser.add_argument("--json", action="store_true", help="print the legend as JSON")
    args = parser.parse_args(argv)

    from HBMToolbox.DynaParser import read

    from . import platform, system_packages

    # The offscreen context is EGL, whatever the session is; PyOpenGL would pick
    # GLX from an X11 session (or from none, as in a sandbox) and find no context.
    platform.align("egl")
    # An application, so it may say where PyOpenGL comes from (the library
    # itself never touches sys.path): the distribution's, where the venv has none.
    system_packages.borrow("OpenGL")

    def ids(text):
        return None if not text else [int(t) for t in text.replace(" ", "").split(",") if t]

    width, height = (int(v) for v in args.size.lower().split("x"))
    fringe = None
    if args.fringe:
        from HBMToolbox.Tools.fields import ElementField

        fringe = ElementField.load(args.fringe)
    span = None if not args.fringe_range else tuple(
        float(v) for v in args.fringe_range.split(","))
    shot = render(read(args.deck), parts=ids(args.parts), ghost_rest=not args.no_ghost,
                  view=args.view, colour_by=args.colour_by, highlight=ids(args.highlight),
                  labels={"auto": None, "on": True, "off": False}[args.labels],
                  width=width, height=height, mesh=args.mesh, fringe=fringe,
                  fringe_range=span)
    Path(args.output).write_bytes(shot.png)
    if args.json:
        print(json.dumps({"legend": shot.legend(), "shown": shot.shown,
                          "ghosted": shot.ghosted, "missing": shot.missing}))
    else:
        print(shot.legend())
    return 0


if __name__ == "__main__":
    sys.exit(main())
