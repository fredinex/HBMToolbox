"""HBMToolbox.GlView.remote_view -- the view commands, for any window.

:mod:`.remote` carries a command from another process to a window; this module
is what the window then does with it -- "show these parts, ghost the rest",
"what has the user picked", "what is on screen" -- written against the
:class:`~HBMToolbox.GlView.scene.Scene` and :class:`~HBMToolbox.GlView.model.Model`
alone, so a window answers the MCP server without its own copy of them, and a
move of the window to another toolkit does not redo them.

A window hands its part over as a *host* (:class:`ViewHost`): the scene it
draws, whether its GL context can be made current, a redraw, framing the
camera, its status line, its own reading of a deck in a worker, its picked
cells, and a picture of what it shows. :class:`RemoteView` keeps what the
commands need to know about the deck on screen -- its path, the caller's
name for it, part -> material, the comparison when there is one -- and the
window tells it with :meth:`RemoteView.shown` whenever a deck arrives.

**What goes over it is a view command and nothing else** (:data:`COMMANDS`):
it changes what is shown, never the deck and never a file. Every command runs
on the window's GUI thread; the listener is what puts it there.
"""

from __future__ import annotations

import base64
from concurrent.futures import Future
from typing import Protocol

import numpy as np

from .._arrays import sorted_unique
from . import diff as diff_mod
from . import field as field_mod
from . import model as model_mod
from . import png
from .camera import STANDARD_VIEWS

#: What a remote client may ask; each is a :class:`RemoteView` method of that name.
COMMANDS = ("status", "load", "compare", "show", "reset", "selection", "visible",
            "picture")

#: How many element ids a selection answer spells out.
SELECTION_LIMIT = 500


class ViewHost(Protocol):
    """What a window gives :class:`RemoteView`."""

    #: The scene on screen -- asked each time, since a window may build a new
    #: one per deck.
    scene: object
    #: Whether a deck is being read right now.
    loading: bool
    #: Cell indices the user collected with the window's "select" pick.
    selection: np.ndarray

    def activate(self) -> bool:
        """Make the GL context current; False when the window has none yet."""

    def redraw(self) -> None:
        """Draw the scene again, soon."""

    def fit(self, cells=None) -> None:
        """Frame the model, or ``cells`` (a mask or indices) of it, in the current direction."""

    def say(self, text: str) -> None:
        """Put a sentence on the window's status line."""

    def view_turned(self, name: str) -> None:
        """The camera now looks along standard view ``name``: keep a view control in step."""

    def view_name(self) -> str:
        """The standard view the window's control names."""

    def clear_hidden(self) -> None:
        """Forget what the user hid by hand: the command shows its own choice."""

    def open_remote(self, path: str, label: str) -> Future:
        """Read ``path`` in a worker for a remote client (an error goes into the
        future, not into a message box); the future holds :meth:`RemoteView.status`
        once the deck is on screen."""

    def compare_remote(self, before: str, after: str, cards: list[int], label: str) -> Future:
        """Read both decks and show ``after`` against ``before`` (:mod:`.diff`)."""

    def grab(self) -> np.ndarray:
        """What the window shows now, as ``(height, width, 3)`` RGB bytes."""

    # Optional: ``scope() -> (cells, {key: pid})`` -- a window that shows more
    # than the deck the commands are about (several models open in one window)
    # names that deck's cells (a mask) and what the part numbers its cells
    # carry in the scene are as the deck's part ids. ``(None, None)``, or no
    # such method, is every cell, numbered by part id.


class RemoteView:
    """The view commands of one window (see the module docstring)."""

    def __init__(self, host: ViewHost) -> None:
        self.host = host
        #: What is on screen: the deck's path and the caller's name for it ("version 2").
        self.shown_path = ""
        self.label = ""
        #: pid -> material id of the deck on screen, for ``colour_by="material"``.
        self.materials: dict[int, int] = {}
        #: The comparison on screen, when there is one (:mod:`.diff`).
        self.change: diff_mod.ChangeView | None = None

    # -- the window tells it --------------------------------------------------- #

    def shown(self, *, path: str = "", label: str = "", materials=None, change=None) -> None:
        """A deck has arrived on screen (the host has put it into its scene).

        With ``change`` the comparison is drawn at once; otherwise the window
        frames the deck as it does for one the user opened.
        """
        self.shown_path, self.label = path, label
        self.materials = dict(materials or {})
        self.change = change
        if change is not None:
            self._show_change()

    def command(self, name: str, args: dict):
        """Carry out one remote command, on the GUI thread; its answer is JSON-able."""
        if name not in COMMANDS:
            raise ValueError(f"unknown command {name!r}; the viewer takes {', '.join(COMMANDS)}")
        return getattr(self, name)(**args)

    # -- the commands ---------------------------------------------------------- #

    def status(self) -> dict:
        model = self.host.scene.model
        selection = self._selected_cells()
        working = None if model is None else self._working_cells()
        return {"deck": self.shown_path, "label": self.label, "loading": self.host.loading,
                "parts": 0 if model is None else int(sorted_unique(model.cell_pid[working]).size),
                "elements": 0 if model is None else int(self.change.n_after if self.change
                                                       else working.sum()),
                "change": None if self.change is None else self.change.summary(),
                "selected_parts": 0 if model is None or not selection.size
                else int(sorted_unique(model.cell_pid[selection]).size)}

    def load(self, path: str, label: str = "") -> Future:
        return self.host.open_remote(path, label)

    def compare(self, before: str | None = None, after: str | None = None, cards=(),
                label: str = "") -> Future:
        """``after`` against ``before`` (two decks' paths); without them, a host that
        holds the versions itself compares version 0 with the current one."""
        return self.host.compare_remote(before, after, [int(c) for c in cards], label)

    def show(self, parts=None, ghost_rest: bool = True, view: str | None = None,
             colour_by: str = "part", highlight=None, fit: bool = True,
             fringe_file: str | None = None, fringe_range=None) -> dict:
        """What the MCP server's ``render`` draws, on this screen: see its docstring.

        ``fringe_file``: a value per element (an ``.npz``
        :class:`HBMToolbox.Tools.fields.ElementField` saved) as a fringe over
        the shown parts; shown cells without a value are ghosted.
        """
        host, model = self.host, self._need_model()
        scene = host.scene
        if view is not None and view not in STANDARD_VIEWS:
            raise ValueError(f"unknown view {view!r}; views: {', '.join(STANDARD_VIEWS)}")
        if colour_by not in ("part", "material"):
            raise ValueError(f"colour_by is 'part' or 'material', not {colour_by!r}")
        working = self._working_cells()
        keys = sorted_unique(model.cell_pid[working]).tolist()
        pid_of = self._pid_of(keys)                 # the scene's part numbers -> part ids
        key_of = {pid: key for key, pid in pid_of.items()}
        present = set(key_of)
        wanted = [int(p) for p in parts] if parts else None     # [] is all, as in render
        missing = [] if wanted is None else [p for p in wanted if p not in present]
        chosen = None if wanted is None else [key_of[p] for p in wanted if p in present]
        if chosen is not None and not chosen:
            raise ValueError(f"none of the parts {wanted} is in the deck on screen")

        field = None
        if fringe_file:
            from HBMToolbox.Tools.fields import ElementField

            field = ElementField.load(fringe_file)

        host.activate()
        self._plain()
        solid = working & (True if chosen is None else np.isin(model.cell_pid, chosen))
        ghost = np.zeros(model.n_cells, bool)
        if self.change is not None:
            scene.set_visible(np.flatnonzero(~working), False)
        if chosen is not None and not ghost_rest:
            # Whole parts, not their cells: hiding a part is one flag bit and
            # leaves what the user blanked inside it alone (a part tree can read
            # the same bit), where hiding cells re-extracts surfaces.
            scene.set_part_visible(sorted(set(keys) - set(chosen)), False)
        elif chosen is not None:
            ghost |= working & ~solid
        shown = sorted(set(sorted_unique(model.cell_pid[solid]).tolist()))
        colours = dict(model.part_rgb)                  # by the scene's part number
        if colour_by == "material":
            by_material = material_colours(self.materials)
            colours.update({key: by_material[pid] for key, pid in pid_of.items()
                            if pid in by_material})
            # One write for every shown cell, its colour looked up by part: a call
            # per part scans the whole model once per part (0.6 s on THUMS).
            table = np.array(sorted(colours), np.int64)
            rgb = np.array([colours[p] for p in table.tolist()], np.uint8)
            cells = np.flatnonzero(solid)
            scene.set_colour(cells, rgb[np.searchsorted(table, model.cell_pid[cells])])
        fringe = None
        if field is not None:
            values = field_mod.per_cell(model, field.families, cells=solid)
            valued = np.isfinite(values)
            if valued.any():
                low, high = (None, None) if fringe_range is None else fringe_range
                low, high = scene.set_field(values, low, high)
                fringe = [field.name, field.unit, low, high, int(valued.sum())]
            ghost |= solid & ~valued
        if ghost.any():
            scene.set_ghost(np.flatnonzero(ghost))
        if highlight:
            gold = np.flatnonzero(working & np.isin(
                model.cell_pid, [key_of[int(p)] for p in highlight if int(p) in key_of]))
            if gold.size:
                scene.set_highlight(gold)
        if view is not None:
            scene.camera.set_standard_view(view)
            host.view_turned(view)
        if fit:
            host.fit(solid)
        host.redraw()
        host.say(f"Shown on request: {len(shown)} part(s)"
                 + (", the rest ghosted" if chosen is not None and ghost_rest else "")
                 + (f";  fringe: {fringe[0]}{f' [{fringe[1]}]' if fringe[1] else ''} "
                    f"{fringe[2]:.4g} to {fringe[3]:.4g}" if fringe else "")
                 + (f"; not in the deck: {', '.join(map(str, missing))}" if missing else ""))
        return {"shown": [[pid_of.get(key, key), model.part_name.get(key, ""),
                           list(colours.get(key, (160,) * 3))] for key in shown],
                "ghosted": 0 if chosen is None or not ghost_rest
                else int(sorted_unique(model.cell_pid[working & ~solid]).size),
                "missing": missing, "view": view or host.view_name(),
                "colour_by": colour_by, "fringe": fringe}

    def reset(self) -> dict:
        """Back to the whole deck -- or the whole comparison -- as it opened."""
        self._need_model()
        host = self.host
        host.activate()
        if self.change is not None:
            self._show_change()
        else:
            self._plain()
            host.fit()
        host.redraw()
        host.say("Everything is shown again." if self.change is None
                 else f"{self.label or 'Changes'}: {self.change.summary()}")
        return self.status()

    def selection(self) -> dict:
        """The parts (and elements) the user collected with the Select pick."""
        model = self._need_model()
        cells = self._selected_cells()
        keys = sorted_unique(model.cell_pid[cells]).tolist() if cells.size else []
        pid_of = self._pid_of(keys)
        families = model.cell_family[cells]
        elements = {}
        for family in sorted_unique(families):
            name = model_mod.FAMILY_NAME.get(int(family), str(family))
            elements[name] = model.cell_eid[cells[families == family]][:SELECTION_LIMIT].tolist()
        return {"parts": sorted([pid_of[key], model.part_name.get(key, "")] for key in keys),
                "elements": elements, "element_count": int(cells.size),
                "deck": self.shown_path, "label": self.label}

    def visible(self) -> dict:
        """The parts on screen: at least one element of the deck shown, and solid.

        What LS-PrePost calls the active parts -- hidden and ghosted ones are
        left out, and so is the original's ghost in a comparison.
        """
        model = self._need_model()
        scene = self.host.scene
        on = self._working_cells() & scene.drawn() & ~scene.ghosted()
        keys = sorted_unique(model.cell_pid[on]).tolist()
        pid_of = self._pid_of(keys)
        return {"parts": sorted([pid_of[key], model.part_name.get(key, "")] for key in keys),
                "of": len(sorted_unique(model.cell_pid[self._working_cells()])),
                "deck": self.shown_path, "label": self.label}

    def picture(self) -> dict:
        """What the window shows, as a PNG."""
        self._need_model()
        if not self.host.activate():
            raise ValueError("the window is not on screen")
        image = self.host.grab()
        return {"png": base64.b64encode(png.encode(image)).decode("ascii"),
                "width": int(image.shape[1]), "height": int(image.shape[0])}

    # -- helpers --------------------------------------------------------------- #

    def _need_model(self):
        model = self.host.scene.model
        if model is None:
            raise ValueError("nothing to draw yet: no deck in the viewer, or one without "
                             "elements"
                             + ("; it is still reading one" if self.host.loading else ""))
        return model

    def _scope(self):
        """``(cells, {key: pid})`` of the host's :meth:`ViewHost.scope`, or ``(None, None)``."""
        scope = getattr(self.host, "scope", None)
        return (None, None) if scope is None or self.change is not None else scope()

    def _selected_cells(self) -> np.ndarray:
        """The host's selection, within the deck the commands are about."""
        cells = self.host.selection
        scope, _names = self._scope()
        return cells if scope is None or not cells.size else cells[scope[cells]]

    def _pid_of(self, keys) -> dict[int, int]:
        """``{key: part id}`` for the scene's part numbers ``keys``."""
        _cells, names = self._scope()
        return {int(k): int(names.get(int(k), k)) if names else int(k) for k in keys}

    def _working_cells(self) -> np.ndarray:
        """A mask of the cells that are the deck on screen (not the original's ghost,
        nor another model the window shows beside it)."""
        model = self.host.scene.model
        if self.change is not None:
            return self.change.after_cells
        cells, _names = self._scope()
        return np.ones(model.n_cells, bool) if cells is None else cells

    def _plain(self) -> None:
        """Everything visible and solid, in its part's colour, nothing marked."""
        scene = self.host.scene
        self.host.clear_hidden()
        cells, _names = self._scope()
        if cells is None:
            scene.show_all()
            scene.set_part_visible(scene.model.part_ids, True)
        else:                                    # the deck's own; the rest as they are
            scene.set_visible(np.flatnonzero(cells), True)
            scene.set_part_visible(sorted_unique(scene.model.cell_pid[cells]).tolist(), True)
        scene.clear_field()
        scene.set_colour(np.arange(scene.model.n_cells), None)
        scene.set_ghost(None)
        scene.set_highlight(None)
        scene.set_pickable(None)

    def _show_change(self) -> None:
        """The comparison on screen: what changed solid, the rest and the original ghosted.

        The cells that moved carry their displacement as a fringe from zero
        (with its legend), parts changed only on their cards are violet
        (:data:`.diff.CHANGED`), added ones gold, removed ones dark grey where
        they were (:data:`.diff.REMOVED`); the original's copy of what moved
        is a ghost where it used to be. Only the working copy can be picked.
        """
        change, scene = self.change, self.host.scene
        self.host.activate()
        self._plain()
        marked = change.marked_cells()
        if change.cards:
            scene.set_colour(change.cells_of(change.cards), diff_mod.CHANGED)
        if change.removed:
            scene.set_colour(change.cells_of(change.removed, after=False), diff_mod.REMOVED)
        if change.moved:
            scene.set_field(change.displacement, 0.0, max(change.max_displacement, 1e-12))
        scene.set_ghost(np.flatnonzero(~marked))
        if change.added:
            scene.set_highlight(change.cells_of(change.added))
        scene.set_pickable(np.flatnonzero(change.after_cells))
        shown = marked | change.before_cells
        self.host.fit(shown if shown.any() else None)


def material_colours(materials: dict[int, int]) -> dict[int, tuple[int, int, int]]:
    """One colour per material, in the deck's part order -- as the snapshot colours them."""
    by_mid: dict[int, tuple[int, int, int]] = {}
    out = {}
    for pid, mid in materials.items():
        by_mid.setdefault(mid, model_mod._fallback_rgb(len(by_mid)))
        out[pid] = by_mid[mid]
    return out


def read_deck(path: str) -> tuple:
    """A deck's :class:`~HBMToolbox.GlView.model.Model`, and pid -> material id."""
    from pathlib import Path

    from HBMToolbox import DynaParser

    return model_of(DynaParser.read(path), Path(path).name, path)


def model_of(deck, name: str = "", path: str | None = None) -> tuple:
    """A deck in memory as :func:`read_deck` gives one read from a file."""
    model = model_mod.build(deck, name=name, path=path)
    return model, model_mod.part_materials(deck)
