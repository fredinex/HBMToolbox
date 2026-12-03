"""Find a ``*DATABASE_CROSS_SECTION`` in the deck and work out its geometry.

What comes out is a :class:`CrossSection` of plain numbers and id arrays; a
viewer turns that into cells to draw. The split is what lets the geometry --
which corner of the cutting plane the origin is, what an omitted edge vector
means -- be tested without a render window.

``secforc`` reports a section by number, and the deck says what that number
cuts through: the elements whose forces are summed (the ``SET`` form) or the
plane LS-DYNA cuts with (the ``PLANE`` form). Both are drawn on the criterion's
page beside the force it produced.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np



#: The element sets a ``_SET`` cross section sums forces over, by card field,
#: with the set kind :meth:`Deck.evaluate_set` knows them as. Solids and
#: shells only -- they are what the mesh builder draws.
_ELEMENT_SETS: tuple[tuple[str, str], ...] = (("hsid", "solid"), ("ssid", "shell"))

#: The rest of the element sets the card may name. They contribute to the
#: force but cannot be drawn (no beam or thick-shell cells in the 3D view), so
#: the page says so rather than showing a section that is quietly incomplete.
_UNDRAWN_SETS: tuple[tuple[str, str], ...] = (
    ("bsid", "beam"), ("tsid", "thick-shell"), ("dsid", "discrete"))

#: How far a cutting plane with no extent of its own is drawn, as a fraction
#: of the model's bounding-box diagonal. LS-DYNA's own default is an infinite
#: plane; a picture needs an edge, and a quarter of the model is big enough to
#: read as "through everything" without swallowing the body it cuts.
INFINITE_SPAN = 0.25

#: Corners of a circular cutting plane. Enough that the edge reads as a circle
#: at any zoom the page offers.
_CIRCLE_POINTS = 48


@dataclass(frozen=True)
class CrossSection:
    """What the deck says the cross section ``secforc`` calls *section_id* is.

    The two forms answer different halves of the picture. A ``SET`` section
    names its own elements and nodes, so it can be drawn exactly: the cut
    elements are highlighted on the parts they belong to. A ``PLANE`` section
    names a cutting plane that LS-DYNA turns into those sets internally, and
    the deck does not hold the result -- so the plane itself is drawn instead,
    over whatever parts its part set restricts it to.
    """

    section_id: int
    kind: str                                 # "plane" or "set"
    title: str = ""
    #: Parts to draw as context: the parts of the cut elements (``SET``), or
    #: the part set the plane is restricted to (``PLANE``).
    part_ids: tuple[int, ...] = ()
    #: The cut elements, highlighted on those parts (``SET`` only).
    element_ids: tuple[int, ...] = ()
    #: The nodes the section is measured at (``SET`` only).
    node_ids: tuple[int, ...] = ()
    #: Cutting plane (``PLANE`` only): its origin and orthonormal frame, where
    #: *normal* is N, *edge* is L and *binormal* is M = N x L.
    origin: tuple[float, float, float] | None = None
    normal: tuple[float, float, float] | None = None
    edge: tuple[float, float, float] | None = None
    binormal: tuple[float, float, float] | None = None
    #: Edge lengths a and b, or None for LS-DYNA's infinite plane.
    lenl: float | None = None
    lenm: float | None = None
    #: A circular cut plane's radius, 0 for a rectangular one.
    radius: float = 0.0
    #: What the page should say about what it could not draw.
    notes: tuple[str, ...] = ()

    @property
    def is_plane(self) -> bool:
        return self.kind == "plane"

    def describe(self) -> str:
        """One line naming the section, for the parameter panel."""
        what = "cutting plane" if self.is_plane else "element and node sets"
        text = f"section {self.section_id} — {what}"
        return f"{text} “{self.title}”" if self.title else text


# -- finding it -------------------------------------------------------------- #

def cross_section_ids(deck) -> list[tuple[int, object]]:
    """``(id, keyword)`` for every ``*DATABASE_CROSS_SECTION_*``, in deck order.

    The id is the one ``secforc`` reports the section under: the ``CSID`` of
    the ``_ID`` form, and otherwise the section's position in the deck --
    LS-DYNA numbers the cross sections in the order it reads them.
    """
    out: list[tuple[int, object]] = []
    for ordinal, keyword in enumerate(deck.get_database_cards("CROSS_SECTION"),
                                      start=1):
        csid = getattr(keyword, "csid", None)
        out.append((int(csid) if csid else ordinal, keyword))
    return out


def cross_section_choices(deck) -> list[tuple[int, str]]:
    """``(id, label)`` for every cross section in *deck*, for a picker.

    The id a section is reported under is not written anywhere the user can
    read it off -- an ``_ID`` form carries its CSID, and the rest are numbered
    by where they happen to sit in the deck -- so typing one into a box meant
    counting ``*DATABASE_CROSS_SECTION`` cards by hand. This is that count,
    with whatever the deck calls each section beside it.

    Deliberately light: the id, the heading and which form the card takes,
    read straight off the keyword. Working out what a section actually cuts
    through means evaluating its sets over the whole model
    (:func:`find_cross_section`), which is far more than filling a combobox
    is worth.
    """
    if deck is None:
        return []
    choices: list[tuple[int, str]] = []
    for csid, keyword in cross_section_ids(deck):
        form = ("cutting plane"
                if keyword.name.upper().startswith(
                    "*DATABASE_CROSS_SECTION_PLANE")
                else "element and node sets")
        title = _title(keyword)
        choices.append((csid, f"{csid} \u2014 {title} ({form})" if title
                        else f"{csid} \u2014 {form}"))
    return choices


def find_cross_section(deck, section_id: int) -> CrossSection | None:
    """Resolve the cross section ``secforc`` calls *section_id*, or None.

    None means the deck has no such section -- which is not an error the run
    cares about (the forces come from the binout, not from here), only a
    picture that cannot be drawn.
    """
    if deck is None or not section_id:
        return None
    wanted = int(section_id)
    # One graph for the whole resolution: every set lookup below would
    # otherwise rebuild the deck's id indices from scratch.
    with deck.frozen_graph():
        for csid, keyword in cross_section_ids(deck):
            if csid != wanted:
                continue
            if keyword.name.upper().startswith("*DATABASE_CROSS_SECTION_PLANE"):
                return _resolve_plane(deck, wanted, keyword)
            return _resolve_set(deck, wanted, keyword)
    return None


def _title(keyword) -> str:
    return (getattr(keyword, "heading", None) or "").strip()


def _id_value(deck, value) -> int:
    """An id field as an int, resolving a ``&parameter`` reference; 0 if unset."""
    try:
        resolved = deck.resolve(value)
    except Exception:               # noqa: BLE001 -- unknown parameter: unset
        return 0
    try:
        return int(resolved or 0)
    except (TypeError, ValueError):
        return 0


# -- the SET form ------------------------------------------------------------ #

def _resolve_set(deck, section_id: int, keyword) -> CrossSection:
    """A section given as node and element sets: draw the elements it sums."""
    values = getattr(keyword, "values", {})
    notes: list[str] = []
    element_ids: list[int] = []
    for card_field, kind in _ELEMENT_SETS:
        sid = _id_value(deck, values.get(card_field))
        if not sid:
            continue
        evaluated = deck.evaluate_set(sid, kind=kind)
        if evaluated is None:
            notes.append(f"{kind} set {sid} is not in the deck")
            continue
        element_ids.extend(int(i) for i in evaluated.ids)

    node_ids: list[int] = []
    nsid = _id_value(deck, values.get("nsid"))
    if nsid:
        nodes = deck.evaluate_set(nsid, kind="node")
        if nodes is None:
            notes.append(f"node set {nsid} is not in the deck")
        else:
            node_ids = [int(i) for i in nodes.ids]

    for card_field, kind in _UNDRAWN_SETS:
        if _id_value(deck, values.get(card_field)):
            notes.append(f"a {kind} set is part of the section but is not drawn")

    parts = parts_of_elements(deck, element_ids)
    if element_ids and not parts:
        notes.append("none of the section's elements are in the deck")
    elif not element_ids:
        notes.append("the section names no solid or shell set to draw")
    return CrossSection(
        section_id=section_id, kind="set", title=_title(keyword),
        part_ids=tuple(parts), element_ids=tuple(element_ids),
        node_ids=tuple(node_ids), notes=tuple(notes))


def parts_of_elements(deck, element_ids) -> list[int]:
    """The parts *element_ids* belong to -- the body a section cuts through.

    One pass over the element keywords rather than a lookup per element: a
    cross section through a femur is a few hundred elements, but the per-element
    index the deck would build to answer them one at a time is over the whole
    model.
    """
    import numpy as np

    from HBMToolbox.DynaParser.keywords.element import (
        ElementShellKeyword,
        ElementSolidKeyword,
    )

    wanted = np.unique(np.asarray(list(element_ids), dtype=np.int64))
    if wanted.size == 0:
        return []
    found: set[int] = set()
    for keyword in deck.keywords:
        if not isinstance(keyword, (ElementShellKeyword, ElementSolidKeyword)):
            continue
        table = keyword.table
        if not len(table):
            continue
        eids = table.column("eid")
        keep = np.isin(eids, wanted)
        if keep.any():
            found.update(int(p) for p in np.unique(table.column("pid")[keep]))
    return sorted(found)


# -- the PLANE form ---------------------------------------------------------- #

def _resolve_plane(deck, section_id: int, keyword) -> CrossSection:
    """A section given as a cutting plane: draw the plane and what it cuts."""
    import numpy as np
    values = getattr(keyword, "values", {})
    notes: list[str] = []

    radius = float(values.get("radius") or 0.0)
    tail = _triple(values, "xct", "yct", "zct")
    head = _triple(values, "xch", "ych", "zch")
    if radius < 0.0:
        # A negative radius says XCT and XCH are node ids and the other four
        # coordinates are ignored -- the plane then follows the model rather
        # than sitting at fixed coordinates.
        radius = -radius
        tail, head, missing = _nodal_axis(deck, values)
        if missing:
            notes.append("the nodes the plane is defined by are not in the deck")

    origin = tail
    normal = head - origin
    if not np.linalg.norm(normal):
        notes.append("the plane's normal vector has no length; drawn along z")
        normal = np.array([0.0, 0.0, 1.0])
    normal = normal / np.linalg.norm(normal)

    edge = _edge_vector(values, origin, normal)
    binormal = np.cross(normal, edge)

    lenl = float(values.get("lenl") or 0.0) or None
    lenm = float(values.get("lenm") or 0.0) or None
    if radius:
        # A circular plane ignores the edge vector and both lengths outright.
        lenl = lenm = None

    parts = _plane_parts(deck, values, notes)
    # Plain floats, not numpy scalars: this is the deck's answer, and a
    # repr full of np.float64 is nobody's idea of one.
    return CrossSection(
        section_id=section_id, kind="plane", title=_title(keyword),
        part_ids=tuple(parts), origin=_tuple(origin), normal=_tuple(normal),
        edge=_tuple(edge), binormal=_tuple(binormal), lenl=lenl, lenm=lenm,
        radius=radius, notes=tuple(notes))


def _tuple(vector: np.ndarray) -> tuple[float, float, float]:
    return tuple(float(v) for v in vector)


def _triple(values: dict, *names: str) -> np.ndarray:
    import numpy as np
    return np.array([float(values.get(n) or 0.0) for n in names])


def _nodal_axis(deck, values) -> tuple[np.ndarray, np.ndarray, bool]:
    """``(tail, head, missing)`` for a plane whose XCT / XCH are node ids."""
    import numpy as np
    ids = [_id_value(deck, values.get("xct")), _id_value(deck, values.get("xch"))]
    coords, found = deck.geometry.coordinates_of(ids, missing="mask")
    coords = np.where(found[:, None], coords, 0.0)
    return coords[0], coords[1], not bool(found.all())


def _edge_vector(values: dict, origin: np.ndarray,
                 normal: np.ndarray) -> np.ndarray:
    """The unit edge vector L, in the plane.

    The card gives the *head* of L, which originates at the plane's origin.
    An omitted card leaves it at zero, which is the origin again and so no
    direction at all; an axis of the plane is picked instead, since which way
    round a rectangle is drawn matters only when the deck says.
    """
    import numpy as np
    edge = _triple(values, "xhev", "yhev", "zhev") - origin
    # Only the component in the plane is an edge of it.
    edge = edge - normal * float(edge @ normal)
    length = float(np.linalg.norm(edge))
    if length > 1e-12:
        return edge / length
    # Any direction perpendicular to the normal will do: cross it with the
    # axis it is least aligned with, which cannot come out as zero.
    axis = np.zeros(3)
    axis[int(np.argmin(np.abs(normal)))] = 1.0
    fallback = np.cross(normal, axis)
    return fallback / np.linalg.norm(fallback)


def _plane_parts(deck, values: dict, notes: list[str]) -> list[int]:
    """The parts a cutting plane is restricted to, via its part set."""
    psid = _id_value(deck, values.get("psid"))
    if not psid:
        # PSID 0 means every part in the model. Drawing an HBM whole is a
        # picture of a body with a plane somewhere inside it, and minutes of
        # mesh building for it, so the plane is shown on its own instead.
        notes.append("the plane cuts every part (PSID = 0); "
                     "only the plane itself is drawn")
        return []
    part_set = deck.evaluate_set(psid, kind="part")
    if part_set is None:
        notes.append(f"part set {psid} is not in the deck")
        return []
    return [int(p) for p in part_set.ids]


# -- what gets drawn --------------------------------------------------------- #

def plane_polygon(section: CrossSection, model_span: float) -> np.ndarray | None:
    """The corners of the cutting plane, as an ``(N, 3)`` array.

    *model_span* is the size of the model the plane cuts (see
    :func:`model_span`): LS-DYNA's default plane is infinite, and a picture
    needs an edge, so an unbounded plane is drawn over
    :data:`INFINITE_SPAN` of it.

    A finite rectangle is anchored the way the manual's Figure 16-2 draws it:
    the plane's origin is a *corner*, with edge a running along L and edge b
    along M. An infinite one has no corner to be anchored by, so it is centred
    on the origin instead -- which is where the section is.
    """
    import numpy as np
    if not section.is_plane or section.origin is None:
        return None
    origin = np.asarray(section.origin, dtype=float)
    edge = np.asarray(section.edge, dtype=float)
    binormal = np.asarray(section.binormal, dtype=float)

    if section.radius:
        angles = np.linspace(0.0, 2.0 * np.pi, _CIRCLE_POINTS, endpoint=False)
        return (origin
                + section.radius * np.cos(angles)[:, None] * edge
                + section.radius * np.sin(angles)[:, None] * binormal)

    # A model with no nodes to measure leaves nothing to scale by; the
    # section's own numbers are then all there is to draw it at.
    span = (model_span * INFINITE_SPAN
            or section.radius or section.lenl or section.lenm or 1.0)

    # A given length runs from the origin outwards -- the corner -- while an
    # omitted one is unbounded and has no corner to run from, so the span is
    # centred on the origin instead. Either edge can be either.
    low_l, high_l = ((0.0, section.lenl) if section.lenl
                     else (-span / 2.0, span / 2.0))
    low_m, high_m = ((0.0, section.lenm) if section.lenm
                     else (-span / 2.0, span / 2.0))
    return np.array([origin + low_l * edge + low_m * binormal,
                     origin + high_l * edge + low_m * binormal,
                     origin + high_l * edge + high_m * binormal,
                     origin + low_l * edge + high_m * binormal])


def model_span(deck) -> float:
    """The model's bounding-box diagonal -- the scale a picture of it has."""
    import numpy as np
    try:
        low, high = deck.geometry.bounding_box()
    except Exception:               # noqa: BLE001 -- an empty or odd deck
        return 0.0
    span = float(np.linalg.norm(np.asarray(high) - np.asarray(low)))
    return span if np.isfinite(span) else 0.0
