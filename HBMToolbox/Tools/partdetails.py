"""HBMToolbox.Tools.partdetails -- everything worth knowing about one part.

:func:`part_details` gathers what a ``*PART`` is and what it carries: its
keyword, title and file, its elements by keyword and its nodes, the box they
span, its section and material (with the few values a reader looks for
first: formulation, thickness, density, stiffness), its hourglass control,
and -- unless asked not to -- its mass and centre of gravity
(:class:`~HBMToolbox.Tools.mass.MassProperties`, on this part alone).

Read only, and cheap enough to ask of one part at a time on a whole-body model
(THUMS AM50, 2382 parts: some 70 ms with the mass, measured).

Typical use::

    from HBMToolbox.Tools import part_details

    details = part_details(deck, 82002001)
    print(details.text())

:func:`combined_rows` sums several parts' details up: elements, the box they
span, their mass and common centre of gravity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..DynaParser import Deck
from .mass import BodyMass, MassProperties
from .materials import _stated_units

#: The section fields shown, in this order, where a section has them: the
#: formulation and what sizes the element (shell and thick-shell thickness and
#: integration points, beam cross section, seatbelt area, discrete mass).
SECTION_FIELDS = ("elform", "nip", "t1", "t2", "t3", "t4", "cst", "a", "ts1", "tt1",
                  "area", "thick", "dro", "kd")

#: The material fields shown where a material has them: density, Young's
#: modulus, Poisson's ratio, yield stress.
MATERIAL_FIELDS = ("ro", "e", "pr", "sigy")


@dataclass
class PartDetails:
    """The result of :func:`part_details`.

    Attributes
    ----------
    pid : int
    title : str
        The ``*PART`` heading, stripped.
    keyword : str
        The part keyword as read (``*PART``, ``*PART_AVERAGED``, ...).
    file : str or None
        The include file the ``*PART`` is in (as the deck names it).
    elements : dict
        ``{element keyword: count}`` of the elements with this part id.
    n_nodes : int
        The distinct nodes those elements use.
    bounds : numpy.ndarray or None
        ``(2, 3)``: the lowest and highest corner of those nodes, as the deck
        has them; ``None`` with no nodes.
    secid : int or None
        As the card writes it.
    section, section_title : str or None
        The section's keyword name (without ``_TITLE``) and its title, where
        the deck defines the section.
    section_values : dict
        The :data:`SECTION_FIELDS` the section has, ``{field: value}``.
    materials : list of tuple
        ``(mid, keyword name or None, title or None)`` of every material the
        part uses -- one, or a composite's layers.
    material_values : dict
        The :data:`MATERIAL_FIELDS` of the part's material, when it has one.
    hgid : int or None
        The hourglass id, ``None`` for none; ``hourglass`` its IHQ when the
        deck defines it.
    mass : BodyMass or None
        Mass, centre of gravity and inertia of the part; ``None`` when it was
        not asked for or nothing of it could be weighed.
    mass_complete : bool
        False when some of the part's elements could not be weighed;
        ``mass_note`` then says what.
    """

    pid: int
    title: str = ""
    keyword: str = "*PART"
    file: str | None = None
    elements: dict[str, int] = field(default_factory=dict)
    n_nodes: int = 0
    bounds: np.ndarray | None = None
    secid: int | str | None = None              # "12 (&secid)" for a parameter
    section: str | None = None
    section_title: str | None = None
    section_values: dict = field(default_factory=dict)
    materials: list[tuple] = field(default_factory=list)
    material_values: dict = field(default_factory=dict)
    hgid: int | str | None = None
    hourglass: object = None
    mass: BodyMass | None = None
    mass_complete: bool = True
    mass_note: str = ""
    #: The unit system the deck states (a PRIMER ``*UNITS`` card), or ``None``:
    #: the values are then in whatever units the model is in, unnamed.
    units: object = None

    @property
    def n_elements(self) -> int:
        return sum(self.elements.values())

    def text(self) -> str:
        """The details as lines of ``label: value``."""
        return "\n".join(f"{label}: {value}" if label else value
                         for label, value in self.rows())

    def rows(self) -> list[tuple[str, str]]:
        """``(label, value)`` lines, a ``("", heading)`` before each group --
        what a window or a printout shows."""
        rows: list[tuple[str, str]] = [("", "Part"), ("ID", str(self.pid)),
                                       ("Title", self.title or "(none)"),
                                       ("Keyword", self.keyword)]
        if self.file:
            rows.append(("File", self.file))
        rows.append(("", "Mesh"))
        kinds = ", ".join(f"{n:,} {name.removeprefix('*ELEMENT_').lower()}"
                          for name, n in sorted(self.elements.items()))
        rows.append(("Elements", f"{self.n_elements:,}" + (f" ({kinds})" if kinds else "")))
        rows.append(("Nodes", f"{self.n_nodes:,}"))
        mass_unit, length_unit, stress_unit = _unit_names(self.units)
        if self.bounds is not None:
            size = self.bounds[1] - self.bounds[0]
            rows.append(("Size", " x ".join(_number(v) for v in size)
                         + (f" {length_unit}" if length_unit else "")))
        rows.append(("", "Section"))
        if self.secid is None:
            rows.append(("Section", "(none)"))
        else:
            rows.append(("Section", _named(self.section, self.secid, self.section_title)))
            rows += [(name, value) for name, value in _section_lines(self.section_values)]
        rows.append(("", "Material"))
        if not self.materials:
            rows.append(("Material", "(none)"))
        for mid, name, title in self.materials:
            rows.append(("Material", _named(name, mid, title)))
        labels = {"ro": "Density", "e": "Young's modulus", "pr": "Poisson's ratio",
                  "sigy": "Yield stress"}
        units = {"ro": f"{mass_unit}/{length_unit}³" if mass_unit else "",
                 "e": stress_unit, "sigy": stress_unit, "pr": ""}
        rows += [(labels[k], f"{_number(v)} {units[k]}".strip())
                 for k, v in self.material_values.items()]
        if self.hgid:
            rows.append(("Hourglass", f"HGID {self.hgid}" + (
                f", IHQ {self.hourglass}" if self.hourglass is not None else "")))
        rows.append(("", "Mass"))
        if self.mass is None:
            rows.append(("Mass", "not weighed"))
        else:
            rows.append(("Mass", _mass_text(self.mass.mass, self.units)))
            rows.append(("Centre of gravity", ", ".join(_number(v) for v in self.mass.cog)
                         + (f" {length_unit}" if length_unit else "")))
            if not self.mass_complete:
                rows.append(("", f"(incomplete: {self.mass_note})"))
        return rows


def part_details(deck: Deck, pid: int, *, mass: bool = True) -> PartDetails:
    """What part ``pid`` of ``deck`` is and carries (:class:`PartDetails`).

    ``mass=False`` skips the weighing, the one part of it that reads the
    deck's elements beyond the part's own. Raises ``KeyError`` for a part id
    the deck does not define.
    """
    graph = deck.graph
    pid = int(pid)
    part = graph.parts[pid]                          # KeyError: no such part
    values = part.values
    details = PartDetails(pid=pid, title=str(getattr(part, "title", "") or "").strip(),
                          keyword=part.name)
    source = getattr(part, "source_include", None)
    if source is not None:
        details.file = getattr(source, "filename", None)

    _eids, node_ids, by_type = graph.part_mesh([pid])
    details.elements = dict(by_type)
    details.n_nodes = len(node_ids)
    if node_ids:
        xyz = np.asarray(deck.geometry.coordinates_of(node_ids, missing="nan"), float)
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        if len(xyz):
            details.bounds = np.array([xyz.min(axis=0), xyz.max(axis=0)])

    secid = values.get("secid")
    details.secid = _plain(secid, deck)
    section = graph.section_of_part(pid) if secid is not None else None
    if section is not None:
        details.section = _kind(section)
        details.section_title = _title(section)
        details.section_values = {k: section.values[k] for k in SECTION_FIELDS
                                  if section.values.get(k) is not None}

    mids = tuple(getattr(part, "material_ids", ()) or ())
    if not mids and values.get("mid") is not None:
        mids = (values.get("mid"),)
    for mid in mids:
        material = graph.materials.get(mid)
        found = material is not None
        details.materials.append((_plain(mid, deck), _kind(material) if found else None,
                                  _title(material) if found else None))
    material = graph.material_of_part(pid)
    if material is not None:
        details.material_values = {k: material.values[k] for k in MATERIAL_FIELDS
                                   if material.values.get(k) is not None}

    hgid = values.get("hgid")
    if hgid:
        details.hgid = _plain(hgid, deck)
        hourglass = graph.hourglass_of_part(pid)
        if hourglass is not None:
            details.hourglass = hourglass.values.get("ihq")

    details.units = _stated_units(deck)
    if mass:
        report = MassProperties(deck, parts=[pid]).run()
        body = report.parts.get(pid)
        details.mass = body if body is not None and body.mass > 0.0 else None
        details.mass_complete = report.complete
        if not report.complete:
            details.mass_note = report.coverage()
    return details


def combined_rows(details: list[PartDetails], *,
                  n_nodes: int | None = None) -> list[tuple[str, str]]:
    """What several parts make together, as :meth:`PartDetails.rows` lines
    under a ``("", "Together")`` heading: how many parts, their elements by
    keyword, ``n_nodes`` (the distinct nodes, when the caller counted them --
    parts share nodes, so the parts' own counts do not add up), the box they
    span, and their mass and common centre of gravity.

    The mass is the sum of the parts weighed; when some were not, a note says
    how many were. The units are named when all parts state the same system.
    """
    rows: list[tuple[str, str]] = [("", "Together"), ("Parts", f"{len(details):,}")]
    elements: dict[str, int] = {}
    for d in details:
        for name, n in d.elements.items():
            elements[name] = elements.get(name, 0) + n
    kinds = ", ".join(f"{n:,} {name.removeprefix('*ELEMENT_').lower()}"
                      for name, n in sorted(elements.items()))
    total = sum(elements.values())
    rows.append(("Elements", f"{total:,}" + (f" ({kinds})" if kinds else "")))
    if n_nodes is not None:
        rows.append(("Nodes", f"{n_nodes:,}"))
    systems = {getattr(d.units, "name", None) for d in details}
    units = details[0].units if details and len(systems) == 1 else None
    _mass_unit, length_unit, _stress = _unit_names(units)
    unit = f" {length_unit}" if length_unit else ""
    boxes = [d.bounds for d in details if d.bounds is not None]
    if boxes:
        low = np.min([b[0] for b in boxes], axis=0)
        high = np.max([b[1] for b in boxes], axis=0)
        rows.append(("Size", " x ".join(_number(v) for v in high - low) + unit))
    weighed = [d for d in details if d.mass is not None]
    mass = sum(float(d.mass.mass) for d in weighed)
    if not weighed or mass <= 0.0:
        rows.append(("Mass", "not weighed"))
        return rows
    rows.append(("Mass", _mass_text(mass, units)))
    cog = sum(float(d.mass.mass) * np.asarray(d.mass.cog, float) for d in weighed) / mass
    rows.append(("Centre of gravity", ", ".join(_number(v) for v in cog) + unit))
    short = [d for d in details if d.mass is None or not d.mass_complete]
    if short:
        rows.append(("", f"(incomplete: {len(details) - len(short)} of "
                         f"{len(details)} parts fully weighed)"))
    return rows


def _plain(value, deck=None):
    """An id as a plain int where it is one; a ``&parameter`` as the id it
    stands for with its name, ``"12 (&secid)"`` (as it is if it names none)."""
    from ..DynaParser.core.field import ParameterRef

    if isinstance(value, ParameterRef):
        ident = deck.resolve_id(value) if deck is not None else None
        return value.raw.strip() if ident is None else f"{ident} ({value.raw.strip()})"
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def _kind(kw) -> str:
    """The keyword's name without ``_TITLE``: the title is shown on its own."""
    return kw.name.removesuffix("_TITLE")


def _title(kw) -> str | None:
    title = getattr(kw, "title", None)
    return str(title).strip() or None if title is not None else None


def _named(name, ident, title) -> str:
    """``*SECTION_SHELL 12 'skin'``."""
    text = f"{name or 'undefined'} {ident}"
    return f"{text} '{title}'" if title else text


def _number(value) -> str:
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return str(value)


#: The stress unit of the systems a ``*UNITS`` card can name.
_STRESS = {"kg-mm-ms": "GPa", "t-mm-s": "MPa", "kg-m-s": "Pa"}


def _unit_names(units) -> tuple[str, str, str]:
    """``(mass, length, stress)`` unit names of a system; empty when unknown."""
    if units is None:
        return "", "", ""
    parts = units.name.split("-")
    mass, length = (parts + ["", ""])[:2]
    return mass, length, _STRESS.get(units.name, "")


def _mass_text(value: float, units) -> str:
    """``7.28876e-06 t (7.29 g)``: in the model's unit, and in g or kg."""
    text = _number(value)
    if units is None:
        return text
    kg = value * float(units.mass)
    plain = f"{kg * 1e3:.3g} g" if kg < 1.0 else f"{kg:.4g} kg"
    return f"{text} {units.name.split('-')[0]} ({plain})"


def _section_lines(values: dict) -> list[tuple[str, str]]:
    """The section values as lines under their card names (``ELFORM``, ...);
    a shell's four equal corner thicknesses as one ``T``."""
    shown = dict(values)
    corners = [shown.get(f"t{i}") for i in range(1, 5)]
    if None not in corners and len({_number(v) for v in corners}) == 1:
        for i in range(1, 5):
            del shown[f"t{i}"]
        shown["t"] = corners[0]                     # after ELFORM, NIP
    return [(key.upper(), _number(value)) for key, value in shown.items()]
