"""Reading what an OpenVT / HBM4VT load case ships besides its decks.

A case of the validation catalogue names everything it evaluates in Dynasaur
definition files (``data/metadata/00_*_ID.def``, JSON with an ``OBJECTS`` list:
a node, a cross-section, a contact, the rib parts of the model), describes the
HBM in ``HBM_characteristics_<HBM>.csv`` (unit system, mass, which ID file is
its) and sets its parameters -- the settling time above all -- in ``*PARAMETER``
cards of its master decks. This module reads the three, and nothing else: no
evaluation, no Dynasaur.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

#: Contact ids carry the side Dynasaur reads in ``rcforc``: ``"21000000m"``.
_CONTACT_ID = re.compile(r"^\s*(\d+)\s*([ms]?)\s*$")


@dataclass(frozen=True)
class CatalogueObject:
    """One entry of a Dynasaur ``OBJECTS`` list.

    Attributes
    ----------
    name : str
        Its name, which the case's calculations refer to (``"N_VERT_Bouquet_1994"``).
    kind : str
        Dynasaur's type: ``NODE``, ``OBJECT`` (parts), ``CROSS_SECTION``,
        ``CONTACT``, ``ENERGY_GLOBAL``, ``ENERGY_PART``, ...
    ids : tuple of int
        The ids listed. Empty when the entry gives a range instead.
    id_range : tuple of int or None
        ``(first, last)``, both included, when the entry gives ``id_range``.
    side : str
        For a contact: ``"m"`` (master) or ``"s"`` (slave) as the id's suffix
        says, ``""`` without one; ``""`` for everything else.
    """

    name: str
    kind: str
    ids: tuple[int, ...] = ()
    id_range: tuple[int, int] | None = None
    side: str = ""

    @property
    def id(self) -> int:
        """The one id of a single-id entry (a node, a section, a contact)."""
        if len(self.ids) != 1:
            raise ValueError(f"{self.name}: {len(self.ids)} ids, not one"
                             + (" (a range)" if self.id_range else ""))
        return self.ids[0]

    def contains(self, value: int) -> bool:
        """Whether *value* is one of the ids, or in the range."""
        if self.id_range is not None:
            return self.id_range[0] <= value <= self.id_range[1]
        return value in self.ids


def _entry(raw: dict, source: Path) -> CatalogueObject:
    try:
        name, kind = str(raw["name"]), str(raw["type"]).upper()
    except KeyError as exc:
        raise ValueError(f"{source}: an object without {exc.args[0]!r}") from None
    if "id_range" in raw:
        first, last = (int(v) for v in raw["id_range"])
        return CatalogueObject(name, kind, (), (first, last))
    ids, sides = [], set()
    for value in raw.get("id", ()):
        if kind == "CONTACT":
            match = _CONTACT_ID.match(str(value))
            if not match:
                raise ValueError(f"{source}: contact {name!r} has id {value!r}")
            ids.append(int(match.group(1)))
            sides.add(match.group(2))
        else:
            ids.append(int(value))
    if len(sides) > 1:
        raise ValueError(f"{source}: contact {name!r} mixes sides {sorted(sides)}")
    return CatalogueObject(name, kind, tuple(ids), None, sides.pop() if sides else "")


def read_objects(*paths) -> dict[str, CatalogueObject]:
    """The objects of one or more definition files, by name.

    Raises
    ------
    ValueError
        If a name occurs twice (in one file or across them): the case's
        calculations refer to objects by name, so a second one would be
        ambiguous.
    """
    objects: dict[str, CatalogueObject] = {}
    for path in paths:
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        for raw in data.get("OBJECTS", ()):
            entry = _entry(raw, path)
            if entry.name in objects:
                raise ValueError(f"{path}: object {entry.name!r} is defined twice")
            objects[entry.name] = entry
    return objects


#: Time unit, in seconds, of the unit systems the catalogue names.
TIME_UNIT = {"s_mm_ton": 1.0, "ms_mm_kg": 1e-3}


@dataclass(frozen=True)
class HbmCharacteristics:
    """One row of ``HBM_characteristics_<HBM>.csv``.

    Attributes
    ----------
    hbm : str
        ``HBM_ID`` (``"THUMS_v4.1_50M"``).
    organisation, solver : str
        Who ran it, with what.
    id_file : str
        The definition file of the model's own ids (``00_THUMS_v4.1_50M_IDs.def``).
    unit_system : str
        ``"s_mm_ton"`` or ``"ms_mm_kg"``.
    mass : float
        ``HBM_mass`` in kg, what the added-mass check is a percentage of.
    measures : dict
        Every other column (the anthropometric measures, in mm), as numbers.
    """

    hbm: str
    organisation: str
    solver: str
    id_file: str
    unit_system: str
    mass: float
    measures: dict = field(default_factory=dict)

    @property
    def time_unit(self) -> float:
        """Duration of one model time unit in seconds."""
        try:
            return TIME_UNIT[self.unit_system]
        except KeyError:
            raise ValueError(f"unit system {self.unit_system!r} is not one of "
                             f"{', '.join(TIME_UNIT)}") from None


def read_hbm_characteristics(path) -> HbmCharacteristics:
    """The (first) row of an ``HBM_characteristics_*.csv`` (``;``-separated)."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))
    if not rows:
        raise ValueError(f"{path}: no HBM row")
    row = {k.strip(): (v or "").strip() for k, v in rows[0].items() if k}
    known = {"HBM_ID", "Organisation", "Solver", "ID_file", "Unit_system", "HBM_mass"}
    missing = known - set(row)
    if missing:
        raise ValueError(f"{path}: missing column(s) {', '.join(sorted(missing))}")
    measures = {}
    for key, value in row.items():
        if key not in known and value:
            try:
                measures[key] = float(value)
            except ValueError:
                measures[key] = value
    return HbmCharacteristics(row["HBM_ID"], row["Organisation"], row["Solver"],
                              row["ID_file"], row["Unit_system"], float(row["HBM_mass"]),
                              measures)


@dataclass(frozen=True)
class MasterInfo:
    """What a master deck says about itself: its version and its parameters."""

    path: Path
    version: str | None
    parameters: dict[str, float | int | str]


def read_master(path) -> MasterInfo:
    """The ``Version:`` line and the ``*PARAMETER`` values of a master deck.

    Only the file itself is read, not its includes (a case's master decks
    include the HBM, which need not be there to evaluate a run). The cards are
    fixed width, up to four pairs a line: a 10-column field holding the type
    letter (``R`` / ``I`` / ``C``) and the name, then a 10-column value --
    ``R SetHBM        350.``, what the catalogue notebooks look for.
    """
    path = Path(path)
    version = None
    parameters: dict[str, float | int | str] = {}
    in_parameter = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if version is None and line.startswith("Version:"):
            version = line.split(":", 1)[1].strip() or None
        if line.startswith("*"):
            in_parameter = line.strip().upper().startswith("*PARAMETER")
            continue
        if not in_parameter or line.startswith("$") or not line.strip():
            continue
        for start in range(0, min(len(line), 80), 20):
            head, text = line[start:start + 10], line[start + 10:start + 20].strip()
            kind, name = head[:1].upper(), head[1:].strip()
            if kind not in ("R", "I", "C") or not name or not text:
                continue
            try:
                if kind == "R":
                    parameters[name] = float(text)
                elif kind == "I":
                    parameters[name] = int(float(text))
                else:
                    parameters[name] = text
            except ValueError:
                continue                             # an expression, not a value
    return MasterInfo(path, version, parameters)
