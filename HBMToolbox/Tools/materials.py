"""HBMToolbox.Tools.materials -- are a model's material cards believable?

``deck.validate()`` answers whether every curve a ``*MAT`` names exists. This
answers what it cannot: whether those curves, and the card's own numbers, are
ones LS-DYNA can use and a material can have. Three findings:

* **non_monotonic** -- a curve reached from a material whose abscissa does not
  increase, or a table whose values do not. R16 requires both: a table's
  "values must be in ascending order", and a ``*DEFINE_CURVE`` whose abscissa
  does not increase monotonically is only allowed as ``DATTYP = 1`` / ``6``
  general data -- which no material reads. The abscissa is taken as LS-DYNA
  takes it, ``SFA x (value + OFFA)``, so a negative scale factor reverses it.
* **rate_not_covered** -- strain-rate data that stops short of the rates the
  run will see. Given ``max_rate`` in 1/s, every curve whose abscissa is a
  strain rate and every table filed by one is checked to reach it. Given the
  rates a run *measured* (:func:`rates_from_run`), each material is held to
  the peak its own parts reached instead -- the brain to the brain's, a rib to
  a rib's -- and ``max_rate``, if also given, covers the materials none of
  whose parts the run wrote out. Beyond its
  data LS-DYNA holds a table at its last curve (and extrapolates a curve), so
  a crash run whose rates exceed the material's data does so silently. The
  low end is not asked about: below the lowest rate the lowest curve is used,
  and that is the quasi-static answer a table is written to give -- THUMS's
  rate tables start anywhere from 0.0005/s to 10/s, and none of them is wrong
  for it. A first rate value below zero is read as
  the natural log of the rate, as the manual has it for rate curves
  ("If the first strain rate value ... is negative, it is assumed that all
  strain rate values are given as a natural logarithm"). Which axis is a rate
  comes from :data:`~.units.catalog.CURVE_USES` -- the same statement the unit
  conversion reads -- carried down any nest of tables.
* **implausible** -- a density outside the band a material's can be in, or a
  stress (modulus, yield, ...) above it, once the value is taken to SI through
  the deck's unit system; likewise a viscosity, a translational spring
  stiffness or damping constant, and a belt's or fabric's mass per length or
  area (:data:`BANDS`); and an isotropic Poisson's ratio outside
  (-1, 0.5). Per dimension, not per material: the bands are wide on purpose
  (a brain is a kilopascal, a bone twenty gigapascal), so what they catch is
  the factor of a thousand a unit mistake puts in a number, not a material
  law somebody disagrees with. A stress has no floor: the small ones on a
  real model are deliberate -- a tangent modulus of 1e-20 for perfect
  plasticity, a cavitation pressure near zero -- and a unit mistake that
  shrinks a modulus below a pascal would need a factor of a million.
  Dimensions whose real values span as widely as a mistake moves them get no
  band at all: a force or a moment (LS-DYNA's "no limit" is a 1e20 in either),
  a rotary stiffness (the same dimension as a moment), a time, a rate.

The unit system is the ``units`` argument, or a PRIMER ``*UNITS`` card in the
deck. Without either the plausibility half cannot run and says so.

Like the other checks it keeps the coverage contract
(:class:`~.report.CheckReport`): a field whose dimension the catalog does not
establish (``REVIEW``), a curve whose axes it does not classify when rates are
asked about, a table read from a file -- each is listed as unchecked rather
than passed.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..DynaParser import Deck
from ..DynaParser.core.field import ParameterRef, whole
from ..DynaParser.keywords.define import DefineCurveKeyword
from ..DynaParser.keywords.define_table import (
    DefineTable2DKeyword,
    DefineTable3DKeyword,
    DefineTableCompactKeyword,
    DefineTableKeyword,
    DefineTableMatrixKeyword,
)
from ..DynaParser.keywords.primer import UnitsKeyword
from .report import CheckReport
from .units.catalog import REVIEW, dimension_of, dimensional_fields
from .units.convert import UnitConverter, _rows_holding
from .units.dimension import (
    AREA_DENSITY,
    DAMPING,
    DENSITY,
    LINE_DENSITY,
    RATE,
    STIFFNESS,
    STRESS,
    SYSTEMS,
    VISCOSITY,
    UnitSystem,
    system,
)

#: What each finding kind means, for the summary.
KINDS = {
    "non_monotonic": "curve or table whose abscissa does not increase",
    "rate_not_covered": "strain-rate data short of the run's rates",
    "implausible": "value outside the band its dimension makes sense in",
}

#: ``dimension -> (low, high, unit)`` in SI: the band a material value of that
#: dimension is believable in (``low`` None: no floor). Wide on purpose -- see
#: the module docstring.
BANDS = {
    # Low-density foam is tens of kg/m^3 and tungsten 19 300; a factor of a
    # thousand either way (kg/mm^3 read as t/mm^3) lands outside. The floor is
    # 1 kg/m^3 and not lower because "massless" carrier elements (THUMS's
    # muscle beams) sit right on it.
    DENSITY: (1.0, 3.0e4, "kg/m^3"),
    # Up to diamond's terapascal.
    STRESS: (None, 2.0e12, "Pa"),
    # The dimensions below were set against every value of the kind in THUMS
    # AM50 V4.1 and V7.1, all of which sit well inside them.
    #
    # Air is 1.8e-5 Pa s, water 1e-3, a muscle's damping (*MAT_MUSCLE DMP,
    # THUMS: 800 to 2000) a few thousand. A DMP of 1000 Pa s written into a
    # kg-mm-ms deck, where the unit is a GPa ms, is 1e9.
    VISCOSITY: (1.0e-6, 1.0e6, "Pa s"),
    # A translational spring: a foam pad's hundreds of N/m to a bolt's 1e9.
    STIFFNESS: (1.0e-3, 1.0e10, "N/m"),
    # A translational damper (THUMS: 0.17 N s/m) to a vehicle damper's 1e5.
    DAMPING: (1.0e-4, 1.0e8, "N s/m"),
    # A seatbelt's mass per length is grams per metre (THUMS: 0.001 to 0.1
    # kg/m); in t/mm it reads a factor of a million off.
    LINE_DENSITY: (1.0e-5, 1.0e2, "kg/m"),
    # Airbag fabric is a few hundred g/m^2 (THUMS's belts and fabrics: 0.85 to 2).
    AREA_DENSITY: (1.0e-3, 1.0e2, "kg/m^2"),
}

#: Relative slack on a band's edges: 1e-12 t/mm^3 is 1 kg/m^3 in exact
#: arithmetic and 0.9999999999999999 in floating point.
_SLACK = 1e-9

#: The isotropic Poisson's ratio columns: (-1, 0.5) for a stable material, and
#: 0.5 itself is incompressible, which an explicit solid cannot take.
_POISSON = frozenset({"pr", "nu"})

_SI = system("kg-m-s")


@dataclass(frozen=True)
class MaterialIssue:
    """One finding: what is wrong, where, and by how much."""

    kind: str                       # a key of :data:`KINDS`
    where: str                      # the curve / material field
    detail: str
    value: float | None = None


@dataclass
class MaterialReport(CheckReport):
    """What :class:`MaterialAudit` found, and what it could not check."""

    issues: list[MaterialIssue] = field(default_factory=list)
    #: The unit system the plausibility half used (None when it could not run).
    units: UnitSystem | None = None
    curves_checked: int = 0
    values_checked: int = 0

    @property
    def ok(self) -> bool:
        return not self.issues

    def by_kind(self, kind: str) -> list[MaterialIssue]:
        return [issue for issue in self.issues if issue.kind == kind]

    def summary(self) -> str:
        counts = defaultdict(int)
        for issue in self.issues:
            counts[issue.kind] += 1
        found = ", ".join(f"{n} {KINDS[k]}" for k, n in sorted(counts.items())) \
            or "no issues"
        units = self.units.name if self.units is not None else "unknown units"
        line = (f"materials: {self.curves_checked} curves/tables and "
                f"{self.values_checked} values checked ({units}): {found}")
        coverage = self.coverage()
        return f"{line}; {coverage}" if coverage else line


#: ``elout`` strain channels per branch: the six tensor components (xx, yy, zz,
#: xy, yz, zx), one set per surface of a shell. The names ``InjuryExtractor``
#: reads; ``STRFLG = 1`` on ``*DATABASE_EXTENT_BINARY`` writes them.
ELOUT_STRAINS = {
    "solid": {"": ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")},
    "shell": {surface: tuple(f"{surface}_eps_{c}"
                             for c in ("xx", "yy", "zz", "xy", "yz", "zx"))
              for surface in ("lower", "upper")},
}


@dataclass
class RunRates(CheckReport):
    """The peak strain rate each part reached in a run (:func:`rates_from_run`).

    The coverage contract applies: a branch without strain channels, an
    element the deck does not know -- each is a skip, so an empty
    :attr:`rates` is never read as "nothing was fast".
    """

    #: ``part id -> peak effective strain rate`` in 1/s.
    rates: dict[int, float] = field(default_factory=dict)
    #: ``part id -> elements it was measured on`` (only the ones the deck asked
    #: ``elout`` output for -- a part's rate is its written elements' peak).
    elements: dict[int, int] = field(default_factory=dict)

    def summary(self) -> str:
        top = sorted(self.rates.items(), key=lambda kv: -kv[1])[:5]
        peaks = ", ".join(f"part {pid} {rate:.3g}/s" for pid, rate in top) or "none"
        line = (f"run strain rates: {len(self.rates)} part(s), "
                f"{sum(self.elements.values())} element(s); highest {peaks}")
        coverage = self.coverage()
        return f"{line}; {coverage}" if coverage else line


def rates_from_run(binout, deck: Deck, units=None, *, id_offset: int = 0) -> RunRates:
    """The peak strain rate per part, measured from a run's ``elout``.

    What :class:`MaterialAudit` holds each material's rate data to, instead of
    one ``max_rate`` for the whole model. ``elout`` carries strains and no
    rates, so every component is differentiated over the output states and
    combined into the effective (von Mises) strain rate,
    ``sqrt(2/3 d:d)`` of the deviatoric rate ``d`` -- the measure LS-DYNA's
    rate-dependent plasticity reads its tables with. A shell is taken at each
    outer surface and the higher kept: bending puts the fastest rate there.

    The result is only as good as the output interval: a coarse one smooths
    the peak away, and differentiation amplifies noise. A state written twice
    at one time (a restart) makes that state's rate infinite; it is left out of
    the peak rather than taken as one. It covers the elements the deck wrote to
    ``elout`` (``*DATABASE_HISTORY_*``) and no others.

    Parameters
    ----------
    binout : HBMToolbox.Tools.binout.Binout
        The run's binout.
    deck : Deck
        The model that was run: it maps each element to its part.
    units : str or UnitSystem, optional
        The system the run is in; defaults to the deck's PRIMER ``*UNITS``.
    id_offset : int, optional
        Added to a deck element id to find it in the binout, for a model that
        was included with an offset.

    Raises
    ------
    ValueError
        If the unit system is neither given nor stated in the deck: a rate in
        1/ms read as 1/s is a factor of a thousand.
    """
    units = system(units) if units is not None else _stated_units(deck)
    if units is None:
        raise ValueError("rates_from_run needs the run's unit system")
    per_second = units.factor(RATE, _SI)
    report = RunRates()
    try:
        branches = binout.read("elout")
    except (KeyError, ValueError, OSError):
        branches = []
    if not isinstance(branches, (list, tuple)) or not branches:
        report.skip("elout", "not in the binout (no *DATABASE_ELOUT)")
        return report
    for branch in branches:
        if branch not in ELOUT_STRAINS:
            report.skip(f"elout/{branch}", "strain rates are read from solids and "
                                           "shells only")
    for family, surfaces in ELOUT_STRAINS.items():
        if family not in branches:
            continue
        channels = set(binout.read("elout", family))
        # elout writes its ids into every state; one row is all there is to know.
        ids = np.asarray(binout.read_first("elout", family, "ids"), dtype=np.int64).ravel()
        time = np.asarray(binout.read("elout", family, "time"), dtype=float).ravel()
        if len(time) < 2 or not len(ids):
            report.skip(f"elout/{family}", "fewer than two states to differentiate")
            continue
        peak = np.full(len(ids), -np.inf)
        read = False
        for surface, names in surfaces.items():
            if not set(names) <= channels:
                missing = sorted(set(names) - channels)
                report.skip(f"elout/{family}" + (f" {surface}" if surface else ""),
                            f"no strain channels ({', '.join(missing)}): "
                            f"STRFLG = 1 writes them")
                continue
            peak = np.maximum(peak, _peak_effective_rate(binout, family, names, time))
            read = True
        if read:
            _by_part(report, deck, family, ids - id_offset, peak * per_second)
    return report


def _peak_effective_rate(binout, family: str, names, time) -> np.ndarray:
    """Per element, the peak over time of ``sqrt(2/3 d:d)`` (deck time units).

    One component at a time: ``d:d`` is the sum of the squared normal rates,
    less a third of the squared trace, plus twice each squared (tensor) shear
    rate -- so three accumulators and one component in memory, not six.
    """
    squares = trace = None
    for index, name in enumerate(names):
        # (states, elements) always: a branch of one element reads back 1-D.
        strain = np.asarray(binout.read("elout", family, name), dtype=float)
        rate = np.gradient(strain.reshape(len(time), -1), time, axis=0)
        if index < 3:
            squares = rate * rate if squares is None else squares + rate * rate
            trace = rate if trace is None else trace + rate
        else:
            squares += 2.0 * rate * rate
    dd = np.maximum(squares - trace * trace / 3.0, 0.0)
    effective = np.sqrt(2.0 / 3.0 * dd)
    effective[~np.isfinite(effective)] = -np.inf    # deleted elements
    return effective.max(axis=0)


def _by_part(report: RunRates, deck, family: str, ids, peak) -> None:
    """Fold per-element peaks into the per-part ones on *report*."""
    known_ids, known_pids = [], []
    for kw in deck.keywords:
        if getattr(kw, "kind", None) == family and len(getattr(kw, "table", ()) or ()):
            known_ids.append(np.asarray(kw.ids, dtype=np.int64))
            known_pids.append(np.asarray(kw.table.column("pid"), dtype=np.int64))
    if not known_ids:
        report.skip(f"elout/{family}", f"the deck has no {family} elements to map "
                                       f"to parts")
        return
    known = np.concatenate(known_ids)
    pids = np.concatenate(known_pids)
    order = np.argsort(known)
    known, pids = known[order], pids[order]
    pos = np.clip(np.searchsorted(known, ids), 0, len(known) - 1)
    hit = known[pos] == ids
    if not hit.all():
        report.skip(f"elout/{family}", f"{int((~hit).sum())} element(s) not in the "
                                       f"deck (a wrong id_offset?)")
    for pid, rate in zip(pids[pos[hit]].tolist(), peak[hit].tolist(), strict=True):
        if not math.isfinite(rate):
            continue
        report.rates[pid] = max(report.rates.get(pid, 0.0), rate)
        report.elements[pid] = report.elements.get(pid, 0) + 1


class MaterialAudit:
    """Check a deck's material curves and card values (see the module docstring).

    Parameters
    ----------
    deck : Deck
        The model.
    units : str or UnitSystem, optional
        The system the deck is written in. Defaults to what a PRIMER ``*UNITS``
        card says; without either, the plausibility half is skipped (reported).
    max_rate : float, optional
        The highest strain rate the run is expected to see, in 1/s -- for every
        material, or for those ``rates`` has nothing on.
    rates : RunRates or dict, optional
        The peak strain rate per part id, in 1/s, as a run measured it
        (:func:`rates_from_run`). Each material is checked against the highest
        rate among the parts that use it. Without ``rates`` or ``max_rate`` the
        rate coverage is not asked about -- it is the one input the model
        does not carry.
    """

    def __init__(self, deck: Deck, units=None, max_rate: float | None = None,
                 rates=None) -> None:
        self.deck = deck
        self.units = system(units) if units is not None else _stated_units(deck)
        if max_rate is not None and not float(max_rate) > 0.0:
            raise ValueError(f"max_rate must be positive, got {max_rate}")
        self.max_rate = None if max_rate is None else float(max_rate)
        if isinstance(rates, RunRates):
            rates = rates.rates
        self.rates = None if rates is None else {int(p): float(r)
                                                 for p, r in rates.items()}

    def run(self) -> MaterialReport:
        report = MaterialReport(units=self.units)
        with self.deck.frozen_graph():
            self._check_curves(report)
            self._check_values(report)
        return report

    # -- curves ------------------------------------------------------------------
    def _check_curves(self, report: MaterialReport) -> None:
        graph = self.deck.graph
        # The walk the unit conversion does, converting nothing: which axis of
        # which curve is a strain rate, carried down any nest of tables.
        probe = self.units or SYSTEMS["kg-mm-ms"]
        sites, left_alone = UnitConverter(self.deck, probe, probe).curve_sites()
        # A plain *DEFINE_TABLE's curves are converted with it, so their uses are
        # recorded on the table: a curve it owns reads its axes off its owner.
        owner = {id(curve): table for table in self.deck.keywords
                 if isinstance(table, DefineTableKeyword) for curve in table.curves}
        asked = self.max_rate is not None or self.rates is not None
        parts_of = self._parts_by_material() if self.rates is not None else {}
        for target, where, mids in self._material_curves(graph):
            report.curves_checked += 1
            source = owner.get(id(target), target)
            uses = [s for s in sites.get(id(source), ()) if s.referrer.startswith("*MAT")]
            if isinstance(target, DefineTableMatrixKeyword):
                report.skip(where, "numbers are in a file beside the deck")
                continue
            if not isinstance(target, (DefineCurveKeyword, DefineTableKeyword,
                                       DefineTable2DKeyword, DefineTable3DKeyword,
                                       DefineTableCompactKeyword)):
                report.skip(where, "a function, not points")
                continue
            self._check_order(target, where, report)
            if not asked:
                continue
            if id(target) in left_alone:
                report.skip(where, f"rate coverage: {left_alone[id(target)]}")
            elif not uses:
                report.skip(where, "rate coverage: axes not classified")
            else:
                rate, source = self._rate_for(mids, parts_of)
                if rate is None:
                    report.skip(where, f"rate coverage: {source}")
                else:
                    self._check_rates(target, where, uses, report, rate, source)

    def _parts_by_material(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = defaultdict(list)
        for part in self.deck.parts:
            pid = whole(_number(self.deck, part.values.get("pid")))
            # a composite part's layers each name a material
            mids = [whole(_number(self.deck, part.values.get("mid")))] \
                if not part.material_ids else list(part.material_ids)
            for mid in mids:
                if mid is not None and pid is not None:
                    out[mid].append(pid)
        return out

    def _rate_for(self, mids, parts_of) -> tuple[float | None, str]:
        """The rate a curve is held to, and where it comes from (or why none).

        The highest the run measured on any part of any material that reads the
        curve; failing that, ``max_rate``.
        """
        if self.rates is not None:
            measured = [self.rates[pid] for mid in mids
                        for pid in parts_of.get(mid, ()) if pid in self.rates]
            if measured:
                return max(measured), "measured on its parts"
        if self.max_rate is not None:
            return self.max_rate, "the run"
        return None, "none of its materials' parts is in the run's elout"

    def _material_curves(self, graph):
        """``(curve, where, material ids)`` for every curve / table a material
        reaches, its nest included, once each -- with every material that
        reaches it, however deep."""
        from ..DynaParser.model import ids as registry

        order: list = []
        found: dict[int, tuple] = {}

        def visit(target, where, mid, seen):
            if target is None or id(target) in seen:
                return
            seen.add(id(target))
            if id(target) not in found:
                found[id(target)] = (target, where, set())
                order.append(id(target))
            found[id(target)][2].add(mid)
            if isinstance(target, DefineTableKeyword):
                children = target.curves
            else:
                children = [graph.curves.get(graph._resolve_id(ref))
                            for ref in getattr(target, "curve_refs", ()) or ()]
            for child in children:
                if child is not None:
                    visit(child, f"{_label(child)} (in {_label(target)})", mid, seen)

        for kw in self.deck.keywords:
            if not kw.name.upper().startswith("*MAT"):
                continue
            mid = whole(_number(self.deck, (getattr(kw, "values", None) or {}).get("mid")))
            seen: set[int] = set()
            for ref in registry.refs_for(kw) or ():
                if ref.kind != registry.CURVE or ref.role != registry.REFERENCES:
                    continue
                ids, _rows = graph._reference_ids(kw, ref)
                for cid in (ids.tolist() if ids is not None else ()):
                    target = graph.curves.get(int(cid))
                    if target is not None:
                        visit(target, f"{_label(target)} (from {_material_label(kw)} "
                                      f"{getattr(ref, 'name', '').upper()})", mid, seen)
        return [found[key] for key in order]

    def _check_order(self, target, where: str, report: MaterialReport) -> None:
        if isinstance(target, DefineTableCompactKeyword):
            return                  # its rows follow their own order (Remark 2)
        if isinstance(target, DefineCurveKeyword):
            if whole(target.header.get("dattyp")) in (1, 6):
                return              # general (x, y) data: allowed not to increase
            values, what = self._abscissa(target.abscissa, target.header), "abscissa"
        else:
            values, what = self._abscissa(_table_values(target), target.header), "values"
        if values is None or len(values) < 2:
            return
        steps = np.diff(values)
        bad = np.flatnonzero(steps <= 0)
        if len(bad):
            i = int(bad[0])
            report.issues.append(MaterialIssue(
                "non_monotonic", where,
                f"{what} do not increase: {values[i]:g} then {values[i + 1]:g} "
                f"(point {i + 1} of {len(values)})", float(values[i + 1])))

    def _abscissa(self, values, header) -> np.ndarray | None:
        """``SFA x (value + OFFA)``, as LS-DYNA reads the column; None if unresolvable."""
        sfa = _number(self.deck, header.get("sfa"))
        offa = _number(self.deck, header.get("offa"))
        if sfa is None or offa is None:
            return None
        values = np.asarray(values, dtype=float)
        return (sfa or 1.0) * (values + offa)

    # -- rates -------------------------------------------------------------------
    def _check_rates(self, target, where: str, uses, report: MaterialReport,
                     rate: float, source: str) -> None:
        columns: list[tuple[str, np.ndarray | None]] = []
        if isinstance(target, DefineCurveKeyword):
            if any(use.abscissa == RATE for use in uses):
                columns.append(("abscissa", self._abscissa(target.abscissa, target.header)))
        elif isinstance(target, DefineTableCompactKeyword):
            levels = next(iter(uses)).filed_under
            for var, level in enumerate(reversed(levels), start=2):
                if level == RATE:
                    scale = _number(self.deck, target.values.get(f"sfa{var}"))
                    column = target.points.column(f"a{var}")
                    columns.append((f"variable {var}", None if scale is None else
                                    (scale or 1.0) * np.asarray(column, dtype=float)))
            if next(iter(uses)).abscissa == RATE:
                scale = _number(self.deck, target.values.get("sfa1"))
                columns.append(("variable 1", None if scale is None else
                                (scale or 1.0) * np.asarray(target.points.column("a1"),
                                                             dtype=float)))
        elif any(use.filed_under == RATE for use in uses):
            columns.append(("values", self._abscissa(_table_values(target), target.header)))
        if not columns:
            return
        if self.units is None:
            report.skip(where, "rate coverage: unit system unknown")
            return
        to_deck = _SI.factor(RATE, self.units)
        high = rate * to_deck
        for what, values in columns:
            if values is None:
                report.skip(where, "rate coverage: a scale factor is not a number")
                continue
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            if values[0] < 0:               # the natural-log convention
                values = np.exp(values)
            hi = float(values.max())
            if high > hi * (1 + _SLACK):
                report.issues.append(MaterialIssue(
                    "rate_not_covered", where,
                    f"{what} cover strain rates up to {hi / to_deck:g}/s, the run "
                    f"reaches {rate:g}/s ({source})", hi / to_deck))

    # -- card values ---------------------------------------------------------------
    def _check_values(self, report: MaterialReport) -> None:
        unchecked: list[str] = []
        for kw in self.deck.keywords:
            if not kw.name.upper().startswith("*MAT"):
                continue
            label = _material_label(kw)
            for name in dimensional_fields(type(kw)):
                for row in _rows_holding(kw, name):
                    value = _number(self.deck, row.get(name))
                    if name in _POISSON:
                        if value is not None:
                            report.values_checked += 1
                            if value != 0.0 and not -1.0 < value < 0.5:
                                report.issues.append(MaterialIssue(
                                    "implausible", f"{label} {name.upper()}",
                                    f"Poisson's ratio {value:g} is outside (-1, 0.5)",
                                    value))
                        continue
                    if not value or value < 0:
                        continue        # blank, default, or a curve id written negative
                    dim = dimension_of(kw, name, self.deck)
                    if dim is REVIEW or dim is None:
                        # None: a resolver could not tell (a spring no part
                        # uses says neither force per length nor per radian).
                        unchecked.append(f"{label} {name.upper()}")
                        continue
                    band = BANDS.get(dim)
                    if band is None:
                        continue
                    if self.units is None:
                        unchecked.append(f"{label} {name.upper()}")
                        continue
                    report.values_checked += 1
                    si = value * self.units.factor(dim, _SI)
                    low, high, unit = band
                    if si > high * (1 + _SLACK):
                        bound = f"above {high:g} {unit}"
                    elif low is not None and si < low * (1 - _SLACK):
                        bound = f"below {low:g} {unit}"
                    else:
                        continue
                    report.issues.append(MaterialIssue(
                        "implausible", f"{label} {name.upper()}",
                        f"{value:g} in {self.units.name} is {si:.3g} {unit}, {bound}",
                        value))
        for what in unchecked:
            report.skip(what, "unit system unknown" if self.units is None
                        else "dimension not established")


def _stated_units(deck) -> UnitSystem | None:
    """The system a PRIMER ``*UNITS`` card names, if the deck has one we know."""
    for kw in deck.keywords:
        if isinstance(kw, UnitsKeyword):
            names = tuple(u.strip().lower() for u in kw.units)
            for candidate in SYSTEMS.values():
                if tuple(u.lower() for u in candidate.primer_units) == names:
                    return candidate
    return None


def _table_values(table) -> list:
    """A table's own column, whichever form it is written in."""
    if isinstance(table, DefineTableKeyword):
        return [value for value, _curve in table.entries]
    return list(table.values)


def _number(deck, token) -> float | None:
    """A card value as a float (0.0 when blank); None for an unresolvable parameter."""
    if token is None or token == "":
        return 0.0
    if isinstance(token, ParameterRef):
        token = deck.resolve(token)
    try:
        value = float(token)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _label(target) -> str:
    tid = getattr(target, "tbid", None)
    if tid is None:
        tid = target.header.get("lcid") if hasattr(target, "header") else ""
    return f"{target.name.split()[0]} {tid}"


def _material_label(kw) -> str:
    values = getattr(kw, "values", None) or {}
    mid = values.get("mid")
    return f"{kw.name.split()[0]} {mid}" if mid is not None else kw.name.split()[0]
