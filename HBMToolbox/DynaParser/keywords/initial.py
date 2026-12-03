"""The ``*INITIAL_VELOCITY*`` keywords, and the foam reference geometry.

The state-initialisation keywords a ``dynain`` file carries -- the strains and
stresses themselves -- live in
:mod:`~HBMToolbox.DynaParser.keywords.initial_state`.

Implemented:

* ``*INITIAL_VELOCITY`` -- a node-set velocity: Card 1 (``NSID, NSIDEX, BOXID,
  IRIGID, ICID``) + Card 2 (``VX..VZR``) and, only when ``NSIDEX > 0``, the
  exempted-node Card 3 (``VXE..VZRE``).
* ``*INITIAL_VELOCITY_GENERATION`` -- rotating/translating body velocity, two
  fixed cards (``ID, STYP, OMEGA, VX, VY, VZ, IVATN, ICID`` then ``XC, YC, ZC,
  NX, NY, NZ, PHASE, IRIGID``).
* ``*INITIAL_VELOCITY_NODE`` / ``*INITIAL_VELOCITY_RIGID_BODY`` -- one velocity
  per row (``NID/PID, VX..VZR, ICID``); several rows may share one keyword.
"""

from __future__ import annotations

import numpy as np

from ..core.card import Card
from ..core.field import Field, number, whole
from ..core.keyword import FieldAccess, Keyword
from ..core.registry import register
from ..core.structured import CardKeyword
from ..core.table import TableBody, as_lines

# Card 2 / Card 3 of *INITIAL_VELOCITY and the velocity columns shared by the
# _NODE / _RIGID_BODY tables: three translational + three rotational components.
_VEL = ("vx", "vy", "vz", "vxr", "vyr", "vzr")


@register
class InitialVelocityKeyword(FieldAccess, Keyword):
    """``*INITIAL_VELOCITY`` -- initial velocity for a node set.

    Card 1 names the node set (and optional exempted set / box / rigid flag /
    coordinate system); Card 2 holds the velocity. When ``NSIDEX > 0`` an
    exempted-node Card 3 follows with that subset's velocity.

    Examples
    --------
    >>> kw = InitialVelocityKeyword.from_block("*INITIAL_VELOCITY", "*INITIAL_VELOCITY",
    ...     ["         3", "       0.0       0.0      -5.0"])
    >>> kw.nsid, kw.vz
    (3, -5.0)
    >>> kw = InitialVelocityKeyword.from_block("*INITIAL_VELOCITY", "*INITIAL_VELOCITY",
    ...     ["         3         9", "       0.0       0.0      -5.0", "       1.0"])
    >>> kw.nsidex, kw.vxe
    (9, 1.0)
    """

    keyword = "*INITIAL_VELOCITY"
    CARD1 = Card(
        Field("nsid", int, 10),
        Field("nsidex", int, 10),
        Field("boxid", int, 10),
        Field("irigid", int, 10),
        Field("icid", int, 10),
    )
    CARD2 = Card(*(Field(name, float, 10) for name in _VEL))
    CARD3 = Card(*(Field(name + "e", float, 10) for name in _VEL))

    def __init__(self, name: str, values: dict[str, object]) -> None:
        super().__init__(name)
        self.values = dict(values)

    @property
    def has_exempted(self) -> bool:
        """True when an exempted-node card is present (``NSIDEX > 0``)."""
        return (whole(self.values.get("nsidex")) or 0) > 0

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        values: dict[str, object] = {}
        values.update(cls.CARD1.parse(data[0] if len(data) > 0 else ""))
        values.update(cls.CARD2.parse(data[1] if len(data) > 1 else ""))
        if (whole(values.get("nsidex")) or 0) > 0:
            values.update(cls.CARD3.parse(data[2] if len(data) > 2 else ""))
        return cls(name, values)

    def write(self) -> list[str]:
        lines = [self.name, self.CARD1.format(self.values), self.CARD2.format(self.values)]
        if self.has_exempted:
            lines.append(self.CARD3.format(self.values))
        return lines


@register
class InitialVelocityGenerationKeyword(CardKeyword):
    """``*INITIAL_VELOCITY_GENERATION`` -- velocity of a rotating/translating body.

    Two fixed cards: the body id / spin / translation (Card 1) and the rotation
    axis (Card 2). Several bodies may be listed under one keyword (one Card1+Card2
    pair each).
    """

    keyword = "*INITIAL_VELOCITY_GENERATION"
    CARDS = [
        Card(
            Field("id", int, 10),
            Field("styp", int, 10),
            Field("omega", float, 10),
            Field("vx", float, 10),
            Field("vy", float, 10),
            Field("vz", float, 10),
            Field("ivatn", int, 10),
            Field("icid", int, 10),
        ),
        Card(
            Field("xc", float, 10),
            Field("yc", float, 10),
            Field("zc", float, 10),
            Field("nx", float, 10),
            Field("ny", float, 10),
            Field("nz", float, 10),
            Field("phase", int, 10),
            Field("irigid", int, 10),
        ),
    ]


@register
class InitialVelocityGenerationStartTimeKeyword(CardKeyword):
    """``*INITIAL_VELOCITY_GENERATION_START_TIME`` -- when the
    ``*INITIAL_VELOCITY_GENERATION`` velocities are applied: ``STIME``, a start
    time when positive, and when negative ``|STIME|`` is the ``*SENSOR_SWITCH``
    whose condition starts them (R16). One card, one field; read as written
    (``number``), so a switch id stays an integer."""

    keyword = "*INITIAL_VELOCITY_GENERATION_START_TIME"
    identity_fields = ()
    GROUPABLE = False
    CARDS = [Card(Field("stime", number, 10))]


class _InitialVelocityTable(Keyword):
    """Shared table body for ``_NODE`` / ``_RIGID_BODY`` (one velocity per row)."""

    #: Subclasses set the id field (``nid`` or ``pid``); velocity columns follow.
    FIELDS: list[Field] = []
    #: id + the three translational components are always written.
    MIN_KEEP = 4

    def __init__(self, name: str, rows: TableBody) -> None:
        super().__init__(name)
        self.rows = rows

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        return cls(name, TableBody.parse(cls.FIELDS, body_lines))

    def _fields_to_write(self) -> list[Field]:
        end = len(self.FIELDS)
        while end > self.MIN_KEEP:
            col = self.rows.column(self.FIELDS[end - 1].name)
            if col.dtype != object and not col.any():
                end -= 1
            else:
                break
        return self.FIELDS[:end]

    def write(self) -> list[str]:
        return [self.name, *self.rows.write(self._fields_to_write())]


@register
class InitialVelocityNodeKeyword(_InitialVelocityTable):
    """``*INITIAL_VELOCITY_NODE`` -- initial velocity for individual nodes.

    Examples
    --------
    >>> kw = InitialVelocityNodeKeyword.from_block(
    ...     "*INITIAL_VELOCITY_NODE", "*INITIAL_VELOCITY_NODE",
    ...     ["       100      10.0       0.0       0.0"])
    >>> kw.rows.column("nid").tolist(), kw.rows.column("vx").tolist()
    ([100], [10.0])
    >>> kw.write()
    ['*INITIAL_VELOCITY_NODE', '       100      10.0       0.0       0.0']
    """

    keyword = "*INITIAL_VELOCITY_NODE"
    compare_collections = {"rows": "keyed:nid"}
    FIELDS = [Field("nid", int, 10), *(Field(n, float, 10) for n in _VEL), Field("icid", int, 10)]


@register
class InitialVelocityRigidBodyKeyword(_InitialVelocityTable):
    """``*INITIAL_VELOCITY_RIGID_BODY`` -- initial velocity for a rigid body (by PID)."""

    keyword = "*INITIAL_VELOCITY_RIGID_BODY"
    compare_collections = {"rows": "keyed:pid"}
    FIELDS = [Field("pid", int, 10), *(Field(n, float, 10) for n in _VEL), Field("icid", int, 10)]


@register
class InitialFoamReferenceGeometryKeyword(Keyword):
    """``*INITIAL_FOAM_REFERENCE_GEOMETRY`` (+ ``RAMP``) -- a foam's unstressed shape.

    A hyperelastic foam's stresses depend only on the deformation gradient, so a
    mesh may be built in its *deformed* configuration and told here what the
    undeformed one was -- which is how a compressed seat foam starts a run
    already compressed, without a dynamic-relaxation phase to get it there.

    One reference-node card per row (``NID, X, Y, Z``, the same layout as
    ``*NODE``); several rows share the keyword. Add rows with
    :meth:`add_reference_node`. The ``RAMP`` option adds a leading card carrying
    :attr:`ndtrrg`, the number of time steps a solid element is given to reach
    its reference shape.

    Examples
    --------
    >>> kw = InitialFoamReferenceGeometryKeyword.from_block(
    ...     "*INITIAL_FOAM_REFERENCE_GEOMETRY_RAMP",
    ...     "*INITIAL_FOAM_REFERENCE_GEOMETRY_RAMP",
    ...     ["        10", "       1             1.0             0.0             0.0"])
    >>> kw.ndtrrg, kw.rows.column("x").tolist()
    (10, [1.0])
    >>> kw.write()[1]
    '        10'
    """
    #: One reference position per node; pooled over the blocks.
    compare_collections = {"rows": "keyed:nid"}

    keyword = "*INITIAL_FOAM_REFERENCE_GEOMETRY"
    aliases = ["*INITIAL_FOAM_REFERENCE_GEOMETRY_RAMP"]
    FIELDS = [Field("nid", int, 8), Field("x", float, 16),
              Field("y", float, 16), Field("z", float, 16)]
    #: The ``RAMP`` option's card: how many time steps an element takes to
    #: restore its reference shape (3D solids only, and LS-DYNA keeps one value
    #: for every foam material -- the last one read).
    RAMP_CARD = Card(Field("ndtrrg", int, 10))

    def __init__(self, name: str, rows: TableBody | None = None, ndtrrg=None) -> None:
        super().__init__(name)
        #: The ``RAMP`` option's NDTRRG, or None when the option is absent.
        self.ndtrrg = ndtrrg
        if rows is None:
            rows = TableBody(self.FIELDS, {
                "nid": np.array([], dtype=np.int64),
                "x": np.array([], dtype=np.float64),
                "y": np.array([], dtype=np.float64),
                "z": np.array([], dtype=np.float64)}, 0)
        self.rows = rows

    @property
    def is_ramp(self) -> bool:
        """Whether the ``RAMP`` option (and so its leading card) is present."""
        return "_RAMP" in self.name.upper()

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        if "_RAMP" not in name.upper():
            return cls(name, TableBody.parse(cls.FIELDS, body_lines))
        lines = as_lines(body_lines)
        data = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("$")]
        ndtrrg = cls.RAMP_CARD.parse(data[0]).get("ndtrrg") if data else None
        return cls(name, TableBody.parse(cls.FIELDS, data[1:]), ndtrrg)

    def add_reference_node(self, nid: int, x: float, y: float,
                           z: float) -> InitialFoamReferenceGeometryKeyword:
        """Append one reference node ``(nid, x, y, z)``; chainable.

        Adding many nodes? Use :meth:`add_reference_nodes` -- this one grows the
        columns per call, so a loop over it is quadratic.
        """
        return self.add_reference_nodes([nid], [x], [y], [z])

    def add_reference_nodes(self, nid, x, y, z) -> InitialFoamReferenceGeometryKeyword:
        """Append many reference nodes at once from four equal-length sequences.

        One concatenate per column, so this costs a single copy of the table
        instead of one per node. Chainable.
        """
        self.rows = self.rows.appended({
            "nid": np.asarray(nid, dtype=np.int64).ravel(),
            "x": np.asarray(x, dtype=np.float64).ravel(),
            "y": np.asarray(y, dtype=np.float64).ravel(),
            "z": np.asarray(z, dtype=np.float64).ravel()})
        return self

    def write(self) -> list[str]:
        lines = [self.name]
        if self.is_ramp:
            lines.append(self.RAMP_CARD.format({"ndtrrg": self.ndtrrg}))
        lines.extend(self.rows.write(self.FIELDS))
        return lines
