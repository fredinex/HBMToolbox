"""The ``*LOAD_*`` keywords.

Implemented:

* ``*LOAD_BODY_{X,Y,Z,RX,RY,RZ}`` -- base acceleration / angular velocity body
  loads (one ``LCID, SF, LCIDDR, XC, YC, ZC, CID`` card), and ``*LOAD_BODY_PARTS``
  (a single part-set id ``PSID``).
* ``*LOAD_NODE_{POINT,SET}`` -- concentrated nodal forces, one ``NID/NSID, DOF,
  LCID, SF, CID, M1, M2, M3`` card per node / node set.
* ``*LOAD_RIGID_BODY`` -- concentrated load on a rigid body, one ``PID, DOF, LCID,
  SF, CID, M1, M2, M3`` card per rigid body.
* ``*LOAD_SHELL_{ELEMENT,SET}`` (+ ``_ID``) -- distributed pressure, one ``EID/ESID,
  LCID, SF, AT`` card per shell / shell set; the ``_ID`` option prepends an
  ``ID, HEADING`` card.
* ``*LOAD_BODY_GENERALIZED`` (+ ``_SET_NODE`` / ``_SET_PART``) -- a body load on
  a node range or a set, scaled per direction.

The ``VECTOR`` body option, the ``SET_ONCE`` node option and the
other ``*LOAD_*`` keywords are not modelled; like any unsupported keyword they are
collected (``deck.unsupported_names()``) but not written back.
"""

from __future__ import annotations

from ..core.card import Card
from ..core.field import Field
from ..core.keyword import Keyword
from ..core.registry import register
from ..core.structured import CardKeyword
from ..core.table import TableBody
from ..io import formats


@register
class LoadBodyKeyword(CardKeyword):
    """``*LOAD_BODY_{X,Y,Z,RX,RY,RZ}`` -- base acceleration / angular velocity load.

    Card: ``LCID, SF, LCIDDR, XC, YC, ZC, CID``. The option in the name selects the
    global direction (X/Y/Z translational, RX/RY/RZ rotational); the card layout is
    the same for all. ``*LOAD_BODY_VECTOR`` takes the direction from a second card,
    ``V1, V2, V3`` (the body force acts along the negative of that vector).

    Examples
    --------
    >>> kw = LoadBodyKeyword.from_block("*LOAD_BODY_Z", "*LOAD_BODY_Z",
    ...     ["         9       1.0"])
    >>> kw.lcid, kw.sf
    (9, 1.0)
    >>> kw.write()                          # unfilled trailing fields are not written
    ['*LOAD_BODY_Z', '         9       1.0']
    """

    keyword = "*LOAD_BODY_X"
    #: LCID is the curve the load follows; the load has no id of its own.
    identity_fields = ()
    aliases = ["*LOAD_BODY_Y", "*LOAD_BODY_Z",
               "*LOAD_BODY_RX", "*LOAD_BODY_RY", "*LOAD_BODY_RZ", "*LOAD_BODY_VECTOR"]
    CARDS = [
        Card(
            Field("lcid", int, 10),
            Field("sf", float, 10, default=1.0),
            Field("lciddr", int, 10),
            Field("xc", float, 10),
            Field("yc", float, 10),
            Field("zc", float, 10),
            Field("cid", int, 10),
        )
    ]
    #: The ``*LOAD_BODY_VECTOR`` card: the direction vector.
    VECTOR_CARD = Card(Field("v1", float, 10), Field("v2", float, 10),
                       Field("v3", float, 10))

    @classmethod
    def _cards_for(cls, name: str) -> list[Card]:
        return [*cls.CARDS, cls.VECTOR_CARD] if name.upper().endswith("_VECTOR") else cls.CARDS


@register
class LoadBodyPartsKeyword(CardKeyword):
    """``*LOAD_BODY_PARTS`` -- restrict the body load to a part set (``PSID``)."""

    keyword = "*LOAD_BODY_PARTS"
    CARDS = [Card(Field("psid", int, 10))]


@register
class LoadBodyGeneralizedKeyword(CardKeyword):
    """``*LOAD_BODY_GENERALIZED`` (+ ``_SET_NODE`` / ``_SET_PART``) -- a body
    load on a node range, a node set or a part set.

    Card 1: ``N1, N2`` (a node range; with a ``_SET`` option N1 is the set and
    N2 unused), ``LCID`` / ``DRLCID`` (the acceleration vs time, in the run and
    in dynamic relaxation) and the centre ``XC, YC, ZC``. Card 2: ``AX, AY,
    AZ`` and ``OMX, OMY, OMZ`` scale the curve per direction, ``CID`` is the
    system they are in and ``ANGTYP`` (``CENT`` / ``CORI`` / ``ROTA``) says
    what the angular part is (R16).
    """

    keyword = "*LOAD_BODY_GENERALIZED"
    aliases = ["*LOAD_BODY_GENERALIZED_SET_NODE", "*LOAD_BODY_GENERALIZED_SET_PART"]
    identity_fields = ()
    GROUPABLE = False
    CARDS = [
        Card(Field("n1", int, 10), Field("n2", int, 10), Field("lcid", int, 10),
             Field("drlcid", int, 10), Field("xc", float, 10), Field("yc", float, 10),
             Field("zc", float, 10)),
        Card(Field("ax", float, 10), Field("ay", float, 10), Field("az", float, 10),
             Field("omx", float, 10), Field("omy", float, 10), Field("omz", float, 10),
             Field("cid", int, 10), Field("angtyp", str, 10)),
    ]


class _LoadTable(Keyword):
    """A ``*LOAD_*`` keyword whose body is a table of identical cards.

    Subclasses set ``FIELDS`` (the per-row card) and ``MIN_KEEP`` (leading fields
    always written; trailing all-zero columns are dropped). With ``HAS_ID_OPTION``
    the ``_ID`` name option prepends an ``ID, HEADING`` card whose heading is kept
    verbatim.
    """

    FIELDS: list[Field] = []
    MIN_KEEP = 2
    HAS_ID_OPTION = False

    def __init__(self, name: str, rows: TableBody, id_value=None, heading="") -> None:
        super().__init__(name)
        self.rows = rows
        self.id_value = id_value
        self.heading = heading

    @property
    def has_id(self) -> bool:
        """True when the ``_ID`` option (leading ID + heading card) is present."""
        return self.HAS_ID_OPTION and self.name.upper().endswith("_ID")

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        index = 0
        id_value, heading = None, ""
        if cls.HAS_ID_OPTION and name.upper().endswith("_ID"):
            if index < len(data):
                id_value, heading = formats.parse_id_card(data[index])
            index += 1
        return cls(name, TableBody.parse(cls.FIELDS, data[index:]), id_value, heading)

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
        lines = [self.name]
        if self.has_id:
            lines.append(formats.format_id_card(self.id_value, self.heading))
        return [*lines, *self.rows.write(self._fields_to_write())]


def _force_fields(first: str) -> list[Field]:
    """The shared concentrated-load card (``LOAD_NODE`` / ``LOAD_RIGID_BODY``)."""
    return [
        Field(first, int, 10),
        Field("dof", int, 10),
        Field("lcid", int, 10),
        Field("sf", float, 10, default=1.0),
        Field("cid", int, 10),
        Field("m1", int, 10),
        Field("m2", int, 10),
        Field("m3", int, 10),
    ]


@register
class LoadNodeKeyword(_LoadTable):
    """``*LOAD_NODE_{POINT,SET}`` -- concentrated nodal force, one row per node/set.

    ``NID`` is a node id (``_POINT``) or a node-set id (``_SET``). ``DOF`` selects
    the direction; ``M1..M3`` define the plane for a follower force/moment
    (``DOF`` 4 / 8). ``SET_ONCE`` is not handled.

    Examples
    --------
    >>> kw = LoadNodeKeyword.from_block("*LOAD_NODE_POINT", "*LOAD_NODE_POINT",
    ...     ["       101         3         8       2.0"])
    >>> kw.rows.column("nid").tolist(), kw.rows.column("dof").tolist()
    ([101], [3])
    >>> kw.write()
    ['*LOAD_NODE_POINT', '       101         3         8       2.0']
    """

    keyword = "*LOAD_NODE_POINT"
    aliases = ["*LOAD_NODE_SET"]
    #: A node may carry a load per direction.
    compare_collections = {"rows": "keyed:nid,dof"}
    compare_set_columns = {"nid": "nsid"}
    FIELDS = _force_fields("nid")
    MIN_KEEP = 4                                      # nid, dof, lcid, sf

    @property
    def is_set(self) -> bool:
        """True for the ``_SET`` option (``NID`` is then a node-set id)."""
        return "_SET" in self.name.upper()


@register
class LoadRigidBodyKeyword(_LoadTable):
    """``*LOAD_RIGID_BODY`` -- concentrated load on a rigid body, one row per body.

    ``PID`` is the rigid body's part id; the rest of the card matches
    ``*LOAD_NODE`` (``DOF, LCID, SF, CID, M1, M2, M3``).
    """

    keyword = "*LOAD_RIGID_BODY"
    compare_collections = {"rows": "keyed:pid,dof"}
    FIELDS = _force_fields("pid")
    MIN_KEEP = 4                                      # pid, dof, lcid, sf


@register
class LoadShellKeyword(_LoadTable):
    """``*LOAD_SHELL_{ELEMENT,SET}`` (+ ``_ID``) -- distributed pressure on shells.

    One ``EID/ESID, LCID, SF, AT`` card per shell (``_ELEMENT``) or shell set
    (``_SET``); pressure acts in the negative shell-normal direction. With ``_ID`` a
    leading ``ID, HEADING`` card names the load.

    Examples
    --------
    >>> kw = LoadShellKeyword.from_block("*LOAD_SHELL_ELEMENT", "*LOAD_SHELL_ELEMENT",
    ...     ["     30001         3      -1.0", "     30002         3      -1.0"])
    >>> kw.rows.column("eid").tolist()
    [30001, 30002]
    >>> kw.rows.column("sf").tolist()
    [-1.0, -1.0]
    """

    keyword = "*LOAD_SHELL_ELEMENT"
    aliases = ["*LOAD_SHELL_SET",
               "*LOAD_SHELL_ELEMENT_ID", "*LOAD_SHELL_SET_ID"]
    HAS_ID_OPTION = True
    compare_collections = {"rows": "keyed:eid"}
    compare_set_columns = {"eid": "esid"}
    FIELDS = [
        Field("eid", int, 10),
        Field("lcid", int, 10),
        Field("sf", float, 10, default=1.0),
        Field("at", float, 10),
    ]
    MIN_KEEP = 3                                      # eid, lcid, sf

    @property
    def is_set(self) -> bool:
        """True for the ``_SET`` option (``EID`` is then a shell-set id)."""
        return "_SET" in self.name.upper()
