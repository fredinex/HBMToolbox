"""The ``*DEFORMABLE_TO_RIGID`` keywords -- parts that change material state.

Three keywords, one mechanism: a part modelled with deformable elements is run
as a rigid body instead, which costs nothing to integrate and is how a
component outside the region of interest is kept in the model without being
solved. They differ in *when* the switch happens and in what LS-DYNA is told
about the body it produces:

* ``*DEFORMABLE_TO_RIGID`` -- switched at time zero, and that is the whole card:
  the part, the lead rigid body it merges into, and whether the id names a part
  or a part set. A block with no card at all is legal and meaningful -- it asks
  the solver to set aside the memory a *restart* would need to switch anything.
* ``*DEFORMABLE_TO_RIGID_AUTOMATIC`` -- a switch *set*: when to switch (a time
  window, or a rigid wall / contact force going to or from zero), what to do
  with the constraints that survive it, and then the parts to make rigid
  (``D2R`` of them) and the parts to make deformable again (``R2D``). The two
  counts say how many cards follow, so they are written from the lists whenever
  the two disagree -- a row appended without the count moved would have the next
  reader take the card after it as part of the list.
* ``*DEFORMABLE_TO_RIGID_INERTIA`` -- the mass, centre of mass and inertia
  tensor of the body a switch creates. Given, LS-DYNA uses them; withheld, it
  recomputes them from the mesh, which is why they are only *needed* for a
  restart, where the mesh they would be computed from is no longer at hand.

``PTYPE`` on the switch cards says whether the id beside it is a part or a
``*SET_PART``, which is why the id registry resolves those columns per card
rather than per keyword (:class:`~HBMToolbox.DynaParser.model.ids.CodedRef` and
``CodedPairsRef``) -- the same reading a ``*DEFINE_FRICTION`` pair gets.
"""

from __future__ import annotations

from ..core.card import Card
from ..core.field import Field, whole
from ..core.keyword import FieldAccess, Keyword
from ..core.registry import register
from ..core.structured import CardKeyword


@register
class DeformableToRigidKeyword(CardKeyword):
    """``*DEFORMABLE_TO_RIGID`` -- a part that starts the run rigid.

    ``LRB`` is the lead rigid body this one merges into; zero leaves the part an
    independent (or itself a lead) rigid body. ``PTYPE`` says whether ``PID`` is
    a part or a part set, and defaults to a part.

    Several switches may share one keyword block, one card each -- and a block
    with no card is legal: it asks the solver for the memory a restart needs to
    switch parts later, without switching any now.

    Examples
    --------
    >>> kw = DeformableToRigidKeyword.from_block(
    ...     "*DEFORMABLE_TO_RIGID", "*DEFORMABLE_TO_RIGID",
    ...     ["        17        20PART"])
    >>> kw.pid, kw.lrb, kw.ptype
    (17, 20, 'PART')
    """

    keyword = "*DEFORMABLE_TO_RIGID"
    CARDS = [
        Card(
            Field("pid", int, 10),
            Field("lrb", int, 10),
            Field("ptype", str, 10),
        )
    ]


@register
class DeformableToRigidAutomaticKeyword(FieldAccess, Keyword):
    """``*DEFORMABLE_TO_RIGID_AUTOMATIC`` -- a switch set with its own trigger.

    Card 1 is when the switch may happen: a time window, the ``CODE`` that
    arms it (a rigid wall or contact force becoming zero or non-zero, or
    ``*SENSOR_CONTROL``), the wall or contact it watches, and the pairing that
    lets two sets fire alternately. Card 2 is what happens to what the switch
    leaves behind -- nodal rigid bodies, nodal constraints and rigid walls, each
    kept, deleted or activated -- plus the time step the run is held to
    afterwards. Then ``D2R`` cards of parts to make rigid (``to_rigid``, each
    with its lead rigid body) and ``R2D`` cards of parts to make deformable
    again (``to_deformable``).

    ``D2R`` and ``R2D`` themselves stay what the card says they are -- counts of
    the cards that follow -- and are written from the lists whenever the two
    disagree: appending a switch and leaving the count behind would make the
    next reader take the card after the list as part of it. Cards beyond what
    the counts claim are kept verbatim in ``extra`` rather than dropped.

    Examples
    --------
    >>> kw = DeformableToRigidAutomaticKeyword.from_block(
    ...     "*DEFORMABLE_TO_RIGID_AUTOMATIC", "*DEFORMABLE_TO_RIGID_AUTOMATIC",
    ...     ["        20         2                                       3        10         1",
    ...      "         0         0         0       0.0         1         0",
    ...      "        17        20PART"])
    >>> kw.swset, kw.code, kw.entno, kw.relsw, kw.paired
    (20, 2, 3, 10, 1)
    >>> kw.to_rigid
    [{'pid': 17, 'lrb': 20, 'ptype': 'PART'}]
    """
    #: Switch records: whether their order matters is not documented, so by position.
    compare_collections = {"to_rigid": "position", "to_deformable": "position", "extra": "position"}

    keyword = "*DEFORMABLE_TO_RIGID_AUTOMATIC"
    CARD1 = Card(
        Field("swset", int, 10),
        Field("code", int, 10),
        Field("time1", float, 10),
        Field("time2", float, 10),
        Field("time3", float, 10),
        Field("entno", int, 10),
        Field("relsw", int, 10),
        Field("paired", int, 10),
    )
    CARD2 = Card(
        Field("nrbf", int, 10),
        Field("ncsf", int, 10),
        Field("rwf", int, 10),
        Field("dtmax", float, 10),
        Field("d2r", int, 10),
        Field("r2d", int, 10),
        Field("offset", float, 10),
    )
    #: One deformable-to-rigid switch -- the part, its lead rigid body, its type.
    D2R_CARD = Card(
        Field("pid", int, 10),
        Field("lrb", int, 10),
        Field("ptype", str, 10),
    )
    #: One rigid-to-deformable switch. No lead rigid body -- there is none to
    #: merge into on the way back, so PTYPE sits in the second column here.
    R2D_CARD = Card(
        Field("pid", int, 10),
        Field("ptype", str, 10),
    )

    def __init__(self, name, values, to_rigid=None, to_deformable=None,
                 extra=None) -> None:
        super().__init__(name)
        self.values = dict(values)
        #: Parts switched to rigid, as ``{field: value}`` cards. Named apart
        #: from the D2R field beside it, which is how many of these there are.
        self.to_rigid: list[dict] = [dict(row) for row in to_rigid or ()]
        #: Parts switched back to deformable, as ``{field: value}`` cards.
        self.to_deformable: list[dict] = [dict(row) for row in to_deformable or ()]
        #: Cards beyond what D2R / R2D claimed, kept verbatim.
        self.extra = list(extra or [])

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        values = cls.CARD1.parse(data[0] if data else "")
        values.update(cls.CARD2.parse(data[1] if len(data) > 1 else ""))
        index = 2
        rows: dict[str, list[dict]] = {"d2r": [], "r2d": []}
        for count_name, card in (("d2r", cls.D2R_CARD), ("r2d", cls.R2D_CARD)):
            for _ in range(whole(values.get(count_name)) or 0):
                if index >= len(data):
                    break
                rows[count_name].append(card.parse(data[index]))
                index += 1
        return cls(name, values, rows["d2r"], rows["r2d"], data[index:])

    def write(self) -> list[str]:
        values = dict(self.values)
        for count_name, rows in (("d2r", self.to_rigid),
                                 ("r2d", self.to_deformable)):
            # Only when they disagree: a blank count over an empty list is the
            # deck's own spelling of zero and stays blank.
            if (whole(values.get(count_name)) or 0) != len(rows):
                values[count_name] = len(rows)
        return [
            self.name,
            self.CARD1.format(values),
            self.CARD2.format(values),
            *(self.D2R_CARD.format(row) for row in self.to_rigid),
            *(self.R2D_CARD.format(row) for row in self.to_deformable),
            *self.extra,
        ]


@register
class DeformableToRigidInertiaKeyword(CardKeyword):
    """``*DEFORMABLE_TO_RIGID_INERTIA`` -- the inertia a switched part is given.

    Without it LS-DYNA recomputes mass, centre of mass and inertia tensor from
    the finite element mesh; with it, these are used instead. The manual's point
    is that they are only *needed* in the initial input when a later restart
    does the switching, and that the properties given for a lead rigid body
    apply to everything merged into it.

    Examples
    --------
    >>> kw = DeformableToRigidInertiaKeyword.from_block(
    ...     "*DEFORMABLE_TO_RIGID_INERTIA", "*DEFORMABLE_TO_RIGID_INERTIA",
    ...     ["        17",
    ...      "      10.0       0.0     100.0       2.5",
    ...      "     150.0       0.0       0.0     200.0       0.0     250.0"])
    >>> kw.pid, kw.xc, kw.tm, kw.izz
    (17, 10.0, 2.5, 250.0)
    """

    keyword = "*DEFORMABLE_TO_RIGID_INERTIA"
    identity_fields = ("pid",)           # the inertia of one switched part
    CARDS = [
        Card(Field("pid", int, 10)),
        Card(
            Field("xc", float, 10),
            Field("yc", float, 10),
            Field("zc", float, 10),
            Field("tm", float, 10),
        ),
        Card(
            Field("ixx", float, 10),
            Field("ixy", float, 10),
            Field("ixz", float, 10),
            Field("iyy", float, 10),
            Field("iyz", float, 10),
            Field("izz", float, 10),
        ),
    ]
