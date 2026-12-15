"""The ``*BOUNDARY_*`` keywords: field access and byte-exact round-trip.

Every case is exercised under both parser backends (``python`` and, when built,
``rust``) so the new keywords behave identically on either path.
"""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords.boundary import (
    BoundaryPrescribedFinalGeometryKeyword,
    BoundaryPrescribedMotionKeyword,
    BoundarySpcKeyword,
)

_BACKENDS = ["python"] + (["rust"] if DynaParser.rust_available() else [])


def _only(deck, cls):
    (kw,) = [k for k in deck.keywords if isinstance(k, cls)]
    return kw


def _f10i(v):
    return f"{int(v):>10d}"


def _f10f(v):
    return f"{float(v):>10}"


def _f8i(v):
    return f"{int(v):>8d}"


def _f16f(v):
    return f"{float(v):>16}"


@pytest.fixture(params=_BACKENDS)
def backend(request):
    return request.param


def _roundtrip(text, backend):
    out = DynaParser.read_string(text, backend=backend).write_string()
    assert out == text
    return DynaParser.read_string(text, backend=backend)


def test_final_geometry(backend):
    nodes = "\n".join([
        _f8i(101) + _f16f(1.5) + _f16f(2.5) + _f16f(0.0) + _f8i(3) + _f16f(2.0e10),
        _f8i(102) + _f16f(3.5) + _f16f(0.5) + _f16f(-1.0) + _f8i(0) + _f16f(0.0),
    ])
    text = ("*KEYWORD\n*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY\n"
            + _f10i(1) + _f10i(7) + _f10f(1e28) + "\n" + nodes + "\n*END\n")
    kw = _only(_roundtrip(text, backend), BoundaryPrescribedFinalGeometryKeyword)
    assert kw.bpfgid == 1 and kw.lcidf == 7
    assert kw.nodes.column("nid").tolist() == [101, 102]
    assert kw.nodes.column("z").tolist() == [0.0, -1.0]


def test_prescribed_motion_node(backend):
    card = (_f10i(101) + _f10i(3) + _f10i(0) + _f10i(8) + _f10f(1.0)
            + _f10i(0) + _f10f(2.0e28) + _f10f(0.0))
    text = "*KEYWORD\n*BOUNDARY_PRESCRIBED_MOTION_NODE\n" + card + "\n*END\n"
    kw = _only(_roundtrip(text, backend), BoundaryPrescribedMotionKeyword)
    assert (kw.typeid, kw.dof, kw.lcid, kw.sf) == (101, 3, 8, 1.0)
    assert not kw.has_id_option


def test_prescribed_motion_rigid_id_keeps_heading(backend):
    card = _f10i(99) + _f10i(1) + _f10i(2) + _f10i(8) + _f10f(2.5)
    text = ("*KEYWORD\n*BOUNDARY_PRESCRIBED_MOTION_RIGID_ID\n"
            + _f10i(42) + " my rigid motion heading\n" + card + "\n*END\n")
    kw = _only(_roundtrip(text, backend), BoundaryPrescribedMotionKeyword)
    assert kw.has_id_option
    assert kw.id_value == 42
    assert kw.heading == " my rigid motion heading"
    assert kw.typeid == 99


def test_spc_node_multiple_rows(backend):
    r1 = "".join(_f10i(v) for v in [6, 0, 1, 1, 1, 1, 1, 1])
    r2 = "".join(_f10i(v) for v in [542, 0, 0, 1, 0, 1, 0, 1])
    text = "*KEYWORD\n*BOUNDARY_SPC_NODE\n" + r1 + "\n" + r2 + "\n*END\n"
    kw = _only(_roundtrip(text, backend), BoundarySpcKeyword)
    assert not kw.is_set
    assert kw.rows.column("nid").tolist() == [6, 542]
    assert kw.rows.column("dofx").tolist() == [1, 0]
    assert kw.rows.column("dofrz").tolist() == [1, 1]


def test_spc_set_id(backend):
    row = "".join(_f10i(v) for v in [10, 0, 1, 1, 1, 0, 0, 0])
    text = ("*KEYWORD\n*BOUNDARY_SPC_SET_ID\n"
            + _f10i(5) + " fix the set\n" + row + "\n*END\n")
    kw = _only(_roundtrip(text, backend), BoundarySpcKeyword)
    assert kw.is_set and kw.has_id_option
    assert kw.id_value == 5 and kw.heading == " fix the set"
    assert kw.rows.column("nid").tolist() == [10]


def test_prescribed_motion_reads_the_offset_card_when_card_one_calls_for_it() -> None:
    """The offsets are *lengths*, and they were kept verbatim.

    LS-DYNA expects the card when |DOF| is 9, 10 or 11 -- a motion about an
    axis offset from the node -- or when VAD is 4, a displacement measured
    against a lead rigid body. Whether it is there follows from card 1, which
    is read first, so it is not guesswork.
    """
    for dof, vad in ((9, 0), (-11, 0), (3, 4)):
        text = ("*KEYWORD\n*BOUNDARY_PRESCRIBED_MOTION_RIGID\n"
                f"       101{dof:>10}{vad:>10}         8       1.0\n"
                "      25.0      30.0         5        11        12\n*END\n")
        deck = DynaParser.read_string(text)
        kw = deck.filter("*BOUNDARY_PRESCRIBED_MOTION_RIGID")[0]
        assert kw.has_offset, (dof, vad)
        assert (kw.values["offset1"], kw.values["offset2"]) == (25.0, 30.0)
        assert (kw.values["lrb"], kw.values["node1"], kw.values["node2"]) == (5, 11, 12)
        assert kw.extra == []
        assert deck.write_string() == text


def test_a_card_after_a_motion_that_wants_no_offset_is_still_kept() -> None:
    """The condition is card 1's, and a deck that writes one anyway keeps it."""
    text = ("*KEYWORD\n*BOUNDARY_PRESCRIBED_MOTION_NODE\n"
            "       101         3         0         8       1.0\n"
            "      25.0      30.0\n*END\n")
    deck = DynaParser.read_string(text)
    kw = deck.filter("*BOUNDARY_PRESCRIBED_MOTION_NODE")[0]
    assert not kw.has_offset
    assert kw.values.get("offset1") is None
    assert kw.extra == ["      25.0      30.0"]
    assert deck.write_string() == text


def test_prescribed_motion_rigid_local_is_read() -> None:
    """Same cards as RIGID, in the body's own system rather than the global one.

    Unsupported until now, which for a keyword means it is dropped on write --
    the motion would have gone missing from the converted deck entirely.
    """
    text = ("*KEYWORD\n*BOUNDARY_PRESCRIBED_MOTION_RIGID_LOCAL\n"
            "       101         3         0         8       1.0\n*END\n")
    deck = DynaParser.read_string(text)
    assert deck.unsupported_names == []
    assert deck.filter("*BOUNDARY_PRESCRIBED_MOTION_RIGID_LOCAL")[0].values["lcid"] == 8
    assert deck.write_string() == text


def test_the_other_prescribed_motion_options_are_reported_not_half_read() -> None:
    """SET_BOX, SET_LINE and the IGA forms each add a card of their own.

    Reading them as if they had none would put that card's numbers into the
    offset card's columns, which is worse than saying they are not supported.
    """
    deck = DynaParser.read_string(
        "*KEYWORD\n*BOUNDARY_PRESCRIBED_MOTION_SET_BOX\n"
        "       101         3         0         8       1.0\n*END\n")
    assert deck.unsupported_names == ["*BOUNDARY_PRESCRIBED_MOTION_SET_BOX"]


def test_final_geometry_birth_time_card_2b(backend):
    """IBRTH = 1 (card 2b): DEATH and BIRTH are eight wide after LCID."""
    def node(nid, x, lcid, death, birth):
        return (_f8i(nid) + _f16f(x) + _f16f(2.5) + _f16f(0.5) + _f8i(lcid)
                + f"{death:>8}" + f"{birth:>8}")

    text = ("*KEYWORD\n*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY\n"
            + _f10i(1) + _f10i(7) + _f10f(1e20) + _f10i(1) + "\n"
            + node(101, 1.5, 3, 5.0, 0.5) + "\n" + node(102, 3.5, 0, 6.0, 1.5)
            + "\n*END\n")
    kw = _only(_roundtrip(text, backend), BoundaryPrescribedFinalGeometryKeyword)
    assert kw.ibrth == 1
    assert kw.nodes.column("death").tolist() == [5.0, 6.0]
    assert kw.nodes.column("birth").tolist() == [0.5, 1.5]
    assert kw.nodes.column("lcid").tolist() == [3, 0]


def test_final_geometry_without_ibrth_has_no_birth_column(backend):
    text = ("*KEYWORD\n*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY\n"
            + _f10i(1) + _f10i(7) + _f10f(1e20) + "\n"
            + _f8i(101) + _f16f(1.5) + _f16f(2.5) + _f16f(0.5) + _f8i(3) + _f16f(5.0)
            + "\n*END\n")
    kw = _only(_roundtrip(text, backend), BoundaryPrescribedFinalGeometryKeyword)
    assert kw.ibrth is None and "birth" not in kw.nodes.columns
