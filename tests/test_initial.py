"""The ``*INITIAL_VELOCITY*`` keywords: field access and byte-exact round-trip.

Each case runs under both parser backends (``python`` and, when built, ``rust``).
"""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords.initial import (
    InitialVelocityGenerationKeyword,
    InitialVelocityKeyword,
    InitialVelocityNodeKeyword,
    InitialVelocityRigidBodyKeyword,
)

_BACKENDS = ["python"] + (["rust"] if DynaParser.rust_available() else [])


def _only(deck, cls):
    (kw,) = [k for k in deck.keywords if isinstance(k, cls)]
    return kw


def _f10i(v):
    return f"{int(v):>10d}"


def _f10f(v):
    return f"{float(v):>10}"


def _row(*vs):
    return "".join(_f10i(v) if isinstance(v, int) else _f10f(v) for v in vs)


@pytest.fixture(params=_BACKENDS)
def backend(request):
    return request.param


def _roundtrip(text, backend):
    out = DynaParser.read_string(text, backend=backend).write_string()
    assert out == text
    return DynaParser.read_string(text, backend=backend)


def test_initial_velocity_set(backend):
    text = ("*KEYWORD\n*INITIAL_VELOCITY\n"
            + _row(3, 0, 0, 0, 0) + "\n"
            + _row(0.0, 0.0, -5.0, 0.0, 0.0, 0.0) + "\n*END\n")
    kw = _only(_roundtrip(text, backend), InitialVelocityKeyword)
    assert kw.nsid == 3 and kw.vz == -5.0
    assert not kw.has_exempted


def test_initial_velocity_exempted_card(backend):
    text = ("*KEYWORD\n*INITIAL_VELOCITY\n"
            + _row(3, 9, 0, 0, 0) + "\n"
            + _row(0.0, 0.0, -5.0, 0.0, 0.0, 0.0) + "\n"
            + _row(1.0, 0.0, 0.0, 0.0, 0.0, 0.0) + "\n*END\n")
    kw = _only(_roundtrip(text, backend), InitialVelocityKeyword)
    assert kw.has_exempted
    assert kw.nsidex == 9 and kw.vxe == 1.0


def test_initial_velocity_generation(backend):
    text = ("*KEYWORD\n*INITIAL_VELOCITY_GENERATION\n"
            + _row(2, 2, 7.5, 0.0, 0.0, 0.0, 0, 0) + "\n"
            + _row(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0, 0) + "\n*END\n")
    kw = _only(_roundtrip(text, backend), InitialVelocityGenerationKeyword)
    assert kw.id == 2 and kw.styp == 2 and kw.omega == 7.5
    assert kw.nz == 1.0


def test_initial_velocity_node_rows(backend):
    text = ("*KEYWORD\n*INITIAL_VELOCITY_NODE\n"
            + _row(100, 10.0, 0.0, 0.0) + "\n"
            + _row(101, 0.0, -3.0, 0.0) + "\n*END\n")
    kw = _only(_roundtrip(text, backend), InitialVelocityNodeKeyword)
    assert kw.rows.column("nid").tolist() == [100, 101]
    assert kw.rows.column("vx").tolist() == [10.0, 0.0]
    assert kw.rows.column("vy").tolist() == [0.0, -3.0]


def test_initial_velocity_rigid_body(backend):
    text = ("*KEYWORD\n*INITIAL_VELOCITY_RIGID_BODY\n"
            + _row(5, 0.0, 0.0, -9.8, 0.0, 0.0, 0.0, 2) + "\n*END\n")
    kw = _only(_roundtrip(text, backend), InitialVelocityRigidBodyKeyword)
    assert kw.rows.column("pid").tolist() == [5]
    assert kw.rows.column("vz").tolist() == [-9.8]
    assert kw.rows.column("icid").tolist() == [2]
