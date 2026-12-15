"""The Tools read fields written ``&parameter`` -- and say so when one does not resolve.

Each case builds a deck whose numbers are references, asserts the parser really
handed the tool a ``ParameterRef``, and checks the tool agrees with the same deck
written with literals; an undefined parameter must not raise.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser import read_string
from HBMToolbox.DynaParser.core.field import ParameterRef
from HBMToolbox.Tools import (
    ConnectionAudit,
    PenetrationChecker,
    ShellThickness,
    scale_shell_thickness,
)
from HBMToolbox.Tools.orientation import coordinate_system, coordinate_systems
from HBMToolbox.Tools.summary import summarize
from HBMToolbox.Tools.surface import export_surface

from test_penetration import _two_shells
from test_positioning_kinematics import _assembly, _kin, _mesh


def _first(deck, prefix: str):
    return next(k for k in deck.keywords if k.name.upper().startswith(prefix))


def test_the_termination_time_may_be_a_parameter() -> None:
    deck = read_string("*KEYWORD\n*PARAMETER\nRend      0.5\n"
                       "*CONTROL_TERMINATION\n      &end\n*END\n")
    assert isinstance(_first(deck, "*CONTROL_TERMINATION").values.get("endtim"), ParameterRef)
    assert summarize(deck).termination_time == 0.5
    assert summarize(read_string("*KEYWORD\n*CONTROL_TERMINATION\n      &end\n*END\n")
                     ).termination_time is None


def _parametric_contact_deck(drop: str = "") -> str:
    text = _two_shells(0.5, contact_card3=f"{'':40}{'&sf':>10}{'&sf':>10}\n")
    defs = "".join(f"{line}\n" for line in ("Ips        5", "Ipm        7", "Isec       2",
                                            "Rthk       1.0", "Rsf        2.0")
                   if line[1:].split()[0] != drop)
    text = text.replace("*NODE", "*PARAMETER\n" + defs + "*NODE", 1)
    text = text.replace("         5         2\n", "&ps,&sec\n")
    text = text.replace("         7         2\n", "&pm,&sec\n")
    text = text.replace("         2         2       0.0         3\n", "&sec,2,0.0,3\n")
    text = text.replace("         5         7         3         3\n", "&ps,&pm,3,3\n")
    return text


@pytest.mark.parametrize("drop", ["", "ps", "pm"])
def test_the_contact_audits_read_sides_given_as_parameters(drop) -> None:
    deck = read_string(_parametric_contact_deck(drop))
    assert isinstance(_first(deck, "*CONTACT")["surfa"], ParameterRef)
    audit = ConnectionAudit(deck).run()      # no TypeError from int(ParameterRef)
    if drop == "ps":
        assert any("does not resolve" in str(sk) for sk in audit.skipped)
    report = PenetrationChecker(deck).run()
    assert (report.contacts_checked == 1) or drop


def test_a_surface_export_reads_a_part_id_given_as_a_parameter(tmp_path) -> None:
    text = _two_shells(0.5).replace("*NODE", "*PARAMETER\nIps        5\n*NODE", 1)
    text = text.replace("         5         2\n", "&ps,2\n")
    deck = read_string(text)
    assert isinstance(_first(deck, "*PART")["pid"], ParameterRef)
    export_surface(deck, tmp_path / "a.obj")
    assert (tmp_path / "a.obj").read_text()


def _csys_deck(*, drop: bool = False) -> str:
    cid = "&cid" if not drop else "&gone"
    return ("*KEYWORD\n*PARAMETER\nIcid       4\nRx         1.0\n"
            "*DEFINE_COORDINATE_VECTOR\n"
            + f"{cid:>10}{'&x':>10}{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}{1.0:10.1f}{0.0:10.1f}\n*END\n")


def test_a_coordinate_system_given_as_parameters_is_built() -> None:
    deck = read_string(_csys_deck())
    assert isinstance(_first(deck, "*DEFINE_COORDINATE")["cid"], ParameterRef)
    assert set(coordinate_systems(deck)) == {4}
    assert np.allclose(coordinate_system(deck, 4).axes(), np.eye(3))


def test_a_coordinate_system_of_an_undefined_parameter_is_an_error_not_a_crash() -> None:
    deck = read_string(_csys_deck(drop=True))
    assert coordinate_systems(deck) == {}
    with pytest.raises(KeyError):
        coordinate_system(deck, 4)
    undefined_x = read_string(_csys_deck().replace("Rx         1.0\n", ""))
    with pytest.raises(ValueError, match="does not resolve"):
        coordinate_system(undefined_x, 4)


def test_joint_stop_angles_and_axes_given_as_parameters() -> None:
    def stiffness(low: str, high: str) -> str:
        return ("*PARAMETER\nRlow      -20.0\nRhigh      60.0\n"
                "*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED\n"
                + f"{9:10d}{1:10d}{2:10d}{0:10d}{0:10d}{0:10d}\n"
                + f"{0:10d}{0:10d}{0:10d}{0:10d}{0:10d}{0:10d}\n"
                + "".join(f"{0.0:10.1f}" for _ in range(6)) + "\n"
                + f"{low:>10}{high:>10}" + "".join(f"{v:10.1f}" for v in (0.0, 0.0, -1.0, 1.0))
                + "\n")
    assemblies = (_assembly(1, "A", parts=(1,), children=((2, 9, 3, 123),))
                  + _assembly(2, "B", parts=(2,)))
    _, kin = _kin(assemblies, mesh=_mesh() + stiffness("&low", "&high"), free_root=False)
    assert kin.joints[2].limits.tolist() == [[-20.0, 60.0], [-180.0, 180.0], [-1.0, 1.0]]
    # an undefined one is no stop, not a crash
    _, kin = _kin(assemblies, mesh=_mesh() + stiffness("&nope", "&high"), free_root=False)
    assert kin.joints[2].limits.tolist()[0] == [-180.0, 180.0]


_SCALE = ("*KEYWORD\n*PARAMETER\nRthk       2.0\n*NODE\n"
          "       1             0.0             0.0             0.0\n"
          "       2             1.0             0.0             0.0\n"
          "       3             1.0             1.0             0.0\n"
          "       4             0.0             1.0             0.0\n"
          "       5             2.0             0.0             0.0\n"
          "       6             2.0             1.0             0.0\n"
          "*SECTION_SHELL\n         2         2\n       1.5       1.5       1.5       1.5\n"
          "*PART\nleft\n         5         2\n*PART\nright\n         6         2\n"
          "*ELEMENT_SHELL_THICKNESS\n"
          "       1       5       1       2       3       4\n"
          + f"{'&thk':>16}" * 4 + "\n"
          "       2       6       2       5       6       3\n"
          + f"{'&gone':>16}" * 4 + "\n*END\n")


def test_scaling_a_thickness_given_as_a_parameter_keeps_the_references_it_leaves() -> None:
    deck = read_string(_SCALE)
    result = scale_shell_thickness(deck, {5: 3.0})
    assert result.ok and result.scaled == [5]
    kw = _first(deck, "*ELEMENT_SHELL_THICKNESS")
    column = kw.thickness.column("thic1")
    assert column[0] == pytest.approx(6.0)                  # 2.0 x 3
    assert isinstance(column[1], ParameterRef)              # the other part's row untouched


def test_scaling_an_undefined_thickness_fails_that_part_and_says_why() -> None:
    deck = read_string(_SCALE)
    result = scale_shell_thickness(deck, {6: 3.0})
    assert not result.ok and 6 in result.failed
    assert "&parameter" in result.failed[6]
    assert any("&gone" in n for n in result.notes)
    assert ShellThickness(deck).notes


@pytest.mark.parametrize("drop", ["", "ps"])
def test_tied_control_points_read_sides_given_as_parameters(drop) -> None:
    from HBMToolbox.Tools import KrigingControlPoints
    text = _parametric_contact_deck(drop).replace(
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE", "*CONTACT_TIED_SURFACE_TO_SURFACE")
    deck = read_string(text)
    ids, xyz = deck.geometry.node_coordinate_table()
    points = KrigingControlPoints()
    current = dict(zip(ids.tolist(), xyz, strict=True))
    points.addTiedPoints(deck, [5], current)             # no TypeError either way
    assert drop or points.tied_nodes


def test_a_blank_beside_a_reference_is_zero_not_unresolved() -> None:
    """THIC1 blank in one row, ``&t`` in another: the column is an object column,
    and its blank is the section's thickness (0), not a parameter gone missing."""
    from HBMToolbox.Tools._parameters import ParameterReader

    def row(*v):
        return "".join(f"{x:>16}" for x in v) + "\n"
    deck = read_string(
        "*KEYWORD\n*PARAMETER\nR   t      1.5\n*ELEMENT_SHELL_THICKNESS\n"
        "       1       1       1       2       3       4\n" + row("&t", "", "", "")
        + "       2       1       1       2       3       4\n" + row("", "1.0", "1.0", "1.0")
        + "*END\n")
    kw = _first(deck, "*ELEMENT_SHELL_THICKNESS")
    assert kw.thickness.column("thic1").dtype == object
    reader = ParameterReader(deck)
    np.testing.assert_array_equal(reader.column(kw.thickness, "thic1"), [1.5, 0.0])
    assert not reader.unresolved
