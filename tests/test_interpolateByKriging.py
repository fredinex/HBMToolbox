"""End-to-end coverage of ``scripts/interpolateByKriging.py`` on the shipped example.

``examples/kriging_contact`` is a kriged block that a target posture drives into a
contact master which *also* moves; see its README. The kriging maths itself lives in
the library and is covered by ``test_kriging.py`` -- this file pins the script's
workflow, in particular that ``--enforceContacts`` really keeps the block out of the
master rather than silently doing nothing (or blowing the morph up).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from HBMToolbox.DynaParser import read

_ROOT = Path(__file__).resolve().parent.parent
_EXAMPLE = _ROOT / "examples" / "kriging_contact"

_spec = importlib.util.spec_from_file_location(
    "interpolateByKriging", _ROOT / "scripts" / "interpolateByKriging.py")
kriging_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kriging_cli)

#: The bone's top face in the target (it is lifted there), i.e. where the kriged
#: block's underside has to come to rest.
_MASTER_TOP = 0.5


def _underside_z(model_path: Path, morphed_path: Path) -> np.ndarray:
    """z of the kriged block's originally-lowest node layer, after morphing."""
    model, out = read(model_path), read(morphed_path)
    bottom = [n for n in model.graph.part_mesh([1])[1]
              if abs(float(model.graph.node_coordinates(n)[2]) - 1.0) < 1e-9]
    assert bottom, "the example lost its bottom node layer"
    return np.array([float(out.graph.node_coordinates(n)[2]) for n in bottom])


@pytest.fixture(scope="module")
def example(tmp_path_factory) -> tuple[Path, Path]:
    """The example decks, regenerated so the test also covers ``make_model.py``."""
    spec = importlib.util.spec_from_file_location(
        "kriging_contact_make_model", _EXAMPLE / "make_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path_factory.mktemp("kriging_contact")
    mod.main([str(out)])
    return out / "model.k", out / "target.k"


def test_example_decks_match_the_committed_ones(example) -> None:
    # the generator is the source of truth; keep the committed decks in step with it
    model, target = example
    assert model.read_text() == (_EXAMPLE / "model.k").read_text()
    assert target.read_text() == (_EXAMPLE / "target.k").read_text()


def test_without_enforcement_the_block_penetrates_the_master(example, tmp_path) -> None:
    model, target = example
    out = tmp_path / "free.k"
    assert kriging_cli.main(
        ["-m", str(model), "-p", "1", "-t", str(target), "-o", str(out)]) == 0
    # follows the target exactly -- straight through the bone
    assert np.allclose(_underside_z(model, out), -1.5, atol=1e-6)


def test_a_control_node_missing_from_the_source_is_named_as_such(example) -> None:
    """Present in the target but not the model: the message names the model."""
    from HBMToolbox.Tools import morph_to_target

    model, target = example
    src, tgt = read(model), read(target)
    tgt.add_node(999999, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match=r"\[999999\] not in the model"):
        morph_to_target(src, tgt, [1], control_nodes=[999999])
    with pytest.raises(ValueError, match=r"\[888888\] not in the model"):
        morph_to_target(src, tgt, [1], control_nodes=[888888])
    src.add_node(777777, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match=r"\[777777\] not in the target"):
        morph_to_target(src, tgt, [1], control_nodes=[777777])


def test_the_cli_names_a_missing_control_node(example, tmp_path) -> None:
    model, target = example
    with pytest.raises(SystemExit, match=r"\[888888\] not in the model"):
        kriging_cli.main(["-m", str(model), "-p", "1", "-t", str(target),
                          "-c", "888888", "-o", str(tmp_path / "x.k")])


def test_enforce_contacts_rests_the_block_on_the_master(example, tmp_path) -> None:
    model, target = example
    out = tmp_path / "contact.k"
    assert kriging_cli.main(
        ["-m", str(model), "-p", "1", "-t", str(target), "--enforceContacts",
         "--substeps", "10", "-o", str(out)]) == 0
    z = _underside_z(model, out)
    # on the master's *target* top face (it was lifted): not through it, and not
    # left floating at the initial one either
    assert np.allclose(z, _MASTER_TOP, atol=1e-3)


def test_enforce_contacts_offset_keeps_a_gap(example, tmp_path) -> None:
    model, target = example
    out = tmp_path / "offset.k"
    assert kriging_cli.main(
        ["-m", str(model), "-p", "1", "-t", str(target), "--enforceContacts",
         "--substeps", "10", "--contactOffset", "0.2", "-o", str(out)]) == 0
    assert np.allclose(_underside_z(model, out), _MASTER_TOP + 0.2, atol=1e-3)


def test_interface_nodes_land_on_the_target(example, tmp_path) -> None:
    # whatever the contact does, the kriged part must stay attached: its interface
    # with the driver skin has to reproduce the target exactly
    model, target = example
    out = tmp_path / "contact.k"
    assert kriging_cli.main(
        ["-m", str(model), "-p", "1", "-t", str(target), "--enforceContacts",
         "--substeps", "10", "-o", str(out)]) == 0
    src, tgt, res = read(model), read(target), read(out)
    interface = sorted(set(src.graph.part_mesh([1])[1]) & set(src.graph.part_mesh([3])[1]))
    assert len(interface) == 41
    assert np.allclose(res.graph.node_coordinates_of(interface),
                       tgt.graph.node_coordinates_of(interface), atol=1e-6)


# -- clearance postprocessing (--obstacleParts) -------------------------------------
#
# ``examples/ligament_clearance`` is the other half of the problem: a ligament and the
# bone it runs over, with no ``*CONTACT_*`` card between them, so there is nothing for
# ``--enforceContacts`` to enforce. The target here is the model itself, which makes
# the morph a no-op and leaves the clearance pass as the only thing under test.

_LIGAMENT = _ROOT / "examples" / "ligament_clearance"


@pytest.fixture(scope="module")
def ligament(tmp_path_factory) -> Path:
    """The ligament example deck, regenerated so this also covers ``make_model.py``."""
    spec = importlib.util.spec_from_file_location(
        "ligament_clearance_make_model", _LIGAMENT / "make_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path_factory.mktemp("ligament_clearance")
    mod.main([str(out)])
    return out / "model.k"


def _bone_top(x: float) -> float:
    """The example's bone surface, restated here so the test does not take the
    generator's word for where the obstacle is."""
    t = (x - 5.0) / 4.0
    return 1.2 * (1.0 - t * t) if abs(t) < 1.0 else 0.0


def test_ligament_example_deck_matches_the_committed_one(ligament) -> None:
    assert ligament.read_text() == (_LIGAMENT / "model.k").read_text()


def test_obstacle_parts_lift_the_strand_clear_of_the_bone(ligament, tmp_path) -> None:
    out = tmp_path / "cleared.k"
    assert kriging_cli.main(
        ["-m", str(ligament), "-p", "1", "-t", str(ligament),
         "--obstacleParts", "2", "--clearance", "0.3",
         "--attachmentTransition", "2.0", "-o", str(out)]) == 0
    src, res = read(ligament), read(out)
    before = [float(src.graph.node_coordinates(n)[2] - _bone_top(
        float(src.graph.node_coordinates(n)[0]))) for n in src.graph.part_mesh([1])[1]]
    assert min(before) < -1.0                  # it started a long way inside the bone
    # mid-span underside: the bone's 1.2 there plus the 0.3 asked for
    mid = 1000 + 21 + 10
    assert float(res.graph.node_coordinates(mid)[2]) == pytest.approx(1.5, abs=1e-3)


def test_the_insertions_survive_the_clearance_pass_untouched(ligament, tmp_path) -> None:
    """The ends are the interface, and the pass must not lift the ligament off the
    bone it inserts on -- the reason the transition zone exists."""
    out = tmp_path / "cleared.k"
    assert kriging_cli.main(
        ["-m", str(ligament), "-p", "1", "-t", str(ligament),
         "--obstacleParts", "2", "--clearance", "0.3",
         "--attachmentTransition", "2.0", "-o", str(out)]) == 0
    src, res = read(ligament), read(out)
    ends = [n for n in src.graph.part_mesh([1])[1]
            if abs(float(src.graph.node_coordinates(n)[0])) < 1e-9
            or abs(float(src.graph.node_coordinates(n)[0]) - 10.0) < 1e-9]
    assert len(ends) == 12
    assert np.array_equal(res.graph.node_coordinates_of(ends),
                          src.graph.node_coordinates_of(ends))


def test_a_clearance_that_cannot_converge_refuses_to_write(ligament, tmp_path) -> None:
    """Writing a model that still penetrates is the one outcome this must not have."""
    out = tmp_path / "nope.k"
    with pytest.raises(SystemExit, match="did not converge"):
        kriging_cli.main(
            ["-m", str(ligament), "-p", "1", "-t", str(ligament),
             "--obstacleParts", "2", "--clearance", "0.3",
             "--clearanceMaxIter", "1", "--maxStep", "0.001", "-o", str(out)])
    assert not out.exists()


def test_the_morph_is_left_alone_when_no_obstacle_is_named(ligament, tmp_path) -> None:
    out = tmp_path / "free.k"
    assert kriging_cli.main(
        ["-m", str(ligament), "-p", "1", "-t", str(ligament), "-o", str(out)]) == 0
    src, res = read(ligament), read(out)
    nodes = sorted(src.graph.part_mesh([1])[1])
    assert np.allclose(res.graph.node_coordinates_of(nodes),
                       src.graph.node_coordinates_of(nodes), atol=1e-9)


def test_a_breached_quality_limit_refuses_to_write(ligament, tmp_path) -> None:
    """Clearing the obstacle by ruining the elements is not success either."""
    out = tmp_path / "bad.k"
    with pytest.raises(SystemExit, match="breached a stated quality limit"):
        kriging_cli.main(
            ["-m", str(ligament), "-p", "1", "-t", str(ligament),
             "--obstacleParts", "2", "--clearance", "0.3",
             "--minJacobian", "0.99", "-o", str(out)])
    assert not out.exists()


def test_a_met_quality_limit_writes_as_usual(ligament, tmp_path) -> None:
    out = tmp_path / "good.k"
    assert kriging_cli.main(
        ["-m", str(ligament), "-p", "1", "-t", str(ligament),
         "--obstacleParts", "2", "--clearance", "0.3",
         "--attachmentTransition", "2.0",
         "--minJacobian", "0.5", "--maxEdgeChange", "5.0", "-o", str(out)]) == 0
    assert out.exists()
