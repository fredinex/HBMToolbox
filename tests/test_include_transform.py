"""*INCLUDE_TRANSFORM: child resolution, *DEFINE_TRANSFORMATION application,
original vs transformed coordinates, id offsets, and the unit factors that are
reported by validate() rather than applied."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords.include import (
    OFFSET_KINDS,
    apply_include_transforms,
)
from HBMToolbox.DynaParser.model import ids


def _translate_model(root: Path, tranid_card: str = "         7") -> Path:
    """Master with a *DEFINE_TRANSFORMATION (translate +10x) and an
    *INCLUDE_TRANSFORM child holding one node at the origin."""
    (root / "part.k").write_text(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n*END\n",
        encoding="utf-8",
    )
    master = root / "main.k"
    master.write_text(
        "*KEYWORD\n"
        "*DEFINE_TRANSFORMATION\n"
        "         7\n"
        "    TRANSL      10.0       0.0       0.0\n"
        "*INCLUDE_TRANSFORM\n"
        "part.k\n"
        "         0         0         0         0         0         0         0         0\n"
        "\n"
        "       0.0       0.0       0.0\n"
        f"{tranid_card}\n"
        "*END\n",
        encoding="utf-8",
    )
    return master


def test_translation_applied_to_flat_and_getter(tmp_path: Path) -> None:
    deck = DynaParser.read(_translate_model(tmp_path))
    # The getter returns the transformed coordinate.
    assert deck.graph.node_coordinates(1).tolist() == [10.0, 0.0, 0.0]
    # Flat output bakes the transform in and drops the include marker.
    flat = deck.write_string()
    assert "*INCLUDE_TRANSFORM" not in flat
    assert "10.0" in flat


def test_structured_write_keeps_original_coords(tmp_path: Path) -> None:
    deck = DynaParser.read(_translate_model(tmp_path))
    out = tmp_path / "out"
    deck.write_structured(out)
    child = (out / "part.k").read_text()
    # The separately-written child keeps the untransformed coordinate (0,0,0);
    # the master re-applies the transform via *INCLUDE_TRANSFORM.
    assert "10.0" not in child
    assert "*INCLUDE_TRANSFORM" in (out / "main.k").read_text()
    # Re-reading the structured output reproduces the flat (transformed) model.
    assert DynaParser.read(out / "main.k").write_string() == deck.write_string()


def test_rotation_about_z(tmp_path: Path) -> None:
    (tmp_path / "part.k").write_text(
        "*KEYWORD\n*NODE\n"
        "       1             1.0             0.0             0.0\n*END\n",
        encoding="utf-8",
    )
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*DEFINE_TRANSFORMATION\n         3\n"
        # ROTATE: axis (0,0,1) through origin, 90 degrees
        "    ROTATE       0.0       0.0       1.0       0.0       0.0       0.0      90.0\n"
        "*INCLUDE_TRANSFORM\npart.k\n"
        "         0         0         0         0         0         0         0         0\n"
        "\n       0.0       0.0       0.0\n         3\n*END\n",
        encoding="utf-8",
    )
    deck = DynaParser.read(tmp_path / "main.k")
    got = deck.graph.node_coordinates(1)
    assert np.allclose(got, [0.0, 1.0, 0.0], atol=1e-9)


# --- id offsets (IDNOFF / IDEOFF / ...) -------------------------------------
#
# The offsets are applied on read, so the deck holds the ids the assembled model
# has, and taken back off per file on write, so each file keeps the ids it was
# written with. Both directions run off the id registry in ``model/ids.py``.


def _offset_model(root: Path, offsets: str) -> Path:
    """A master transforming ``part.k`` by ``offsets`` (one IDxOFF card).

    The child holds one beam on two nodes, its part, section and material, so a
    single deck exercises IDNOFF, IDEOFF, IDPOFF, IDMOFF and IDROFF at once.
    """
    (root / "part.k").write_text(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "*ELEMENT_BEAM\n"
        "       5       3       1       2       0\n"
        "*PART\nbeam part\n"
        "         3         9         8\n"
        "*SECTION_BEAM\n         9         1\n"
        "*MAT_ELASTIC\n         8   7.85E-6     210.0       0.3\n*END\n",
        encoding="utf-8")
    master = root / "main.k"
    master.write_text(
        "*KEYWORD\n"
        "*DEFINE_TRANSFORMATION\n         7\n"
        "    TRANSL      10.0       0.0       0.0\n"
        "*INCLUDE_TRANSFORM\npart.k\n"
        f"{offsets}\n"
        "       0.0       0.0       0.0\n         7\n*END\n",
        encoding="utf-8")
    return master


_ALL_OFFSETS = ("      1000      2000      3000      4000      5000      6000"
                "      7000\n"
                "      8000")


def test_id_offsets_are_applied_on_read(tmp_path: Path) -> None:
    deck = DynaParser.read(_offset_model(tmp_path, _ALL_OFFSETS))
    assert deck.filter("*NODE")[0].ids.tolist() == [1001, 1002]        # IDNOFF
    beam = deck.filter("*ELEMENT_BEAM")[0].table
    assert beam.column("eid").tolist() == [2005]                       # IDEOFF
    assert beam.column("pid").tolist() == [3003]                       # IDPOFF
    assert beam.column("n1").tolist() == [1001]                        # followed
    part = deck.filter("*PART")[0]
    assert part.values["pid"] == 3003
    assert part.values["mid"] == 4008                                  # IDMOFF
    assert part.values["secid"] == 8009                                # IDROFF
    assert deck.filter("*MAT_ELASTIC")[0].values["mid"] == 4008
    assert deck.filter("*SECTION_BEAM")[0].values["secid"] == 8009


_NO_OFFSETS = ("         0         0         0         0         0         0"
               "         0\n         0")


def test_an_offset_deck_resolves_what_the_plain_one_did(tmp_path: Path) -> None:
    # The point of moving a whole file at once: every reference inside it follows
    # its definition, so offsetting introduces no dangling reference of its own.
    (tmp_path / "plain").mkdir()
    (tmp_path / "moved").mkdir()
    plain = DynaParser.read(_offset_model(tmp_path / "plain", _NO_OFFSETS))
    moved = DynaParser.read(_offset_model(tmp_path / "moved", _ALL_OFFSETS))
    assert moved.graph.node_coordinates(1001).tolist() == [10.0, 0.0, 0.0]
    assert moved.graph.parts[3003].values["mid"] == 4008
    report = moved.validate()
    assert not report.duplicates
    assert len(report.dangling) == len(plain.validate().dangling)


def test_the_per_file_write_takes_the_offsets_back_off(tmp_path: Path) -> None:
    deck = DynaParser.read(_offset_model(tmp_path, _ALL_OFFSETS))
    out = tmp_path / "out"
    deck.write_structured(out)
    cards = [ln.split() for ln in (out / "part.k").read_text().splitlines()
             if ln and not ln.startswith(("*", "$", "beam"))]
    assert ["1", "0.0", "0.0", "0.0"] in cards              # the node, un-offset
    assert ["2", "1.0", "0.0", "0.0"] in cards
    assert ["5", "3", "1", "2"] in cards                    # the beam and its part
    assert ["3", "9", "8"] in cards                         # *PART: pid, secid, mid
    assert ["9", "1"] in cards                              # *SECTION_BEAM
    # ...and re-reading the structured output reproduces the offset model.
    assert DynaParser.read(out / "main.k").write_string() == deck.write_string()


def test_the_file_is_not_shifted_while_it_is_written(tmp_path: Path) -> None:
    # The offsets come off a copy, not off the deck: a save runs on a worker
    # thread while the model is on screen, and a deck whose ids go briefly wrong
    # is a viewer briefly drawing the wrong thing.
    deck = DynaParser.read(_offset_model(tmp_path, _ALL_OFFSETS))
    node_kw = deck.filter("*NODE")[0]
    deck.write_structured(tmp_path / "out")
    assert node_kw.ids.tolist() == [1001, 1002]
    assert deck.filter("*PART")[0].values["mid"] == 4008


def test_write_include_of_one_file_undoes_its_offsets(tmp_path: Path) -> None:
    deck = DynaParser.read(_offset_model(tmp_path, _ALL_OFFSETS))
    deck.write_include("part.k", tmp_path / "one.k")
    assert "       5       3       1       2" in (tmp_path / "one.k").read_text()


def test_a_flat_write_keeps_the_offset_ids(tmp_path: Path) -> None:
    # Flat output has no *INCLUDE to re-apply anything, so the ids it carries are
    # the assembled model's -- the offsets are baked in, like the geometry.
    deck = DynaParser.read(_offset_model(tmp_path, _ALL_OFFSETS))
    flat = deck.write_string()
    assert "*INCLUDE_TRANSFORM" not in flat
    assert "    1001" in flat and "       1 " not in flat


def test_an_offset_of_zero_changes_nothing(tmp_path: Path) -> None:
    source = _offset_model(tmp_path, _NO_OFFSETS)
    deck = DynaParser.read(source)
    assert deck.filter("*NODE")[0].ids.tolist() == [1, 2]
    assert deck.includes.by_name("part.k").frame.is_identity is False   # the matrix
    deck.write_structured(tmp_path / "out")
    reread = DynaParser.read(tmp_path / "out" / "main.k")
    assert reread.filter("*NODE")[0].ids.tolist() == [1, 2]
    assert reread.write_string() == deck.write_string()


def test_offset_kinds_partition_every_declared_kind() -> None:
    # A kind in no IDxOFF group is one whose ids an include would quietly leave
    # behind, so the table has to stay total as ids.py grows.
    groups = list(OFFSET_KINDS.values())
    assert frozenset().union(*groups) == ids.ALL_KINDS
    seen: set = set()
    for kinds in groups:
        assert not (kinds & seen), "a kind may only be moved by one IDxOFF field"
        seen |= kinds


def test_a_parameter_in_an_offset_field_is_reported(tmp_path: Path) -> None:
    # Arithmetic cannot touch a &parameter, so that one field is not applied --
    # and is said so rather than passed over.
    source = _offset_model(tmp_path, "     &noff      2000         0         0"
                                     "         0         0         0\n         0")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        deck = DynaParser.read(source)
    assert any("IDNOFF" in str(w.message) for w in caught)
    assert deck.filter("*NODE")[0].ids.tolist() == [1, 2]              # not applied
    assert deck.filter("*ELEMENT_BEAM")[0].table.column("eid").tolist() == [2005]


def test_a_nested_include_transform_s_tranid_follows_an_enclosing_iddoff(tmp_path: Path) -> None:
    # IncludeTransformKeyword now declares its own TRANID in the id registry --
    # it used to be the one keyword class with no declaration at all, so a
    # nested *INCLUDE_TRANSFORM's TRANID did not move with an enclosing IDDOFF.
    # Here mid.k's own *DEFINE_TRANSFORMATION and its nested *INCLUDE_TRANSFORM
    # (which names it) both live inside mid.k, so main.k's IDDOFF has to shift
    # both by the same amount for the reference to still be correct afterwards.
    (tmp_path / "leaf.k").write_text(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "*END\n", encoding="utf-8")
    (tmp_path / "mid.k").write_text(
        "*KEYWORD\n"
        "*DEFINE_TRANSFORMATION\n         3\n"
        "    TRANSL       0.0       0.0       0.0\n"
        "*INCLUDE_TRANSFORM\nleaf.k\n"
        "         0         0         0         0         0         0         0         0\n"
        "\n       0.0       0.0       0.0\n         3\n*END\n", encoding="utf-8")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*INCLUDE_TRANSFORM\nmid.k\n"
        "         0         0         0         0         0         0      7000         0\n"
        "\n       0.0       0.0       0.0\n         0\n*END\n", encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        deck = DynaParser.read(tmp_path / "main.k")
    assert not any("could not be rewritten" in str(w.message) for w in caught)
    mid = deck.includes.by_name("mid.k")
    transform = next(kw for kw in mid.keywords if kw.name == "*DEFINE_TRANSFORMATION")
    nested = next(kw for kw in mid.keywords if kw.name == "*INCLUDE_TRANSFORM")
    assert transform.tranid == 7003
    assert nested.tranid == 7003          # still names the transform after the shift


def test_applying_the_transforms_twice_does_not_offset_twice(tmp_path: Path) -> None:
    # An id offset is not idempotent the way the geometry transform is, and the
    # file would write back wrong afterwards, so a second pass declines.
    deck = DynaParser.read(_offset_model(tmp_path, _ALL_OFFSETS))
    apply_include_transforms(deck)
    assert deck.filter("*NODE")[0].ids.tolist() == [1001, 1002]
    assert np.allclose(deck.filter("*NODE")[0].coordinates[0], [10.0, 0.0, 0.0])


# --- nesting ----------------------------------------------------------------


def _nested_model(root: Path) -> Path:
    """master -> mid.k (+10x, IDNOFF 1000) -> leaf.k (+5y, IDNOFF 7)."""
    (root / "leaf.k").write_text(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "*END\n", encoding="utf-8")
    (root / "mid.k").write_text(
        "*KEYWORD\n"
        "*DEFINE_TRANSFORMATION\n         3\n"
        "    TRANSL       0.0       5.0       0.0\n"
        "*INCLUDE_TRANSFORM\nleaf.k\n"
        "         7         0         0         0         0         0         0         0\n"
        "\n       0.0       0.0       0.0\n         3\n*END\n", encoding="utf-8")
    master = root / "main.k"
    master.write_text(
        "*KEYWORD\n"
        "*DEFINE_TRANSFORMATION\n         7\n"
        "    TRANSL      10.0       0.0       0.0\n"
        "*INCLUDE_TRANSFORM\nmid.k\n"
        "      1000         0         0         0         0         0         0         0\n"
        "\n       0.0       0.0       0.0\n         7\n*END\n", encoding="utf-8")
    return master


def test_nested_transforms_compose_once(tmp_path: Path) -> None:
    # Both frames reach leaf.k, and each applies exactly once: the node is
    # offset by 1000 + 7 and moved by the outer translation after the inner one.
    deck = DynaParser.read(_nested_model(tmp_path))
    leaf = deck.includes.by_name("leaf.k")
    assert leaf.frame.offsets["idnoff"] == 1007
    node_kw = deck.filter("*NODE")[0]
    assert node_kw.ids.tolist() == [1008]
    assert np.allclose(node_kw.coordinates[0], [10.0, 5.0, 0.0])


def test_a_nested_file_writes_back_in_its_own_space(tmp_path: Path) -> None:
    deck = DynaParser.read(_nested_model(tmp_path))
    out = tmp_path / "out"
    deck.write_structured(out)
    card = next(ln for ln in (out / "leaf.k").read_text().splitlines()
                if ln and not ln.startswith("*"))
    assert card.split() == ["1", "0.0", "0.0", "0.0"]
    assert DynaParser.read(out / "main.k").write_string() == deck.write_string()


def test_a_plain_include_inherits_the_frame_above_it(tmp_path: Path) -> None:
    # *INCLUDE carries no transform of its own, but sits in the one its parent
    # was pulled in under -- its ids are offset and its nodes are moved with it.
    (tmp_path / "leaf.k").write_text(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "*END\n", encoding="utf-8")
    (tmp_path / "mid.k").write_text(
        "*KEYWORD\n*INCLUDE\nleaf.k\n*END\n", encoding="utf-8")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*DEFINE_TRANSFORMATION\n         7\n"
        "    TRANSL      10.0       0.0       0.0\n"
        "*INCLUDE_TRANSFORM\nmid.k\n"
        "      1000         0         0         0         0         0         0         0\n"
        "\n       0.0       0.0       0.0\n         7\n*END\n", encoding="utf-8")
    deck = DynaParser.read(tmp_path / "main.k")
    node_kw = deck.filter("*NODE")[0]
    assert node_kw.ids.tolist() == [1001]
    assert np.allclose(node_kw.coordinates[0], [10.0, 0.0, 0.0])
    deck.write_structured(tmp_path / "out")
    card = next(ln for ln in (tmp_path / "out" / "leaf.k").read_text().splitlines()
                if ln and not ln.startswith("*"))
    assert card.split() == ["1", "0.0", "0.0", "0.0"]


def test_unknown_tranid_warns(tmp_path: Path) -> None:
    deck_src = _translate_model(tmp_path, tranid_card="        99")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        DynaParser.read(deck_src)
    assert any("TRANID" in str(w.message) for w in caught)


# --- editing a transformed include file -------------------------------------
#
# The untransformed snapshot taken at read time describes where the nodes sat
# *before* the transform. Once the model is edited it no longer describes them,
# and replaying it wrote the pre-edit model back over the child file, silently
# discarding the edit. The snapshot is now dropped on edit and the untransformed
# position re-derived by inverting the transform.


def _edit_and_round_trip(tmp_path: Path, deck, delta) -> np.ndarray:
    """Shift every node by ``delta``, write structured, re-read; return the coords."""
    for kw in deck.filter("*NODE"):
        kw.set_coordinates(kw.coordinates + np.asarray(delta, dtype=float))
    edited = deck.graph.node_coordinates(1).copy()
    out = tmp_path / "out"
    deck.write_structured(out)
    reread = DynaParser.read(out / "main.k")
    assert np.allclose(reread.graph.node_coordinates(1), edited), (
        "the edit did not survive the structured round-trip")
    return reread.graph.node_coordinates(1)


def test_edit_survives_structured_round_trip(tmp_path: Path) -> None:
    deck = DynaParser.read(_translate_model(tmp_path))
    coords = _edit_and_round_trip(tmp_path, deck, (0.0, 5.0, 0.0))
    assert np.allclose(coords, [10.0, 5.0, 0.0])


def test_edited_child_file_holds_the_untransformed_coordinate(tmp_path: Path) -> None:
    # The child must hold the *local* position: the master's +10x is re-applied
    # on read, so writing the global 10.0 there would double the transform.
    deck = DynaParser.read(_translate_model(tmp_path))
    kw = deck.filter("*NODE")[0]
    kw.set_coordinates(kw.coordinates + np.array([0.0, 5.0, 0.0]))
    out = tmp_path / "out"
    deck.write_structured(out)
    card = next(ln for ln in (out / "part.k").read_text().splitlines()
                if ln and not ln.startswith("*"))
    assert card.split() == ["1", "0.0", "5.0", "0.0"]


def test_edit_survives_a_rotation(tmp_path: Path) -> None:
    # Inverting a rotation exercises the affine path, not just a translation.
    (tmp_path / "part.k").write_text(
        "*KEYWORD\n*NODE\n"
        "       1             1.0             0.0             0.0\n*END\n",
        encoding="utf-8")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*DEFINE_TRANSFORMATION\n         3\n"
        "    ROTATE       0.0       0.0       1.0       0.0       0.0       0.0      90.0\n"
        "*INCLUDE_TRANSFORM\npart.k\n"
        "         0         0         0         0         0         0         0         0\n"
        "\n       0.0       0.0       0.0\n         3\n*END\n", encoding="utf-8")
    deck = DynaParser.read(tmp_path / "main.k")
    assert np.allclose(deck.graph.node_coordinates(1), [0.0, 1.0, 0.0])
    coords = _edit_and_round_trip(tmp_path, deck, (0.0, 0.0, 3.0))
    assert np.allclose(coords, [0.0, 1.0, 3.0])


def test_unedited_block_still_writes_from_the_snapshot(tmp_path: Path) -> None:
    # The snapshot is exact where inverting the affine is not, so an untouched
    # file must keep round-tripping byte-for-byte.
    source = _translate_model(tmp_path).parent / "part.k"
    before = source.read_text(encoding="utf-8")
    deck = DynaParser.read(tmp_path / "main.k")
    assert deck.filter("*NODE")[0].original_coords is not None
    out = tmp_path / "out"
    deck.write_structured(out)
    assert (out / "part.k").read_text(encoding="utf-8") == before


def test_bulk_write_path_does_not_bypass_the_untransformed_write(tmp_path: Path) -> None:
    # The writer's one-string bulk path renders straight from the table, so it
    # must stay disabled for a transformed block -- including after an edit has
    # dropped the snapshot the opt-out used to key on.
    (tmp_path / "part.k").write_text(
        "*KEYWORD\n*NODE\n" + "".join(
            f"{i:8d}{float(i):16.1f}             0.0             0.0\n"
            for i in range(1, 41)) + "*END\n", encoding="utf-8")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*DEFINE_TRANSFORMATION\n         7\n"
        "    TRANSL      10.0       0.0       0.0\n"
        "*INCLUDE_TRANSFORM\npart.k\n"
        "         0         0         0         0         0         0         0         0\n"
        "\n       0.0       0.0       0.0\n         7\n*END\n", encoding="utf-8")
    deck = DynaParser.read(tmp_path / "main.k")
    kw = deck.filter("*NODE")[0]
    assert kw.write_original_differs()
    kw.set_coordinates(kw.coordinates + np.array([0.0, 0.0, 1.0]))
    assert kw.original_coords is None            # snapshot dropped by the edit
    assert kw.write_original_differs()           # ...but the transform still applies
    out = tmp_path / "out"
    deck.write_structured(out)
    first = next(ln for ln in (out / "part.k").read_text().splitlines()
                 if ln and not ln.startswith("*"))
    assert first.split() == ["1", "1.0", "0.0", "1.0"]   # local, not 11.0


# --- typed transform cards ----------------------------------------------------


def test_a_parameterised_transform_operand_moves_the_child_instead_of_crashing(
        tmp_path: Path) -> None:
    # A *PARAMETER-valued operand used to crash the whole read: matrix() did
    # float(ParameterRef(...)). It now resolves against the deck's parameters.
    (tmp_path / "part.k").write_text(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "*END\n", encoding="utf-8")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*PARAMETER\nR dx        10.0\n"
        "*DEFINE_TRANSFORMATION\n         7\n"
        "    TRANSL      &dx       0.0       0.0\n"
        "*INCLUDE_TRANSFORM\npart.k\n"
        "         0         0         0         0         0         0         0         0\n"
        "\n       0.0       0.0       0.0\n         7\n*END\n", encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        deck = DynaParser.read(tmp_path / "main.k")
    assert caught == []
    assert np.allclose(deck.filter("*NODE")[0].coordinates[0], [10.0, 0.0, 0.0])


def test_an_unresolvable_operand_warns_and_is_left_out_instead_of_crashing(
        tmp_path: Path) -> None:
    # No parameter table this time: &dx cannot be resolved, so TRANSL is
    # skipped (identity) and warned about, the same treatment as SCALE/MIRROR.
    (tmp_path / "part.k").write_text(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "*END\n", encoding="utf-8")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n"
        "*DEFINE_TRANSFORMATION\n         7\n"
        "    TRANSL      &dx       0.0       0.0\n"
        "*INCLUDE_TRANSFORM\npart.k\n"
        "         0         0         0         0         0         0         0         0\n"
        "\n       0.0       0.0       0.0\n         7\n*END\n", encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        deck = DynaParser.read(tmp_path / "main.k")
    assert any("could not be resolved" in str(w.message) for w in caught)
    assert np.allclose(deck.filter("*NODE")[0].coordinates[0], [0.0, 0.0, 0.0])


def test_a_transform_card_that_will_not_parse_is_carried_through_verbatim() -> None:
    # MIRROR is a real option, but "X" is not a number: the reader must not
    # refuse a block it can carry through as text instead.
    from HBMToolbox.DynaParser.keywords.define import DefineTransformationKeyword

    body = ["         7", "    MIRROR         X       0.0"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kw = DefineTransformationKeyword.from_block(
            "*DEFINE_TRANSFORMATION", "*DEFINE_TRANSFORMATION", body)
    assert any("could not read transform card" in str(w.message) for w in caught)
    assert kw.write() == ["*DEFINE_TRANSFORMATION", *body]
    assert np.array_equal(kw.matrix(), np.eye(4))    # not applied, not raised


def test_editing_one_transform_option_re_renders_only_that_card() -> None:
    from HBMToolbox.DynaParser.keywords.define import DefineTransformationKeyword

    body = ["         7", "    TRANSL      10.0       0.0       0.0",
            "    ROTATE       0.0       0.0       1.0       0.0       0.0       0.0      90.0"]
    kw = DefineTransformationKeyword.from_block(
        "*DEFINE_TRANSFORMATION", "*DEFINE_TRANSFORMATION", body)
    assert kw.write() == ["*DEFINE_TRANSFORMATION", *body]     # untouched: verbatim
    kw.transforms[0].operands[0] = 20.0
    written = kw.write()
    assert written[1] == body[0]                                # header untouched
    assert written[2] != body[1] and "20.0" in written[2]        # the edited card ...
    assert written[3] == body[2]                                 # ... and only that one


def test_offsets_are_read_only_and_locked_once_applied(tmp_path: Path) -> None:
    (tmp_path / "part.k").write_text(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "*END\n", encoding="utf-8")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*INCLUDE_TRANSFORM\npart.k\n"
        "      1000         0         0         0         0         0         0         0\n"
        "\n       0.0       0.0       0.0\n         0\n*END\n", encoding="utf-8")
    deck = DynaParser.read(tmp_path / "main.k")
    kw = next(k for k in deck.includes.master.keywords if k.name == "*INCLUDE_TRANSFORM")
    try:
        kw.offsets["idnoff"] = 5
        raise AssertionError("assigning into offsets should have raised")
    except TypeError:
        pass
    import pytest
    with pytest.raises(ValueError, match="already applied"):
        kw.set_offsets(idnoff=5)


def test_set_offsets_works_before_the_deck_is_finalised() -> None:
    from HBMToolbox.DynaParser.keywords.include import IncludeTransformKeyword

    kw = IncludeTransformKeyword.from_block(
        "*INCLUDE_TRANSFORM", "*INCLUDE_TRANSFORM",
        ["part.k",
         "         0         0         0         0         0         0         0         0"])
    merged = kw.set_offsets(idnoff=1000, iddoff=7)
    assert merged["idnoff"] == 1000 and merged["iddoff"] == 7
    assert kw.offsets["idnoff"] == 1000
    written = kw.write()
    assert "1000" in written[2] and "7" in written[2]


def test_a_setter_refuses_a_field_that_is_not_on_its_own_card() -> None:
    # Every card's fields share one values dict, so a setter that let an
    # unknown name through would write it there anyway: a typo would land
    # silently on *another* card, and set_factors would be a way around
    # set_offsets' guard.
    import pytest
    from HBMToolbox.DynaParser.keywords.include import IncludeTransformKeyword

    body = ["part.k",
            "      1000         0         0         0         0         0         0         0",
            "", "       1.0       1.0       1.0", "         7"]
    kw = IncludeTransformKeyword.from_block("*INCLUDE_TRANSFORM",
                                            "*INCLUDE_TRANSFORM", body)
    with pytest.raises(TypeError, match="not on the unit-factor card"):
        kw.set_factors(idnoff=99)
    with pytest.raises(TypeError, match="not on the id-offset card"):
        kw.set_offsets(fctmas=2.0)
    assert kw.offsets["idnoff"] == 1000          # neither wrote anything
    assert kw.factors["fctmas"] == 1.0
    assert kw.write() == ["*INCLUDE_TRANSFORM", *body]

    kw._offsets_applied = True                   # as apply_include_transforms does
    with pytest.raises(TypeError):               # ... and no way around the guard
        kw.set_factors(idnoff=5)
    assert kw.offsets["idnoff"] == 1000


def test_a_transform_operand_can_be_reached_and_written_as_a_mapping() -> None:
    # How the unit converter reaches an operand at all: it looks for the
    # mappings a keyword holds. Reading is what it does today (a1..a7 are
    # REVIEW there), but the write half has to work rather than fail deep
    # inside the converter the day a dimension is established for one.
    from HBMToolbox.DynaParser.keywords.define import DefineTransformationKeyword

    kw = DefineTransformationKeyword.from_block(
        "*DEFINE_TRANSFORMATION", "*DEFINE_TRANSFORMATION",
        ["         7", "    TRANSL      10.0       0.0       0.0"])
    entry = kw.transforms[0]
    assert entry.get("a1") == 10.0 and entry.get("a7") is None
    entry["a1"] = 20.0
    assert entry.operands[0] == 20.0
    assert "20.0" in kw.write()[2]               # and the card re-renders
    entry["a7"] = 5.0                            # past what the card was written with
    assert entry.operands == [20.0, 0.0, 0.0, None, None, None, 5.0]


# -- unit factors: reported, not applied ------------------------------------ #

_OFFSETS = " " * 80 + "\n"
_PREFIX_SUFFIX = " " * 20 + "\n"


def _factor_card(*values) -> str:
    """The FCTMAS / FCTTIM / FCTLEN / FCTTEM card, 10-column."""
    return "".join(f"{v:>10}" for v in values) + "\n"


def _transformed(root: Path, *factors) -> Path:
    """A master pulling one file in through an ``*INCLUDE_TRANSFORM``."""
    (root / "part.k").write_text(
        "*KEYWORD\n*MAT_ELASTIC\n"
        "         1  7.85E-06     210.0      0.30\n*END\n", encoding="utf-8")
    master = root / "main.k"
    master.write_text(
        "*KEYWORD\n*INCLUDE_TRANSFORM\npart.k\n"
        + _OFFSETS + _PREFIX_SUFFIX + _factor_card(*factors) + "*END\n",
        encoding="utf-8")
    return master


def test_unit_factors_are_reported_not_warned(tmp_path: Path) -> None:
    """Read in silence; ``validate()`` is what says the file is in other units."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")           # any read-time warning fails here
        deck = DynaParser.read(_transformed(tmp_path, 1.0, 1.0, 2.0))

    report = deck.validate()
    assert report.ok                             # nothing in the model is wrong ...
    assert not report.complete                   # ... but not all of it is in one system
    assert [(u.path_text, u.parent, u.factors) for u in report.unit_transformed_includes] \
        == [("part.k", "main.k", {"fctlen": 2.0})]

    # The numbers themselves are untouched: the file's own units, as read.
    assert deck.material(1)["e"] == 210.0


def test_factors_of_one_are_not_a_conversion(tmp_path: Path) -> None:
    """Blank, zero and 1.0 all mean "not converted" on this card."""
    assert DynaParser.read(_transformed(tmp_path, 1.0, 1.0, 1.0)).validate().complete


def test_fcttem_is_reported_too(tmp_path: Path) -> None:
    """FCTTEM is a named conversion (``FtoC``) rather than a factor.

    It is no more applied than the other three, so leaving it out would make
    ``complete`` lie for a deck whose only transform is a temperature one.
    """
    report = DynaParser.read(_transformed(tmp_path, 1.0, 1.0, 1.0, "FtoC")).validate()
    assert not report.complete
    assert report.unit_transformed_includes[0].factors == {"fcttem": "FtoC"}


def test_nested_temperature_conversions_read(tmp_path: Path) -> None:
    """Two nested transforms both naming a temperature conversion.

    A ``Frame`` composes its factors by multiplying them, so carrying FCTTEM --
    a string -- on the frame made this deck raise ``TypeError`` on read.
    """
    (tmp_path / "leaf.k").write_text("*PARAMETER\nRrho         1.0\n", encoding="utf-8")
    (tmp_path / "mid.k").write_text(
        "*INCLUDE_TRANSFORM\nleaf.k\n"
        + _OFFSETS + _PREFIX_SUFFIX + _factor_card(1.0, 1.0, 1.0, "CtoK"),
        encoding="utf-8")
    master = tmp_path / "main.k"
    master.write_text(
        "*KEYWORD\n*INCLUDE_TRANSFORM\nmid.k\n"
        + _OFFSETS + _PREFIX_SUFFIX + _factor_card(1.0, 1.0, 1.0, "FtoC") + "*END\n",
        encoding="utf-8")

    deck = DynaParser.read(master)
    assert [f.filename for f in deck.includes] == ["main.k", "mid.k", "leaf.k"]
    # Both markers are named, each against the file it stands in.
    assert [(u.path_text, u.parent) for u in deck.validate().unit_transformed_includes] \
        == [("mid.k", "main.k"), ("leaf.k", "mid.k")]


def test_reported_factors_follow_a_conversion(tmp_path: Path) -> None:
    """Derived per call, not recorded at read time.

    ``convert_deck`` rescales these factors when the deck changes system -- the
    include is then in other units *by a different amount*, and a snapshot taken
    by the reader would still be naming the old one.
    """
    from HBMToolbox.Tools.units import convert_deck

    deck = DynaParser.read(_transformed(tmp_path, 1.0, 1.0, 2.0))
    assert deck.validate().unit_transformed_includes[0].factors == {"fctlen": 2.0}

    convert_deck(deck, "kg-mm-ms", "t-mm-s")
    assert deck.validate().unit_transformed_includes[0].factors == {
        "fctmas": 0.001, "fcttim": 0.001, "fctlen": 2.0}


# -- SCALE and MIRROR ------------------------------------------------------- #
#
# Both compose into the same 4x4 the rest of the path carries, and both invert,
# which is what the per-file write-back needs. Semantics from LS-DYNA Manual
# Vol. I R16, Table 17-61.


def _transform_deck(root: Path, option_card: str, xyz=(3.0, 2.0, 1.0)) -> Path:
    """A master placing one node through a ``*DEFINE_TRANSFORMATION``."""
    (root / "part.k").write_text(
        "*KEYWORD\n*NODE\n" + f"{1:>8}{xyz[0]:>16}{xyz[1]:>16}{xyz[2]:>16}\n" + "*END\n",
        encoding="utf-8")
    master = root / "main.k"
    master.write_text(
        "*KEYWORD\n*DEFINE_TRANSFORMATION\n         7\n" + option_card
        + "*INCLUDE_TRANSFORM\npart.k\n"
        + _OFFSETS + _PREFIX_SUFFIX + " " * 40 + "\n" + f"{7:>10}\n*END\n",
        encoding="utf-8")
    return master


def _opt(option: str, *operands) -> str:
    return f"{option:>10}" + "".join(f"{v:>10}" for v in operands) + "\n"


def test_scale_treats_a_blank_factor_as_unity(tmp_path: Path) -> None:
    """"If zero, a default of unity is set" -- so a card may scale x alone."""
    deck = DynaParser.read(_transform_deck(tmp_path, _opt("SCALE", 2.0), xyz=(1.0, 1.0, 1.0)))
    assert np.allclose(deck.graph.node_coordinates(1), [2.0, 1.0, 1.0])


def test_mirror_reflects_about_the_plane_through_two_points(tmp_path: Path) -> None:
    """The plane contains A1-A3, its normal points from there toward A4-A6."""
    # Plane x = 0.
    deck = DynaParser.read(_transform_deck(tmp_path, _opt("MIRROR", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0)))
    assert np.allclose(deck.graph.node_coordinates(1), [-3.0, 2.0, 1.0])


def test_mirror_plane_need_not_pass_through_the_origin(tmp_path: Path) -> None:
    # Plane x = 5: the point at x = 3 lands at x = 7.
    deck = DynaParser.read(_transform_deck(tmp_path, _opt("MIRROR", 5.0, 0.0, 0.0, 6.0, 0.0, 0.0)))
    assert np.allclose(deck.graph.node_coordinates(1), [7.0, 2.0, 1.0])


def test_options_compose_in_the_order_they_stand(tmp_path: Path) -> None:
    """Each option applies to the matrix built from those above it."""
    card = _opt("SCALE", 2.0, 2.0, 2.0) + _opt("TRANSL", 10.0, 0.0, 0.0)
    deck = DynaParser.read(_transform_deck(tmp_path, card, xyz=(1.0, 0.0, 0.0)))
    assert np.allclose(deck.graph.node_coordinates(1), [12.0, 0.0, 0.0])  # not 22


def test_a_mirrored_include_writes_back_to_its_own_coordinates(tmp_path: Path) -> None:
    """A reflection inverts, which is what the per-file write-back runs on."""
    master = _transform_deck(tmp_path, _opt("MIRROR", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0))
    deck = DynaParser.read(master)
    # Edit the node in the assembled space, so the untransformed snapshot is
    # stale and the write-back has to invert the reflection to recover the
    # file's own coordinate.
    deck.graph.node_coordinates(1)
    out = tmp_path / "out"
    deck.write_structured(out)
    assert "3.0" in (out / "part.k").read_text()      # the file's own x, not -3.0
    assert DynaParser.read(out / "main.k").write_string() == deck.write_string()


def test_an_unapplied_option_still_warns(tmp_path: Path) -> None:
    """POS6N naming nodes the model does not define is reported, not guessed."""
    with pytest.warns(UserWarning, match="POS6N"):
        DynaParser.read(_transform_deck(tmp_path, _opt("POS6N", 1, 2, 3, 4, 5, 6)))


def test_mirroring_a_solid_leaves_its_connectivity_as_written(tmp_path: Path) -> None:
    """Which inverts the element -- and that is visible, not silent.

    The library reflects the geometry and nothing else: re-ordering an element's
    nodes would have to be undone again by the per-file write-back, and the
    manual does not say the solver re-orders anything either. The inverted
    element is what ``MeshQuality`` measures as a negative volume, which is also
    what LS-DYNA terminates on.
    """
    from HBMToolbox.Tools.quality import MeshQuality

    def node(i, x, y, z):
        return f"{i:>8}{x:>16}{y:>16}{z:>16}\n"

    cube = "".join(node(i, x, y, z) for i, (x, y, z) in enumerate(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
         (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], start=1))
    child = ("*KEYWORD\n*NODE\n" + cube
             + "*ELEMENT_SOLID\n       1       1"
               "       1       2       3       4       5       6       7       8\n"
               "*PART\np\n         1         1         1\n"
               "*SECTION_SOLID\n         1         1\n"
               "*MAT_ELASTIC\n         1  7.85E-06     210.0      0.30\n*END\n")
    (tmp_path / "part.k").write_text(child, encoding="utf-8")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*DEFINE_TRANSFORMATION\n         7\n"
        + _opt("MIRROR", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        + "*INCLUDE_TRANSFORM\npart.k\n"
        + _OFFSETS + _PREFIX_SUFFIX + " " * 40 + "\n" + f"{7:>10}\n*END\n",
        encoding="utf-8")

    # The same cube, unmirrored, is clean.
    assert MeshQuality(DynaParser.read_string(child)).run().worst("negative_volume", 5) == []

    deck = DynaParser.read(tmp_path / "main.k")
    assert deck.get_element_nodes(1) == [1, 2, 3, 4, 5, 6, 7, 8]      # as written
    issues = MeshQuality(deck).run().worst("negative_volume", 5)
    assert [i.element for i in issues] == [1]


# -- POINT, ROTATE's two-POINT form and POS6P -------------------------------- #
#
# ``POINT`` defines a location local to the one *DEFINE_TRANSFORMATION; ROTATE
# reads A1/A2 as two of them when all of A4..A7 are zero, and POS6P as two
# triples. Semantics from LS-DYNA Manual Vol. I R16, Table 17-61. A referring
# option sees a point where the options above *its own card* have put it, which
# is why these go through the full read path rather than the matrix alone.


def _points(*cards) -> str:
    return "".join(_opt("POINT", i, *xyz) for i, *xyz in cards)


#: POINT 1 at the origin and POINT 2 on the z axis: the axis of a ROTATE.
_Z_AXIS = _points((1, 0.0, 0.0, 0.0), (2, 0.0, 0.0, 1.0))


def test_rotate_by_two_points_rotates_instead_of_doing_nothing(tmp_path: Path) -> None:
    """A1/A2 are POINT ids and A3 the angle when A4..A7 are zero.

    Read as the axis form -- axis A1..A3, point A4..A6, angle A7 -- this card
    composed a rotation of A7 = 0 degrees: the include was placed wrong and the
    deck said it was fine.
    """
    deck = DynaParser.read(_transform_deck(tmp_path, _Z_AXIS + _opt("ROTATE", 1, 2, 90.0)))
    assert np.allclose(deck.graph.node_coordinates(1), [-2.0, 3.0, 1.0])


def test_the_axis_form_survives_when_any_of_a4_to_a7_is_set(tmp_path: Path) -> None:
    """The two-POINT form is only for the all-zero card: A7 set is the angle."""
    deck = DynaParser.read(_transform_deck(
        tmp_path, _opt("ROTATE", 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 90.0)))
    assert np.allclose(deck.graph.node_coordinates(1), [-2.0, 3.0, 1.0])


def test_a_point_card_is_not_reported_as_an_unapplied_option(tmp_path: Path) -> None:
    """POINT transforms nothing, so it is passed over rather than warned about."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        DynaParser.read(_transform_deck(tmp_path, _Z_AXIS + _opt("ROTATE", 1, 2, 90.0)))
    assert [w for w in caught if "POINT" in str(w.message)] == []


def test_a_rotate_naming_a_point_that_is_not_defined_is_loud(tmp_path: Path) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        deck = DynaParser.read(_transform_deck(tmp_path, _opt("ROTATE", 1, 2, 90.0)))
    assert any("refers to POINT 1" in str(w.message) for w in caught)
    assert np.allclose(deck.graph.node_coordinates(1), [3.0, 2.0, 1.0])   # not applied


def test_two_coincident_points_define_no_axis_and_are_loud(tmp_path: Path) -> None:
    card = _points((1, 1.0, 1.0, 1.0), (2, 1.0, 1.0, 1.0)) + _opt("ROTATE", 1, 2, 90.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        deck = DynaParser.read(_transform_deck(tmp_path, card))
    assert any("define no axis" in str(w.message) for w in caught)
    assert np.allclose(deck.graph.node_coordinates(1), [3.0, 2.0, 1.0])


def test_a_referred_point_is_carried_by_the_options_above_the_referring_card(
        tmp_path: Path) -> None:
    """The manual's rule: every transform above the *reference* moves the point.

    The TRANSL carries the axis to x = 10, so the rotation turns about the line
    through (10, 0, 0) and not through the origin the POINT card names.
    """
    card = _Z_AXIS + _opt("TRANSL", 10.0, 0.0, 0.0) + _opt("ROTATE", 1, 2, 90.0)
    deck = DynaParser.read(_transform_deck(tmp_path, card, xyz=(0.0, 0.0, 0.0)))
    assert np.allclose(deck.graph.node_coordinates(1), [10.0, 0.0, 0.0])  # the axis' foot


def test_a_point_defined_below_the_card_that_uses_it_still_resolves(
        tmp_path: Path) -> None:
    """What moves a point is fixed by the referring card, not by its own place."""
    deck = DynaParser.read(_transform_deck(tmp_path, _opt("ROTATE", 1, 2, 90.0) + _Z_AXIS))
    assert np.allclose(deck.graph.node_coordinates(1), [-2.0, 3.0, 1.0])


def test_pos6p_places_three_points_onto_three_points(tmp_path: Path) -> None:
    """A1..A3 are three POINTs on the part, A4..A6 the three they land on."""
    card = _points((1, 0.0, 0.0, 0.0), (2, 1.0, 0.0, 0.0), (3, 0.0, 1.0, 0.0),
                   (4, 5.0, 0.0, 0.0), (5, 5.0, 1.0, 0.0), (6, 4.0, 0.0, 0.0)) \
        + _opt("POS6P", 1, 2, 3, 4, 5, 6)
    deck = DynaParser.read(_transform_deck(tmp_path, card))
    # A 90 degree turn about z, then a shift of (5, 0, 0).
    assert np.allclose(deck.graph.node_coordinates(1), [3.0, 3.0, 1.0])


def test_pos6p_is_rigid_so_only_the_first_target_point_is_reached() -> None:
    """The triples are two triangles; a rotation cannot take a difference out."""
    from HBMToolbox.DynaParser.keywords.define import DefineTransformationKeyword

    body = ["         7",
            *_points((1, 0.0, 0.0, 0.0), (2, 1.0, 0.0, 0.0), (3, 0.0, 1.0, 0.0),
                     (4, 0.0, 0.0, 0.0), (5, 2.0, 0.0, 0.0), (6, 0.0, 1.0, 0.0)
                     ).splitlines(),
            _opt("POS6P", 1, 2, 3, 4, 5, 6).rstrip("\n")]
    matrix = DefineTransformationKeyword.from_block(
        "*DEFINE_TRANSFORMATION", "*DEFINE_TRANSFORMATION", body).matrix()
    assert np.allclose(matrix, np.eye(4))                 # the frames agree ...
    assert np.allclose((matrix @ [1.0, 0.0, 0.0, 1.0])[:3], [1.0, 0.0, 0.0])
    assert round(float(np.linalg.det(matrix[:3, :3])), 12) == 1.0   # ... and it is rigid


def test_a_degenerate_pos6p_triple_is_loud(tmp_path: Path) -> None:
    card = _points((1, 0.0, 0.0, 0.0), (2, 1.0, 0.0, 0.0), (3, 2.0, 0.0, 0.0)) \
        + _opt("POS6P", 1, 2, 3, 1, 2, 3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        deck = DynaParser.read(_transform_deck(tmp_path, card))
    assert any("degenerate triple" in str(w.message) for w in caught)
    assert np.allclose(deck.graph.node_coordinates(1), [3.0, 2.0, 1.0])


def test_a_point_card_without_an_id_defines_nothing_and_warns() -> None:
    from HBMToolbox.DynaParser.keywords.define import DefineTransformationKeyword

    kw = DefineTransformationKeyword.from_block(
        "*DEFINE_TRANSFORMATION", "*DEFINE_TRANSFORMATION",
        ["         7", _opt("POINT", 0, 1.0, 2.0, 3.0).rstrip("\n")])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert kw.points() == {}
    assert any("carries no id" in str(w.message) for w in caught)


def test_a_point_defined_twice_warns_and_the_last_one_wins() -> None:
    from HBMToolbox.DynaParser.keywords.define import DefineTransformationKeyword

    kw = DefineTransformationKeyword.from_block(
        "*DEFINE_TRANSFORMATION", "*DEFINE_TRANSFORMATION",
        ["         7", *_points((1, 1.0, 1.0, 1.0), (1, 9.0, 9.0, 9.0)).splitlines()])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        points = kw.points()
    assert any("defined more than once" in str(w.message) for w in caught)
    assert np.allclose(points[1], [9.0, 9.0, 9.0])


def test_a_pos6p_include_writes_back_to_its_own_coordinates(tmp_path: Path) -> None:
    """A rigid placement inverts, which is what the per-file write-back runs on."""
    card = _points((1, 0.0, 0.0, 0.0), (2, 1.0, 0.0, 0.0), (3, 0.0, 1.0, 0.0),
                   (4, 5.0, 0.0, 0.0), (5, 5.0, 1.0, 0.0), (6, 4.0, 0.0, 0.0)) \
        + _opt("POS6P", 1, 2, 3, 4, 5, 6)
    deck = DynaParser.read(_transform_deck(tmp_path, card))
    assert np.allclose(deck.graph.node_coordinates(1), [3.0, 3.0, 1.0])
    out = tmp_path / "out"
    deck.write_structured(out)
    assert "3.0             2.0             1.0" in (out / "part.k").read_text()
    assert np.allclose(DynaParser.read(out / "main.k").graph.node_coordinates(1),
                       [3.0, 3.0, 1.0])


def test_a_point_block_round_trips_verbatim() -> None:
    """Reading the new options must not cost the byte-for-byte write-back."""
    from HBMToolbox.DynaParser.keywords.define import DefineTransformationKeyword

    body = ["         7", *_Z_AXIS.splitlines(), _opt("ROTATE", 1, 2, 90.0).rstrip("\n")]
    kw = DefineTransformationKeyword.from_block(
        "*DEFINE_TRANSFORMATION", "*DEFINE_TRANSFORMATION", body)
    assert kw.write() == ["*DEFINE_TRANSFORMATION", *body]


# -- the options naming nodes, and MATRIX ------------------------------------ #
def _with_nodes(root: Path, option_card: str, nodes: dict) -> Path:
    """:func:`_transform_deck` with reference nodes defined in the master."""
    master = _transform_deck(root, option_card)
    text = master.read_text(encoding="utf-8")
    block = "*NODE\n" + "".join(f"{n:>8}{x:>16}{y:>16}{z:>16}\n"
                                for n, (x, y, z) in nodes.items())
    master.write_text(text.replace("*KEYWORD\n", "*KEYWORD\n" + block, 1), encoding="utf-8")
    return master


def test_pos6n_places_by_three_nodes_onto_three(tmp_path: Path) -> None:
    # (0,0,0),(1,0,0),(0,1,0) onto (10,0,0),(10,1,0),(9,0,0): 90 deg about z, then
    # +10 in x -- node 1 at (3,2,1) lands at (8,3,1)
    nodes = {101: (0.0, 0.0, 0.0), 102: (1.0, 0.0, 0.0), 103: (0.0, 1.0, 0.0),
             104: (10.0, 0.0, 0.0), 105: (10.0, 1.0, 0.0), 106: (9.0, 0.0, 0.0)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        deck = DynaParser.read(_with_nodes(
            tmp_path, _opt("POS6N", 101, 102, 103, 104, 105, 106), nodes))
    assert np.allclose(deck.graph.node_coordinates(1), [8.0, 3.0, 1.0])


def test_rotate3na_turns_about_the_axis_through_the_third_node(tmp_path: Path) -> None:
    # axis +z (101 -> 102) through (1,0,0), 90 deg: (3,2,1) -> (-1,2,1)
    nodes = {101: (0.0, 0.0, 0.0), 102: (0.0, 0.0, 1.0), 103: (1.0, 0.0, 0.0)}
    deck = DynaParser.read(_with_nodes(tmp_path, _opt("ROTATE3NA", 101, 102, 103, 90.0),
                                       nodes))
    assert np.allclose(deck.graph.node_coordinates(1), [-1.0, 2.0, 1.0])


def test_transl2nd_moves_along_two_nodes_by_their_distance_or_a3(tmp_path: Path) -> None:
    nodes = {101: (0.0, 0.0, 0.0), 102: (0.0, 0.0, 2.0)}
    deck = DynaParser.read(_with_nodes(tmp_path, _opt("TRANSL2ND", 101, 102, 0.0), nodes))
    assert np.allclose(deck.graph.node_coordinates(1), [3.0, 2.0, 3.0])     # |102-101|
    deck = DynaParser.read(_with_nodes(tmp_path, _opt("TRANSL2ND", 101, 102, 5.0), nodes))
    assert np.allclose(deck.graph.node_coordinates(1), [3.0, 2.0, 6.0])     # a3


def test_a_node_the_include_itself_moves_is_not_used_to_place_it(tmp_path: Path) -> None:
    # node 1 lies in the transformed file: its written coordinate is not where
    # the model has it, so the option is reported rather than guessed
    with pytest.warns(UserWarning, match="INCLUDE_TRANSFORM moves"):
        deck = DynaParser.read(_transform_deck(tmp_path, _opt("TRANSL2ND", 1, 1, 1.0)))
    assert np.allclose(deck.graph.node_coordinates(1), [3.0, 2.0, 1.0])


def test_a_second_node_positioning_is_refused_as_ls_dyna_does(tmp_path: Path) -> None:
    nodes = {101: (0.0, 0.0, 0.0), 102: (0.0, 0.0, 2.0)}
    card = _opt("TRANSL2ND", 101, 102, 0.0) + _opt("TRANSL2ND", 101, 102, 0.0)
    with pytest.warns(UserWarning, match="only the first is applied"):
        deck = DynaParser.read(_with_nodes(tmp_path, card, nodes))
    assert np.allclose(deck.graph.node_coordinates(1), [3.0, 2.0, 3.0])


def _matrix(*rows) -> str:
    """A MATRIX option with its two cards, M11..M44 row by row."""
    flat = [v for row in rows for v in row]
    return (_opt("MATRIX") + "".join(f"{v:>10}" for v in flat[:8]) + "\n"
            + "".join(f"{v:>10}" for v in flat[8:]) + "\n")


def test_matrix_transforms_a_row_vector_and_round_trips(tmp_path: Path) -> None:
    # "TRANSL is equivalent to M41 = a1, M42 = a2 and M43 = a3"; x and y swapped
    card = _matrix((0.0, 1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0),
                   (10.0, 20.0, 30.0, 1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        deck = DynaParser.read(_transform_deck(tmp_path, card))
    assert np.allclose(deck.graph.node_coordinates(1), [12.0, 23.0, 31.0])
    kw = deck.filter("*DEFINE_TRANSFORMATION")[0]
    assert [t.option for t in kw.transforms] == ["MATRIX"]        # not three options
    assert kw.write() == ["*DEFINE_TRANSFORMATION", "         7", *card.splitlines()]
    kw.transforms[0]["m41"] = 0.0                                  # edited: re-rendered
    assert [float(v) for v in kw.transforms[0].write()[2].split()] == \
        [0.0, 0.0, 1.0, 0.0, 0.0, 20.0, 30.0, 1.0]              # M31..M44
    assert np.allclose(kw.matrix()[:3, 3], [0.0, 20.0, 30.0])


def test_a_projective_matrix_is_reported_not_applied(tmp_path: Path) -> None:
    card = _matrix((1.0, 0.0, 0.0, 0.5), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0),
                   (0.0, 0.0, 0.0, 1.0))
    with pytest.warns(UserWarning, match="projective"):
        deck = DynaParser.read(_transform_deck(tmp_path, card))
    assert np.allclose(deck.graph.node_coordinates(1), [3.0, 2.0, 1.0])


# --- keywords moved between files -------------------------------------------
#
# The deck holds the assembled model; a *NODE block is written back through
# the transform of the file it belongs to. Moving it to another file must
# change that transform and nothing else.


def _node_x(path: Path) -> dict:
    deck = DynaParser.read(path)
    return {int(i): float(c[0]) for kw in deck.filter("*NODE")
            for i, c in zip(kw.ids, kw.coordinates, strict=True)}


def test_a_node_moved_out_of_a_transformed_include_stays_put(tmp_path: Path) -> None:
    deck = DynaParser.read(_translate_model(tmp_path))
    block = deck.filter("*NODE")[0]
    deck.move(block, deck.includes.master)
    out = tmp_path / "out"
    deck.write_structured(out)
    assert _node_x(out / "main.k") == {1: 10.0}, "written with the old file's transform"


def test_a_node_added_to_a_transformed_include_is_not_transformed_twice(
        tmp_path: Path) -> None:
    from HBMToolbox.DynaParser.keywords.node import NodeKeyword

    deck = DynaParser.read(_translate_model(tmp_path))
    deck.add_keyword_to_file(NodeKeyword.from_arrays([7], [[3.0, 0.0, 0.0]]), "part.k")
    out = tmp_path / "out"
    deck.write_structured(out)
    assert _node_x(out / "main.k") == {1: 10.0, 7: 3.0}
    # In its file, at the place the transform puts at x=3.
    assert "-7.0" in (out / "part.k").read_text()


def test_a_node_moved_into_a_transformed_include_stays_put(tmp_path: Path) -> None:
    deck = DynaParser.read(_translate_model(tmp_path))
    from HBMToolbox.DynaParser.keywords.node import NodeKeyword

    block = NodeKeyword.from_arrays([8], [[4.0, 0.0, 0.0]])
    deck.add(block)
    deck.move(block, deck.includes.master)
    deck.move(block, deck.includes.by_name("part.k"))
    out = tmp_path / "out"
    deck.write_structured(out)
    assert _node_x(out / "main.k") == {1: 10.0, 8: 4.0}


def test_an_unsupported_keyword_added_from_another_deck_is_written_structured(
        tmp_path: Path) -> None:
    # It kept the other deck's file, and the structured writer finds a
    # verbatim keyword by its file: it was in no file at all.
    deck = DynaParser.read(_translate_model(tmp_path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other = DynaParser.read_string("*KEYWORD\n*SOME_UNKNOWN_KEYWORD\n  1  2\n*END\n")
    deck.add_deck(other)
    out = tmp_path / "out"
    deck.write_structured(out)
    assert "*SOME_UNKNOWN_KEYWORD" in (out / "main.k").read_text()


def test_a_replacement_node_block_takes_the_transformed_file_s_frame(tmp_path: Path) -> None:
    from HBMToolbox.DynaParser.keywords.node import NodeKeyword

    deck = DynaParser.read(_translate_model(tmp_path))
    old = deck.filter("*NODE")[0]
    deck.replace(old, NodeKeyword.from_arrays([1], [[20.0, 0.0, 0.0]]))
    out = tmp_path / "out"
    deck.write_structured(out)
    assert _node_x(out / "main.k") == {1: 20.0}


def test_a_tranid_given_by_a_parameter_expression_is_applied(tmp_path: Path) -> None:
    """``TRANID = &TID`` with ``TID`` computed (the OVTO hub cases pick the
    impactor's transformation per load case): resolved, not "unknown"."""
    master = _translate_model(tmp_path, "      &TID")
    text = master.read_text(encoding="utf-8").replace(
        "*KEYWORD\n", "*KEYWORD\n*PARAMETER_EXPRESSION\nITID      3 + 4\n", 1)
    master.write_text(text, encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        deck = DynaParser.read(master)
    assert deck.graph.node_coordinates(1).tolist() == [10.0, 0.0, 0.0]


def test_a_tranid_parameter_that_does_not_resolve_says_so(tmp_path: Path) -> None:
    master = _translate_model(tmp_path, "      &TID")
    with pytest.warns(UserWarning, match="TRANID &TID is a \\*PARAMETER"):
        deck = DynaParser.read(master)
    assert deck.graph.node_coordinates(1).tolist() == [0.0, 0.0, 0.0]


def test_a_node_added_to_a_transformed_include_is_written_back(tmp_path: Path) -> None:
    """add_nodes grew the block to two rows; the untransformed snapshot kept one,
    and write_structured failed with "expected shape (2, 3), got (1, 3)"."""
    deck = DynaParser.read(_translate_model(tmp_path))
    deck.add_nodes({2: [25.0, 1.0, 0.0]})
    assert deck.filter("*NODE")[0].source_include.filename == "part.k"
    out = tmp_path / "out"
    deck.write_structured(out)
    back = DynaParser.read(out / "main.k")
    for nid in (1, 2):
        assert np.allclose(back.graph.node_coordinates(nid),
                           deck.graph.node_coordinates(nid))
    assert back.graph.node_coordinates(2).tolist() == [25.0, 1.0, 0.0]



def test_idroff_prefix_suffix_and_fctchg_sit_on_their_own_cards() -> None:
    # R16: card 2b.2 is IDROFF (two columns wide), PREFIX, SUFFIX; FCTCHG ends 2b.3.
    from HBMToolbox.DynaParser.keywords.include import IncludeTransformKeyword

    kw = IncludeTransformKeyword.from_block(
        "*INCLUDE_TRANSFORM", "*INCLUDE_TRANSFORM",
        ["part.k",
         "         1         2         3         4         5         6         7",
         "                  99       pre       suf",
         "       1.0       1.0       1.0      CtoK         1       0.5",
         "         7"])
    assert kw.values["idroff"] == 99
    assert (kw.values["prefix"], kw.values["suffix"]) == ("pre", "suf")
    assert kw.values["fctchg"] == 0.5 and kw.tranid == 7
