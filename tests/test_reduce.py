"""Deck.reduce -- bidirectional extraction of a self-contained sub-model."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model.reduce import ModelReducer, parameter_names_used

# A small but complete model: two rib parts (3 cortical / 5 trabecular) and an
# unrelated part 9, with sets / a contact / damping / a cross section /
# coordinate system pointing at them.
_MODEL = (
    "*KEYWORD\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*SECTION_SOLID\n        13         1\n"
    "*HOURGLASS\n         1         6\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*PART\nrib cortical\n         3        12         7         0         1\n"
    "*PART\nrib trabecular\n         5        13         7\n"
    "*PART\nother\n         9        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "       5             2.0             0.0             0.0\n"
    "*ELEMENT_SHELL\n"
    "      10       3       1       2       3       4\n"
    "      20       3       2       5       3       4\n"
    "*ELEMENT_SOLID\n"
    "     100       5       1       2       3       4       1       2       3       4\n"
    "*ELEMENT_SHELL\n     200       9       1       2       3       4\n"
    "*SET_PART_LIST\n       100\n         3         5         9\n"
    "*SET_SHELL_LIST\n       200\n        10        20\n"
    "*SET_NODE_LIST\n       300\n         1         2\n"
    "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         3         0         3         0\n"
    "*DAMPING_PART_STIFFNESS\n         3       0.1\n"
    "*DATABASE_CROSS_SECTION_SET\n       300         0         0       200\n"
    "*DEFINE_COORDINATE_NODES\n         1         1         2         3\n"
    "*END\n"
)


def _deck():
    return DynaParser.read_string(_MODEL)


def test_reduce_part_seed_downstream() -> None:
    reduced = _deck().reduce(parts=[3, 5])

    # Only the selected parts and the properties they reference.
    assert sorted(p["pid"] for p in reduced.parts) == [3, 5]
    assert reduced.material(7) is not None
    assert reduced.section(12) is not None and reduced.section(13) is not None
    assert reduced.hourglass(1) is not None

    # Part 9's shell 200 is gone; everything else stays.
    out_eids = sorted(int(e) for kw in reduced.keywords
                      if hasattr(kw, "connectivity") and kw.name.startswith("*ELEMENT")
                      for e in kw.ids)
    assert out_eids == [10, 20, 100]
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


def test_reduce_part_seed_upstream() -> None:
    reduced = _deck().reduce(parts=[3, 5])

    # Sets are trimmed to the kept members; here every member but part 9 stays.
    assert reduced.filter("*SET_PART_LIST")[0].ids.tolist() == [3, 5]
    assert reduced.filter("*SET_SHELL_LIST")[0].ids.tolist() == [10, 20]
    assert reduced.filter("*SET_NODE_LIST")[0].ids.tolist() == [1, 2]

    # The contact (slave = part 3), damping, cross section and coordinate system
    # all resolve, so they come along.
    assert len(reduced.filter("*CONTACT")) == 1
    assert len(reduced.filter("*DAMPING_PART_STIFFNESS")) == 1
    assert len(reduced.filter("*DATABASE_CROSS_SECTION")) == 1
    assert len(reduced.filter("*DEFINE_COORDINATE_NODES")) == 1


def test_reduce_part_set_seed_expands_to_parts() -> None:
    # Seeding by the part set 100 keeps all three of its parts.
    reduced = _deck().reduce(part_sets=[100])
    assert sorted(p["pid"] for p in reduced.parts) == [3, 5, 9]
    assert reduced.filter("*SET_PART_LIST")[0].ids.tolist() == [3, 5, 9]


def test_reduce_element_seed_keeps_part_def_not_siblings() -> None:
    # Seed only shell element 10 (part 3 also owns 20). The part *definition* is
    # kept for validity, but its sibling element 20 is not, and part 3 is only
    # *partially* kept -> the part-level referrers are gated out.
    reduced = _deck().reduce(elements=[10])

    out_eids = sorted(int(e) for kw in reduced.keywords
                      if kw.name.startswith("*ELEMENT") for e in kw.ids)
    assert out_eids == [10]
    assert sorted(p["pid"] for p in reduced.parts) == [3]   # definition kept
    assert reduced.material(7) is not None

    # Part 3 is not wholly kept, so part-bound referrers do not come in.
    assert reduced.filter("*CONTACT") == []
    assert reduced.filter("*DAMPING_PART_STIFFNESS") == []
    # The part set is trimmed to whole parts only -> empty -> dropped.
    assert reduced.filter("*SET_PART_LIST") == []
    # The shell set still groups the kept element; node set + coord system stay.
    assert reduced.filter("*SET_SHELL_LIST")[0].ids.tolist() == [10]
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


def test_reduce_element_seed_whole_part_admits_referrers() -> None:
    # Seeding *both* of part 3's elements makes it wholly kept, so the part-level
    # contact / damping are admitted again.
    reduced = _deck().reduce(elements=[10, 20])
    assert sorted(p["pid"] for p in reduced.parts) == [3]
    assert len(reduced.filter("*CONTACT")) == 1
    assert len(reduced.filter("*DAMPING_PART_STIFFNESS")) == 1


def test_reduce_element_set_seed() -> None:
    # Seeding by shell set 200 (elements 10, 20, both part 3's) -> whole part 3.
    reduced = _deck().reduce(element_sets=[200])
    assert sorted(int(e) for kw in reduced.keywords
                  if kw.name.startswith("*ELEMENT") for e in kw.ids) == [10, 20]
    assert sorted(p["pid"] for p in reduced.parts) == [3]


def test_reduce_typed_shell_seed_keeps_part_whole_but_trims_elements() -> None:
    # Seed shell 10 as a *typed* seed. Unlike elements=[10], part 3 comes in
    # whole -- its contact / damping / part set are admitted -- while its sibling
    # shell 20 (and the nodes only 20 uses) are trimmed away.
    reduced = _deck().reduce(shells=[10])

    out_eids = sorted(int(e) for kw in reduced.keywords
                      if kw.name.startswith("*ELEMENT") for e in kw.ids)
    assert out_eids == [10]                                   # sibling 20 gone
    assert sorted(p["pid"] for p in reduced.parts) == [3]

    # Part 3 is whole *by request*, so its part-level referrers come along.
    assert len(reduced.filter("*CONTACT")) == 1
    assert len(reduced.filter("*DAMPING_PART_STIFFNESS")) == 1
    assert reduced.filter("*SET_PART_LIST")[0].ids.tolist() == [3]
    # The shell set is trimmed to the surviving element, not left dangling at 20.
    assert reduced.filter("*SET_SHELL_LIST")[0].ids.tolist() == [10]
    # Node 5 was used only by the trimmed shell 20 -> it is dropped too.
    kept_nodes = sorted(int(n) for kw in reduced.keywords
                        if kw.name == "*NODE" for n in kw.ids)
    assert kept_nodes == [1, 2, 3, 4]
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


def test_reduce_typed_solid_seed_resolves_to_its_part() -> None:
    reduced = _deck().reduce(solids=[100])
    assert sorted(p["pid"] for p in reduced.parts) == [5]     # solid 100's part
    assert sorted(int(e) for kw in reduced.keywords
                  if kw.name.startswith("*ELEMENT") for e in kw.ids) == [100]


def test_reduce_typed_seed_combines_with_part_seed() -> None:
    # Part 5 whole (its solid) + shell 10 pulling part 3 in whole-but-trimmed.
    reduced = _deck().reduce(parts=[5], shells=[10])
    assert sorted(p["pid"] for p in reduced.parts) == [3, 5]
    assert sorted(int(e) for kw in reduced.keywords
                  if kw.name.startswith("*ELEMENT") for e in kw.ids) == [10, 100]


def test_reduce_typed_seed_is_family_checked() -> None:
    # 100 is a solid, 10 is a shell -- a typed seed must name the right family.
    with pytest.raises(KeyError):
        _deck().reduce(shells=[100])
    with pytest.raises(KeyError):
        _deck().reduce(solids=[10])


def test_reduce_typed_discrete_seed() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "       3             2.0             0.0             0.0\n"
        "       4             3.0             0.0             0.0\n"
        "*ELEMENT_DISCRETE\n"
        "       1       7       1       2       0             1.0\n"
        "       2       7       3       4       0             1.0\n"
        "*PART\np\n         7        20         0\n"
        "*SECTION_DISCRETE\n        20\n*END\n")
    reduced = deck.reduce(discretes=[1])
    assert sorted(int(e) for kw in reduced.keywords
                  if kw.name.startswith("*ELEMENT") for e in kw.ids) == [1]
    assert sorted(p["pid"] for p in reduced.parts) == [7]
    assert sorted(int(n) for kw in reduced.keywords
                  if kw.name == "*NODE" for n in kw.ids) == [1, 2]   # 3,4 dropped


def test_reduce_requires_a_seed() -> None:
    with pytest.raises(ValueError):
        _deck().reduce()


def test_reduce_unknown_part_set_raises() -> None:
    with pytest.raises(KeyError):
        _deck().reduce(part_sets=[999])


# A contact carrying a friction load curve: the curve must be re-descended from
# the admitted contact, or it would dangle.
_CURVE_CONTACT_MODEL = (
    "*KEYWORD\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*PART\np3\n         3        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "*ELEMENT_SHELL\n      10       3       1       2       3       4\n"
    # Card 2 field 1 (FS) holds a negative load-curve id -> friction curve 500.
    "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n"
    "         3         0         3         0\n"
    "      -500       0.0       0.0       0.0       0.0         0       0.0       0.0\n"
    "*DEFINE_CURVE\n       500\n"
    "                 0.0                 0.1\n"
    "                 1.0                 0.2\n"
    "*END\n"
)


def test_reduce_redescends_into_contact_curve() -> None:
    # The contact comes in (slave = whole part 3); its friction curve 500 must be
    # pulled in too (the gap the worklist closes), so nothing dangles.
    reduced = DynaParser.read_string(_CURVE_CONTACT_MODEL).reduce(parts=[3])
    assert len(reduced.filter("*CONTACT")) == 1
    assert [c.lcid for c in reduced.filter("*DEFINE_CURVE")] == [500]


_SENSOR_MODEL = (
    "*KEYWORD\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
    "         7   7.85e-9  210000.0       0.3\n"
    f"{' ' * 20}{500:>10}\n"                          # card 2: LCSS = 500
    "*DEFINE_CURVE_FUNCTION\n       500\n"
    "SENSORD(7,0.0)*2.0\n"                            # references sensor 7
    f"*SENSOR_DEFINE_FORCE\n{7:>10}{'SPC':>10}{1:>10}{'XFORCE':>10}{0:>10}\n"
    f"*SENSOR_DEFINE_FORCE\n{8:>10}{'SPC':>10}{1:>10}{'XFORCE':>10}{0:>10}\n"
    "*PART\nrib\n         3        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "*ELEMENT_SHELL\n      10       3       1       2       3       4\n"
    "*END\n"
)


def test_reduce_pulls_in_sensor_referenced_by_curve_function() -> None:
    # The material's LCSS=500 is a *DEFINE_CURVE_FUNCTION whose text calls
    # SENSORD(7, ...); sensor 7 must come along, sensor 8 (unreferenced) must not.
    reduced = DynaParser.read_string(_SENSOR_MODEL).reduce(parts=[3])
    assert len(reduced.filter("*DEFINE_CURVE_FUNCTION")) == 1
    sensors = reduced.filter("*SENSOR_DEFINE_FORCE")
    assert len(sensors) == 1 and sensors[0].values["sensid"] == 7
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


def test_reduce_preserves_deck_order() -> None:
    reduced = _deck().reduce(parts=[3, 5])
    names = [kw.name for kw in reduced.keywords]
    assert names[0] == "*KEYWORD" and names[-1] == "*END"
    # *SECTION precedes *PART precedes *NODE, as in the source deck.
    assert names.index("*SECTION_SHELL") < names.index("*PART") < names.index("*NODE")


def test_parameter_names_used_scans_curve_function_text() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*DEFINE_CURVE_FUNCTION\n        10\n"
        "&gain*pidctl(LC&HC601301, ...) + &offset\n*END\n"
    )
    fn = deck.filter("*DEFINE_CURVE_FUNCTION")[0]
    assert parameter_names_used(fn) == {"gain", "HC601301", "offset"}


_PARAM_MODEL = (
    "*KEYWORD\n"
    "*PARAMETER\n"
    "Remod     210000.0\n"
    "Rrho      7.85e-9\n"
    "Runused   1.0\n"
    "*PARAMETER_EXPRESSION\n"
    "Re2       emod*2.0\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*HOURGLASS\n         1         6\n"
    "*MAT_ELASTIC\n         7      &rho       &e2       0.3\n"
    "*PART\nrib\n         3        12         7         0         1\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "*ELEMENT_SHELL\n      10       3       1       2       3       1\n"
    "*END\n"
)


def test_reduce_pulls_in_referenced_parameters_transitively() -> None:
    reduced = DynaParser.read_string(_PARAM_MODEL).reduce(parts=[3])
    # The material needs &rho and &e2; e2 expands to emod. 'unused' is dropped.
    assert reduced.parameters.names() == ["e2", "emod", "rho"]
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


def test_model_reducer_directly_over_graph() -> None:
    # The class can be used directly over a graph (Deck.reduce is a thin wrapper).
    deck = _deck()
    reduced = ModelReducer(deck.graph).reduce(parts=[3, 5])
    assert sorted(p["pid"] for p in reduced.parts) == [3, 5]


def test_reduce_does_not_mutate_source() -> None:
    deck = _deck()
    before = deck.write_string()
    deck.reduce(parts=[3])
    assert deck.write_string() == before     # source deck untouched


_SET_TRIM_MODEL = (
    "*KEYWORD\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*PART\np3\n         3        12         7\n"
    "*PART\np9\n         9        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "       5             2.0             0.0             0.0\n"
    "*ELEMENT_SHELL\n"
    "      10       3       1       2       3       4\n"
    "      90       9       2       5       3       4\n"
    "*SET_PART_LIST\n       100\n         3         9\n"      # 9 not selected
    "*SET_SHELL_LIST\n       200\n        10        90\n"     # 90 is part 9's
    "*SET_NODE_LIST\n       300\n         1         5\n"      # 5 only on part 9
    "*SET_NODE_LIST\n       400\n         5\n"                # empty after trim
    "*SET_SEGMENT\n       500\n"
    "         1         2         3         4\n"              # all kept -> stays
    "         2         5         3         4\n"              # node 5 -> dropped
    "*END\n"
)


def test_reduce_trims_sets_to_surviving_members() -> None:
    reduced = DynaParser.read_string(_SET_TRIM_MODEL).reduce(parts=[3])

    assert reduced.filter("*SET_PART_LIST")[0].ids.tolist() == [3]
    assert reduced.filter("*SET_SHELL_LIST")[0].ids.tolist() == [10]
    node_sets = reduced.filter("*SET_NODE_LIST")
    assert len(node_sets) == 1                       # set 400 emptied out -> dropped
    assert node_sets[0].sid == 300 and node_sets[0].ids.tolist() == [1]

    # A segment survives only if all its (nonzero) nodes are kept.
    segs = reduced.filter("*SET_SEGMENT")[0].segments
    assert len(segs) == 1 and segs.column("n2").tolist() == [2]
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


_CONSTRAINED_MODEL = (
    "*KEYWORD\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*PART\np3\n         3        12         7\n"
    "*PART\np5\n         5        12         7\n"
    "*PART\np9\n         9        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "*ELEMENT_SHELL\n"
    "      10       3       1       2       3       4\n"
    "      50       5       1       2       3       4\n"
    "      90       9       1       2       3       4\n"
    # both parts kept -> carried in (generic part-id referrer)
    "*CONSTRAINED_RIGID_BODIES\n         5         3\n"
    # part 9 not kept -> gated out
    "*CONSTRAINED_RIGID_BODIES\n         9         3\n"
    "*END\n"
)


def test_reduce_carries_generic_part_referrers() -> None:
    # *CONSTRAINED_* (and any part-id keyword) bound to whole kept parts is
    # admitted by the generic part-referrer rule; the one naming part 9 is not.
    reduced = DynaParser.read_string(_CONSTRAINED_MODEL).reduce(parts=[3, 5])
    constrained = reduced.filter("*CONSTRAINED_RIGID_BODIES")
    assert len(constrained) == 1
    assert {constrained[0].values["pidl"], constrained[0].values["pidc"]} == {3, 5}
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


_NODE_ADD_MODEL = (
    "*KEYWORD\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*PART\np3\n         3        12         7\n"
    "*PART\np9\n         9        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "       5             2.0             0.0             0.0\n"
    "*ELEMENT_SHELL\n"
    "      10       3       1       2       3       4\n"
    "      90       9       2       5       3       4\n"
    "*SET_NODE_LIST\n       301\n         1         2\n"      # part 3 nodes -> kept
    "*SET_NODE_LIST\n       302\n         5\n"                # part 9 node -> dropped
    "*SET_NODE_ADD\n       400\n       301       302\n"       # gathers 301 + 302
    # A node-set slave contact (SURFATYP=4) on the gathered node set 400.
    "*CONTACT_AUTOMATIC_NODES_TO_SURFACE\n       400         0         4         0\n"
    "*END\n"
)


def test_reduce_resolves_set_node_add_into_contact() -> None:
    # The *SET_NODE_ADD gathers two node sets; one survives the trim. The ADD set
    # is kept (trimmed to the surviving child), and the node-set contact on it
    # (SURFATYP=4) is admitted -- previously neither happened.
    reduced = DynaParser.read_string(_NODE_ADD_MODEL).reduce(parts=[3])

    add = reduced.filter("*SET_NODE_ADD")
    assert len(add) == 1 and add[0].ids.tolist() == [301]   # 302 dropped (empty)
    assert {s.sid for s in reduced.filter("*SET_NODE_LIST")} == {301}
    assert len(reduced.filter("*CONTACT")) == 1
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


_PART_ADD_MODEL = (
    "*KEYWORD\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*PART\np3\n         3        12         7\n"
    "*PART\np5\n         5        12         7\n"
    "*PART\np9\n         9        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "*ELEMENT_SHELL\n"
    "      10       3       1       2       3       4\n"
    "      50       5       1       2       3       4\n"
    "      90       9       1       2       3       4\n"
    "*SET_PART_LIST\n       100\n         3         5\n"      # kept whole -> [3,5]
    "*SET_PART_LIST\n       101\n         9\n"                # part 9 -> dropped
    "*SET_PART_ADD\n       200\n       100       101\n"       # gathers 100 + 101
    "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n       200         0         2         0\n"
    "*END\n"
)


def test_reduce_resolves_set_part_add_into_contact() -> None:
    reduced = DynaParser.read_string(_PART_ADD_MODEL).reduce(parts=[3, 5])

    add = reduced.filter("*SET_PART_ADD")
    assert len(add) == 1 and add[0].ids.tolist() == [100]   # 101 (part 9) dropped
    assert {s.sid for s in reduced.filter("*SET_PART_LIST")} == {100}
    # The contact whose part-set surface is the gathered set 200 is admitted.
    assert len(reduced.filter("*CONTACT")) == 1
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


_GENERAL_MODEL = (
    "*KEYWORD\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*PART\np3\n         3        12         7\n"
    "*PART\np5\n         5        12         7\n"
    "*PART\np9\n         9        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "       5             2.0             0.0             0.0\n"
    "*ELEMENT_SHELL\n"
    "      10       3       1       2       3       4\n"
    "      20       3       2       5       3       4\n"
    "      50       5       1       2       3       4\n"
    "      90       9       1       2       3       4\n"
    f"*SET_SHELL_GENERAL\n{200:>10}\n{'PART':<10}{3:>10}\n"        # all shells of part 3
    f"*SET_PART_GENERAL\n{100:>10}\n{'PART':<10}{3:>10}{5:>10}\n"  # parts 3 + 5
    f"*SET_NODE_GENERAL\n{300:>10}\n{'PART':<10}{3:>10}\n"         # nodes of part 3
    f"*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n{200:>10}{0:>10}{1:>10}{0:>10}\n"
    f"*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n{100:>10}{0:>10}{2:>10}{0:>10}\n"
    "*END\n"
)


def test_reduce_resolves_general_sets_and_their_contacts() -> None:
    reduced = DynaParser.read_string(_GENERAL_MODEL).reduce(parts=[3, 5])

    # The *SET_*_GENERAL stay general (their option cards are kept), and the graph
    # still resolves them to explicit members in the reduced deck.
    assert len(reduced.filter("*SET_SHELL_GENERAL")) == 1
    assert len(reduced.filter("*SET_PART_GENERAL")) == 1
    assert len(reduced.filter("*SET_NODE_GENERAL")) == 1
    g = reduced.graph
    assert g.shell_sets[200].ids.tolist() == [10, 20]      # PART 3
    assert g.node_sets[300].ids.tolist() == [1, 2, 3, 4, 5]
    assert reduced.filter("*SET_PART_GENERAL")[0].options == [("PART", [3, 5])]

    # Both contacts (on the shell-set and the part-set) are admitted.
    assert len(reduced.filter("*CONTACT")) == 2
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


_XSEC_COORD_MODEL = (
    "*KEYWORD\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*PART\np3\n         3        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "*ELEMENT_SHELL\n      10       3       1       2       3       4\n"
    "*SET_SHELL_LIST\n       200\n        10\n"
    "*DEFINE_COORDINATE_SYSTEM\n"
    "        88       0.0       0.0       0.0       1.0       0.0       0.0\n"
    "       0.0       1.0       0.0\n"
    "*DEFINE_COORDINATE_SYSTEM\n"          # cid 99 -- unreferenced, must be dropped
    "        99       0.0       0.0       0.0       1.0       0.0       0.0\n"
    "       0.0       1.0       0.0\n"
    # cross section on shell set 200, measured in local system 88 (ITYPE=2)
    f"*DATABASE_CROSS_SECTION_SET\n{0:>10}{0:>10}{0:>10}{200:>10}{0:>10}{0:>10}{88:>10}{2:>10}\n"
    "*END\n"
)


def test_reduce_pulls_in_cross_section_coordinate_system() -> None:
    reduced = DynaParser.read_string(_XSEC_COORD_MODEL).reduce(parts=[3])
    assert len(reduced.filter("*DATABASE_CROSS_SECTION")) == 1
    # The ITYPE=2 ID names coordinate system 88, which is carried in; the
    # unreferenced system 99 is not.
    coords = reduced.filter("*DEFINE_COORDINATE_SYSTEM")
    assert [c["cid"] for c in coords] == [88]
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


def test_reduce_trims_general_set_options_in_place() -> None:
    # A shell GENERAL over both parts, seeded with only part 3: the PART option is
    # trimmed to part 3 (5 dropped) but the set stays *SET_SHELL_GENERAL.
    model = (
        "*KEYWORD\n"
        "*SECTION_SHELL\n        12         2       1.0\n"
        "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
        "*PART\np3\n         3        12         7\n"
        "*PART\np5\n         5        12         7\n"
        "*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "       3             1.0             1.0             0.0\n"
        "       4             0.0             1.0             0.0\n"
        "*ELEMENT_SHELL\n"
        "      10       3       1       2       3       4\n"
        "      50       5       1       2       3       4\n"
        f"*SET_SHELL_GENERAL\n{200:>10}\n{'PART':<10}{3:>10}{5:>10}\n"
        "*END\n"
    )
    reduced = DynaParser.read_string(model).reduce(parts=[3])
    general = reduced.filter("*SET_SHELL_GENERAL")
    assert reduced.filter("*SET_SHELL_LIST") == []          # not materialised to a list
    assert general[0].options == [("PART", [3])]            # part 5 trimmed out
    assert reduced.graph.shell_sets[200].ids.tolist() == [10]
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


def test_reduce_follows_table_referenced_on_unmodeled_card() -> None:
    # *MAT_SIMPLIFIED_RUBBER's LC/TBID (card 2, kept verbatim) points at a
    # *DEFINE_TABLE; the table and its owned curves must reach the output, an
    # unrelated curve must not.
    blank = " " * 10
    src = "\n".join([
        "*KEYWORD",
        "*SECTION_SHELL", "        12         2       1.0",
        "*MAT_SIMPLIFIED_RUBBER",
        "         8   1.0e-9       0.0       0.0",
        f"{blank}{blank}{blank}{50:>10}",         # card 2: LC/TBID = 50
        "*DEFINE_TABLE", f"{50:>10}", f"{0.0:>20}", f"{1.0:>20}",
        "*DEFINE_CURVE", f"{51:>10}", f"{0.0:>20}{0.0:>20}", f"{1.0:>20}{2.0:>20}",
        "*DEFINE_CURVE", f"{52:>10}", f"{0.0:>20}{0.0:>20}", f"{1.0:>20}{3.0:>20}",
        "*DEFINE_CURVE", f"{99:>10}", f"{0.0:>20}{0.0:>20}", f"{1.0:>20}{9.0:>20}",
        "*PART", "rubber", "         3        12         8",
        "*NODE",
        "       1             0.0             0.0             0.0",
        "       2             1.0             0.0             0.0",
        "       3             1.0             1.0             0.0",
        "       4             0.0             1.0             0.0",
        "*ELEMENT_SHELL", "      10       3       1       2       3       4",
        "*END", "",
    ])
    reduced = DynaParser.read_string(src).reduce(parts=[3])

    assert [t.tbid for t in reduced.filter("*DEFINE_TABLE")] == [50]
    # The table owns curves 51/52 (written with it); unrelated curve 99 is absent.
    assert sorted(reduced.graph.curves) == [50, 51, 52]
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


# --------------------------------------------------------------------------- #
# Admission is read off the id registry, not guessed from field names
# --------------------------------------------------------------------------- #

def test_a_part_set_reference_is_not_taken_for_a_part() -> None:
    """``*PART_MOVE`` with ``IFSET = 1`` names a part *set*.

    The admission used to read any field called ``pid`` as a part id, so a move
    of part set 3 was kept whenever a *part* 3 survived -- two different
    entities that happened to share a number. The flag decides, and the registry
    is where that is written down.
    """
    move = "*PART_MOVE\n       3             0.0             0.0            25.0"
    by_part = DynaParser.read_string(
        _MODEL.replace("*END\n", move + "\n*END\n")).reduce(parts=[3])
    by_set = DynaParser.read_string(
        _MODEL.replace("*END\n", move + "               1\n*END\n")).reduce(parts=[3])
    assert [kw.name for kw in by_part.keywords].count("*PART_MOVE") == 1
    assert "*PART_MOVE" not in [kw.name for kw in by_set.keywords]


def test_a_resource_reference_does_not_decide_whether_a_referrer_survives() -> None:
    """A curve is dragged along by a survivor, it does not gate one.

    The registry knows every reference a keyword holds, entities and resources
    alike; only the entity kinds may block admission. A ``*DEFINE_FRICTION``
    orientation card bound to a kept part must survive whether or not its curves
    were kept -- and the curves then come along downstream.
    """
    orientation = ("*DEFINE_FRICTION_ORIENTATION\n"
                   "         3        15        16       1.0       0.0       0.0")
    curves = ("*DEFINE_CURVE\n        15\n"
              "                 0.0                 0.3\n"
              "*DEFINE_CURVE\n        16\n"
              "                 0.1                 0.3")
    reduced = DynaParser.read_string(
        _MODEL.replace("*END\n", orientation + "\n" + curves + "\n*END\n")
    ).reduce(parts=[3])
    kept = [kw.name for kw in reduced.keywords]
    assert "*DEFINE_FRICTION_ORIENTATION" in kept
    assert kept.count("*DEFINE_CURVE") == 2          # pulled in downstream


# --------------------------------------------------------------------------- #
# A membership -- a bulk table's column, a list of cards, a flat id list or a
# list of record tuples -- is trimmed to its surviving rows, not admitted or
# rejected as a whole (TODO.md item 1).
# --------------------------------------------------------------------------- #

_VELOCITY_MODEL = (
    "*KEYWORD\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*PART\np3\n         3        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "       5             2.0             0.0             0.0\n"   # not used by any element
    "*ELEMENT_SHELL\n      10       3       1       2       3       4\n"
    "*INITIAL_VELOCITY_NODE\n"
    "         1       1.0       0.0       0.0\n"
    "         2       2.0       0.0       0.0\n"
    "         5       5.0       0.0       0.0\n"
    "*END\n"
)


def test_reduce_trims_a_bulk_table_membership_to_surviving_nodes() -> None:
    """``*INITIAL_VELOCITY_NODE`` is a table, one independent row per node.

    Before the fix the whole block was dropped the moment any one of its rows
    named a node the reduction did not keep -- here node 5, on the model's own
    initial pass. A ``ColumnRef`` membership is trimmed to its surviving rows
    (:func:`~HBMToolbox.DynaParser.model.reduce._trim_membership`) instead.
    """
    reduced = DynaParser.read_string(_VELOCITY_MODEL).reduce(parts=[3])
    kw = reduced.filter("*INITIAL_VELOCITY_NODE")
    assert len(kw) == 1
    assert kw[0].rows.column("nid").tolist() == [1, 2]        # node 5 dropped
    assert kw[0].rows.column("vx").tolist() == [1.0, 2.0]
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


def test_reduce_drops_a_bulk_table_membership_with_no_surviving_rows() -> None:
    # Part 9's element uses nodes 6-9, none of which the velocity block names
    # (1, 2, 5) -- every row fails admission, so the block is gone, not an
    # empty *INITIAL_VELOCITY_NODE with nothing under it.
    src = _VELOCITY_MODEL.replace(
        "*PART\np3\n         3        12         7\n",
        "*PART\np3\n         3        12         7\n"
        "*PART\np9\n         9        12         7\n"
    ).replace(
        "       5             2.0             0.0             0.0\n",
        "       5             2.0             0.0             0.0\n"
        "       6             0.0             0.0             1.0\n"
        "       7             1.0             0.0             1.0\n"
        "       8             1.0             1.0             1.0\n"
        "       9             0.0             1.0             1.0\n"
    ).replace(
        "*ELEMENT_SHELL\n      10       3       1       2       3       4\n",
        "*ELEMENT_SHELL\n"
        "      10       3       1       2       3       4\n"
        "      90       9       6       7       8       9\n",
    )
    reduced = DynaParser.read_string(src).reduce(parts=[9])
    assert reduced.filter("*INITIAL_VELOCITY_NODE") == []


_FRICTION_MODEL = _MODEL.replace(
    "*END\n",
    "*DEFINE_FRICTION\n         1       0.2       0.1       0.0       0.0         0\n"
    "         3         5       0.3       0.2       0.0       0.0      PART      PART\n"
    "         3         9       0.3       0.2       0.0       0.0      PART      PART\n"
    "*END\n",
)


def test_reduce_trims_a_pair_list_membership_to_surviving_parts() -> None:
    """``*DEFINE_FRICTION``'s pairs are a list of cards, one binding per row.

    Reducing to parts 3 and 5 keeps the (3, 5) pair -- both its parts survive
    -- and drops the (3, 9) one, whose part 9 does not; the keyword itself
    stays, trimmed, rather than disappearing because *one* of its rows failed.
    """
    reduced = DynaParser.read_string(_FRICTION_MODEL).reduce(parts=[3, 5])
    friction = reduced.filter("*DEFINE_FRICTION")
    assert len(friction) == 1
    assert [(p["pidi"], p["pidj"]) for p in friction[0].pairs] == [(3, 5)]
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


def test_reduce_drops_a_pair_list_membership_with_no_surviving_rows() -> None:
    # Only part 3 survives; every pair names a second part (5 or 9) that does
    # not, so every row fails admission and the keyword is dropped whole.
    reduced = DynaParser.read_string(_FRICTION_MODEL).reduce(parts=[3])
    assert reduced.filter("*DEFINE_FRICTION") == []


def test_reduce_does_not_trim_a_keyword_whose_row_count_is_a_declared_value() -> None:
    """A ``LayoutKeyword`` (``*INTEGRATION_SHELL``) is never row-trimmed.

    Its point count (``NIP`` on card 1) is not derived from how many point
    cards follow the way a table's row count or a pair list's D2R/R2D is --
    ``write()`` emits ``NIP`` as read, so dropping a point card without also
    correcting it would write a rule that lies about how many points it has.
    Trimming is refused for exactly this reason (see the module docstring);
    the keyword is still admitted or rejected as a whole, so with a foreign
    part on one of its cards it is rejected -- unchanged from before this fix,
    and worth pinning down so a future generalisation does not relax it by
    accident.
    """
    rule = ("*INTEGRATION_SHELL\n"
            "         7         2\n"
            "      -0.5       0.5         3\n"
            "       0.5       0.5         9\n")
    reduced = DynaParser.read_string(
        _MODEL.replace("*END\n", rule + "*END\n")).reduce(parts=[3, 5])
    assert reduced.filter("*INTEGRATION_SHELL") == []


_HISTORY_MODEL = (
    "*KEYWORD\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*PART\np3\n         3        12         7\n"
    "*PART\np9\n         9        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "       5             2.0             0.0             0.0\n"   # only element 90 uses it
    "*ELEMENT_SHELL\n"
    "      10       3       1       2       3       4\n"
    "      90       9       2       5       3       4\n"
    "*DATABASE_HISTORY_NODE\n         1         2         5\n"
    "*END\n"
)


def test_reduce_trims_a_flat_id_list_membership_to_surviving_nodes() -> None:
    """``*DATABASE_HISTORY_NODE`` is a flat ``ArrayRef`` id list, not a table
    or a card list -- one more membership shape the same mechanism covers."""
    reduced = DynaParser.read_string(_HISTORY_MODEL).reduce(parts=[3])
    kw = reduced.filter("*DATABASE_HISTORY_NODE")
    assert len(kw) == 1
    assert kw[0].ids == [1, 2]                 # node 5 (part 9's only) dropped
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


def test_reduce_drops_a_flat_id_list_membership_with_no_surviving_rows() -> None:
    # Node 5 is part 9's only node; reducing to part 3 keeps none of it.
    src = _HISTORY_MODEL.replace(
        "*DATABASE_HISTORY_NODE\n         1         2         5\n",
        "*DATABASE_HISTORY_NODE\n         5\n")
    reduced = DynaParser.read_string(src).reduce(parts=[3])
    assert reduced.filter("*DATABASE_HISTORY_NODE") == []


_TRANSFORM_MODEL = (
    "*KEYWORD\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*PART\np3\n         3        12         7\n"
    "*PART\np9\n         9        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "       5             2.0             0.0             0.0\n"   # only element 90 uses it
    "*ELEMENT_SHELL\n"
    "      10       3       1       2       3       4\n"
    "      90       9       2       5       3       4\n"
    "*SET_NODE_LIST\n        50\n         1         2\n"           # part 3's own nodes
    "*SET_NODE_LIST\n        60\n         5\n"                     # part 9's only node
    "*DEFINE_TRANSFORMATION\n         7      MIRROR         X\n"
    "*NODE_TRANSFORM\n         7        50\n         7        60\n"
    "*END\n"
)


def test_reduce_trims_a_record_tuple_membership_to_surviving_node_sets() -> None:
    """``*NODE_TRANSFORM``'s entries are ``EntriesRef`` tuples naming a node set.

    Reducing to part 3 keeps node set 50 (nodes 1, 2, both part 3's) but empties
    -- and so drops -- node set 60 (node 5, part 9's only); the entry naming it
    is trimmed away, not the whole ``*NODE_TRANSFORM``.
    """
    reduced = DynaParser.read_string(_TRANSFORM_MODEL).reduce(parts=[3])
    kw = reduced.filter("*NODE_TRANSFORM")
    assert len(kw) == 1
    assert kw[0].entries == [(7, 50, None)]
    assert bool(DynaParser.read_string(reduced.write_string()).validate())


def test_reduce_drops_a_record_tuple_membership_with_no_surviving_rows() -> None:
    # Only the entry naming set 60 (kept), the one that drops on its own.
    src = _TRANSFORM_MODEL.replace("*NODE_TRANSFORM\n         7        50\n"
                                   "         7        60\n",
                                   "*NODE_TRANSFORM\n         7        60\n")
    reduced = DynaParser.read_string(src).reduce(parts=[3])
    assert reduced.filter("*NODE_TRANSFORM") == []


def test_reduce_keeps_every_option_card_in_step_with_its_element() -> None:
    # Only the connectivity used to be subset, so a beam's option cards or a
    # thick shell's BETA came out whole beside fewer elements and the write
    # refused them.
    nodes = "".join(f"{n:>8}{float(n):>16}{0.0:>16}{0.0:>16}\n" for n in range(1, 9))
    src = ("*KEYWORD\n*NODE\n" + nodes
           + "*PART\nkept\n         7         1         5\n"
           + "*PART\ndropped\n         8         1         5\n"
           + "*SECTION_BEAM\n         1\n"
           + "*MAT_ELASTIC\n         5       1.0    1000.0       0.3\n"
           + "*ELEMENT_BEAM_OFFSET\n"
           + "       1       8       1       2\n"
           + "       0.0       0.0       2.5       0.0       0.0       2.5\n"
           + "       2       7       3       4\n"
           + "       0.0       0.0       9.0       0.0       0.0       9.0\n"
           + "*ELEMENT_TSHELL_BETA\n"
           + "       5       8       1       2       3       4       5       6       7       8\n"
           + f"{33.0:>80}\n"
           + "       6       7       1       2       3       4       5       6       7       8\n"
           + f"{44.0:>80}\n"
           + "*END\n")
    reduced = DynaParser.read_string(src).reduce(parts=[7])
    beam = reduced.filter("*ELEMENT_BEAM_OFFSET")[0]
    tshell = reduced.filter("*ELEMENT_TSHELL_BETA")[0]
    assert beam.ids.tolist() == [2] and beam.offset.column("wz1").tolist() == [9.0]
    assert tshell.ids.tolist() == [6] and tshell.beta.column("beta").tolist() == [44.0]
    reduced.write_string()


def test_an_element_id_shared_by_a_shell_and_a_solid_is_not_conflated():
    # element ids are unique per type only: keeping shell 1 of part 2 must not
    # keep solid 1 of part 1, nor a shell seed the solid with its id
    from HBMToolbox.DynaParser import read_string

    deck = read_string("""*KEYWORD
*SECTION_SOLID
         1         1
*SECTION_SHELL
         2         2
       2.0       2.0       2.0       2.0
*MAT_ELASTIC
         1   7.85e-9  210000.0       0.3
*PART
block
         1         1         1
*PART
plate
         2         2         1
*NODE
       1             0.0             0.0             0.0
       2            10.0             0.0             0.0
       3            10.0            10.0             0.0
       4             0.0            10.0             0.0
       5             0.0             0.0            10.0
       6            10.0             0.0            10.0
       7            10.0            10.0            10.0
       8             0.0            10.0            10.0
      11            20.0             0.0            10.0
      12            20.0            10.0            10.0
*ELEMENT_SOLID
       1       1       1       2       3       4       5       6       7       8
*ELEMENT_SHELL
       1       2       6      11      12       7
*END
""")
    for sub in (deck.reduce(parts=[2]), deck.reduce(shells=[1])):
        assert [p.pid for p in sub.parts] == [2]
        assert sub.filter("*ELEMENT_SOLID") == []
        assert sorted(sub.get_nodes()) == [6, 7, 11, 12]
        assert not sub.validate().dangling
