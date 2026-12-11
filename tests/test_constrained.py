"""*CONSTRAINED_* parsing and joint-subtype aliases."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser


def test_nodal_rigid_body_title() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*CONSTRAINED_NODAL_RIGID_BODY_TITLE\nshoulder\n"
        "         3         0         9\n*END\n"
    )
    nrb = deck.filter("*CONSTRAINED_NODAL_RIGID_BODY")[0]
    assert nrb.name == "*CONSTRAINED_NODAL_RIGID_BODY_TITLE"
    assert nrb.title == "shoulder"
    assert (nrb["pid"], nrb["nsid"]) == (3, 9)


def test_joint_subtype_alias_preserved() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*CONSTRAINED_JOINT_SPHERICAL\n"
        "         1         2\n*END\n"
    )
    joint = deck.filter("*CONSTRAINED_JOINT")[0]
    assert joint.name == "*CONSTRAINED_JOINT_SPHERICAL"
    assert (joint["n1"], joint["n2"]) == (1, 2)


def test_joint_stiffness_generalized_fields() -> None:
    src = (
        "*KEYWORD\n*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED\n"
        "         1        10        20         0         0         5\n"
        "       100       101       102\n"
        "       1.0       1.0       1.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    js = deck.filter("*CONSTRAINED_JOINT_STIFFNESS")[0]
    assert js.name == "*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED"
    assert js.subtype == "GENERALIZED"
    # card 1 (incl. the RPS field, blank here) and the stiffness cards are modelled
    assert (js["jsid"], js["pida"], js["pidb"], js["jid"]) == (1, 10, 20, 5)
    assert (js["lcidph"], js["lcidt"], js["lcidps"]) == (100, 101, 102)
    assert (js["esph"], js["fmph"], js["est"]) == (1.0, 1.0, 1.0)
    assert deck.unsupported_names == []
    assert deck.write_string() == src                # trailing blank card 2b.3 omitted


def test_joint_stiffness_generalized_blank_interior_card() -> None:
    # Card 2b.2 (ESPH..FMPS) is blank while 2b.3 carries the stop angles; the
    # blank interior card must not shift NSAPH/PSAPH onto the wrong slot.
    src = (
        "*KEYWORD\n*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED\n"
        "         1        10        20         0         0         5\n"
        "       100       101       102\n"
        "\n"                                          # 2b.2 blank (unused)
        "       7.0       8.0       9.0      10.0      11.0      12.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    js = deck.filter("*CONSTRAINED_JOINT_STIFFNESS")[0]
    assert (js["lcidph"], js["lcidt"], js["lcidps"]) == (100, 101, 102)
    assert js.values.get("esph") is None            # 2b.2 stays blank
    assert (js["nsaph"], js["psaph"]) == (7.0, 8.0)  # 2b.3 read into the right fields
    assert (js["nsaps"], js["psaps"]) == (11.0, 12.0)
    assert deck.unsupported_names == []
    assert deck.write_string() == src


def test_joint_stiffness_cylindrical_round_trips_gaps() -> None:
    # CYLINDRICAL has blank columns inside its cards; build one and check the
    # gaps stay blank and it re-reads to the same values.
    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    js = deck.add_constrained_joint_stiffness(7, 10, 20, subtype="CYLINDRICAL")
    js["rps"] = 1.0
    js["lcidr"], js["lcidz"], js["lcidt"] = 200, 201, 400
    js["esr"], js["ffr"], js["rad1"], js["rad2"] = 2.0, 3.0, 0.5, 0.6
    js["psdr"], js["nsdz"], js["fs"], js["fd"] = 7.0, 8.0, 0.15, 0.25

    text = deck.write_string()
    reparsed = DynaParser.read_string(text)
    assert reparsed.unsupported_names == []
    assert reparsed.write_string() == text           # idempotent, gaps preserved
    k = reparsed.filter("*CONSTRAINED_JOINT_STIFFNESS")[0]
    assert (k["lcidr"], k["lcidt"], k["rad2"], k["fd"]) == (200, 400, 0.6, 0.25)


def test_rigid_bodies_multiple_and_set_option() -> None:
    src = (
        "*KEYWORD\n*CONSTRAINED_RIGID_BODIES\n"
        "        12        35\n        12        70\n        12        71\n"
        "*CONSTRAINED_RIGID_BODIES_SET\n        12       200\n*END\n"
    )
    deck = DynaParser.read_string(src)
    bodies = deck.filter("*CONSTRAINED_RIGID_BODIES")
    # Three merges grouped under the plain keyword + one under the _SET option.
    assert [(b["pidl"], b["pidc"]) for b in bodies] == [
        (12, 35), (12, 70), (12, 71), (12, 200),
    ]
    assert [b.is_set for b in bodies] == [False, False, False, True]
    assert bodies[3].name == "*CONSTRAINED_RIGID_BODIES_SET"
    assert deck.unsupported_names == []
    # Grouped back under one keyword line each, byte-identical.
    assert deck.write_string() == src


def test_interpolation_card1_and_independent_nodes() -> None:
    src = (
        "*KEYWORD\n*CONSTRAINED_INTERPOLATION\n"
        "         1       100    123456         0         0         1         0\n"
        "       200    123456       1.0\n"
        "       201    123456       1.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    ci = deck.filter("*CONSTRAINED_INTERPOLATION")[0]
    assert (ci["icid"], ci["dnid"], ci["ddof"]) == (1, 100, 123456)
    assert not ci.is_local
    # The independent-node cards are parsed into typed values...
    assert ci.extra.rows == [[200, 123456, 1.0], [201, 123456, 1.0]]
    assert deck.unsupported_names == []
    assert deck.write_string() == src


def test_interpolation_local_option() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*CONSTRAINED_INTERPOLATION_LOCAL\n"
        "         2       110    123456         0         0         1         0\n"
        "       210    123456       1.0\n         5\n*END\n"
    )
    ci = deck.filter("*CONSTRAINED_INTERPOLATION")[0]
    assert ci.name == "*CONSTRAINED_INTERPOLATION_LOCAL"
    assert ci.is_local
    assert ci["icid"] == 2


def test_extra_nodes_node_and_set() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*CONSTRAINED_EXTRA_NODES_NODE\n         1        42\n"
        "*CONSTRAINED_EXTRA_NODES_SET\n         1         7\n*END\n"
    )
    node = deck.filter("*CONSTRAINED_EXTRA_NODES_NODE")[0]
    sset = deck.filter("*CONSTRAINED_EXTRA_NODES_SET")[0]
    assert node["nid"] == 42
    assert sset["nsid"] == 7


def test_constrained_factories() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    nrb = deck.add_constrained_nodal_rigid_body(7, 50, title="head")
    nrb.cid = 3
    en = deck.add_constrained_extra_nodes(7, 100)
    es = deck.add_constrained_extra_nodes(7, 200, option_set=True)
    rb = deck.add_constrained_rigid_bodies(1, 2, iflag=1)
    rbs = deck.add_constrained_rigid_bodies(1, 9, part_set=True)
    jt = deck.add_constrained_joint("REVOLUTE", [10, 11, 12, 13], rps=1.0)
    ip = deck.add_constrained_interpolation(5, 1000, ddof=123, ityp=1, cidd=4)
    js = deck.add_constrained_joint_stiffness(7, 11, 12, subtype="GENERALIZED", title="knee")

    assert nrb.name == "*CONSTRAINED_NODAL_RIGID_BODY_TITLE"
    assert (nrb["pid"], nrb["nsid"], nrb["cid"]) == (7, 50, 3)
    assert en.name == "*CONSTRAINED_EXTRA_NODES_NODE" and (en["pid"], en["nid"]) == (7, 100)
    assert es.name == "*CONSTRAINED_EXTRA_NODES_SET" and (es["pid"], es["nsid"]) == (7, 200)
    assert rb.name == "*CONSTRAINED_RIGID_BODIES"
    assert (rb["pidl"], rb["pidc"], rb["iflag"]) == (1, 2, 1)
    assert rbs.name == "*CONSTRAINED_RIGID_BODIES_SET"
    assert jt.name == "*CONSTRAINED_JOINT_REVOLUTE"
    assert [jt[f"n{i}"] for i in range(1, 5)] == [10, 11, 12, 13]
    assert ip.name == "*CONSTRAINED_INTERPOLATION"
    assert (ip["icid"], ip["ityp"], ip["cidd"]) == (5, 1, 4)
    assert js.name == "*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED_TITLE" and js["jsid"] == 7

    # the factory output re-reads cleanly and the lookups find them
    text = deck.write_string()
    reparsed = DynaParser.read_string(text)
    assert reparsed.unsupported_names == []
    assert reparsed.write_string() == text
    assert set(reparsed.get_constrained("NODAL_RIGID_BODY")) == {7}
    assert set(reparsed.get_constrained("EXTRA_NODES")) == {7}


def _curves(*ids: int) -> str:
    return "".join(f"*DEFINE_CURVE\n{i:10d}\n{0.0:20}{0.0:20}\n{1.0:20}{1.0:20}\n"
                   for i in ids)


def _card(*values) -> str:
    return "".join(f"{v:>10}" for v in values) + "\n"


def _missing(deck_text: str, kind: str) -> list[int]:
    report = DynaParser.read_string(deck_text).validate()
    return sorted(d.missing_id for d in report.dangling if d.kind == kind)

_JOINT_STIFFNESS_FIELDS = {
    "FLEXION-TORSION": ("lcidal", "lcidg", "lcidbt", "dlcidal", "dlcidg", "dlcidbt"),
    "GENERALIZED": ("lcidph", "lcidt", "lcidps", "dlcidph", "dlcidt", "dlcidps"),
    "TRANSLATIONAL": ("lcidx", "lcidy", "lcidz", "dlcidx", "dlcidy", "dlcidz"),
    "CYLINDRICAL": ("lcidr", None, "lcidz", "dlcidr", "dlcidp", "dlcidz"),
}


def _joint_stiffness(subtype: str, curves, friction=()) -> str:
    text = ("*KEYWORD\n" + _curves(11, 12, 13, 14, 15, 16)
            + f"*CONSTRAINED_JOINT_STIFFNESS_{subtype}\n" + _card(1) + _card(*curves))
    return text + (_card(*friction) if friction else "") + "*END\n"


@pytest.mark.parametrize("subtype", sorted(_JOINT_STIFFNESS_FIELDS))
def test_joint_stiffness_curves_follow_renumbering_and_are_validated(subtype) -> None:
    names = _JOINT_STIFFNESS_FIELDS[subtype]
    slots = [i for i, name in enumerate(names) if name]
    curves = [0] * 6
    for rank, slot in enumerate(slots):
        curves[slot] = 11 + rank % 6
    deck = DynaParser.read_string(_joint_stiffness(subtype, curves))
    kw = deck.filter("*CONSTRAINED_JOINT_STIFFNESS")[0]
    assert _missing(_joint_stiffness(subtype, curves), "curve") == []
    deck.renumber_references("curve", 11, 111)
    assert kw[names[slots[0]]] == 111
    assert kw[names[slots[1]]] == 12
    for slot in slots:                       # each column alone is checked
        alone = [0] * 6
        alone[slot] = 99
        assert _missing(_joint_stiffness(subtype, alone), "curve") == [99], names[slot]


def test_joint_stiffness_zero_curves_are_no_reference() -> None:
    assert _missing(_joint_stiffness("GENERALIZED", [0] * 6), "curve") == []


def test_joint_stiffness_negative_friction_moment_is_a_curve() -> None:
    # FMPH < 0: -FMPH is a load curve or table id; positive is a moment.
    def build(fmph) -> str:
        return _joint_stiffness("GENERALIZED", [0] * 6, ["", fmph])
    from HBMToolbox.DynaParser.model import ids
    deck = DynaParser.read_string(build("-12.0"))
    kw = deck.filter("*CONSTRAINED_JOINT_STIFFNESS")[0]
    ids.remap_ids([kw], ids.offset(100), kinds=[ids.CURVE])
    assert kw["fmph"] == -112.0                  # the sign stays, the id moves
    kw = DynaParser.read_string(build("12.0")).filter("*CONSTRAINED_JOINT_STIFFNESS")[0]
    ids.remap_ids([kw], ids.offset(100), kinds=[ids.CURVE])
    assert kw["fmph"] == 12.0                    # a moment, not an id
    assert _missing(build("-99.0"), "curve") == [99]
    assert _missing(build("99.0"), "curve") == []        # a moment
    assert _missing(build("0.0"), "curve") == []


def test_joint_stiffness_translational_friction_force_curve() -> None:
    def build(ffx) -> str:
        return _joint_stiffness("TRANSLATIONAL", [0] * 6, ["", ffx])
    assert _missing(build("-99.0"), "curve") == [99]
    assert _missing(build("5.0"), "curve") == []


def test_interpolation_independent_records_read_and_write() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*CONSTRAINED_INTERPOLATION_LOCAL\n"
        "         2       110    123456\n"
        "       210    123456       1.0\n         5\n"
        "       211       123       0.5\n         0\n*END\n")
    ci = deck.filter("*CONSTRAINED_INTERPOLATION")[0]
    records = ci.independent
    assert [(r["inid"], r["idof"], r["twghtx"], r["cidi"]) for r in records] == [
        (210, 123456, 1.0, 5), (211, 123, 0.5, 0)]
    assert records[0]["rwghtz"] is None
    # A node without a system still writes its local card: a blank line would
    # be read as none and pair the next node with this one's system.
    ci.independent = [*records, {"inid": 300}]
    again = DynaParser.read_string(deck.write_string())
    assert [r["inid"] for r in again.filter("*CONSTRAINED_INTERPOLATION")[0].independent] \
        == [210, 211, 300]
    assert again.filter("*CONSTRAINED_INTERPOLATION")[0].independent[2]["cidi"] == 0


def test_interpolation_nodes_expand_node_sets() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_NODE_LIST\n         7\n       202       201\n"
        "*CONSTRAINED_INTERPOLATION\n         1       100    123456         0         1\n"
        "         7\n         8\n"
        "*CONSTRAINED_INTERPOLATION\n         2       101\n       205\n       204\n       205\n"
        "*END\n")
    by_sets, by_nodes = deck.filter("*CONSTRAINED_INTERPOLATION")
    assert by_sets.node_sets and not by_nodes.node_sets
    dnid, ids, unresolved = deck.interpolation_nodes(by_sets)
    assert dnid == 100 and ids.tolist() == [201, 202] and unresolved == ["node set 8"]
    dnid, ids, unresolved = deck.interpolation_nodes(by_nodes)
    assert dnid == 101 and ids.tolist() == [204, 205] and unresolved == []


def test_spotweld_and_rigidwall_name_their_cards_by_option() -> None:
    from HBMToolbox.DynaParser.keywords.constrained import ConstrainedSpotweldKeyword as Weld
    from HBMToolbox.DynaParser.keywords.rigidwall import RigidwallPlanarKeyword as Wall

    assert Weld.active_cards({}, "*CONSTRAINED_SPOTWELD") == [Weld.CARD1]
    assert Weld.active_cards({}, "*CONSTRAINED_SPOTWELD_FILTERED_FORCE_ID") == [
        Weld.ID_CARD, Weld.CARD1, Weld.FILTER_CARD]
    assert Wall.active_cards({}, "*RIGIDWALL_PLANAR_MOVING_ID") == [
        Wall.ID_CARD, Wall.CARD1, Wall.CARD2, *dict(Wall.OPTION_CARDS)["_MOVING"]]
    assert "_DISPLAY" in Wall.option_suffixes()


_NRB_OPTIONS = """*KEYWORD
*CONSTRAINED_NODAL_RIGID_BODY_INERTIA
         5         0        10
       0.0       0.0       0.0       2.5         0
       1.0       0.0       0.0       1.0       0.0       1.0
       0.0       0.0       0.0       0.0       0.0       0.0
         6         0        11
       1.0       0.0       0.0       3.5         0
       1.0       0.0       0.0       1.0       0.0       1.0
       0.0       0.0       0.0       0.0       0.0       0.0
*CONSTRAINED_NODAL_RIGID_BODY_SPC_TITLE
body
         7         0        12
       1.0    111000    111000
*END
"""


def test_nodal_rigid_body_spc_and_inertia_options() -> None:
    deck = DynaParser.read_string(_NRB_OPTIONS)
    assert not deck.unsupported_names
    a, b, c = deck.filter("*CONSTRAINED_NODAL_RIGID_BODY")
    assert (a["pid"], a["tm"], a["izz"], b["pid"], b["xc"], b["tm"]) == (5, 2.5, 1.0, 6, 1.0, 3.5)
    assert c.title == "body" and (c["cmo"], c["con1"], c["con2"]) == (1.0, 111000, 111000)
    assert DynaParser.read_string(deck.write_string()).write_string() == deck.write_string()
    assert type(c).option_suffixes() == ["_SPC", "_INERTIA"]
    assert len(type(a).active_cards(a.values, a.name)) == 4
    both = DynaParser.read_string("*KEYWORD\n*CONSTRAINED_NODAL_RIGID_BODY_SPC_INERTIA\n"
                                  "         1\n*END\n")
    assert both.unsupported_names == ["*CONSTRAINED_NODAL_RIGID_BODY_SPC_INERTIA"]


def test_an_inertia_body_with_a_line_more_keeps_it() -> None:
    src = _NRB_OPTIONS.split("         6")[0].rstrip("\n").split("\n")
    text = "\n".join([*src, "       9.0       9.0", "*END", ""])
    deck = DynaParser.read_string(text)
    (body,) = deck.filter("*CONSTRAINED_NODAL_RIGID_BODY")
    assert body.extra == ["       9.0       9.0"] and body["tm"] == 2.5
    assert "       9.0       9.0" in deck.write_string()


def test_joint_id_option_is_a_joint_id_a_stiffness_names() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "       2             0.0             0.0             1.0\n"
        "*CONSTRAINED_JOINT_REVOLUTE_ID\n         7knee\n"
        "         1         1         2         2\n"
        "*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED\n"
        "         1         0         0         0         0         7\n"
        "*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED\n"
        "         2         0         0         0         0         9\n*END\n")
    joint = deck.filter("*CONSTRAINED_JOINT_REVOLUTE")[0]
    assert joint.is_id and (joint["jid"], joint["heading"], joint["n3"]) == (7, "knee", 2)
    assert "         7knee" in deck.write_string()
    missing = sorted((d.kind, d.missing_id) for d in deck.validate().dangling)
    assert ("joint", 9) in missing and ("joint", 7) not in missing
    deck.renumber_references("joint", 7, 70)
    assert deck.filter("*CONSTRAINED_JOINT_STIFFNESS")[0]["jid"] == 70
    plain = DynaParser.read_string("*KEYWORD\n*CONSTRAINED_JOINT_SPHERICAL\n         1         2\n"
                                   "*END\n").filter("*CONSTRAINED_JOINT")[0]
    assert not plain.is_id and "jid" not in plain.values
