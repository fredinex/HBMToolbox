"""Deck convenience API: id getters and add* factory helpers."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser import Deck, read, read_string
from HBMToolbox.DynaParser.keywords.control import EndMarker, KeywordMarker


def _empty_deck() -> Deck:
    deck = Deck()
    deck.add(KeywordMarker("*KEYWORD", "*KEYWORD", []))
    deck.add(EndMarker("*END", "*END", []))
    return deck


def test_part_getters_and_factory() -> None:
    deck = _empty_deck()
    assert deck.part(1) is None
    assert deck.parts == []

    kw = deck.add_part(id=1, title="steel cube")
    kw.secid, kw.mid, kw.hgid = 2, 3, 4      # remaining params set as attributes
    kw.color = 16711680
    assert deck.part(1) is kw
    assert deck.parts == [kw]
    assert (kw.title, kw["pid"], kw["secid"], kw["mid"], kw["hgid"]) == (
        "steel cube", 1, 2, 3, 4)
    assert kw.color == 16711680


def test_add_part_takes_its_section_material_and_hourglass() -> None:
    deck = _empty_deck()
    kw = deck.add_part(1, "skin", secid=2, mid=3, hgid=4)
    assert (kw["pid"], kw["secid"], kw["mid"], kw["hgid"]) == (1, 2, 3, 4)
    # 0 is LS-DYNA's "none": the fields stay blank, written as without them
    zero = deck.add_part(5, "p", secid=0, mid=0, hgid=0)
    assert (zero["secid"], zero["mid"], zero["hgid"]) == (None, None, None)
    plain = _empty_deck().add_part(5, "p")
    assert zero.write() == plain.write()
    # the same fields as a part read from a file, blank ones None
    read = read_string("*KEYWORD\n*PART\np\n         5\n*END\n").part(5)
    assert plain.values == read.values and plain.write() == read.write()


def test_section_factories_use_title_variant() -> None:
    deck = _empty_deck()
    solid = deck.add_solid_section(id=1, title="a solid")
    solid.elform = 2
    shell = deck.add_shell_section(id=2)                       # no title
    shell.elform = 16

    assert solid.name == "*SECTION_SOLID_TITLE" and solid.title == "a solid"
    assert shell.name == "*SECTION_SHELL"                    # plain, no title line
    assert deck.section(1) is solid and deck.section(2) is shell
    assert {s["secid"] for s in deck.sections} == {1, 2}


def test_material_factory_and_attribute_access() -> None:
    deck = _empty_deck()
    mat = deck.add_material_elastic(id=5, title="steel")
    mat.ro, mat.e, mat.pr = 7.85e-9, 210000.0, 0.3   # attribute proxy -> values
    assert mat.name == "*MAT_ELASTIC_TITLE"
    assert deck.material(5) is mat
    assert mat.values == {"mid": 5, "ro": 7.85e-9, "e": 210000.0, "pr": 0.3}
    assert (mat.mid, mat["e"], mat.pr) == (5, 210000.0, 0.3)   # attr / item / property
    # without a title the plain keyword is emitted
    plain = deck.add_material_elastic(id=6)
    assert plain.name == "*MAT_ELASTIC" and plain.title is None


def test_hourglass_factory() -> None:
    deck = _empty_deck()
    hg = deck.add_hourglass(id=5, title="hg control")
    hg.ihq, hg.qm = 6, 0.1                    # remaining fields as attributes
    assert hg.name == "*HOURGLASS_TITLE" and hg.title == "hg control"
    assert hg.values == {"hgid": 5, "ihq": 6, "qm": 0.1}
    plain = deck.add_hourglass(id=6)
    assert plain.name == "*HOURGLASS" and plain.title is None


def test_element_solid_factory_pads_degenerate() -> None:
    deck = _empty_deck()
    hexa = deck.add_element_solid(id=1, pid=10, nodes=[1, 2, 3, 4, 5, 6, 7, 8])
    tet = deck.add_element_solid(id=2, pid=10, nodes=[1, 2, 3, 4])

    # both elements land in a single *ELEMENT_SOLID block
    assert [k for k in deck if k.name == "*ELEMENT_SOLID"] == [hexa]
    assert hexa is tet
    assert hexa.ids.tolist() == [1, 2]
    # the tet is padded to the degenerate-hex form (last node repeated)
    assert hexa.connectivity.tolist() == [[1, 2, 3, 4, 5, 6, 7, 8],
                                          [1, 2, 3, 4, 4, 4, 4, 4]]


def test_element_shell_factory_quad_and_tri() -> None:
    deck = _empty_deck()
    shell = deck.add_element_shell(id=11, pid=20, nodes=[1, 2, 3, 4])
    deck.add_element_shell(id=12, pid=20, nodes=[1, 2, 3])      # tri -> degenerate

    assert shell.ids.tolist() == [11, 12]
    assert shell.connectivity.tolist() == [[1, 2, 3, 4, 0, 0, 0, 0],
                                           [1, 2, 3, 3, 0, 0, 0, 0]]
    # solids and shells are separate blocks
    assert deck.add_element_solid(id=1, pid=20, nodes=[1, 2, 3, 4]) is not shell


def test_element_discrete_factory() -> None:
    deck = _empty_deck()
    a = deck.add_element_discrete(id=200, pid=5, nodes=[10, 11], s=2.5)
    b = deck.add_element_discrete(id=201, pid=5, nodes=[12])       # n2 -> ground

    assert a is b                                                  # one shared block
    assert a.name == "*ELEMENT_DISCRETE"
    assert a.ids.tolist() == [200, 201]
    assert a.connectivity.tolist() == [[10, 11], [12, 0]]
    assert a.table.column("s").tolist() == [2.5, 0.0]


def test_element_mass_factory() -> None:
    deck = _empty_deck()
    a = deck.add_element_mass(id=300, nid=42, mass=1.5, pid=9)
    b = deck.add_element_mass(id=301, nid=43, mass=9.9)            # pid defaults to 0

    assert a is b
    assert a.name == "*ELEMENT_MASS"
    assert a.ids.tolist() == [300, 301]
    assert a.table.column("nid").tolist() == [42, 43]
    assert a.table.column("mass").tolist() == [1.5, 9.9]
    assert a.table.column("pid").tolist() == [9, 0]


def test_set_element_nodes() -> None:
    deck = read_string(
        "*KEYWORD\n"
        "*ELEMENT_SHELL\n      10       1       1       2       3       4\n"
        "*ELEMENT_SOLID\n     100       1       1       2       3       4"
        "       5       6       7       8\n"
        "*ELEMENT_DISCRETE\n     200       5      10      11       0"
        "             2.5       0             0.0\n*END\n")
    deck.set_shell_nodes(10, [21, 22, 23])         # tri -> degenerate quad
    deck.set_solid_nodes(100, [31, 32, 33, 34])    # tet -> degenerate hex
    deck.set_discrete_nodes(200, [40])             # n2 -> ground

    assert deck.get_elements("shell")[10] == [21, 22, 23, 23]
    assert deck.get_elements("solid")[100] == [31, 32, 33, 34, 34, 34, 34, 34]
    assert deck.get_elements("discrete")[200] == [40]
    # non-connectivity columns are preserved
    assert deck.filter("*ELEMENT_DISCRETE")[0].table.column("s").tolist() == [2.5]
    # wrong element kind for the id raises
    with pytest.raises(KeyError):
        deck.set_shell_nodes(100, [1, 2, 3])       # 100 is a solid
    assert read_string(deck.write_string()).write_string() == deck.write_string()


def test_element_shell_thickness_variant() -> None:
    deck = _empty_deck()
    plain = deck.add_element_shell(id=1, pid=1, nodes=[1, 2, 3, 4])
    thick = deck.add_element_shell(id=2, pid=1, nodes=[1, 2, 3, 4], thickness=1.25)

    # the _THICKNESS variant is a separate keyword with a parallel thickness card
    assert thick.name == "*ELEMENT_SHELL_THICKNESS" and thick is not plain
    assert thick.is_thickness
    assert [thick.thickness.column(f"thic{i}").tolist() for i in range(1, 5)] == [
        [1.25], [1.25], [1.25], [1.25]]
    # a per-node thickness list is honoured too
    assert thick.thickness is not None          # the table exists
    deck.add_element_shell(id=3, pid=1, nodes=[1, 2, 3, 4],
                         thickness=[1.0, 1.1, 1.2, 1.3])
    assert thick.thickness.column("thic2").tolist() == [1.25, 1.1]


def test_add_node_and_nodes_share_one_block() -> None:
    deck = _empty_deck()
    deck.add_node(nid=1, co=[0.0, 0.0, 0.0])
    kw = deck.add_nodes({2: [1.0, 0.0, 0.0], 3: [1.0, 1.0, 0.0]})

    # all three nodes land in a single *NODE keyword
    node_keywords = [k for k in deck if k.name == "*NODE"]
    assert len(node_keywords) == 1 and node_keywords[0] is kw
    assert kw.ids.tolist() == [1, 2, 3]
    assert kw.coordinates.tolist() == [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                                       [1.0, 1.0, 0.0]]


def test_add_element_solids_batch() -> None:
    deck = _empty_deck()
    seed = deck.add_element_solid(id=1, pid=10, nodes=[1, 2, 3, 4, 5, 6, 7, 8])
    # dict form; the tet is padded and everything joins the existing block
    block = deck.add_element_solids({2: (10, [1, 2, 3, 4]),
                                     3: (10, [11, 12, 13, 14, 15, 16, 17, 18])})
    assert block is seed
    assert [k for k in deck if k.name == "*ELEMENT_SOLID"] == [seed]
    assert seed.ids.tolist() == [1, 2, 3]
    assert seed.connectivity.tolist()[1] == [1, 2, 3, 4, 4, 4, 4, 4]


def test_add_element_solids_batch_mixed_node_counts() -> None:
    deck = _empty_deck()
    # hex + tet in one call exercises the per-row padding fallback
    block = deck.add_element_solids([(1, 10, [1, 2, 3, 4, 5, 6, 7, 8]),
                                     (2, 10, [1, 2, 3, 4])])
    assert block.connectivity.tolist() == [[1, 2, 3, 4, 5, 6, 7, 8],
                                           [1, 2, 3, 4, 4, 4, 4, 4]]


def test_add_element_shells_batch_splits_thickness() -> None:
    deck = _empty_deck()
    # iterable-of-tuples form, mixing plain (tri padded) and per-node thickness
    blocks = deck.add_element_shells([(11, 20, [1, 2, 3]),
                                      (12, 20, [1, 2, 3, 4], 1.25),
                                      (13, 20, [1, 2, 3, 4], [1.0, 1.1, 1.2, 1.3])])
    names = {b.name for b in blocks}
    assert names == {"*ELEMENT_SHELL", "*ELEMENT_SHELL_THICKNESS"}
    plain = next(b for b in blocks if b.name == "*ELEMENT_SHELL")
    thick = next(b for b in blocks if b.name == "*ELEMENT_SHELL_THICKNESS")
    assert plain.ids.tolist() == [11]
    assert plain.connectivity.tolist() == [[1, 2, 3, 3, 0, 0, 0, 0]]
    assert thick.ids.tolist() == [12, 13]
    assert thick.thickness.column("thic1").tolist() == [1.25, 1.0]
    assert thick.thickness.column("thic3").tolist() == [1.25, 1.2]


def test_add_element_beams_batch() -> None:
    deck = Deck()
    block = deck.add_element_beams({11: (3, [1, 2]), 12: (3, [2, 3, 9])})
    assert block.name == "*ELEMENT_BEAM"
    assert deck.get_elements("beam") == {11: [1, 2], 12: [2, 3, 9]}
    again = deck.add_element_beams([(13, 4, [3, 4])])     # appended, not a new block
    assert again is block and len(block.table) == 3
    plain = Deck().add_element_beams([(1, 1, [5, 6])])    # no N3: written as two nodes
    assert plain.write()[1].split() == ["1", "1", "5", "6"]
    with pytest.raises(ValueError):
        deck.add_element_beams([(14, 4, [5])])


def test_add_element_discretes_batch() -> None:
    deck = _empty_deck()
    seed = deck.add_element_discrete(id=200, pid=5, nodes=[10, 11], s=2.5)
    block = deck.add_element_discretes({201: (5, [12]),            # n2 -> ground
                                        202: (5, [13, 14], 7, 3.3)})
    assert block is seed
    assert seed.ids.tolist() == [200, 201, 202]
    assert seed.connectivity.tolist() == [[10, 11], [12, 0], [13, 14]]
    assert seed.table.column("vid").tolist() == [0, 0, 7]
    assert seed.table.column("s").tolist() == [2.5, 0.0, 3.3]


def test_add_element_masses_batch() -> None:
    deck = _empty_deck()
    seed = deck.add_element_mass(id=300, nid=42, mass=1.5, pid=9)
    block = deck.add_element_masses([(301, 43, 9.9), (302, 44, 2.2, 8)])
    assert block is seed
    assert seed.ids.tolist() == [300, 301, 302]
    assert seed.table.column("mass").tolist() == [1.5, 9.9, 2.2]
    assert seed.table.column("pid").tolist() == [9, 0, 8]
    # round-trips cleanly through the writer
    assert read_string(deck.write_string()).write_string() == deck.write_string()


def test_batch_element_factories_empty_raise() -> None:
    deck = _empty_deck()
    for call in (deck.add_element_solids, deck.add_element_shells,
                 deck.add_element_discretes, deck.add_element_masses):
        with pytest.raises(ValueError):
            call({})


def test_list_set_factories() -> None:
    deck = _empty_deck()
    ns = deck.add_set_node(10, "front nodes", [1, 2, 3])
    ps = deck.add_set_part(20, None, [100, 101])          # no title
    ss = deck.add_set_shell(30, "skin", [500, 501])
    sd = deck.add_set_solid(40, solid_ids=[900])          # title omitted

    assert (ns.name, ns.sid, ns.title, ns.ids.tolist()) == (
        "*SET_NODE_LIST_TITLE", 10, "front nodes", [1, 2, 3])   # LS-DYNA asks the _LIST
    assert (ps.name, ps.title, ps.ids.tolist()) == ("*SET_PART_LIST", None, [100, 101])
    assert ss.name == "*SET_SHELL_LIST_TITLE" and ss.ids.tolist() == [500, 501]
    assert sd.name == "*SET_SOLID_LIST" and sd.ids.tolist() == [900]

    # they resolve through evaluate_set and round-trip
    assert deck.evaluate_set(10, kind="node").has_node_id(2)
    text = deck.write_string()
    assert read_string(text).write_string() == text


def test_set_node_general_factory() -> None:
    deck = read_string(
        "*KEYWORD\n*PART\np1\n         1         1         1\n"
        "*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "       3             1.0             1.0             0.0\n"
        "       4             0.0             1.0             0.0\n"
        "*ELEMENT_SHELL\n      10       1       1       2       3       4\n*END\n")
    s = deck.add_set_node_general(100, "hip nodes")
    s.add_item("PART", [1]).add_item("NODE", [9]).add_item("DNODE", [2])

    assert s.name == "*SET_NODE_GENERAL_TITLE" and s.sid == 100
    assert s.options == [("PART", [1]), ("NODE", [9]), ("DNODE", [2])]
    # part-1 nodes (1..4) + node 9, minus removed node 2
    ev = deck.evaluate_set(100, kind="node")
    assert sorted(ev.ids.tolist()) == [1, 3, 4, 9]
    text = deck.write_string()
    assert read_string(text).write_string() == text


def test_built_deck_round_trips() -> None:
    deck = _empty_deck()
    deck.set_title("demo")
    mat = deck.add_material_elastic(id=1, title="steel")
    mat.ro, mat.e, mat.pr = 7.85e-9, 210000.0, 0.3
    deck.add_solid_section(id=1, title="solid").elform = 1
    part = deck.add_part(id=1, title="cube")
    part.secid, part.mid = 1, 1
    deck.add_nodes({1: [0.0, 0.0, 0.0], 2: [1.0, 0.0, 0.0]})

    text = deck.write_string()
    reparsed = read_string(text)
    assert reparsed.unsupported_names == []
    assert reparsed.write_string() == text          # idempotent
    assert reparsed.material(1)["e"] == 210000.0
    assert reparsed.part(1).title == "cube"


def test_misc_factories() -> None:
    deck = _empty_deck()
    c = deck.add_define_coordinates(5, "local axes")
    c.n1, c.n2, c.n3 = 1, 2, 3
    cs = deck.add_database_cross_section(9, "midsection")
    cs["nsid"] = 10
    fg = deck.add_initial_foam_ref_geo()
    fg.add_reference_node(1, 0.0, 0.0, 0.0).add_reference_node(2, 1.0, 0.0, 0.0)
    sf = deck.add_sensor_define_force(100, "CONTACT", 7, "XFORCE", crd=3)

    assert c.name == "*DEFINE_COORDINATE_NODES_TITLE"
    assert (c["cid"], c["n1"], c["n2"], c["n3"]) == (5, 1, 2, 3)
    assert cs.name == "*DATABASE_CROSS_SECTION_SET_ID" and cs.csid == 9 and cs["nsid"] == 10
    assert fg.name == "*INITIAL_FOAM_REFERENCE_GEOMETRY"
    assert fg.rows.column("nid").tolist() == [1, 2]
    assert sf.name == "*SENSOR_DEFINE_FORCE"
    assert (sf["sensid"], sf["ftype"], sf["typeid"], sf["vid"], sf["crd"]) == (
        100, "CONTACT", 7, "XFORCE", 3)

    # lookups + round trip
    assert set(deck.get_coordinates()) == {5}
    assert deck.get_coordinate("local axes") is c
    assert deck.get_coordinate("  LOCAL AXES ") is c  # trimmed, case-insensitive
    assert deck.get_coordinate("missing") is None
    text = deck.write_string()
    reparsed = read_string(text)
    assert reparsed.unsupported_names == []
    assert reparsed.write_string() == text


def test_control_termination_factory() -> None:
    deck = _empty_deck()
    term = deck.add_control_termination(0.06, dtmin=0.001)
    assert term.write() == ["*CONTROL_TERMINATION", "      0.06               0.001"]
    assert (term.values["endtim"], term.values["dtmin"]) == (0.06, 0.001)

    # the card survives a write/read round trip
    back = read_string(deck.write_string())
    assert back.filter("*CONTROL_TERMINATION")[0].values["endtim"] == 0.06


def test_control_termination_rejects_a_field_the_card_has_not_got() -> None:
    with pytest.raises(TypeError, match="endtme"):
        _empty_deck().add_control_termination(0.06, endtme=1.0)


def test_set_control_termination_changes_the_card_the_deck_has() -> None:
    deck = read_string("*KEYWORD\n*CONTROL_TERMINATION\n      0.12         0     0.001\n*END\n")
    [term] = deck.set_control_termination(0.15)
    assert len(deck.filter("*CONTROL_TERMINATION")) == 1            # changed, not added
    assert term.write() == ["*CONTROL_TERMINATION", "      0.15         0     0.001"]
    deck.set_control_termination(dtmin=0.002)                     # endtim kept
    assert (term.endtim, term.dtmin) == (0.15, 0.002)


def test_set_control_termination_adds_the_card_where_there_is_none() -> None:
    deck = _empty_deck()
    with pytest.raises(ValueError, match="needs endtim"):
        deck.set_control_termination(dtmin=0.001)
    [term] = deck.set_control_termination(0.06)
    assert deck.filter("*CONTROL_TERMINATION") == [term] and term.endtim == 0.06
    with pytest.raises(TypeError, match="endtme"):
        deck.set_control_termination(endtme=1.0)


def test_a_card_the_deck_holds_twice_is_set_only_when_asked() -> None:
    deck = read_string("*KEYWORD\n*CONTROL_TIMESTEP\n       0.0       0.9\n"
                       "*CONTROL_TIMESTEP\n       0.0       0.8\n*END\n")
    with pytest.raises(ValueError, match="2 \\*CONTROL_TIMESTEP cards.*tssfac 0.9.*tssfac 0.8"):
        deck.set_control_timestep(tssfac=0.67)
    assert [kw.tssfac for kw in deck.filter("*CONTROL_TIMESTEP")] == [0.9, 0.8]
    deck.set_control_timestep(tssfac=0.67, all_cards=True)
    assert [kw.tssfac for kw in deck.filter("*CONTROL_TIMESTEP")] == [0.67, 0.67]


def test_a_field_given_as_a_parameter_is_not_overwritten() -> None:
    deck = read_string("*KEYWORD\n*PARAMETER\nRtend,0.12\n*CONTROL_TERMINATION\n&tend\n*END\n")
    with pytest.raises(ValueError, match="&tend: change the parameter"):
        deck.set_control_termination(0.15)
    assert str(deck.filter("*CONTROL_TERMINATION")[0].endtim) == "&tend"


def test_set_control_timestep_reaches_the_mass_scaling_card() -> None:
    deck = read_string("*KEYWORD\n*CONTROL_TIMESTEP\n       0.0       0.9         0       0.0"
                       "   -1.0e-6\n       0.0         0         0         0         0       0.0"
                       "       0.0         0\n       1\n*END\n")
    [ts] = deck.set_control_timestep(dt2ms=-2.0e-6, dt2msf=0.5, imscl=7)
    assert (ts.tssfac, ts.dt2ms, ts.dt2msf, ts.imscl) == (0.9, -2.0e-6, 0.5, 7)
    assert ts.write()[2].split()[:3] == ["0.5", "0", "7"]
    assert ts.write()[3].strip() == "1"                  # card 3 kept as written
    [fresh] = _empty_deck().set_control_timestep(tssfac=0.9)
    assert len(fresh.write()) == 2                       # no blank card 2


def _same_blocks(a, b) -> None:
    a = [k for k in a if hasattr(k, "table")]
    b = [k for k in b if hasattr(k, "table")]
    assert [k.name for k in a] == [k.name for k in b] and a
    for x, y in zip(a, b, strict=True):
        assert list(x.table.columns) == list(y.table.columns)
        for name, col in x.table.columns.items():
            assert col.dtype == y.table.columns[name].dtype
            assert col.tolist() == y.table.columns[name].tolist()


@pytest.mark.parametrize("kind,k,adder", [
    ("solid", 8, "add_element_solids"), ("solid", 4, "add_element_solids"),
    ("solid", 6, "add_element_solids"), ("shell", 4, "add_element_shells"),
    ("shell", 3, "add_element_shells"), ("beam", 2, "add_element_beams"),
    ("beam", 3, "add_element_beams")])
@pytest.mark.parametrize("seeded", [False, True])
def test_add_element_arrays_equals_the_tuple_methods(kind, k, adder, seeded) -> None:
    eids = np.array([5, 6, 9])
    pids = np.array([10, 11, 10])
    nodes = np.arange(1, 3 * k + 1).reshape(3, k)
    new, old = _empty_deck(), _empty_deck()
    if seeded:
        for d in (new, old):
            getattr(d, adder)([(1, 10, list(range(1, k + 1)))])
    block = new.add_element_arrays(kind, eids, pids, nodes)
    getattr(old, adder)([(int(e), int(p), r) for e, p, r
                         in zip(eids, pids, nodes.tolist(), strict=True)])
    assert block.name in {"*ELEMENT_SOLID", "*ELEMENT_SHELL", "*ELEMENT_BEAM"}
    _same_blocks(list(new), list(old))


def test_add_element_arrays_validates() -> None:
    deck = _empty_deck()
    ok = np.array([[1, 2, 3, 4]])
    with pytest.raises(ValueError):
        deck.add_element_arrays("hex", [1], [1], ok)
    with pytest.raises(ValueError):
        deck.add_element_arrays("shell", [], [], np.zeros((0, 4), int))
    with pytest.raises(ValueError):
        deck.add_element_arrays("shell", [1, 2], [1], ok)
    with pytest.raises(ValueError):
        deck.add_element_arrays("shell", [1], [1], np.array([1, 2, 3]))
    with pytest.raises(ValueError):
        deck.add_element_arrays("beam", [1], [1], ok)
    with pytest.raises(ValueError):
        deck.add_element_arrays("beam", [1], [1], np.array([[1]]))


def test_six_nodes_are_written_as_a_pentahedron():
    nodes = {1: [0, 0, 0], 2: [0, 0, 9], 3: [0, 6, 9], 4: [0, 6, 0], 5: [4, 0, 0], 6: [4, 0, 9]}
    # a wedge: the quad 4 1 2 3, then the edge 5-6 opposite, 5 beside the first two
    penta = [4, 1, 2, 3, 5, 6]
    for add in ("one", "batch", "arrays"):
        deck = Deck()
        deck.add_nodes(nodes)
        if add == "one":
            block = deck.add_element_solid(1, 1, penta)
        elif add == "batch":
            block = deck.add_element_solids({1: (1, penta)})
        else:
            block = deck.add_element_arrays("solid", [1], [1], [penta])
        assert block.row_nodes(0) == [4, 1, 2, 3, 5, 5, 6, 6]
        assert abs(deck.geometry.solid_volumes([1])[0]) == pytest.approx(108.0)


def test_a_ten_node_block_takes_further_solids():
    deck = read_string("*KEYWORD\n*ELEMENT_SOLID\n       7       3\n" + "".join(
        f"{n:8d}" for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)) + "\n*END\n")
    deck.add_element_solids({8: (3, [1, 2, 3, 4])})
    block = deck.add_element_solid(9, 3, [1, 2, 3, 4])
    back = read_string(deck.write_string())
    rows = back.filter("*ELEMENT_SOLID")[0].connectivity.tolist()
    assert rows == [list(range(1, 11))] + 2 * [[1, 2, 3, 4, 4, 4, 4, 4, 0, 0]]
    assert len(block.table) == 3


def test_nodes_and_solids_go_to_the_named_include(tmp_path):
    (tmp_path / "main.k").write_text("*KEYWORD\n*INCLUDE\na.k\n*NODE\n       1" + "             0.0"
                                     * 3 + "\n*END\n")
    (tmp_path / "a.k").write_text("*KEYWORD\n*END\n")
    deck = read(tmp_path / "main.k")
    deck.add_nodes({2: [1, 0, 0], 3: [0, 1, 0], 4: [0, 0, 1]}, include="a.k")
    deck.add_nodes({5: [1, 1, 1]}, include="a.k")
    deck.add_element_solids({1: (1, [1, 2, 3, 4])}, include="a.k")
    blocks = [(kw.source_include.filename, len(kw.table)) for kw in deck.filter("*NODE")]
    assert sorted(blocks) == [("a.k", 4), ("main.k", 1)]
    assert deck.filter("*ELEMENT_SOLID")[0].source_include.filename == "a.k"
    with pytest.raises(KeyError, match="no include file"):
        deck.add_nodes({6: [0, 0, 0]}, include="b.k")
