"""``Deck.footprint``: what of the model a keyword stands on."""

from __future__ import annotations

from HBMToolbox import DynaParser

NODES = "*NODE\n" + "".join(f"{n:8d}{float(n):16.1f}{0.0:16.1f}{0.0:16.1f}\n" for n in range(1, 9))
DECK = NODES + """*ELEMENT_SHELL
     100       2       1       2       3       4
     101       2       5       6       7       8
*PART
plate
         2         2         1
*SECTION_SHELL
         2         2
*MAT_ELASTIC
         1     7.8-9  210000.0       0.3
*SET_NODE_LIST
         7
         1         2         3
*SET_PART_LIST
         8
         2
*SET_SHELL_LIST
         9
       100       101
*SET_SEGMENT
        10
         5         6         7         8
*SET_NODE_GENERAL
        11
PART             2
*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE
        10         8         0         2
*BOUNDARY_SPC_SET
         7         0         1         1         1         0         0         0
*BOUNDARY_SPC_NODE
         5         0         1         1         1         0         0         0
*CONSTRAINED_NODAL_RIGID_BODY
        50         0         7
*BOUNDARY_SPC_SET
        99         0         1         1         1         0         0         0
*END
"""


def _deck():
    return DynaParser.read_string(DECK)


def _of(deck, name, index=0):
    kw = [k for k in deck.keywords if k.name.upper() == name][index]
    found = deck.footprint(kw)
    return (found["nodes"].tolist(), found["parts"].tolist(),
            {k: v.tolist() for k, v in found["elements"].items()}, found["unresolved"])


def test_sets_their_members_every_form() -> None:
    deck = _deck()
    assert _of(deck, "*SET_NODE_LIST") == ([1, 2, 3], [], {}, [])
    assert _of(deck, "*SET_PART_LIST") == ([], [2], {}, [])
    assert _of(deck, "*SET_SHELL_LIST") == ([], [], {"shell": [100, 101]}, [])
    assert _of(deck, "*SET_SEGMENT") == ([5, 6, 7, 8], [], {}, [])
    assert _of(deck, "*SET_NODE_GENERAL")[0] == list(range(1, 9))


def test_parts_materials_sections_and_bulk_blocks_their_parts() -> None:
    deck = _deck()
    assert _of(deck, "*PART") == ([], [2], {}, [])
    assert _of(deck, "*MAT_ELASTIC")[1] == [2]
    assert _of(deck, "*SECTION_SHELL")[1] == [2]
    assert _of(deck, "*ELEMENT_SHELL") == ([], [2], {}, [])     # not its 8 nodes
    assert _of(deck, "*NODE") == ([], [], {}, [])


def test_contacts_constraints_and_boundaries_what_they_name() -> None:
    deck = _deck()
    # SURFATYP 0: segment set 10; SURFBTYP 2: part set 8 = part 2
    assert _of(deck, "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE")[:2] == ([5, 6, 7, 8], [2])
    assert _of(deck, "*BOUNDARY_SPC_SET")[0] == [1, 2, 3]
    assert _of(deck, "*BOUNDARY_SPC_NODE")[0] == [5]
    assert _of(deck, "*CONSTRAINED_NODAL_RIGID_BODY")[:2] == ([1, 2, 3], [50])


def test_a_set_the_deck_lacks_is_unresolved() -> None:
    deck = _deck()
    assert _of(deck, "*BOUNDARY_SPC_SET", 1) == ([], [], {}, ["node set 99"])
