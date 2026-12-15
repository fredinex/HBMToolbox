"""*CONTROL_*: columns of cards whose manual table has blank columns or cards that
depend on a value -- each named field reads the column the manual gives it."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser


def line(*cells, width=10) -> str:
    """Cells as right-aligned fields; ``None`` is a blank column."""
    return "".join(("" if c is None else str(c)).rjust(width) for c in cells).rstrip()


def read(name: str, *cards: str):
    deck = DynaParser.read_string("\n".join(["*KEYWORD", name, *cards, "*END", ""]))
    kws = [k for k in deck.keywords if k.name.upper() == name]
    assert len(kws) == 1
    return kws[0]


def written(kw) -> list[str]:
    return kw.write()[1:]


#: keyword, cards, {field: expected value}
CASES = [
    ("*CONTROL_ACOUSTIC_SPECTRAL", [line(8, 1, 10, 2, 4)],
     {"maseord": 8, "masehrf": 1, "masekfl": 10, "maseigx": 2, "maseplt": 4}),
    ("*CONTROL_CPG", [line(None, 7, None, 2, None, 1, None, 2)],
     {"ncpc": 7, "verb": 2, "nslip": 1, "icorr": 2}),
    ("*CONTROL_EXPLOSIVE_SHADOW_SET", [line(55)], {"setid": 55}),
    ("*CONTROL_FORMING_MAXID", [line(4, 5921980, 8790292, None, 1)],
     {"pid": 4, "maxidn": 5921980, "maxide": 8790292, "i2dynain": 1}),
    ("*CONTROL_FORMING_ONESTEP", [line(7, None, 0.5, 0.8, 0.3, None, 500, 1.254), ""],
     {"option": 7, "autobd": 0.5, "tsclmin": 0.8, "epsmax": 0.3, "lcsdg": 500,
      "dmgexp": 1.254}),
    ("*CONTROL_FORMING_PRE_BENDING_LOCAL", [line(5, -1000.0, 1.0, 1.0, 0.0), line(8)],
     {"pset": 5, "radius": -1000.0, "cid": 8}),
    ("*CONTROL_FORMING_TRIMMING", [line(11, None, 1)], {"psid": 11, "ityp": 1}),
    ("*CONTROL_IMPLICIT_AUTO", [line(3, 11, 5, 0.01, 0.03, 0, 0, 0),
                                line(201, 202, 203, 204, 205, 206, 207, 208)],
     {"iauto": 3, "hcmin": 201, "hcmax": 202, "hmmin": 203, "hmmax": 204, "hntmax": 205,
      "hnrmax": 206, "hrtmax": 207, "hrrmax": 208}),
    ("*CONTROL_IMPLICIT_DYNAMICS", [line(1, 0.6, 0.38, None, None, None, 0, -1),
                                    line(201, 202)],
     {"alpha": -1, "rows": [{"psid": 201, "angle": 202}]}),
    ("*CONTROL_IMPLICIT_MODAL_DYNAMIC", [line(4, 0.01), "eigen.d3eigv", "constr.d3eigv",
                                         "resid.d3eigv"],
     {"mdflag": 4, "filename": "eigen.d3eigv", "filename2": "constr.d3eigv",
      "filename3": "resid.d3eigv"}),
    ("*CONTROL_IMPLICIT_MODES", [line(1, 2, 3, 4, "m.k", "d.k", "s.k", "i.k"), "super.k",
                                 line(1, 2, 3)],
     {"nsidc": 1, "nsida": 2, "neig": 3, "ibase": 4, "se_mass": "m.k", "se_damp": "d.k",
      "se_stiff": "s.k", "se_inert": "i.k", "se_filename": "super.k",
      "iresvec": 1, "istress": 2, "id3mode": 3}),
    ("*CONTROL_IMPLICIT_SOLVER", [line(*range(101, 109)), line(*range(201, 209)),
                                  line(*range(301, 309))],
     {"rparm2": 205, "rparm4": 207, "rparm5": 208, "isingle": 304, "iblropt": 305,
      "ispd": 307, "memlvl": 308}),
    ("*CONTROL_IMPLICIT_STATIC_CONDENSATION", [line(1, 2, 3, "m.k", "s.k", "i.k"), "super.k"],
     {"sc_flag": 1, "sc_nsid": 2, "sc_psid": 3, "se_mass": "m.k", "se_stiff": "s.k",
      "se_inert": "i.k", "se_filename": "super.k"}),
    ("*CONTROL_MAT", [line(1, None, 1, 1)], {"maef": 1, "umchk": 1, "oldintp": 1}),
    ("*CONTROL_PORE_FLUID", [line(1, None, 2.0, 1000.0, 9.81, 2.0e7, 1, 0.5),
                             line(0.5, 0.0, 1.0, 0.0, 1.0e-4, 1.0e20, 0.0, 0.0)],
     {"atype": 1, "wtable": 2.0, "pf_rho": 1000.0, "tmf": 0.5, "conv": 1.0e-4}),
    ("*CONTROL_REFERENCE_CONFIGURATION_ITER",
     [line(5) + "target.k", line(1, 1.0, 0.0), "iter.k"],
     {"maxiter": 5, "targetfile": "target.k", "method": 1, "step": 1.0, "iterfile": "iter.k"}),
    ("*CONTROL_REMESHING_EFG", [line(1, 2, 1, 0, 0, 4, 0, 0), line(1, 0, 0, 0, 0),
                                line(101, 102, 103)],
     {"rmin": 1, "ivt": 1, "iat1": 101, "iat2": 102, "iat3": 103}),
    ("*CONTROL_RIGID", [line(*range(101, 109)), line(201, 202, 203, 204, 205, 206)],
     {"norbic": 201, "gjadstf": 202, "gjadvsc": 203, "tjadstf": 204, "tjadvsc": 205,
      "rcvlr2d": 206}),
    ("*CONTROL_SHELL", [line(*range(101, 109)), line(*range(201, 206)),
                        line(*range(301, 309)), line(*range(401, 409)),
                        line(501, 502, 503, 504)],
     {"nfail1": 401, "nfail4": 402, "psnfail": 403, "keepcs": 404, "intperr": 408,
      "drcmth": 501, "iswshl": 504, "w_mode": 306, "icrq": 308}),
    ("*CONTROL_SOLID", [line(*range(101, 109)),
                        line(*range(1, 11), width=8), line(201, 202, 203)],
     {"tet13k": 108, "pm10": 10, "tet13v": 201, "rinrt": 202, "coheqc": 203}),
    ("*CONTROL_SPH", [line(*range(101, 109)), line(*range(201, 209)),
                      line(301, 302, 0.01, None, 305, 306)],
     {"ithk": 301, "istab": 302, "ql": 0.01, "sphsort": 305, "ishift": 306}),
    ("*CONTROL_STAGED_CONSTRUCTION", [line(0.0, 1, 2, 0.0, 1.0e-6, None, 1, 1),
                                      line(1, None, 1)],
     {"stgs": 1, "stge": 2, "dordel": 1, "nopdel": 1, "itime": 1, "idynain": 1}),
    ("*CONTROL_THERMAL_SOLVER", [line(0, 0, 11, None, 8, 1.0, 1.0, 0.0),
                                 line(0, 500, 1e-10, 1e-6, 1.0, None, None, 1.0),
                                 line(0, 0.0, 0, None, 1)],
     {"solver": 11, "gpt": 8, "sbc": 0.0, "maxitr": 500, "tsf": 1.0, "ncycl": 1}),
    ("*CONTROL_TIMESTEP", [line(0.0, 0.9, 0, 0.0, 0.0, 0, 0, 0),
                           line(None, None, 3, None, None, 0.1, 0.2, 1),
                           line(None, 1, 1.0e-6, 2)],
     {"imscl": 3, "rmscl": 0.1, "emscl": 0.2, "ihdo": 1, "igado": 1, "dtusr": 1.0e-6,
      "dtdynv": 2}),
]


@pytest.mark.parametrize("name,cards,expected", CASES, ids=[c[0] for c in CASES])
def test_named_fields_read_their_columns(name, cards, expected):
    kw = read(name, *cards)
    for field, value in expected.items():
        if field == "rows":
            assert [dict(r) for r in kw.rows] == value
        else:
            assert kw.values[field] == value, field


@pytest.mark.parametrize("name,cards,expected", CASES, ids=[c[0] for c in CASES])
def test_round_trip_exact(name, cards, expected):
    kw = read(name, *cards)
    again = read(name, *written(kw))
    assert written(again) == written(kw)
    assert dict(again.values) == dict(kw.values)


#: The fields the draft manual added: keyword, cards in the manual's layout, {field: value}.
DRAFT_CASES = [
    ("*CONTROL_ADAPTIVE", [line(1000.0, None, 7, None, 0.0, 1e20, 4, 1),
                           line(0.5, None, None, 0.1, 1, 60, 1, 1.5), line(0.8)],
     {"adptyp": 7, "adpscl": 0.5, "adpene": 0.1, "adpdam": 1, "memory": 60, "adpmic": 1,
      "adptgen": 1.5}),
    ("*CONTROL_CONSTRAINED", [line(1, 2, 3, 12)],
     {"sprchk": 1, "sprsmd": 2, "sprsrch": 3, "skpcnrb": 12}),
    ("*CONTROL_CONTACT", [line(*range(1, 9)), line(*range(11, 19)), line(*range(21, 29)),
                          line(*range(31, 39)), line(*range(41, 49)), line(*range(51, 59)),
                          line(1, None, 2, 3, 4, 2.5e3)],
     {"irevspt": 1, "cohtiem": 2, "tieopt": 3, "strobj": 4, "defblk": 2.5e3}),
    ("*CONTROL_CPG", [line(None, 7, None, 2, None, 1, 2, 1), line(1)],
     {"ncpc": 7, "verb": 2, "nslip": 1, "ibchk": 2, "icorr": 1, "iturb": 1}),
    ("*CONTROL_DISCRETE_ELEMENT",
     [line(*range(1, 9)), line(*range(11, 19)), line(*range(21, 29)),
      line(1.0, 2.0, 3.0, None, 25.0, 293.0)],
     {"cp": 1.0, "tc": 2.0, "tfac": 3.0, "ht_coef": 25.0, "atm_tmp": 293.0}),
    ("*CONTROL_DYNAMIC_RELAXATION", [line(250, 0.001, 0.995, None, None, 0, 0.04, 1),
                                     line(0.05)],
     {"idrflg": 1, "drtmin": 0.05}),
    ("*CONTROL_FORMING_ONESTEP_AUTO_CONSTRAINT", [line(1, 11, 12, 13, 5, None, -1)],
     {"icon": 1, "node1": 11, "node2": 12, "node3": 13, "padid": 5, "idraw": -1}),
    ("*CONTROL_IMPLICIT_MODES", [line(1, 2, 3, 4), line(1, 2, 3, 1, None, 8)],
     {"nsidc": 1, "ibase": 4, "iresvec": 1, "istress": 2, "id3mode": 3, "unitsc": 1,
      "bufsiz": 8}),
    ("*CONTROL_MAT", [line(1, None, 1, 1, 1, None, 7, 8)],
     {"maef": 1, "umchk": 1, "oldintp": 1, "impcont": 1, "psmaef": 7, "rateset": 8}),
    ("*CONTROL_MPP_DECOMPOSITION_OUTDECOMP", [line(1)], {"itype": 1}),
    ("*CONTROL_PORE_AIR", [line(1.2e-9, 0.1, 5.0, 0, 1, 1)],
     {"air_rho": 1.2e-9, "optapa": 1, "pa_dr": 1}),
    ("*CONTROL_TIMESTEP", [line(0.0, 0.9, 0, 0.0, 0.0, 0, 0, 0),
                           line(None, None, 3, None, None, 0.1, 0.2, 1),
                           line(1.5e-3, 1, 1.0e-6, 2)],
     {"rmavg": 1.5e-3, "igado": 1, "dtusr": 1.0e-6, "dtdynv": 2}),
]


@pytest.mark.parametrize("name,cards,expected", DRAFT_CASES, ids=[c[0] for c in DRAFT_CASES])
def test_draft_manual_fields(name, cards, expected):
    kw = read(name, *cards)
    for field, value in expected.items():
        assert kw.values[field] == value, field
    assert written(kw) == cards
    assert written(read(name, *written(kw))) == written(kw)


def test_dynamic_relaxation_minimum_time_card_only_for_idrflg_1():
    def card1(idrflg):
        return line(250, 0.001, 0.995, None, None, 0, 0.04, idrflg)

    kw = read("*CONTROL_DYNAMIC_RELAXATION", card1(3), line(12))
    assert kw.values["idrflg"] == 3 and kw.values["drpset"] == 12
    assert "drtmin" not in kw.values
    kw = read("*CONTROL_DYNAMIC_RELAXATION", card1(1))
    assert written(kw) == [card1(1)]            # the card is optional
    kw.values["drtmin"] = 0.2
    assert written(kw)[1] == line(0.2)
    kw = read("*CONTROL_DYNAMIC_RELAXATION", card1(2), line(100, 1), line(3, 4))
    assert [dict(r) for r in kw.rows] == [{"psid": 3, "vecid": 4}] and kw.nc == 100


def test_the_old_cards_read_as_before():
    # the new columns are blank in decks written before the draft
    kw = read("*CONTROL_TIMESTEP", line(0.0, 0.9), line(), line(None, 1, 1.0e-6, 2))
    assert kw.values["rmavg"] is None and kw.values["igado"] == 1
    assert written(kw)[-1] == line(None, 1, 1.0e-6, 2)
    kw = read("*CONTROL_MAT", line(1, None, 1, 1))
    assert written(kw) == [line(1, None, 1, 1)]


def test_subcycle_mass_scaled_part_rows():
    kw = read("*CONTROL_SUBCYCLE_MASS_SCALED_PART", line(7, 1.0e-6), line(8, 2.0e-6))
    assert [(r["pid"], r["ts"]) for r in kw.rows] == [(7, 1.0e-6), (8, 2.0e-6)]
