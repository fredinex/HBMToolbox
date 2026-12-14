"""*CONTROL_* keywords of control.py added later: parse, round trip, fields, options, ids."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords import control
from HBMToolbox.DynaParser.model import ids


def _row(*values, width=10) -> str:
    return "".join(" " * width if v is None else str(v).rjust(width) for v in values)


def _read(*blocks: str):
    return DynaParser.read_string("*KEYWORD\n" + "\n".join(blocks) + "\n*END\n")


def _lines(deck) -> list[str]:
    return [ln for kw in deck.keywords if kw.name not in ("*KEYWORD", "*END")
            for ln in kw.write()]


def _kw(deck, name):
    return next(k for k in deck.keywords if k.name.upper() == name)


#: keyword -> (class, card lines, {field: value})
CASES = {
    "*CONTROL_2D_REMESHING_REGION": (
        control.Control2dRemeshingRegion,
        [_row(1, 5, 0.5), _row(2, 7)], {"ltyp": 1, "par1": 5, "par2": 0.5}),
    "*CONTROL_ACOUSTIC": (control.ControlAcoustic, [_row(1)], {"macdvp": 1}),
    "*CONTROL_ACOUSTIC_COUPLING": (
        control.ControlAcousticCoupling, [_row(4, 1.5, 0.79, 1, 0.95)],
        {"maccpl": 4, "acecf1": 1.5, "acecf4": 0.95}),
    "*CONTROL_ACOUSTIC_SPECTRAL": (
        control.ControlAcousticSpectral, [_row(8, 1, 10, 2, 4)],
        {"maseord": 8, "masehrf": 1, "masekfl": 10, "maseigx": 2, "maseplt": 4}),
    "*CONTROL_ADAPSTEP": (control.ControlAdapstep, [_row(0.1, 0.01)],
                          {"factin": 0.1, "dfactr": 0.01}),
    "*CONTROL_ADAPTIVE": (
        control.ControlAdaptive,
        [_row(1000.0, 5.0, 1, 3, 0.0, 1e20, 4, 1), _row(0.5, 2, 1, 0.1),
         _row(1, 0, 10, 1, 0.5, 0.0, 1e20, 6)],
        {"adpfreq": 1000.0, "adptyp": 1, "lcadp": 4, "ioflag": 1, "adpsize": 0.5,
         "adpass": 2, "ncfreq": 10, "lclvl": 6}),
    "*CONTROL_ADAPTIVE_CURVE": (control.ControlAdaptiveCurve, [_row(3, 2, 4, 0.3, 1)],
                                {"idset": 3, "itype": 2, "n": 4, "smin": 0.3, "itriopt": 1}),
    "*CONTROL_AIRBAG": (control.ControlAirbag, [_row(1)], {"ckerr": 1}),
    "*CONTROL_ALE": (
        control.ControlAle,
        [_row(1, 1, 2, 0.1, 0.2, 0.3, 0.4, 0.5), _row(0.0, 1e20, 1.0, 1e-06, 0, 0, 0.0, 9),
         _row(1, 50, 0, 0.0, 0.0, 0, 0.0, 0.5), _row(1, 1, 3, 1e-05)],
        {"dct": 1, "efac": 0.5, "nsidebc": 9, "nbkt": 50, "dtmufac": 0.5, "bndflx": 3,
         "minmas": 1e-05}),
    "*CONTROL_CHECK_SHELL": (control.ControlCheckShell,
                             [_row(3, 1, 1, 1, 0.25, 150.0, 0.0), _row(-2, 0)],
                             {"psid": 3, "ifauto": 1, "aratio": 0.25, "angle": 150.0}),
    "*CONTROL_COARSEN": (control.ControlCoarsen,
                         [_row(1, 8.0, 2, 5, 2.5), _row(11, 12)],
                         {"icoarse": 1, "angle": 8.0, "nseed": 2, "psid": 5, "smax": 2.5}),
    "*CONTROL_CONSTRAINED": (control.ControlConstrained, [_row(1, 2, 3)],
                             {"sprchk": 1, "sprsmd": 2, "sprsrch": 3}),
    "*CONTROL_CPG": (control.ControlCpg, [_row(None, 5, None, 1, None, 2, None, 3)],
                     {"ncpc": 5, "verb": 1, "nslip": 2, "icorr": 3}),
    "*CONTROL_CPM": (control.ControlCpm,
                     [_row(11, 5, 0, 0, 1.0, 0, 0, 1), _row(2)],
                     {"cpmout": 11, "sffdc": 1.0, "p2pmix": 1, "pmis": 2}),
    "*CONTROL_CPU": (control.ControlCpu, [_row(3600.0, 1)], {"cputim": 3600.0, "iglst": 1}),
    "*CONTROL_DISCRETE_ELEMENT": (
        control.ControlDiscreteElement,
        [_row(0.1, 0.2, 0.3, 0.4, 0.01, 0.2857, 1, 1),
         _row(0.5, 0.6, 0.7, 0.8, None, 1, 6, 2),
         _row(3, 4, None, 0.3, 0.1, 5, 1.0, 1e20), _row(1.0, 2.0, 3.0),
         _row(1, 0.1, None, 2, 20)],
        {"ndamp": 0.1, "cap": 1, "vtk": 1, "gamma": 0.5, "parallel": 2, "lnorm": 3,
         "lshear": 4, "fricd": 0.3, "dt": 1e20, "cp": 1.0, "tfac": 3.0, "idesoft": 1,
         "maxnei": 20}),
    "*CONTROL_EFG": (control.ControlEfg, [_row(1, 2, 12), _row(1, 1e-4, 0, 3, 4)],
                     {"ispline": 1, "inint": 12, "imlm": 1, "etol": 1e-4, "ssort": 4}),
    "*CONTROL_LSDA": (control.ControlLsda, [_row(3), _row(1, 2, 3)], {"npexcl": 3}),
    "*CONTROL_NONLOCAL": (control.ControlNonlocal, [_row(100)], {"mem": 100}),
    "*CONTROL_PORE_AIR": (control.ControlPoreAir, [_row(1.2e-9, 0.1, 5.0, 1, 2)],
                          {"air_rho": 1.2e-9, "air_p": 0.1, "eterm": 5.0, "optapa": 2}),
    "*CONTROL_PORE_FLUID": (
        control.ControlPoreFluid,
        [_row(1, 0.0, 2.5, 1e-9, 9810.0, 2e6, 1, 1.0),
         _row(1.0, 0.0, 0.0, 0.0, 1e-4, 1e20, 0.0, 0.0), _row(1)],
        {"atype": 1, "wtable": 2.5, "pf_rho": 1e-9, "tmf": 1.0, "targ": 1.0,
         "conmax": 1e20, "etflag": 1}),
    "*CONTROL_PZELECTRIC": (control.ControlPzelectric,
                            [_row(12, 1, 500, 1e-20, 1e-10, 1, 0)],
                            {"solver": 12, "msgitr": 1, "maxitr": 500, "epzmsg": 0}),
    "*CONTROL_REFINE_ALE": (
        control.ControlRefineAle,
        [_row(-4, 5, 2, 0, 7, 1), _row(100, 0.5, 1, 0.1, 0.0, 1e20, 2, 0.0),
         _row(50, 0.5, 2, 0.2, 0.0, 1e20, 3, 0.0)],
        {"id": -4, "type": 5, "nlvl": 2, "ibox": 7, "ntotrf": 100, "layrf": 2,
         "maxrm": 50, "mmsrm": 3}),
    "*CONTROL_REFINE_ALE2D": (
        control.ControlRefineAle2d,
        [_row(4, 5, 2, 0, 7, 1, 1), _row(100, 0.5, 1, 0.1, 0.0, 1e20, 2)],
        {"id": 4, "type": 5, "ibox": 7, "initrn": 1, "ntotrf": 100, "layrf": 2}),
    "*CONTROL_REFINE_SHELL": (
        control.ControlRefineShell,
        [_row(4, 2, 2, 7, 1), _row(100, 0.5, 1, 0.1, 0.0, 1e20, 2),
         _row(50, 0.5, 2, 0.2, 0.0, 1e20)],
        {"id": 4, "type": 2, "nlvl": 2, "ibox": 7, "ielout": 1, "maxrm": 50}),
    "*CONTROL_REFINE_SOLID": (
        control.ControlRefineSolid,
        [_row(4, 2, 2, 7, 1), _row(100, 0.5, 1, 0.1, 0.0, 1e20, 2)],
        {"id": 4, "type": 2, "ibox": 7, "ntotrf": 100, "layrf": 2}),
    "*CONTROL_REMESHING": (
        control.ControlRemeshing,
        [_row(0.1, 0.5, 1.0, 0.0, 0.0, 4, 3, 0.0), _row(1, 0, 0, 0, 1)],
        {"rmin": 0.1, "rmax": 0.5, "icurv": 4, "cid": 3, "ivt": 1, "mm": 1}),
    "*CONTROL_SEGMENTS_IN_ALE_COUPLING": (
        control.ControlSegmentsInAleCoupling, [_row(2, 6, 10, 0), _row(1, 0.5)],
        {"rankey": 2, "segset": 6, "ncychk": 10, "ninthk": 1, "conthk": 0.5}),
    "*CONTROL_SPH": (
        control.ControlSph,
        [_row(1, 4, 1e20, 3, 150, 0, 0.0, "1e+15"), _row(0, 0, 0, 0, 0, 0, 0, 100),
         _row(1, 1, 0.01, None, 1, 1)],
        {"ncbs": 1, "boxid": 4, "idim": 3, "maxv": 1e15, "isymp": 100, "ithk": 1,
         "sphsort": 1, "ishift": 1}),
    "*CONTROL_SPH_INCOMPRESSIBLE": (
        control.ControlSphIncompressible, [_row(1, 0.01, 1e20, 1e20, 1, 2, 3, 0.5)],
        {"ibndp": 1, "tavg": 0.01, "ihtc": 1, "imat": 2, "irmv": 3, "acmp": 0.5}),
    "*CONTROL_SPOTWELD_BEAM": (
        control.ControlSpotweldBeam, [_row(1, 2, 3, 1, 4, 0, 8, 1000)],
        {"lct": 1, "lcs": 2, "t_ort": 3, "prtflg": 1, "t_ors": 4, "bmsid": 8,
         "id_off": 1000}),
    "*CONTROL_STAGED_CONSTRUCTION": (
        control.ControlStagedConstruction,
        [_row(0.0, 1, 5, 9.81, 1e-06, None, 1, 1), _row(1, None, 2)],
        {"tstart": 0.0, "stgs": 1, "stge": 5, "accel": 9.81, "dordel": 1, "nopdel": 1,
         "itime": 1, "idynain": 2}),
    "*CONTROL_START": (control.ControlStart, [_row(0.5)], {"begtim": 0.5}),
    "*CONTROL_STEADY_STATE_ROLLING": (
        control.ControlSteadyStateRolling, [_row(1, 2, 3, 1, 4)],
        {"imass": 1, "lcdmu": 2, "lcdmur": 3, "ivel": 1, "scl_k": 4}),
    "*CONTROL_SUBCYCLE_MASS_SCALED_PART": (
        control.ControlSubcycleMassScaledPart, [_row(3, 1e-05), _row(4, 2e-05)],
        {"pid": 3, "ts": 1e-05}),
    "*CONTROL_SUBCYCLE_MASS_SCALED_PART_SET": (
        control.ControlSubcycleMassScaledPartSet, [_row(3, 1e-05), _row(4, 2e-05)],
        {"psid": 3, "ts": 1e-05}),
}

#: Keywords without a card.
FLAGS = {
    "*CONTROL_DEBUG": control.ControlDebug,
    "*CONTROL_MAPPING_SHIFT_BY_DT": control.ControlMappingShiftByDt,
    "*CONTROL_STRUCTURED": control.ControlStructured,
    "*CONTROL_SUBCYCLE": control.ControlSubcycle,
}


@pytest.mark.parametrize("name", CASES)
def test_cards_round_trip_and_fields(name) -> None:
    cls, cards, expected = CASES[name]
    deck = _read(name, *cards)
    assert deck.unsupported_names == []
    kw = _kw(deck, name)
    assert type(kw) is cls
    assert _lines(deck) == [name, *cards]
    for field, value in expected.items():
        if type(kw).HAS_ROWS and not type(kw).CARDS:        # a list: the first set
            assert kw.rows[0][field] == value
            continue
        assert kw.values[field] == value
        assert getattr(kw, field) == value


@pytest.mark.parametrize("name", FLAGS)
def test_flags(name) -> None:
    deck = _read(name)
    assert type(_kw(deck, name)) is FLAGS[name]
    assert _lines(deck) == [name]


def test_named_fields_are_edited_in_place() -> None:
    deck = _read("*CONTROL_CPU", _row(3600.0, 1))
    kw = _kw(deck, "*CONTROL_CPU")
    kw.cputim = 100.0
    kw.values["iglst"] = 0
    assert kw.write() == ["*CONTROL_CPU", _row(100.0, 0)]


def test_optional_cards_follow_the_write_rule() -> None:
    # card 2 blank: not written; card 3 set: the blank card 2 is written too
    deck = _read("*CONTROL_PORE_FLUID", _row(1), _row(), _row(1))
    assert _lines(deck) == ["*CONTROL_PORE_FLUID", _row(1), "", _row(1)]
    deck = _read("*CONTROL_CPM", _row(11), _row(0))
    assert _lines(deck) == ["*CONTROL_CPM", _row(11)]
    # a segments card 2 alone needs the (optional) blank card 1 before it
    deck = _read("*CONTROL_SEGMENTS_IN_ALE_COUPLING", "", _row(1, 0.5))
    assert _lines(deck) == ["*CONTROL_SEGMENTS_IN_ALE_COUPLING", "", _row(1, 0.5)]


def test_region_and_refinement_keywords_repeat() -> None:
    assert control.Control2dRemeshingRegion.compare_singleton is False
    assert control.ControlRefineSolid.compare_singleton is False
    assert control.ControlCpu.compare_singleton is True


# -- text cards ---------------------------------------------------------------

def test_units_card_text_and_scales() -> None:
    cards = ["m         ms        g         K", _row(None, None, 3600.0, width=20)]
    deck = _read("*CONTROL_UNITS", *cards)
    kw = _kw(deck, "*CONTROL_UNITS")
    assert [kw.values[n] for n in ("length", "time", "mass", "temp")] == ["m", "ms", "g", "K"]
    assert kw.values["mass_scale"] == 3600.0
    assert _lines(deck) == ["*CONTROL_UNITS", *cards]
    kw.values["time"] = "sec"
    assert kw.write()[1] == "m         sec       g         K"


@pytest.mark.parametrize("name", ["*CONTROL_EOS_USER_LIBRARY", "*CONTROL_EOS_USER_LIBRARY_ASCII"])
def test_eos_user_library(name) -> None:
    path = "/opt/libs/seslib dir/table.ascii"
    cards = [path, _row(1.0, 1.0, 1.0, 100.0), _row(1.0, 2.0, 3.0, 4.0)]
    deck = _read(name, *cards)
    kw = _kw(deck, name)
    assert type(kw) is control.ControlEosUserLibrary
    assert kw.values["path"] == path
    assert (kw.values["conp"], kw.values["sclp"]) == (100.0, 4.0)
    assert _lines(deck) == [name, *cards]
    kw.values["path"] = "other"
    assert kw.write()[1] == "other"
    assert control.ControlEosUserLibrary.option_suffixes() == ["_ASCII"]


@pytest.mark.parametrize("name,count", [("*CONTROL_REFERENCE_CONFIGURATION", 2),
                                        ("*CONTROL_REFERENCE_CONFIGURATION_ITER", 3)])
def test_reference_configuration(name, count) -> None:
    target = "/data/geometry/target_geometry_nodes.k"
    cards = [_row(25) + target, _row(2, 1.0, 0.001), "start_guess"][:count]
    deck = _read(name, *cards)
    kw = _kw(deck, name)
    assert (kw.values["maxiter"], kw.values["targetfile"]) == (25, target)
    assert kw.values["method"] == 2
    assert _lines(deck) == [name, *cards]
    active = control.ControlReferenceConfiguration.active_cards({}, name)
    assert len(active) == count
    assert control.ControlReferenceConfiguration.option_suffixes() == ["_ITER"]
    if count == 3:
        assert kw.values["iterfile"] == "start_guess"


# -- options ------------------------------------------------------------------

def test_explosive_shadow_set_option() -> None:
    deck = _read("*CONTROL_EXPLOSIVE_SHADOW_SET", _row(12))
    kw = _kw(deck, "*CONTROL_EXPLOSIVE_SHADOW_SET")
    assert kw.values["setid"] == 12
    assert _lines(deck) == ["*CONTROL_EXPLOSIVE_SHADOW_SET", _row(12)]
    plain = _read("*CONTROL_EXPLOSIVE_SHADOW")
    assert _lines(plain) == ["*CONTROL_EXPLOSIVE_SHADOW"]
    cls = control.ControlExplosiveShadow
    assert cls.option_suffixes() == ["_SET"]
    assert cls.active_cards({}, "*CONTROL_EXPLOSIVE_SHADOW") == []
    assert len(cls.active_cards({}, "*CONTROL_EXPLOSIVE_SHADOW_SET")) == 1


def test_remeshing_efg_option() -> None:
    cards = [_row(0.1, 0.5), _row(1, 2, 0, 0, 1), _row(5.0, 6.0, 7.0)]
    deck = _read("*CONTROL_REMESHING_EFG", *cards)
    kw = _kw(deck, "*CONTROL_REMESHING_EFG")
    assert kw.values["iat3"] == 7.0
    assert _lines(deck) == ["*CONTROL_REMESHING_EFG", *cards]
    cls = control.ControlRemeshing
    assert len(cls.active_cards({}, "*CONTROL_REMESHING")) == 2
    assert len(cls.active_cards({}, "*CONTROL_REMESHING_EFG")) == 3


def test_structured_term_option() -> None:
    for name in ("*CONTROL_STRUCTURED", "*CONTROL_STRUCTURED_TERM"):
        deck = _read(name)
        assert type(_kw(deck, name)) is control.ControlStructured
        assert _lines(deck) == [name]
    assert control.ControlStructured.option_suffixes() == ["_TERM"]


@pytest.mark.parametrize("name", ["*CONTROL_SUBCYCLE", "*CONTROL_SUBCYCLE_16",
                                  "*CONTROL_SUBCYCLE_16_4", "*CONTROL_SUBCYCLE_1_1",
                                  "*CONTROL_SUBCYCLE_64_8"])
def test_subcycle_k_l_forms(name) -> None:
    deck = _read(name)
    assert deck.unsupported_names == []
    assert type(_kw(deck, name)) is control.ControlSubcycle
    assert _lines(deck) == [name]


# -- ids ----------------------------------------------------------------------

def _remap(deck, kind, add):
    ids.remap_ids(deck.keywords, ids.offset(add), kinds=[kind])


def _found(deck, kind, number):
    return ids.find_references(deck.keywords, kind, [number]).references


def test_curves_of_the_cards_are_renumbered() -> None:
    deck = _read("*CONTROL_ADAPTIVE", _row(1.0, 5.0, 1, 3, 0.0, 1e20, 4, 0), _row(),
                 _row(1, 0, 10, 1, 0.5, 0.0, 1e20, 6),
                 "*CONTROL_SPOTWELD_BEAM", _row(1, 2, 3, 0, 4, 0, 0, 0),
                 "*CONTROL_STEADY_STATE_ROLLING", _row(0, 5, 6),
                 "*CONTROL_DISCRETE_ELEMENT", _row(), _row(), _row(7, 8),
                 "*CONTROL_REMESHING", _row(-9, 0.5))
    _remap(deck, ids.CURVE, 100)
    out = _lines(deck)
    assert out[1] == _row(1.0, 5.0, 1, 3, 0.0, 1e20, 104, 0)
    assert out[3] == _row(1, 0, 10, 1, 0.5, 0.0, 1e20, 106)
    assert out[5] == _row(101, 102, 103, 0, 104, 0, 0, 0)
    assert out[7] == _row(0, 105, 106)
    assert out[11] == _row(107, 108)
    assert out[13] == _row(-109, 0.5)         # a negative RMIN is a curve; the sign stays


def test_remeshing_rmin_positive_is_a_length() -> None:
    deck = _read("*CONTROL_REMESHING", _row(5, 0.5))
    _remap(deck, ids.CURVE, 100)
    assert _lines(deck)[1] == _row(5, 0.5)


def test_adaptive_lclvl_only_for_the_shell_layout() -> None:
    cards = [_row(1.0, None, 1, 3, 0.0, 1e20, 4), _row(), _row(1, 0, 10, 1, 0.5, 0.0, 1e20, 6)]
    deck = _read("*CONTROL_ADAPTIVE", *cards)
    _remap(deck, ids.CURVE, 100)
    assert _lines(deck)[1] == _row(1.0, None, 1, 3, 0.0, 1e20, 104)
    assert _lines(deck)[3] == _row(1, 0, 10, 1, 0.5, 0.0, 1e20, 106)
    # the 2D form has no such column: its card 4d is not a curve
    other = [_row(1.0, None, 8, 3, 0.0, 1e20, 4), _row(), _row(), _row(110.0, None, None, 6)]
    deck = _read("*CONTROL_ADAPTIVE", *other)
    _remap(deck, ids.CURVE, 100)
    assert _lines(deck)[1] == _row(1.0, None, 8, 3, 0.0, 1e20, 104)
    assert _lines(deck)[4] == _row(110.0, None, None, 6)


def test_adaptive_ireflg_is_a_curve_when_negative() -> None:
    deck = _read("*CONTROL_ADAPTIVE", _row(1.0, None, 1), _row(0.5, 0, -7), _row(), _row())
    _remap(deck, ids.CURVE, 100)
    assert _lines(deck)[2] == _row(0.5, 0, -107)
    deck = _read("*CONTROL_ADAPTIVE", _row(1.0, None, 1), _row(0.5, 0, 2))
    _remap(deck, ids.CURVE, 100)
    assert _lines(deck)[2] == _row(0.5, 0, 2)                 # a level count


def test_sets_boxes_and_nodes_are_renumbered() -> None:
    deck = _read("*CONTROL_ALE", _row(), _row(0.0, 1e20, 1.0, 1e-06, 0, 0, 0.0, 9),
                 "*CONTROL_SPH", _row(1, 4),
                 "*CONTROL_SEGMENTS_IN_ALE_COUPLING", _row(2, 6),
                 "*CONTROL_COARSEN", _row(1, 8.0, 0, 5), _row(11, 12),
                 "*CONTROL_SPOTWELD_BEAM", _row(0, 0, 0, 0, 0, 0, 8))
    _remap(deck, ids.NODE_SET, 10)
    _remap(deck, ids.BOX, 20)
    _remap(deck, ids.SEGMENT_SET, 30)
    _remap(deck, ids.PART_SET, 40)
    _remap(deck, ids.NODE, 50)
    _remap(deck, ids.BEAM_SET, 60)
    out = _lines(deck)
    assert out[2] == _row(0.0, 1e20, 1.0, 1e-06, 0, 0, 0.0, 19)
    assert out[4] == _row(1, 24)
    assert out[6] == _row(2, 36)
    assert out[8] == _row(1, 8.0, 0, 45)
    assert out[9] == _row(61, 62)
    assert out[11] == _row(0, 0, 0, 0, 0, 0, 68)


def test_check_shell_and_lsda_part_lists() -> None:
    deck = _read("*CONTROL_CHECK_SHELL", _row(3, 1), _row(-2, 0),
                 "*CONTROL_LSDA", _row(3), _row(1, 2, 3),
                 "*CONTROL_SUBCYCLE_MASS_SCALED_PART", _row(7, 1e-05),
                 "*CONTROL_SUBCYCLE_MASS_SCALED_PART_SET", _row(8, 1e-05))
    _remap(deck, ids.PART, 100)
    out = _lines(deck)
    assert out[1] == _row(103, 1)
    assert out[2] == _row(-2, 0)                    # negative: a part set
    assert out[4] == _row(3)                        # NPEXCL stays
    assert out[5] == _row(101, 102, 103)
    assert out[7] == _row(107, 1e-05)
    assert out[9] == _row(8, 1e-05)
    _remap(deck, ids.PART_SET, 10)
    out = _lines(deck)
    assert out[2] == _row(-12, 0)
    assert out[9] == _row(18, 1e-05)


def test_set_kind_follows_the_code_column() -> None:
    deck = _read("*CONTROL_ADAPTIVE_CURVE", _row(3, 1),
                 "*CONTROL_REFINE_SHELL", _row(-5, 2, 2, 7),
                 "*CONTROL_REFINE_SOLID", _row(6, 1, 1, 8),
                 "*CONTROL_REFINE_ALE", _row(9, 5, 1, 0, 10),
                 "*CONTROL_REFINE_ALE2D", _row(11, 4, 1, 0, 12))
    assert _found(deck, ids.SHELL_SET, 3) and _found(deck, ids.SHELL_SET, 5)
    assert _found(deck, ids.PART, 6) and not _found(deck, ids.SOLID_SET, 6)
    assert _found(deck, ids.SOLID_SET, 9)
    assert _found(deck, ids.BEAM_SET, 11)
    assert all(_found(deck, ids.BOX, n) for n in (7, 8, 10, 12))
    _remap(deck, ids.SHELL_SET, 100)
    out = _lines(deck)
    assert out[1] == _row(103, 1)
    assert out[3] == _row(-105, 2, 2, 7)             # the sign stays
    _remap(deck, ids.BOX, 50)
    assert _lines(deck)[3] == _row(-105, 2, 2, 57)


def test_remeshing_coordinate_system() -> None:
    deck = _read("*CONTROL_REMESHING", _row(0.1, 0.5, 1.0, 0.0, 0.0, 4, 3))
    _remap(deck, ids.COORDINATE, 100)
    assert _lines(deck)[1] == _row(0.1, 0.5, 1.0, 0.0, 0.0, 4, 103)


def test_2d_remeshing_region_par1_follows_ltyp() -> None:
    cards = [_row(1, 5, 0.5), _row(2, 6), _row(3, 7, 1.0), _row(4, 8), _row(5, 9, 0.1),
             _row(7, 10), _row(8, 11), _row(10, 12)]
    deck = _read("*CONTROL_2D_REMESHING_REGION", *cards)
    _remap(deck, ids.BOX, 100)
    _remap(deck, ids.PART_SET, 200)
    _remap(deck, ids.NODE_SET, 300)
    _remap(deck, ids.SHELL_SET, 400)
    _remap(deck, ids.SEGMENT_SET, 500)
    _remap(deck, ids.CURVE, 600)
    out = _lines(deck)[1:]
    assert out == [_row(1, 105, 0.5), _row(2, 206), _row(3, 7, 1.0), _row(4, 108),
                   _row(5, 309, 0.1), _row(7, 410), _row(8, 511), _row(10, 612)]


def test_explosive_shadow_set_kind_is_reported_undecided() -> None:
    deck = _read("*CONTROL_EXPLOSIVE_SHADOW_SET", _row(12))
    refs = ids.refs_for(_kw(deck, "*CONTROL_EXPLOSIVE_SHADOW_SET"))
    assert any(isinstance(r, ids.UnknownRef) for r in refs)
    plain = _read("*CONTROL_EXPLOSIVE_SHADOW")
    assert not ids.refs_for(_kw(plain, "*CONTROL_EXPLOSIVE_SHADOW"))


# -- every card of every form is named -----------------------------------------

def _pm(*values) -> str:
    return "".join(str(v).rjust(8) for v in values)


#: id -> (keyword line, card lines, {field: value} read by name)
FORMS = {
    "contact-7-cards": (
        "*CONTROL_CONTACT",
        [_row(0.1, 2.0, 1, 0, 1, 0, 1, 0), _row(0, 0, 10, 0, 4.0, 0, 0, 0),
         _row(0.3, 0.2, 0.1, 0.5, 1.5, 1.0, 0.9, 2.0),
         _row(1, 1, 1, 1, 1, 1, 0.5, 1),
         _row(-5, 1, 1, 2e-3, 1.5, 1, 0.4, 1),
         _row(1, 1, 1, 1, 1, None, 0.5, 1),
         _row(1, None, 1, 2, 3)],
        {"sfric": 0.3, "vfc": 0.5, "th": 1.5, "ptscl": 2.0, "spothin": 0.5, "dir_tie": 1,
         "isym": -5, "rwgdth": 2e-3, "swradf": 0.4, "ithoff": 1, "shltrw": 0.5,
         "igactc": 1, "irevspt": 1, "cohtiem": 1, "tieopt": 2, "strobj": 3}),
    "energy": ("*CONTROL_ENERGY", [_row(2, 2, 2, 2, 2, 2, 2, 2)],
               {"irgen": 2, "maten": 2, "drlen": 2, "disen": 2}),
    "hourglass": ("*CONTROL_HOURGLASS", [_row(4, 0.1)], {"ihq": 4, "qh": 0.1}),
    "hourglass-936": ("*CONTROL_HOURGLASS_936", [_row(4, 0.1)], {"ihq": 4, "qh": 0.1}),
    "output-6-cards": (
        "*CONTROL_OUTPUT",
        [_row(1, 0, 0, 0, 0.5, 0, 100, 5000),
         _row(1, 1, 2, 50, 0, 0.01, 1, 1),
         _row(2, 0, 1, 1, 0, 1, 10.0, 1),
         _row(1, 1, 1, 1, 1, 1, 1, 1),
         _row(1, 2, 3, 4, 5, 6, 7),
         _row(1, 2, 3)],
        {"opifs": 0.5, "iprtf": 1, "gmdt": 0.01, "eocs": 1, "cdetol": 10.0, "igeom": 1,
         "engout": 1, "isfcnt": 7, "insf": 1, "ielogkey": 1, "ielogsol": 3}),
    "rigid-2-cards": ("*CONTROL_RIGID",
                      [_row(0, 0, 0, 0, 0, 0, 0, 0), _row(1, 1e-3, 2e-3, 3.0, 4.0, 1)],
                      {"norbic": 1, "gjadstf": 1e-3, "gjadvsc": 2e-3, "tjadstf": 3.0,
                       "tjadvsc": 4.0, "rcvlr2d": 1}),
    "shell-5-cards": (
        "*CONTROL_SHELL",
        [_row(20.0, 1, -1, 1, 2, 2, 1, 0), _row(1.0, 1, 1, 1, 1),
         _row(4, 5, 1, 1, 1, 30.0, 1.5, 2),
         _row(1, 1, 6, 1, 1, 7, 0.5, 1), _row(1, 8, 1, 1)],
        {"rotascl": 1.0, "thshel": 1, "pstupd": 4, "sidt4tu": 5, "irquad": 1,
         "w_mode": 30.0, "stretch": 1.5, "icrq": 2, "nfail1": 1, "psnfail": 6,
         "drcpsid": 7, "drcprm": 0.5, "intperr": 1, "drcmth": 1, "lispsid": 8,
         "nlocdt": 1, "iswshl": 1}),
    "solid-3-cards": ("*CONTROL_SOLID",
                      [_row(1, 0, 4, 1, 3, 0.1, 0, 1), _pm(*range(1, 11)), _row(1, 1, 12)],
                      {"psfail": 3, "t10jtol": 0.1, "pm1": 1, "pm10": 10, "tet13v": 1,
                       "rinrt": 1, "coheqc": 12}),
    "solution": ("*CONTROL_SOLUTION", [_row(0, 0, 0, 100, 0, 1, 0, 1)],
                 {"lcint": 100, "crvp": 1}),
    "timestep-3-cards": (
        "*CONTROL_TIMESTEP",
        [_row(0.0, 0.9), _row(0.1, 5, -3, None, None, 0.5, 0.2, 1),
         _row(None, 1, 1e-6, 1)],
        {"dt2msf": 0.1, "dt2mslc": 5, "imscl": -3, "rmscl": 0.5, "ihdo": 1, "igado": 1,
         "dtusr": 1e-6, "dtdynv": 1}),
    # ADPTYP picks the cards: 1, 2, 4 shells; 7 solids (ADPDAM > 1 one card more); |8| 2D
    "adaptive-shell-1": (
        "*CONTROL_ADAPTIVE",
        [_row(1000.0, 5.0, 1, 3, 0.0, 1e20, 4, 1), _row(0.5, 2, 1, 0.1, 0.3, 80, 1, 5000),
         _row(1, 0, 10, 1, 0.5, 0.0, 1e20, 6),
         _row(None, None, None, None, None, 1, None, 1), _row(60)],
        {"adpfreq": 1000.0, "adpth": 0.3, "orient": 1, "maxel": 5000, "iadpn90": 1,
         "adpctl": 0.5, "cdeath": 1e20, "d3trace": 1, "ifsand": 1, "inmemry": 60}),
    "adaptive-shell-4": (
        "*CONTROL_ADAPTIVE",
        [_row(1.0, 5.0, 4), _row(), _row(), _row(None, None, None, None, 3, 1), _row(7)],
        {"adptyp": 4, "adperr": 3, "d3trace": 1, "inmemry": 7}),
    "adaptive-solid-7": (
        "*CONTROL_ADAPTIVE",
        [_row(1.0, None, 7, None, 0.0, 1e20, 2, 1), _row(0.5, None, None, 0.1, 1, 70),
         _row(), _row(None, None, None, None, None, 1, 2), _row(9)],
        {"adpd3p": 1, "adpscl": 0.5, "adpene": 0.1, "adpdam": 1, "memory": 70,
         "d3trace": 1, "iadpcf": 2, "inmemry": 9}),
    "adaptive-solid-7-damage": (
        "*CONTROL_ADAPTIVE",
        [_row(1.0, None, 7), _row(0.5, None, None, 0.1, 2, 70), _row(0.8),
         _row(None, None, None, None, None, 1, 2), _row(9)],
        {"adpdam": 2, "dam1": 0.8, "d3trace": 1, "iadpcf": 2, "inmemry": 9}),
    "adaptive-2d--8": (
        "*CONTROL_ADAPTIVE",
        [_row(1.0, 5.0, -8, 3, 0.0, 1e20, 2), _row(0.5, 1, None, None, None, 60, None, 900),
         _row(), _row(110.0, None, None, 1, None, 1), _row(4)],
        {"adptyp": -8, "adpsize": 0.5, "memory": 60, "maxel": 900, "cnla": 110.0,
         "mmm2d": 1, "d3trace": 1, "inmemry": 4}),
    "dynamic-relaxation-plain": (
        "*CONTROL_DYNAMIC_RELAXATION", [_row(250, 0.001, 0.995, None, None, 0, 0.04, 1)],
        {"idrflg": 1}),
    "dynamic-relaxation-part-set": (
        "*CONTROL_DYNAMIC_RELAXATION", [_row(250, 0.001, 0.995, None, None, 0, 0.04, -3),
                                        _row(12)],
        {"idrflg": -3, "drpset": 12}),
    "dynamic-relaxation-geometry": (
        "*CONTROL_DYNAMIC_RELAXATION", [_row(250, 0.001, 0.995, None, None, 0, 0.04, 2),
                                        _row(100, 2), _row(3, 4), _row(5, 6)],
        {"idrflg": 2, "nc": 100, "np": 2}),
}


def _kw_of(name, cards):
    deck = _read(name, *cards)
    assert deck.unsupported_names == []
    return deck, _kw(deck, name)


@pytest.mark.parametrize("form", FORMS)
def test_every_card_of_a_form_is_named(form) -> None:
    from HBMToolbox.DynaParser.keywords.control_protocol import unnamed_cards

    name, cards, expected = FORMS[form]
    deck, kw = _kw_of(name, cards)
    assert unnamed_cards(kw) == []
    assert _lines(deck) == [name, *cards]
    for field, value in expected.items():
        assert kw.values[field] == value, field
        assert getattr(kw, field) == value, field


@pytest.mark.parametrize("name", CASES)
def test_the_cases_have_no_unnamed_card(name) -> None:
    from HBMToolbox.DynaParser.keywords.control_protocol import unnamed_cards

    _, kw = _kw_of(name, CASES[name][1])
    assert unnamed_cards(kw) == []


def test_the_rows_of_a_dynamic_relaxation_geometry() -> None:
    name, cards, _ = FORMS["dynamic-relaxation-geometry"]
    deck, kw = _kw_of(name, cards)
    assert [dict(r) for r in kw.rows] == [{"psid": 3, "vecid": 4}, {"psid": 5, "vecid": 6}]
    kw.rows.append({"psid": 7, "vecid": 8})
    assert kw.np == 3
    assert kw.write()[-1] == _row(7, 8)
    del kw.rows[0]
    assert (kw.np, len(kw.rows)) == (2, 2)
    # with another IDRFLG the cards after card 1 are another card, not geometry sets
    kw.idrflg = 3
    assert "drpset" in kw.values and "np" not in kw.values
    assert kw.rows == []


def test_adaptive_changing_adptyp_lays_the_other_cards() -> None:
    _, kw = _kw_of("*CONTROL_ADAPTIVE", [_row(1.0, 5.0, 1, 3, 0.0, 1e20, 4, 1)])
    kw.adptyp = 7
    assert "adpd3p" in kw.values and "ioflag" not in kw.values
    assert kw.lcadp == 4 and kw.adpfreq == 1.0
    kw.values.update({"adpdam": 2, "dam1": 0.7, "adpscl": 0.5})
    assert [k for k in kw.values.keys() if k in ("adpdam", "dam1")] == ["adpdam", "dam1"]
    assert kw.write()[2:] == [_row(0.5, None, None, None, 2), _row(0.7)]
    kw.adpdam = 0                              # no DAM1 card any more
    assert "dam1" not in kw.values


def test_hourglass_936_option() -> None:
    assert control.ControlHourglass.option_suffixes() == ["_936"]
    deck = _read("*CONTROL_HOURGLASS_936", _row(4, 0.1))
    assert type(_kw(deck, "*CONTROL_HOURGLASS_936")) is control.ControlHourglass


def test_the_ids_of_the_named_cards_are_found_and_renumbered() -> None:
    deck = _read(
        "*CONTROL_SHELL", _row(20.0), _row(), _row(-4, 5), _row(0, 0, 6, 0, 0, 7, -8),
        _row(0, 9),
        "*CONTROL_SOLID", _row(0, 0, 4, 1, 3),
        "*CONTROL_TIMESTEP", _row(), _row(None, 12, -13),
        "*CONTROL_CONTACT", _row(), _row(), _row(), _row(), _row(-14),
        "*CONTROL_DYNAMIC_RELAXATION", _row(250, 0.001, 0.995, None, None, 0, 0.04, 2),
        _row(100, 1), _row(15, 16),
        "*CONTROL_ALE", _row(), _row(), _row(0, -17, 0, 0, 0, -18))
    _remap(deck, ids.PART_SET, 100)
    _remap(deck, ids.CURVE, 200)
    _remap(deck, ids.NODE_SET, 300)
    _remap(deck, ids.VECTOR, 400)
    out = _lines(deck)
    assert out[3] == _row(-104, 105)                              # PSTUPD, SIDT4TU
    assert out[4] == _row(0, 0, 106, 0, 0, 107, -208)            # PSNFAIL, DRCPSID, DRCPRM
    assert out[5] == _row(0, 109)                                 # LISPSID
    assert out[7] == _row(0, 0, 4, 1, 103)                        # PSFAIL
    assert out[10] == _row(None, 212, -113)                       # DT2MSLC, -IMSCL
    assert out[16] == _row(-314)                                  # ISYM: a node set
    assert out[20] == _row(115, 416)                              # PSID, VECID
    assert out[24] == _row(0, -217, 0, 0, 0, -218)                # NBKT, MMGPREF
