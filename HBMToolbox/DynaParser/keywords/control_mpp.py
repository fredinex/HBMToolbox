"""*CONTROL_* keywords (mpp group): see control.py for the base class."""

from __future__ import annotations

from ..core.registry import register
from .control import _cf, _ControlKeyword, _text_card


class _MppKeyword(_ControlKeyword):
    """A ``*CONTROL_MPP_*`` keyword; its ``OPTIONS`` (``_LOCAL`` ...) add no card."""


class _MppFlag(_MppKeyword):
    """A keyword without parameters: its presence is the setting."""

    NO_CARDS = True


# -- contact / decomposition lists ------------------------------------------
@register
class ControlMppContactGroupable(_MppKeyword):
    """``*CONTROL_MPP_CONTACT_GROUPABLE`` (one card: GRP, a sum of flags)."""

    keyword = "*CONTROL_MPP_CONTACT_GROUPABLE"
    CARDS = [_cf("grp")]


@register
class ControlMppDecompositionAdjustMtypeCost(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_ADJUST_MTYPE_COST`` (one card per material
    type: TYPEID, A, B; new cost = A x cost + B)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_ADJUST_MTYPE_COST"
    compare_singleton = False
    ROW_CARDS = (_cf("typeid", "a", "b"),)


@register
class ControlMppDecompositionAdjustPartCost(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_ADJUST_PART_COST`` (one card per part:
    PID, A, B; new cost = A x cost + B)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_ADJUST_PART_COST"
    compare_singleton = False
    ROW_CARDS = (_cf("pid", "a", "b"),)


@register
class ControlMppDecompositionArrangeParts(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_ARRANGE_PARTS[_LOCAL]`` (one card per
    region: ID, TYPE, NPROC, FRSTP, NPTOT).

    TYPE says what ID is: 0 / 10 / 20 a part, 1 / 11 / 21 a part set.
    """

    keyword = "*CONTROL_MPP_DECOMPOSITION_ARRANGE_PARTS"
    OPTIONS = ("_LOCAL",)
    compare_singleton = False
    ROW_CARDS = (_cf("id", "type", "nproc", "frstp", "nptot"),)


@register
class ControlMppDecompositionAutomatic(_MppFlag):
    """``*CONTROL_MPP_DECOMPOSITION_AUTOMATIC`` -- flag only."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_AUTOMATIC"


@register
class ControlMppDecompositionBagref(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_BAGREF`` (optional cards of up to eight
    airbag reference geometry ids; no card: all bags)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_BAGREF"
    compare_singleton = False
    ROW_CARDS = (_cf(*(f"bagid{i}" for i in range(1, 9))),)


@register
class ControlMppDecompositionCheckSpeed(_MppFlag):
    """``*CONTROL_MPP_DECOMPOSITION_CHECK_SPEED`` -- flag only."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_CHECK_SPEED"


@register
class ControlMppDecompositionContactDistribute(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_CONTACT_DISTRIBUTE[_LOCAL]`` (ID1-ID5
    contact interfaces to spread over all processors)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_CONTACT_DISTRIBUTE"
    OPTIONS = ("_LOCAL",)
    compare_singleton = False
    ROW_CARDS = (_cf("id1", "id2", "id3", "id4", "id5"),)


@register
class ControlMppDecompositionContactIsolate(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_CONTACT_ISOLATE`` (ID1-ID5 contact
    interfaces to keep on one processor)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_CONTACT_ISOLATE"
    compare_singleton = False
    ROW_CARDS = (_cf("id1", "id2", "id3", "id4", "id5"),)


@register
class ControlMppDecompositionDeformedGeometry(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_DEFORMED_GEOMETRY`` (optional card: SPH)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_DEFORMED_GEOMETRY"
    REQUIRED = 0
    CARDS = [_cf("sph")]


@register
class ControlMppDecompositionDisableUnrefCurves(_MppFlag):
    """``*CONTROL_MPP_DECOMPOSITION_DISABLE_UNREF_CURVES`` -- flag only."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_DISABLE_UNREF_CURVES"


@register
class ControlMppDecompositionDistributeAleElements(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_DISTRIBUTE_ALE_ELEMENTS`` (optional card:
    OVERLAP)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_DISTRIBUTE_ALE_ELEMENTS"
    REQUIRED = 0
    CARDS = [_cf("overlap")]


@register
class ControlMppDecompositionDistributeSphElements(_MppFlag):
    """``*CONTROL_MPP_DECOMPOSITION_DISTRIBUTE_SPH_ELEMENTS`` -- flag only."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_DISTRIBUTE_SPH_ELEMENTS"


@register
class ControlMppDecompositionElcost(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_ELCOST`` (one card: ITYPE)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_ELCOST"
    CARDS = [_cf("itype")]


@register
class ControlMppDecompositionFile(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_FILE[_READ|_WRITE]`` (one A80 card: NAME)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_FILE"
    OPTIONS = ("_READ", "_WRITE")
    CARDS = [_text_card("name")]


@register
class ControlMppDecompositionFlagStressStrainCurve(_MppFlag):
    """``*CONTROL_MPP_DECOMPOSITION_FLAG_STRESS_STRAIN_CURVE`` -- flag only."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_FLAG_STRESS_STRAIN_CURVE"


@register
class ControlMppDecompositionMethod(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_METHOD`` (one A80 card: NAME, ``RCB`` or
    ``GREEDY``)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_METHOD"
    CARDS = [_text_card("name")]


@register
class ControlMppDecompositionNodistributeDesElements(_MppFlag):
    """``*CONTROL_MPP_DECOMPOSITION_NODISTRIBUTE_DES_ELEMENTS`` -- flag only."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_NODISTRIBUTE_DES_ELEMENTS"


@register
class ControlMppDecompositionNumproc(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_NUMPROC`` (one card: N)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_NUMPROC"
    CARDS = [_cf("n")]


@register
class ControlMppDecompositionOutdecomp(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_OUTDECOMP`` (one card: the manual's table
    names the variable TYPE, its description ITYPE; read as ``type``)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_OUTDECOMP"
    CARDS = [_cf("type")]


@register
class ControlMppDecompositionPartsDistribute(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_PARTS_DISTRIBUTE[_LOCAL]`` (cards of up to
    eight ids: positive a part, negative a part set; one region)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_PARTS_DISTRIBUTE"
    OPTIONS = ("_LOCAL",)
    compare_singleton = False
    ROW_CARDS = (_cf(*(f"id{i}" for i in range(1, 9))),)


@register
class ControlMppDecompositionPartsetDistribute(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_PARTSET_DISTRIBUTE[_LOCAL]`` (cards of up
    to eight part set ids)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_PARTSET_DISTRIBUTE"
    OPTIONS = ("_LOCAL",)
    compare_singleton = False
    ROW_CARDS = (_cf(*(f"id{i}" for i in range(1, 9))),)


@register
class ControlMppDecompositionRcblog(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_RCBLOG`` (one A80 card: FILENAME)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_RCBLOG"
    CARDS = [_text_card("filename")]


@register
class ControlMppDecompositionRedecomposition(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_REDECOMPOSITION[_ONCE]`` (one card: FREQ,
    DEFGEO, WEIGHT, REMSPH, STIME, SAMPT)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_REDECOMPOSITION"
    OPTIONS = ("_ONCE",)
    CARDS = [_cf("freq", "defgeo", "weight", "remsph", "stime", "sampt")]


@register
class ControlMppDecompositionScaleContactCost(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_SCALE_CONTACT_COST`` (SF and up to 15
    contact interface ids; a second card continues the ids from column 1)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_SCALE_CONTACT_COST"
    compare_singleton = False
    CARDS = [_cf("sf", *(f"id{i}" for i in range(1, 8)))]
    #: The second card, when more than seven interfaces are scaled (15 at most).
    ROW_CARDS = (_cf(*(f"id{i}" for i in range(8, 16))),)


@register
class ControlMppDecompositionScaleFactorSph(_MppKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_SCALE_FACTOR_SPH`` (one card: SF)."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_SCALE_FACTOR_SPH"
    CARDS = [_cf("sf")]


@register
class ControlMppDecompositionShow(_MppFlag):
    """``*CONTROL_MPP_DECOMPOSITION_SHOW`` -- flag only."""

    keyword = "*CONTROL_MPP_DECOMPOSITION_SHOW"


# -- I/O, material driver, pfile, rebalance ----------------------------------
@register
class ControlMppIoNotiedio(_MppFlag):
    """``*CONTROL_MPP_IO_NOTIEDIO`` -- flag only."""

    keyword = "*CONTROL_MPP_IO_NOTIEDIO"


@register
class ControlMppIoSwapbytes(_MppFlag):
    """``*CONTROL_MPP_IO_SWAPBYTES`` -- flag only."""

    keyword = "*CONTROL_MPP_IO_SWAPBYTES"


@register
class ControlMppMaterialModelDriver(_MppFlag):
    """``*CONTROL_MPP_MATERIAL_MODEL_DRIVER`` -- flag only."""

    keyword = "*CONTROL_MPP_MATERIAL_MODEL_DRIVER"


@register
class ControlMppPfile(_ControlKeyword):
    """``*CONTROL_MPP_PFILE`` -- the lines of an MPP ``p=`` file, up to the next
    keyword. Free text (a command language of its own, not cards): kept verbatim
    in :attr:`lines`."""

    keyword = "*CONTROL_MPP_PFILE"
    FREE_TEXT = True
    compare_singleton = False
    compare_collections = {"lines": "position"}


@register
class ControlMppRebalance(_MppKeyword):
    """``*CONTROL_MPP_REBALANCE`` (one card: NCYCLE, ICOOR, ICOST, THRES)."""

    keyword = "*CONTROL_MPP_REBALANCE"
    CARDS = [_cf("ncycle", "icoor", "icost", "thres")]


@register
class ControlRefineMppDistribution(_MppKeyword):
    """``*CONTROL_REFINE_MPP_DISTRIBUTION`` (one card: ID, DX, DY, DZ, EX, EY,
    EZ; ID = -NTOTRF of ``*CONTROL_REFINE_ALE``)."""

    keyword = "*CONTROL_REFINE_MPP_DISTRIBUTION"
    CARDS = [_cf("id", "dx", "dy", "dz", "ex", "ey", "ez")]
