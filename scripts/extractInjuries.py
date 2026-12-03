#!/usr/bin/env python3
"""Compute injury criteria (HIC, BrIC, CSDM, MPS, PVP, rib fracture) from LS-DYNA results.

Usage
-----
    python scripts/extractInjuries.py -b BINOUT [--metric ...] [options]

By default every metric whose inputs are available is computed. Restrict the
selection with one or more ``--metric`` flags, e.g. ``--metric hic --metric bric``
or ``--metric csdm`` to compute only those.

HIC and BrIC are read from the ``nodout`` channels of a head node (``--node``).
CSDM additionally needs the keyword deck (``-m``) -- to find the brain elements
of the given parts (``--part``) and to compute their volumes -- and element
strains in the binout ``elout/solid`` branch.

Rib fracture (``ribfx``) needs the deck and one rib definition each via either a
``*SET`` (``--rib-set``) or the cortical part id(s) (``--rib-parts``, one rib per
flag, e.g. ``--rib-parts 100`` or ``--rib-parts 200,201``), plus the occupant
``--age``: each rib's cortical shells give a mid-plane peak strain (optionally
``--rib-mps-filter`` MPS95/MPS98), which the ``--rib-model`` risk function
(Larsson21 by default) maps to a per-rib
fracture probability, aggregated into the expected number of fractured ribs and
the requested ``--nfr`` endpoints (e.g. P(NFR>=3)). Several ``--age`` values may
be given (repeat the flag or comma-separate); the risk is evaluated for each and,
with ``--plot``, drawn as one bar per age within each NFR group.

MPS (``mps``) is the peak first principal strain over the selected parts
(``--mps-part``) -- similar to CSDM but without volume weighting and without a
cumulative damage concept. The raw maximum over all elements and time steps is
reported; ``--mps-filter MPS95`` / ``--mps-filter MPS98`` reduce it to the 95th /
98th percentile of per-element peak strains, damping single-element outliers.
An optional ``--mps-threshold`` marks a pass / fail limit on the plot and in the
output.

PVP (``pvp``) is the peak virtual power -- the peak rate of mechanical work per
unit volume (stress x strain rate) over the selected solid parts (``--pvp-part``,
needs ``-m/--model``). ``--pvp-variant`` picks the formulation (``tensor`` for the
full ``σ:ε̇`` contraction, ``principal`` for ``σ₁·ε̇₁``); ``--pvp-filter``
MPS95/MPS98 damps single-element outliers like MPS does. The value is reported in
model units and in W/m³; ``--pvp-threshold`` (model units) marks a pass / fail
limit. Because ``elout`` has no strain-rate channel the rate is differentiated
from the strain history, so the value depends on the output interval and
``--pvp-cfc`` can pre-filter the noise that differentiation amplifies.

Cross-section force/moment (``secforc``) reads the resultant force and moment
magnitudes at a specific cross-section from the ``secforc`` database (requires
``*DATABASE_SECFORC`` and ``*DATABASE_CROSS_SECTION_*`` in the input deck).
Pass ``--section-id`` to select the cross-section and optionally ``--force-limit``
and/or ``--moment-limit`` to mark pass/fail thresholds.

Example
-------
::

    # HIC + BrIC + CSDM + MPS for the same brain parts at MPS95 with a 0.25 limit:
    python scripts/extractInjuries.py -b binout0000 -m model.k \\
        --node 100000 --part 700 --part 701 \\
        --mps-part 700 --mps-part 701 --mps-filter MPS95 --mps-threshold 0.25

    # MPS only (no head node needed):
    python scripts/extractInjuries.py -b binout0000 -m model.k \\
        --metric mps --mps-part 700 --mps-part 701 --mps-filter MPS95 \\
        --mps-threshold 0.25 --plot

    # PVP (peak virtual power) for the same brain parts, principal formulation:
    python scripts/extractInjuries.py -b binout0000 -m model.k \\
        --metric pvp --pvp-part 700 --pvp-part 701 --pvp-variant principal \\
        --pvp-filter MPS95

    # Cross-section 101 with a force and moment limit:
    python scripts/extractInjuries.py -b binout0000 \\
        --metric secforc --section-id 101 --force-limit 5000 --moment-limit 1000

    # Tibia Index for section 201 (50th pct male, kg-mm-ms: Fc=35.9 kN, Mc=225 N·m):
    python scripts/extractInjuries.py -b binout0000 \\
        --metric tibia --tibia-section 201 --tibia-fc 35900 --tibia-mc 225000

    # Chest deflection, sternum node 5001 against spine node 5002 (one point):
    python scripts/extractInjuries.py -b binout0000 \\
        --metric chest --chest-pair 5001:5002 --chest-limit 63

    # ... or at four points (upper left/right, lower left/right) -- Dmax:
    python scripts/extractInjuries.py -b binout0000 --metric chest \\
        --chest-pair 5011:5021 --chest-pair 5012:5021 \\
        --chest-pair 5013:5022 --chest-pair 5014:5022

With ``--plot`` the selected curves are also drawn: the HIC acceleration with
its maximising window, the BrIC angular-velocity components, the CSDM damaged
volume / fraction over time, the MPS / PVP running peak, and a rib-fracture bar
plot of the risk for each requested NFR endpoint. ``--plot-file PATH`` saves the
figure instead of showing it.

The binout database is usually split over several files; naming one member
(``-b binout0000``) reads the whole family. You can also pass an explicit glob,
e.g. ``-b 'binout*'`` (quote it so the shell does not expand it).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow running as a plain script (``python scripts/extractInjuries.py``) without
# an editable install: Python only puts this script's own directory on sys.path,
# so add the repo root too, making the HBMToolbox package importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from HBMToolbox.InjuryExtractor import (  # noqa: E402
    KG_MM_MS,
    T_MM_S,
    BricSpec,
    ChestDeflectionSpec,
    CsdmSpec,
    DamageSpec,
    HicSpec,
    InjuryExtractor,
    MpsSpec,
    PvpSpec,
    RibfxSpec,
    SecforcSpec,
    TibiaIndexSpec,
)
from HBMToolbox.InjuryExtractor.criteria import (  # noqa: E402
    RibFractureResult,
    SecforcResult,
    TibiaIndexResult,
)
from HBMToolbox.Tools import Binout, expand_family  # noqa: E402

log = logging.getLogger("extract_injury")

#: The injury metrics this script can compute, in report order.
ALL_METRICS = ("hic", "bric", "damage", "csdm", "mps", "pvp", "ribfx",
               "secforc", "tibia", "chest")

#: Per-metric prerequisites. Each entry is ``(attrs, flag)``: the requirement is
#: met when *any* of the argparse attributes in ``attrs`` is set (so a metric can
#: accept alternative inputs, e.g. ribfx takes --rib-set or --rib-parts). ``flag``
#: is the human-readable name(s) shown when the requirement is missing. Used both
#: to infer the default selection and to validate an explicit ``--metric``.
METRIC_REQUIREMENTS = {
    "hic": [(("node",), "--node")],
    "bric": [(("node",), "--node")],
    "damage": [(("node",), "--node")],
    "csdm": [(("part",), "--part"), (("model",), "-m/--model")],
    "mps": [(("mps_part",), "--mps-part"), (("model",), "-m/--model")],
    "pvp": [(("pvp_part",), "--pvp-part"), (("model",), "-m/--model")],
    "ribfx": [(("rib_set", "rib_parts"), "--rib-set or --rib-parts"),
              (("ages",), "--age"), (("model",), "-m/--model")],
    "secforc": [(("section_id",), "--section-id")],
    "tibia": [(("tibia_section",), "--tibia-section"),
              (("tibia_fc",), "--tibia-fc"),
              (("tibia_mc",), "--tibia-mc")],
    "chest": [(("chest_pairs",), "--chest-pair")],
}


def _part_group(text: str) -> list[int]:
    """Parse one ``--rib-parts`` value (e.g. ``"200,201"`` or ``"200 201"``)."""
    pids = [int(token) for token in text.replace(",", " ").split()]
    if not pids:
        raise argparse.ArgumentTypeError("expected at least one part id")
    return pids


def _node_pair(text: str) -> tuple[int, int]:
    """Parse one ``--chest-pair`` value, ``CHEST:SPINE`` (e.g. ``"5001:5002"``)."""
    try:
        chest, spine = (int(token) for token in text.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected CHEST:SPINE node ids, got {text!r}") from None
    return chest, spine


def _age_group(text: str) -> list[float]:
    """Parse one ``--age`` value (e.g. ``"45"`` or ``"25,45,75"``) into ages."""
    ages = [float(token) for token in text.replace(",", " ").split()]
    if not ages:
        raise argparse.ArgumentTypeError("expected at least one age")
    return ages


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])

    inputs = parser.add_argument_group("inputs")
    inputs.add_argument("-b", "--binout", required=True,
                        help="binout file to read (may be a glob, e.g. 'binout*')")
    inputs.add_argument("-m", "--model", help="keyword deck (needed for CSDM)")
    inputs.add_argument("--id-offset", dest="id_offset", type=int, default=0,
                        metavar="N",
                        help="added to the model ids given below to reach the "
                             "ones in the binout (default: 0). Use it when the "
                             "model was included into a larger one with "
                             "*INCLUDE_TRANSFORM, which shifts every node, "
                             "element and section id the solver then writes. "
                             "Part and *SET ids are resolved through the model "
                             "and are not offset.")
    inputs.add_argument("--unit-system", dest="unit_system",
                        choices=["kg-mm-ms", "t-mm-s"], default="kg-mm-ms",
                        help="consistent unit system of the binout database "
                             "(default: kg-mm-ms). Sets the defaults for g, "
                             "time-unit, HIC window, and BrIC critical velocities; "
                             "override per-metric with --g / --time-unit / --window.")

    selection = parser.add_argument_group("metric selection")
    selection.add_argument("--metric", choices=ALL_METRICS, action="append",
                           dest="metrics",
                           metavar="{hic,bric,damage,csdm,mps,pvp,ribfx,"
                                   "secforc,tibia,chest}",
                           help="metric to compute; repeat for several "
                                "(default: every metric whose inputs are given)")

    head = parser.add_argument_group("HIC / BrIC (head node)")
    head.add_argument("--node", type=int,
                      help="head node id (for HIC and BrIC)")
    head.add_argument("--window", type=float, default=None,
                      help="HIC window in model time units (default: from --unit-system; "
                           "15 ms for kg-mm-ms, 0.015 s for t-mm-s)")
    head.add_argument("--g", type=float, default=None,
                      help="value of 1 g in the model's accel units (default: from "
                           "--unit-system; 9.81e-3 mm/ms² for kg-mm-ms, "
                           "9810 mm/s² for t-mm-s)")
    head.add_argument("--time-unit", type=float, default=None, dest="time_unit",
                      help="seconds per model time unit (default: from --unit-system; "
                           "1e-3 for ms, 1.0 for s)")
    head.add_argument("--cfc", type=int, default=None,
                      help="optional SAE J211 CFC class to filter signals")

    dmg = parser.add_argument_group("DAMAGE (head node)")
    dmg.add_argument("--damage-cfc", type=int, default=60, dest="damage_cfc",
                     help="SAE J211 CFC class for the DAMAGE angular "
                          "velocities (default 60, as Euro NCAP TB 035 asks; "
                          "0 filters nothing). Separate from --cfc because "
                          "DAMAGE differentiates the channel and HIC does not.")
    dmg.add_argument("--damage-window", type=float, nargs=2, default=None,
                     dest="damage_window", metavar=("START", "END"),
                     help="Interval to evaluate, in model time units. Euro NCAP "
                          "measures T0 to at most 200 ms, stopping at a "
                          "secondary head contact; the default rates the whole "
                          "run, which is not the protocol.")

    brain = parser.add_argument_group("CSDM (brain elements)")
    brain.add_argument("--part", type=int, action="append", default=[],
                       help="brain part id (repeat for several)")
    brain.add_argument("--threshold", type=float, default=0.15,
                       help="CSDM maximum-principal-strain threshold "
                            "(default: 0.15, the level the published scale "
                            "belongs to)")

    mps_grp = parser.add_argument_group("MPS criterion (peak first principal strain)")
    mps_grp.add_argument("--mps-part", type=int, action="append", default=[],
                         dest="mps_part",
                         help="part id to include in the MPS criterion "
                              "(repeat for several; needs -m/--model)")
    mps_grp.add_argument("--mps-threshold", type=float, default=None,
                         dest="mps_threshold",
                         help="pass/fail threshold for the MPS value (optional)")
    mps_grp.add_argument("--mps-filter", dest="mps_filter", default="none",
                         choices=["none", "MPS95", "MPS98"],
                         help="element-peak reduction for MPS criterion "
                              "(default: none = max; MPS95/MPS98 = 95th/98th "
                              "percentile of per-element peak strains)")

    pvp_grp = parser.add_argument_group("PVP criterion (peak virtual power)")
    pvp_grp.add_argument("--pvp-part", type=int, action="append", default=[],
                         dest="pvp_part",
                         help="part id to include in the PVP criterion "
                              "(repeat for several; needs -m/--model)")
    pvp_grp.add_argument("--pvp-threshold", type=float, default=None,
                         dest="pvp_threshold",
                         help="pass/fail threshold for the PVP value, in model "
                              "units (optional; compare result.value_si for W/m³)")
    pvp_grp.add_argument("--pvp-filter", dest="pvp_filter", default="none",
                         choices=["none", "MPS95", "MPS98"],
                         help="element-peak reduction for the PVP criterion "
                              "(default: none = max; MPS95/MPS98 = 95th/98th "
                              "percentile of per-element peak power)")
    pvp_grp.add_argument("--pvp-variant", dest="pvp_variant", default="tensor",
                         choices=["tensor", "principal"],
                         help="PVP formulation: tensor (full σ:ε̇ contraction) or "
                              "principal (σ₁·ε̇₁); default tensor")
    pvp_grp.add_argument("--pvp-cfc", type=int, default=None, dest="pvp_cfc",
                         help="optional SAE J211 CFC class to filter the strains "
                              "before they are differentiated into a rate")

    ribs = parser.add_argument_group("rib fracture")
    ribs.add_argument("--rib-set", type=int, action="append", default=[],
                      dest="rib_set", metavar="SID",
                      help="*SET id of one rib's shells (repeat: one set per rib)")
    ribs.add_argument("--rib-parts", type=_part_group, action="append", default=[],
                      dest="rib_parts", metavar="PID[,PID...]",
                      help="cortical part id(s) of one rib (repeat: one rib per "
                           "flag; comma/space-separate several parts, e.g. 200,201)")
    ribs.add_argument("--age", type=_age_group, action="append", default=[],
                      dest="ages", metavar="AGE[,AGE...]",
                      help="occupant age in years, 25-80 (required for ribfx); repeat or "
                           "comma-separate several ages to evaluate each (one bar "
                           "per age in the --plot risk chart)")
    ribs.add_argument("--rib-model", dest="rib_model", default=None,
                      metavar="NAME",
                      help="rib-fracture model: Larsson21 (default), PMHS, "
                           "THUMS41, GHBMC6, or a _frontal / _lateral variant. "
                           "Sets the risk function AND the strain processing it "
                           "was calibrated on")
    ribs.add_argument("--rib-mps-filter", dest="rib_mps_filter", default=None,
                      choices=["none", "MPS95", "MPS98"],
                      help="override the model's per-rib strain reduction "
                           "(default: the model's; Larsson21 uses none = max)")
    ribs.add_argument("--nfr", action="append", default=None, metavar="K|K+",
                      help="rib-count endpoint to report, e.g. 1 2 3+ "
                           "(repeat; default: 1 2 3+)")

    tibia_grp = parser.add_argument_group(
        "Tibia Index (tibia)",
        "TI = |F_axial|/Fc + M_bending/Mc; passes when TI ≤ 1.0")
    tibia_grp.add_argument("--tibia-section", type=int, default=None,
                           dest="tibia_section",
                           help="cross-section id for the tibia "
                                "(from *DATABASE_CROSS_SECTION)")
    tibia_grp.add_argument("--tibia-fc", type=float, default=None,
                           dest="tibia_fc",
                           help="critical axial force Fc (model force units; "
                                "e.g. 35900 N for 50th pct male in kg-mm-ms)")
    tibia_grp.add_argument("--tibia-mc", type=float, default=None,
                           dest="tibia_mc",
                           help="critical bending moment Mc (model moment units; "
                                "e.g. 225000 N·mm for 50th pct male in kg-mm-ms)")
    tibia_grp.add_argument("--tibia-axial", type=int, default=2,
                           dest="tibia_axial",
                           help="index of the axial force component (0=x 1=y 2=z; "
                                "default 2)")
    tibia_grp.add_argument("--tibia-bending", type=int, nargs=2,
                           default=[0, 1], dest="tibia_bending",
                           metavar="I",
                           help="indices of the two bending moment components "
                                "(default 0 1, i.e. x and y, excluding torsion)")
    tibia_grp.add_argument("--tibia-cfc", type=int, default=None,
                           dest="tibia_cfc",
                           help="SAE J211 CFC class for the cross-section loads. "
                                "The Tibia Index is DEFINED on CFC 600; nothing "
                                "here filters unless asked, so the default is "
                                "unfiltered and warns -- pass 600 for the "
                                "criterion as specified")

    chest_grp = parser.add_argument_group(
        "chest deflection (chest)",
        "shortening of chest-to-spine node distances; one pair measures as a "
        "Hybrid III does, four as THOR's IR-TRACCs (UL, UR, LL, LR) -- Dmax")
    chest_grp.add_argument("--chest-pair", type=_node_pair, action="append",
                           default=[], dest="chest_pairs", metavar="CHEST:SPINE",
                           help="a chest node and the spine node it is measured "
                                "against (repeat per point; both written to "
                                "nodout)")
    chest_grp.add_argument("--chest-limit", type=float, default=None,
                           dest="chest_limit",
                           help="pass/fail limit on the peak deflection (model "
                                "length units)")
    chest_grp.add_argument("--chest-cfc", type=int, default=180,
                           dest="chest_cfc",
                           help="SAE J211 CFC class for the deflection (default "
                                "180, the class it is defined on; 0 for none)")

    secforc_grp = parser.add_argument_group("cross-section force/moment (secforc)")
    secforc_grp.add_argument("--section-id", type=int, default=None,
                             dest="section_id",
                             help="cross-section id from *DATABASE_CROSS_SECTION")
    secforc_grp.add_argument("--force-limit", type=float, default=None,
                             dest="force_limit",
                             help="pass/fail limit on peak resultant force "
                                  "(optional; unit must match the model)")
    secforc_grp.add_argument("--moment-limit", type=float, default=None,
                             dest="moment_limit",
                             help="pass/fail limit on peak resultant moment "
                                  "(optional; unit must match the model)")
    secforc_grp.add_argument("--secforc-cfc", type=int, default=None,
                             dest="secforc_cfc",
                             help="SAE J211 CFC class for the section's force "
                                  "and moment channels (default none). A "
                                  "section force is a sum of element forces "
                                  "and a peak keeps all of the mesh's "
                                  "ringing, so a limit drawn for a filtered "
                                  "channel has to be held up to one")

    output = parser.add_argument_group("output")
    output.add_argument("--plot", action="store_true",
                        help="show the selected curves (needs matplotlib)")
    output.add_argument("--plot-file", dest="plot_file",
                        help="save the curves to this image file instead of showing")
    output.add_argument("-v", "--verbose", action="store_true",
                        help="log detailed progress (DEBUG level)")
    return parser.parse_args(argv)


def _requirement_met(args: argparse.Namespace, attrs: tuple[str, ...]) -> bool:
    """Whether any of the inputs behind ``attrs`` was supplied (handles lists)."""
    return any(bool(getattr(args, attr)) for attr in attrs)


def resolve_metrics(args: argparse.Namespace) -> list[str]:
    """Decide which metrics to compute, validating their inputs.

    Without ``--metric`` every metric whose inputs are present is selected.
    An explicit selection is honoured but checked: if a requested metric is
    missing an input, a clear error is raised so the user is not silently
    given a partial report.
    """
    if args.metrics:
        # de-duplicate while keeping report order
        selected = [m for m in ALL_METRICS if m in set(args.metrics)]
        missing = [
            f"{m} needs {flag}"
            for m in selected
            for attrs, flag in METRIC_REQUIREMENTS[m]
            if not _requirement_met(args, attrs)
        ]
        if missing:
            raise SystemExit("error: " + "; ".join(missing))
        return selected

    selected = [
        m for m in ALL_METRICS
        if all(_requirement_met(args, attrs) for attrs, _ in METRIC_REQUIREMENTS[m])
    ]
    if not selected:
        raise SystemExit(
            "error: nothing to compute -- pass --node (HIC/BrIC), --part with "
            "-m/--model (CSDM), --mps-part with -m/--model (MPS), "
            "--pvp-part with -m/--model (PVP), "
            "--rib-set or --rib-parts with --age and -m/--model (ribfx), "
            "--section-id (secforc), and/or "
            "--tibia-section with --tibia-fc and --tibia-mc (tibia)"
        )
    log.info("Computing metrics %s (inferred from inputs)", ", ".join(selected))
    return selected


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    metrics = resolve_metrics(args)

    pattern = expand_family(args.binout)
    log.info("Opening binout '%s'", pattern)
    binout = Binout(pattern)
    deck = None
    if args.model:
        from HBMToolbox import DynaParser
        log.info("Reading deck '%s'", args.model)
        deck = DynaParser.read(args.model)

    unit_system = {"kg-mm-ms": KG_MM_MS, "t-mm-s": T_MM_S}[args.unit_system]
    log.info("Unit system: %s", unit_system.name)
    inj = InjuryExtractor(binout, deck=deck, unit_system=unit_system,
                          id_offset=getattr(args, "id_offset", 0))
    report = inj.run(_specs(args, metrics))

    if report.hic:
        r = report.hic
        print(f"HIC   = {r.value:.2f}  (t1={r.t1:g}, t2={r.t2:g})")
    if report.bric:
        print(f"BrIC  = {report.bric.value:.4f}")
    if report.csdm:
        c = report.csdm
        print(f"brain volume = {c.total_volume:.4g}  (parts {args.part})")
        print(f"CSDM  = {c.value:.4f}  (threshold {args.threshold})")
    if report.mps:
        m = report.mps
        filter_label = m.mps_filter if m.mps_filter != "none" else "max"
        status = ""
        if m.threshold is not None:
            status = "  [PASS]" if m.value <= m.threshold else "  [FAIL]"
        print(f"MPS ({filter_label}) = {m.value:.4f}"
              f"  (parts {args.mps_part}){status}")
        if m.threshold is not None:
            print(f"  threshold = {m.threshold:g}")
    if report.pvp:
        p = report.pvp
        filter_label = p.mps_filter if p.mps_filter != "none" else "max"
        status = ""
        if p.threshold is not None:
            status = "  [PASS]" if p.value <= p.threshold else "  [FAIL]"
        print(f"PVP ({p.variant}, {filter_label}) = {p.value:.4g}"
              f"  ({p.value_si:.4g} W/m³, parts {args.pvp_part}){status}")
        if p.threshold is not None:
            print(f"  threshold = {p.threshold:g} ({p.threshold * p.power_unit:.4g} W/m³)")
    tibia_results = [r for r in report.results if isinstance(r, TibiaIndexResult)]
    for ti in tibia_results:
        status = "PASS" if ti.passed else "FAIL"
        print(f"Tibia Index (section {ti.section_id}) = {ti.value:.4f}  [{status}]")
        print(f"  |F_axial| = {ti.peak_axial_force:.4g}  (Fc = {ti.force_critical:g})")
        print(f"  M_bending = {ti.peak_bending_moment:.4g}  (Mc = {ti.moment_critical:g})")

    if report.chest:
        cd = report.chest
        status = "" if cd.passed is None else f"  [{'PASS' if cd.passed else 'FAIL'}]"
        where = f" at {cd.worst_label}" if cd.n_points > 1 else ""
        print(f"Chest deflection = {cd.value:.4g}{where}"
              f"  ({cd.ratio:.1%} of chest depth){status}")
        for label, peak, depth in zip(cd.labels, cd.peak, cd.initial_length,
                                      strict=True):
            print(f"  {label}: peak {peak:.4g} of depth {depth:.4g}")
        if cd.limit is not None:
            print(f"  limit = {cd.limit:g}")

    secforc_results = [r for r in report.results if isinstance(r, SecforcResult)]
    for sf in secforc_results:
        fstatus = ""
        if sf.force_passed is not None:
            fstatus = f"  [{'PASS' if sf.force_passed else 'FAIL'}]"
        mstatus = ""
        if sf.moment_passed is not None:
            mstatus = f"  [{'PASS' if sf.moment_passed else 'FAIL'}]"
        print(f"secforc section {sf.section_id}:"
              f"  |F| = {sf.peak_resultant_force:.4g}{fstatus}"
              f"  |M| = {sf.peak_resultant_moment:.4g}{mstatus}")
        if sf.force_limit is not None:
            print(f"  force limit = {sf.force_limit:g}")
        if sf.moment_limit is not None:
            print(f"  moment limit = {sf.moment_limit:g}")

    ribfx_results = [r for r in report.results if isinstance(r, RibFractureResult)]
    if ribfx_results:
        n_ribs = len(args.rib_set) + len(args.rib_parts)
        # The per-rib max strain is age-independent, so print it once (from the
        # first age), then the age-dependent risk for each evaluated age.
        first = ribfx_results[0]
        # The result says what was actually used; the model may have supplied
        # the filter, so args.rib_mps_filter is not the answer on its own.
        used = first.model or "Larsson (2021)"
        filt = first.mps_filter or "none"
        strain_label = "max strain" if filt == "none" else f"{filt} strain"
        print(f"rib fracture  ({used}, {filt}, {n_ribs} ribs)")
        if first.strains is not None:
            labels = first.labels or [f"rib{i + 1}" for i in range(len(first.strains))]
            for label, strain in zip(labels, first.strains, strict=True):
                print(f"  {label}: {strain_label} = {strain:.4g}")
        for rib in ribfx_results:
            print(f"  age {rib.age:g}: expected fractured ribs = {rib.expected_nfr:.3f}")
            for label, prob in rib.endpoints:
                print(f"    {label} = {prob:.4f}")

    if args.plot or args.plot_file:
        log.info("Plotting curves")
        _plot(report, args)

    return 0


def _specs(args: argparse.Namespace, metrics: list[str]) -> list:
    """Build the per-metric request specs for :meth:`InjuryExtractor.run`."""
    specs: list = []
    if "hic" in metrics:
        specs.append(HicSpec(node=args.node, window=args.window, g=args.g,
                             time_unit=args.time_unit, cfc=args.cfc))
    if "bric" in metrics:
        specs.append(BricSpec(node=args.node, cfc=args.cfc,
                              time_unit=args.time_unit))
    if "damage" in metrics:
        window = (tuple(args.damage_window) if args.damage_window else None)
        specs.append(DamageSpec(node=args.node, cfc=args.damage_cfc or None,
                                window=window, time_unit=args.time_unit))
    if "csdm" in metrics:
        specs.append(CsdmSpec(part_ids=args.part, threshold=args.threshold))
    if "mps" in metrics:
        specs.append(MpsSpec(part_ids=args.mps_part, threshold=args.mps_threshold,
                             mps_filter=args.mps_filter))
    if "pvp" in metrics:
        specs.append(PvpSpec(part_ids=args.pvp_part, threshold=args.pvp_threshold,
                             mps_filter=args.pvp_filter, variant=args.pvp_variant,
                             cfc=args.pvp_cfc))
    if "tibia" in metrics:
        specs.append(TibiaIndexSpec(
            section_id=args.tibia_section,
            force_critical=args.tibia_fc,
            moment_critical=args.tibia_mc,
            axial_index=args.tibia_axial,
            bending_indices=tuple(args.tibia_bending),
            cfc=args.tibia_cfc or None,
        ))
    if "chest" in metrics:
        specs.append(ChestDeflectionSpec(points=tuple(args.chest_pairs),
                                         limit=args.chest_limit,
                                         cfc=args.chest_cfc or None))
    if "secforc" in metrics:
        specs.append(SecforcSpec(section_id=args.section_id,
                                 force_limit=args.force_limit,
                                 moment_limit=args.moment_limit,
                                 cfc=args.secforc_cfc or None))
    if "ribfx" in metrics:
        endpoints = tuple(args.nfr) if args.nfr else (1, 2, "3+")
        ages = tuple(age for group in args.ages for age in group)
        log.debug("ribfx: %d rib-set(s) %s, %d rib-part group(s) %s, ages=%s, "
                  "model=%s, rib_mps_filter=%s, endpoints=%s",
                  len(args.rib_set), args.rib_set,
                  len(args.rib_parts), args.rib_parts, ages,
                  args.rib_model, args.rib_mps_filter, endpoints)
        specs.append(RibfxSpec(rib_sets=args.rib_set, rib_parts=args.rib_parts,
                               ages=ages, model=args.rib_model,
                               mps_filter=args.rib_mps_filter,
                               endpoints=endpoints))
    return specs


def _plot(report, args: argparse.Namespace) -> None:
    """Draw the report's curves (from the stored results) and show or save."""
    import matplotlib
    if args.plot_file:  # headless save
        matplotlib.use("Agg")

    fig, _ = report.plot()
    if fig is None:
        log.info("No plottable metrics selected")
    elif args.plot_file:
        fig.savefig(args.plot_file)
        print(f"saved plot to {args.plot_file}")
    else:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    raise SystemExit(main())
