"""Brain-injury criteria: HIC, BrIC, CSDM and the helpers they build on."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from HBMToolbox.InjuryExtractor import (
    BRIC_CRITICAL,
    LARSSON_COEFFS,
    RIB_WEIBULL_PRESETS,
    WEIBULL_COEFFS,
    LarssonCoeffs,
    RibProcessingWarning,
    WeibullCoeffs,
    bric,
    bric_history,
    cfc_filter,
    check_monotonic_time,
    check_uniform_time,
    csdm,
    csdm_history,
    endpoint_probabilities,
    hic,
    larsson_rib_risk,
    mps_reduce,
    poisson_binomial_pmf,
    principal_max_strain,
    resolve_rib_processing,
    resultant,
    rib_fracture,
    rib_risk_model,
    strain_rate,
    weibull_rib_risk,
)


def test_resultant() -> None:
    r = resultant([3.0, 0.0], [4.0, 0.0], [0.0, 5.0])
    assert r.tolist() == [5.0, 5.0]


def test_hic_constant_pulse_below_window() -> None:
    # kg-mm-ms defaults: time in ms, the leading factor is in seconds. A constant
    # resultant of k*g over a 10 ms record (< 15 ms window) gives the whole record
    # as the best interval, HIC = T_seconds * k**2.5.
    t = np.linspace(0.0, 10.0, 101)  # ms
    k = 2.0
    r = hic(t, np.full_like(t, k * 100.0), g=100.0)  # window 15 ms by default
    assert r.value == pytest.approx(0.01 * k**2.5, rel=1e-6)
    assert (r.t1, r.t2) == pytest.approx((0.0, 10.0))


def test_hic_window_caps_the_interval() -> None:
    # For a constant pulse longer than the window, the maximising interval length
    # is capped at the (default 15 ms) window.
    t = np.linspace(0.0, 50.0, 501)  # ms
    r = hic(t, np.full_like(t, 100.0), g=100.0)
    assert (r.t2 - r.t1) == pytest.approx(15.0, abs=0.2)
    assert r.value == pytest.approx(0.015, rel=1e-3)


def test_hic_time_unit_seconds() -> None:
    # Same pulse expressed in seconds with time_unit=1.0 must give the same HIC.
    t = np.linspace(0.0, 0.05, 501)  # s
    r = hic(t, np.full_like(t, 100.0), window=0.015, g=100.0, time_unit=1.0)
    assert r.value == pytest.approx(0.015, rel=1e-3)


def test_bric_single_axis_at_critical_is_one() -> None:
    n = np.zeros(10)
    assert bric(np.full(10, BRIC_CRITICAL[0]), n, n) == pytest.approx(1.0)
    assert bric(n, np.full(10, BRIC_CRITICAL[1]), n) == pytest.approx(1.0)
    assert bric(n, n, np.full(10, BRIC_CRITICAL[2])) == pytest.approx(1.0)


def test_bric_all_axes_at_critical_is_sqrt3() -> None:
    cx, cy, cz = BRIC_CRITICAL
    val = bric([cx], [cy], [cz])
    assert val == pytest.approx(math.sqrt(3.0))


def test_bric_uses_peak_absolute_value() -> None:
    # a large negative excursion still counts (peak |w| = 2 * critical)
    omega = [-2 * BRIC_CRITICAL[0], 0.5 * BRIC_CRITICAL[0]]
    assert bric(omega, [0.0], [0.0]) == pytest.approx(2.0)


def test_bric_history_rises_to_the_criterion_it_ends_at() -> None:
    # BrIC is a peak criterion, so its history is the criterion of everything
    # up to each state: never falling, and ending on the run's own value.
    rng = np.random.default_rng(0)
    omega = rng.normal(0.0, BRIC_CRITICAL[0], (3, 200))

    series = bric_history(*omega)

    assert series.shape == (200,)
    assert np.all(np.diff(series) >= -1e-12)
    assert series[-1] == pytest.approx(bric(*omega))


def test_bric_history_steps_where_an_axis_reaches_a_new_peak() -> None:
    # Nothing, then y at its critical value, then x at twice its own: the
    # series is flat, 1, then sqrt(1 + 4) -- one step per event, in time.
    cx, cy, _cz = BRIC_CRITICAL
    zeros = [0.0, 0.0, 0.0]
    series = bric_history([0.0, 0.0, 2 * cx], [0.0, cy, 0.0], zeros)

    assert series == pytest.approx([0.0, 1.0, math.sqrt(5.0)])


def test_principal_max_strain_uniaxial() -> None:
    eps = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert principal_max_strain(eps) == pytest.approx(0.2)


def test_principal_max_strain_pure_shear() -> None:
    # tensor shear eps_xy used directly -> principal +/- eps_xy
    eps = np.array([0.0, 0.0, 0.0, 0.2, 0.0, 0.0])
    assert principal_max_strain(eps) == pytest.approx(0.2)


def test_principal_max_strain_matches_eigvalsh() -> None:
    # the closed-form largest eigenvalue must match a full eigen-decomposition
    rng = np.random.default_rng(0)
    eps = rng.uniform(-1.0, 1.0, size=(200, 6))
    xx, yy, zz, xy, yz, zx = (eps[:, i] for i in range(6))
    tensors = np.stack([
        np.stack([xx, xy, zx], axis=-1),
        np.stack([xy, yy, yz], axis=-1),
        np.stack([zx, yz, zz], axis=-1),
    ], axis=-2)
    reference = np.linalg.eigvalsh(tensors)[..., -1]
    assert np.allclose(principal_max_strain(eps), reference, atol=1e-10)


def test_principal_max_strain_keeps_leading_shape() -> None:
    eps = np.zeros((3, 5, 6))
    eps[..., 0] = 0.1  # uniaxial xx everywhere
    out = principal_max_strain(eps)
    assert out.shape == (3, 5)
    assert np.allclose(out, 0.1)


def test_numexpr_fast_path_matches_numpy(monkeypatch) -> None:
    # On a large enough array the numexpr fast path is used (when installed); it
    # must agree with the numpy path. Skip if numexpr is not available.
    from HBMToolbox.InjuryExtractor.criteria import (
        _NUMEXPR_MIN_SIZE,
        _numexpr,
        max_principal_from_components,
    )

    monkeypatch.delenv("HBMTOOLBOX_NO_NUMEXPR", raising=False)
    if _numexpr() is None:
        pytest.skip("numexpr not installed")

    rng = np.random.default_rng(1)
    n = _NUMEXPR_MIN_SIZE + 1000        # large enough to take the numexpr path
    comps = [np.ascontiguousarray(rng.uniform(-0.4, 0.4, n).astype(np.float32))
             for _ in range(6)]

    fast = max_principal_from_components(*comps)            # numexpr path
    monkeypatch.setenv("HBMTOOLBOX_NO_NUMEXPR", "1")        # force numpy path
    ref = max_principal_from_components(*comps)
    assert fast.dtype == ref.dtype == np.float32
    assert np.allclose(fast, ref, atol=1e-4)


def test_csdm_fraction() -> None:
    strain = np.array([[0.1, 0.3, 0.05], [0.2, 0.3, 0.05]])  # peaks: .2 .3 .05
    vols = np.array([1.0, 3.0, 6.0])
    # only element 1 (peak 0.3) reaches threshold 0.25
    assert csdm(strain, vols, threshold=0.25) == pytest.approx(3.0 / 10.0)
    # CSDM-15 is the default: elements 0 and 1 reach 0.15, element 2 does not
    assert csdm(strain, vols) == pytest.approx(4.0 / 10.0)


def test_csdm_edge_cases() -> None:
    strain = np.array([[0.5, 0.5]])
    vols = np.array([2.0, 2.0])
    assert csdm(strain, vols, threshold=0.0) == pytest.approx(1.0)  # all fail
    assert csdm(strain, vols, threshold=1.0) == pytest.approx(0.0)  # none fail
    assert csdm(strain, np.zeros(2), threshold=0.0) == 0.0          # no volume


def test_csdm_history_is_cumulative() -> None:
    # elem 0 fails at state 1, elem 1 at state 2; damage is cumulative.
    s = np.array([[0.1, 0.1], [0.3, 0.1], [0.3, 0.3]])
    vols = np.array([1.0, 3.0])
    damaged_volume, fraction = csdm_history(s, vols, threshold=0.25)
    assert damaged_volume.tolist() == [0.0, 1.0, 4.0]
    assert fraction.tolist() == [0.0, 0.25, 1.0]
    # the final value matches the scalar csdm()
    assert fraction[-1] == pytest.approx(csdm(s, vols, threshold=0.25))


def test_csdm_result_records_when_each_element_was_damaged() -> None:
    # damaged_state is the whole per-element history in one array: the state an
    # element crossed the threshold at, -1 for one that never does. It is what
    # lets a viewer replay the damage without keeping (n_states, n_elem).
    from HBMToolbox.InjuryExtractor.extractor import CsdmCache

    # elem 0 fails at state 1, elem 1 at state 2, elem 2 never.
    s = np.array([[0.1, 0.1, 0.05], [0.3, 0.1, 0.05], [0.3, 0.3, 0.05]])
    cache = CsdmCache(np.array([0.0, 1.0, 2.0]), np.maximum.accumulate(s, axis=0),
                      np.array([1.0, 3.0, 1.0]), [10, 11, 12])
    result = cache.evaluate(0.25)
    assert result.damaged_state.tolist() == [1, 2, -1]
    # the replay agrees with the fraction curve at every state
    volumes = np.array([1.0, 3.0, 1.0])
    for state, fraction in enumerate(result.fraction):
        damaged = (result.damaged_state >= 0) & (result.damaged_state <= state)
        assert volumes[damaged].sum() / volumes.sum() == pytest.approx(fraction)


def test_an_element_without_any_finite_result_is_counted_on_the_result() -> None:
    # An element non-finite in every state reaches the caches as -inf: CSDM counts
    # it undamaged, MPS / PVP leave it out. The number is right either way; what
    # must not happen is the result reading as if every element had been measured.
    from HBMToolbox.InjuryExtractor.extractor import CsdmCache, MpsCache, PvpCache

    peak = np.array([0.3, -np.inf, 0.1])
    running = np.array([[0.1, -np.inf, 0.1], [0.3, -np.inf, 0.1]])
    csdm_result = CsdmCache(np.array([0.0, 1.0]), running, np.ones(3),
                            [1, 2, 3]).evaluate(0.25)
    assert csdm_result.n_unmeasured == 1 and csdm_result.n_elements == 3
    assert csdm_result.value == pytest.approx(1.0 / 3.0)   # its volume stays in

    mps_result = MpsCache(np.array([0.0, 1.0]), peak, np.array([0.1, 0.3]),
                          [1, 2, 3]).evaluate()
    assert mps_result.n_unmeasured == 1 and mps_result.value == pytest.approx(0.3)
    pvp_result = PvpCache(np.array([0.0, 1.0]), peak, np.array([0.1, 0.3]),
                          [1, 2, 3], "tensor").evaluate()
    assert pvp_result.n_unmeasured == 1

    measured = MpsCache(np.array([0.0]), np.array([0.2]), np.array([0.2]),
                        [1]).evaluate()
    assert measured.n_unmeasured == 0


def test_cfc_filter_passes_dc_and_attenuates_high_frequency() -> None:
    scipy_signal = pytest.importorskip("scipy.signal")  # noqa: F841
    fs = 100_000.0
    t = np.arange(0, 0.05, 1.0 / fs)  # seconds -> time_unit=1.0
    dc = np.full_like(t, 3.0)
    assert np.allclose(cfc_filter(t, dc, cfc=1000, time_unit=1.0), 3.0, atol=1e-6)

    high = np.sin(2 * np.pi * 8000.0 * t)  # well above the CFC1000 passband
    filtered = cfc_filter(t, high, cfc=1000, time_unit=1.0)
    assert np.std(filtered) < 0.1 * np.std(high)


def test_cfc_filter_ms_time_unit_matches_seconds() -> None:
    # The kg-mm-ms default (time_unit=1e-3) on a ms time vector must give the
    # same result as the equivalent seconds vector with time_unit=1.0.
    pytest.importorskip("scipy.signal")
    fs = 100_000.0
    t_s = np.arange(0, 0.05, 1.0 / fs)
    sig = np.sin(2 * np.pi * 300.0 * t_s) + np.sin(2 * np.pi * 8000.0 * t_s)
    from_s = cfc_filter(t_s, sig, cfc=1000, time_unit=1.0)
    from_ms = cfc_filter(t_s * 1000.0, sig, cfc=1000)  # ms vector, default unit
    assert np.allclose(from_s, from_ms, atol=1e-9)


def test_cfc_filter_rejects_too_coarse_sampling() -> None:
    # Reproduces the original bug: a ms time vector filtered as if seconds drives
    # the cutoff above Nyquist; that must be a clear error, not a singular matrix.
    pytest.importorskip("scipy.signal")
    t_ms = np.arange(400) * 0.05  # 0.05 ms steps
    with pytest.raises(ValueError, match="time_unit"):
        cfc_filter(t_ms, np.zeros_like(t_ms), cfc=500, time_unit=1.0)


# -- rib fracture (Forman framework + Larsson risk function) --------------- #


def test_larsson_risk_median_at_exp_mu() -> None:
    # at strain = exp(mu(age)) the log-argument is zero -> risk = 0.5
    age = 40.0
    mu = LARSSON_COEFFS.beta_0 + LARSSON_COEFFS.beta_1 * age
    assert float(larsson_rib_risk(math.exp(mu), age)) == pytest.approx(0.5)


def test_larsson_risk_monotonic_and_bounded() -> None:
    strain = np.linspace(1e-4, 0.5, 200)
    risk = larsson_rib_risk(strain, age=45.0)
    assert np.all((risk >= 0.0) & (risk <= 1.0))
    assert np.all(np.diff(risk) >= 0.0)              # increasing in strain
    # non-positive strain -> zero risk
    assert float(larsson_rib_risk(0.0, 45.0)) == 0.0
    assert float(larsson_rib_risk(-0.1, 45.0)) == 0.0


def test_larsson_risk_rises_with_age() -> None:
    # beta_1 < 0 -> for a fixed strain, an older occupant is at higher risk
    young = larsson_rib_risk(0.03, age=25.0)
    old = larsson_rib_risk(0.03, age=75.0)
    assert float(old) > float(young)


def test_weibull_risk_at_scale() -> None:
    # at strain = scale = exp(beta_0 + beta_1*age) the Weibull argument is 1,
    # so risk = 1 - exp(-1) ~= 0.63212
    age = 64.0
    c = WEIBULL_COEFFS
    scale = math.exp(c.beta_0 + c.beta_1 * age)
    assert float(weibull_rib_risk(scale, age)) == pytest.approx(1.0 - math.exp(-1.0))


def test_weibull_risk_monotonic_and_bounded() -> None:
    strain = np.linspace(1e-4, 0.5, 200)
    risk = weibull_rib_risk(strain, age=64.0)
    assert np.all((risk >= 0.0) & (risk <= 1.0))
    assert np.all(np.diff(risk) >= 0.0)              # increasing in strain
    # non-positive strain -> zero risk (no NaN from a fractional power of <0)
    assert float(weibull_rib_risk(0.0, 64.0)) == 0.0
    assert float(weibull_rib_risk(-0.1, 64.0)) == 0.0


def test_weibull_risk_rises_with_age() -> None:
    # beta_1 < 0 -> for a fixed strain, an older occupant is at higher risk
    young = weibull_rib_risk(0.02, age=25.0)
    old = weibull_rib_risk(0.02, age=75.0)
    assert float(old) > float(young)


def test_weibull_default_is_ghbmc_combined() -> None:
    assert WEIBULL_COEFFS is RIB_WEIBULL_PRESETS["ghbmc_combined"]
    assert WEIBULL_COEFFS.beta_0 == pytest.approx(-3.21057)
    assert WEIBULL_COEFFS.beta_1 == pytest.approx(-0.01598)
    # alpha (shape) is fixed at the Larsson (2021) value for every fitted row
    assert all(c.alpha == pytest.approx(3.3562) for c in RIB_WEIBULL_PRESETS.values())


def test_rib_fracture_accepts_weibull_coeffs() -> None:
    strains = [0.015, 0.02, 0.03, 0.04]
    res = rib_fracture(strains, age=64.0, coeffs=WEIBULL_COEFFS)
    # per-rib probs come from the Weibull risk, not the default Larsson one
    expected = weibull_rib_risk(np.asarray(strains), 64.0)
    assert np.allclose(res.probabilities, expected)
    assert res.pmf.sum() == pytest.approx(1.0)
    # the Weibull IRF is shifted left of Larsson -> higher risk at equal strain
    larsson = rib_fracture(strains, age=64.0)
    assert res.expected_nfr > larsson.expected_nfr


def test_weibull_coeffs_risk_method_matches_function() -> None:
    c = WeibullCoeffs(alpha=3.3562, beta_0=-3.0, beta_1=-0.02)
    got = c.risk(np.array([0.01, 0.02, 0.03]), 50.0)
    want = weibull_rib_risk(np.array([0.01, 0.02, 0.03]), 50.0, coeffs=c)
    assert np.allclose(got, want)


def test_mps_reduce_filters() -> None:
    peak = [0.1, 0.2, 0.3, 0.4, 0.5]
    assert mps_reduce(peak, "none") == pytest.approx(0.5)         # the maximum
    assert mps_reduce(peak, "MPS95") == pytest.approx(0.48)       # 95th percentile
    assert mps_reduce(peak, "mps98") == pytest.approx(0.492)      # case-insensitive
    with pytest.raises(ValueError):
        mps_reduce(peak, "p90")
    with pytest.raises(ValueError):
        mps_reduce([], "none")


def test_poisson_binomial_matches_brute_force() -> None:
    import itertools

    probs = [0.1, 0.4, 0.6, 0.9]
    pmf = poisson_binomial_pmf(probs)
    # brute-force enumeration of all 2**n outcomes
    expected = np.zeros(len(probs) + 1)
    for combo in itertools.product([0, 1], repeat=len(probs)):
        prob = np.prod([p if c else 1 - p
                        for c, p in zip(combo, probs, strict=True)])
        expected[sum(combo)] += prob
    assert np.allclose(pmf, expected)
    assert pmf.sum() == pytest.approx(1.0)


def test_poisson_binomial_degenerate() -> None:
    # certain successes -> all mass on k = n; no trials -> all mass on k = 0
    assert poisson_binomial_pmf([1.0, 1.0]).tolist() == [0.0, 0.0, 1.0]
    assert poisson_binomial_pmf([0.0, 0.0]).tolist() == [1.0, 0.0, 0.0]


def test_endpoint_probabilities_point_and_tail() -> None:
    pmf = np.array([0.1, 0.2, 0.3, 0.4])  # P(NFR = 0..3)
    out = endpoint_probabilities(pmf, endpoints=(1, 2, "3+"))
    assert out == [("P(NFR=1)", pytest.approx(0.2)),
                   ("P(NFR=2)", pytest.approx(0.3)),
                   ("P(NFR>=3)", pytest.approx(0.4))]
    # a tail / count beyond the rib count is zero, not an error
    assert endpoint_probabilities(pmf, endpoints=(5, "5+")) == [
        ("P(NFR=5)", 0.0), ("P(NFR>=5)", 0.0)]


def test_rib_fracture_aggregates() -> None:
    strains = [0.02, 0.03, 0.05, 0.06]
    res = rib_fracture(strains, age=55.0, labels=["L1", "L2", "L3", "L4"])
    assert res.expected_nfr == pytest.approx(float(res.probabilities.sum()))
    assert res.pmf.sum() == pytest.approx(1.0)
    assert res.labels == ["L1", "L2", "L3", "L4"]
    # P(NFR>=1) == 1 - P(no fracture); risk_of_at_least mirrors the endpoints
    assert res.risk_of_at_least(1) == pytest.approx(1.0 - res.pmf[0])
    assert res.risk_of_exactly(2) == pytest.approx(res.pmf[2])


def test_extractor_rib_fracture_end_to_end() -> None:
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_SHELL_STRAIN, InjuryExtractor

    # one rib = *SET_SHELL 1 holding shells 10 and 20
    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_SHELL_LIST\n"
        "         1\n"
        "        10        20\n"
        "*END\n"
    )
    n_states = 2
    data = {("elout", "shell", "ids"): np.array([[10, 20]] * n_states)}
    # default 'mid' = mean of lower & upper; set them equal so the membrane
    # xx strain is shell 10 -> 0.05, shell 20 -> 0.02
    for surface in ("lower", "upper"):
        for i, name in enumerate(ELOUT_SHELL_STRAIN[surface]):
            comp = np.zeros((n_states, 2))
            if i == 0:
                comp[:, 0], comp[:, 1] = 0.05, 0.02
            data[("elout", "shell", name)] = comp

    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    res = inj.rib_fracture([1], age=45.0)               # mps_filter 'none' -> max
    assert res.labels == ["rib1"]
    assert res.strains.tolist() == pytest.approx([0.05])
    assert res.probabilities[0] == pytest.approx(float(larsson_rib_risk(0.05, 45.0)))


def test_extractor_rib_fracture_general_part_set() -> None:
    # The rib set is a *SET_SHELL_GENERAL selecting a whole part; it must resolve
    # to the part's shell elements just like an explicit *SET_SHELL list.
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_SHELL_STRAIN, InjuryExtractor

    deck = DynaParser.read_string(
        "*KEYWORD\n*ELEMENT_SHELL\n"
        "      10       3       1       2       3       4\n"
        "      20       3       1       2       3       4\n"
        "*SET_SHELL_GENERAL\n         1\n      PART         3\n*END\n"
    )
    n_states = 2
    data = {("elout", "shell", "ids"): np.array([[10, 20]] * n_states)}
    for surface in ("lower", "upper"):
        for i, name in enumerate(ELOUT_SHELL_STRAIN[surface]):
            comp = np.zeros((n_states, 2))
            if i == 0:
                comp[:, 0], comp[:, 1] = 0.05, 0.02
            data[("elout", "shell", name)] = comp

    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    res = inj.rib_fracture([1], age=45.0)
    assert res.strains.tolist() == pytest.approx([0.05])


def _rib_part_deck_and_data():
    """Deck with two cortical parts (100, 200) and per-shell membrane xx strain."""
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_SHELL_STRAIN

    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*PART\nrib1 cortical\n       100         1         1\n"
        "*PART\nrib2 cortical\n       200         1         1\n"
        "*ELEMENT_SHELL\n"
        "      10     100       1       2       3       4\n"
        "      20     100       1       2       3       4\n"
        "      30     200       1       2       3       4\n"
        "*END\n"
    )
    n_states = 2
    data = {("elout", "shell", "ids"): np.array([[10, 20, 30]] * n_states)}
    for surface in ("lower", "upper"):
        for i, name in enumerate(ELOUT_SHELL_STRAIN[surface]):
            comp = np.zeros((n_states, 3))
            if i == 0:                       # xx: part 100 -> max 0.05, part 200 -> 0.07
                comp[:, 0], comp[:, 1], comp[:, 2] = 0.05, 0.02, 0.07
            data[("elout", "shell", name)] = comp
    return deck, data


def test_extractor_rib_fracture_by_part_one_per_rib() -> None:
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _rib_part_deck_and_data()
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    # Each part id is its own rib (mps_filter 'none' -> max over the part's shells).
    res = inj.rib_fracture(rib_parts=[100, 200], age=45.0)
    assert res.labels == ["rib100", "rib200"]
    assert res.strains.tolist() == pytest.approx([0.05, 0.07])


@pytest.mark.filterwarnings(
    "ignore::HBMToolbox.InjuryExtractor.criteria.RibProcessingWarning")
def test_rib_strain_cache_keeps_the_peaks_per_element_with_their_ids() -> None:
    """The per-rib strains are a reduction of a field that stays available."""
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import (
        ELOUT_SHELL_STRAIN,
        InjuryExtractor,
    )

    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*PART\nrib1 cortical\n       100         1         1\n"
        "*ELEMENT_SHELL\n"
        "      10     100       1       2       3       4\n"
        "      20     100       1       2       3       4\n"
        "*END\n"
    )
    # Element 10 peaks at state 1 and relaxes; element 20 climbs to the end.
    xx = np.array([[0.01, 0.01], [0.06, 0.03], [0.02, 0.09]])
    data = {("elout", "shell", "ids"): np.array([[10, 20]] * 3)}
    for surface in ("lower", "upper"):
        for i, name in enumerate(ELOUT_SHELL_STRAIN[surface]):
            data[("elout", "shell", name)] = xx if i == 0 else np.zeros((3, 2))

    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    cache = inj.prepare_rib_strains(rib_parts=[100])

    assert cache.element_ids.tolist() == [10, 20]
    peaks = cache.peak_per_element(strain_measure="tensile")
    # The peak over time, not the last state: element 10 keeps what it let go.
    assert peaks == pytest.approx([0.06, 0.09])
    # The invariant a viewer relies on: this is what the rib strain reduces.
    _, strains = cache.reduced_strains(strain_measure="tensile")
    assert float(peaks.max()) == pytest.approx(float(strains[0]))

    # A percentile filter discards the hottest elements of the rib, so they
    # leave the field rather than staying on it as its peak: what is drawn is
    # what the risk function was given.
    filtered = cache.peak_per_element(strain_measure="tensile",
                                      mps_filter="mps80")
    assert np.isnan(filtered[1])            # 0.09, above the 80th percentile
    assert filtered[0] == pytest.approx(0.06)
    assert np.nanmax(filtered) <= cache.reduced_strains(
        strain_measure="tensile", mps_filter="mps80")[1][0]


def test_extractor_rib_fracture_ages_sweep() -> None:
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _rib_part_deck_and_data()
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    # The per-rib strains are age-independent; one result per age, each tagged.
    results = inj.rib_fracture_ages((25.0, 75.0), rib_parts=[100, 200])
    assert [r.age for r in results] == [25.0, 75.0]
    assert results[0].strains.tolist() == pytest.approx([0.05, 0.07])
    assert results[1].strains.tolist() == pytest.approx([0.05, 0.07])
    # Risk rises with age, so the expected NFR is higher for the older occupant.
    assert results[1].expected_nfr > results[0].expected_nfr


def test_run_ribfx_spec_with_multiple_ages() -> None:
    from HBMToolbox.InjuryExtractor import RibfxSpec
    from HBMToolbox.InjuryExtractor.criteria import RibFractureResult
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _rib_part_deck_and_data()
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    report = inj.run([RibfxSpec(rib_parts=[[100], [200]], ages=(25.0, 45.0, 75.0))])
    ribfx = [r for r in report.results if isinstance(r, RibFractureResult)]
    assert [r.age for r in ribfx] == [25.0, 45.0, 75.0]


def test_extractor_rib_fracture_multiple_parts_one_rib() -> None:
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _rib_part_deck_and_data()
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    # A single rib spanning both cortical parts -> peak over all its shells.
    res = inj.rib_fracture(rib_parts=[[100, 200]], age=45.0)
    assert res.labels == ["rib100+200"]
    assert res.strains.tolist() == pytest.approx([0.07])


def test_extractor_rib_fracture_part_ignores_nonshell_elements() -> None:
    # A lumped *ELEMENT_MASS attached to the rib part id must NOT be treated as a
    # rib shell: it carries no elout/shell strain, so including it would look up
    # an id that is absent from elout/shell/ids and wrongly fail.
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_SHELL_STRAIN, InjuryExtractor

    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*PART\nrib cortical\n       100         1         1\n"
        "*ELEMENT_SHELL\n"
        "      10     100       1       2       3       4\n"
        "      20     100       1       2       3       4\n"
        "*ELEMENT_MASS\n"
        "10437731       5             2.5     100\n"   # mass attached to part 100
        "*END\n"
    )
    # elout/shell only holds the two real shells (not the mass element).
    data = {("elout", "shell", "ids"): np.array([[10, 20]])}
    for surface in ("lower", "upper"):
        for i, name in enumerate(ELOUT_SHELL_STRAIN[surface]):
            comp = np.zeros((1, 2))
            if i == 0:
                comp[:, 0], comp[:, 1] = 0.05, 0.02
            data[("elout", "shell", name)] = comp

    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    assert inj._rib_part_element_ids([100]) == [10, 20]      # mass excluded
    res = inj.rib_fracture(rib_parts=[100], age=45.0)        # no lookup failure
    assert res.strains.tolist() == pytest.approx([0.05])


def test_extractor_rib_fracture_unknown_part_raises() -> None:
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _rib_part_deck_and_data()
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    with pytest.raises(KeyError):
        inj.rib_fracture(rib_parts=[999], age=45.0)


def test_extractor_rib_fracture_mid_average() -> None:
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_SHELL_STRAIN, InjuryExtractor

    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_SHELL_LIST\n         1\n        10\n*END\n"
    )
    data = {("elout", "shell", "ids"): np.array([[10]])}
    # lower xx = 0.06, upper xx = 0.02 -> mid-plane (membrane) = 0.04
    for i, name in enumerate(ELOUT_SHELL_STRAIN["lower"]):
        data[("elout", "shell", name)] = np.array([[0.06 if i == 0 else 0.0]])
    for i, name in enumerate(ELOUT_SHELL_STRAIN["upper"]):
        data[("elout", "shell", name)] = np.array([[0.02 if i == 0 else 0.0]])

    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    res = inj.rib_fracture([1], age=45.0, strain_plane="mid_average")
    assert res.strains.tolist() == pytest.approx([0.04])
    # the default 'mid' is the same membrane average (no direct mid channel)
    res_mid = inj.rib_fracture([1], age=45.0)
    assert res_mid.strains.tolist() == pytest.approx([0.04])
    # 'center' is an accepted alias of 'mid'
    res_center = inj.rib_fracture([1], age=45.0, strain_plane="center")
    assert res_center.strains.tolist() == pytest.approx([0.04])


def _uniaxial_rib_deck_and_data(xx: float):
    """One rib (shell 10) under uniaxial membrane strain ``xx`` (lower==upper)."""
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_SHELL_STRAIN

    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_SHELL_LIST\n         1\n        10\n*END\n"
    )
    data = {("elout", "shell", "ids"): np.array([[10]])}
    for surface in ("lower", "upper"):
        for i, name in enumerate(ELOUT_SHELL_STRAIN[surface]):
            data[("elout", "shell", name)] = np.array([[xx if i == 0 else 0.0]])
    return deck, data


@pytest.mark.filterwarnings(
    "ignore::HBMToolbox.InjuryExtractor.criteria.RibProcessingWarning")
def test_extractor_rib_fracture_strain_measure_compression() -> None:
    # uniaxial COMPRESSION: the tensile (max) principal strain is ~0, but the
    # absolute principal strain is the compression magnitude.
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _uniaxial_rib_deck_and_data(-0.05)
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)

    res_abs = inj.rib_fracture([1], age=45.0, strain_measure="abs")
    assert res_abs.strains.tolist() == pytest.approx([0.05])
    res_tensile = inj.rib_fracture([1], age=45.0, strain_measure="tensile")
    assert res_tensile.strains[0] == pytest.approx(0.0, abs=1e-9)


def test_extractor_rib_fracture_default_measure_is_tensile() -> None:
    """The out-of-the-box default is the Larsson model, on the TENSILE principal.

    Larsson et al. (2021a) fed the framework "peak first principal strains", and
    Heo et al. (2026) argue the point explicitly: the absolute value was
    "explored" in past studies, but cortical bone is stronger in compression
    than in tension, so only the tensile component belongs in the IRF. A rib in
    pure compression must therefore NOT score as if it were in tension.
    """
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _uniaxial_rib_deck_and_data(-0.05)      # uniaxial COMPRESSION
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    strains = inj.rib_fracture([1], age=45.0).strains
    assert strains.tolist() != pytest.approx([0.05])     # not the |compression|
    assert float(strains[0]) < 0.05
    # the discarded convention stays reachable as an explicit override
    with pytest.warns(RibProcessingWarning):
        legacy = inj.rib_fracture([1], age=45.0, strain_measure="abs")
    assert legacy.strains.tolist() == pytest.approx([0.05])


def test_spec_set_risk_function_end_to_end() -> None:
    # a RibfxSpec configured for GHBMC6 runs the Weibull IRF on the tensile strain
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor
    from HBMToolbox.InjuryExtractor.specs import RibfxSpec

    deck, data = _uniaxial_rib_deck_and_data(0.02)
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)

    spec = RibfxSpec(rib_sets=[1], age=64.0).set_risk_function("GHBMC6")
    assert spec.strain_measure == "tensile"
    assert spec.mps_filter == "mps95"
    report = inj.run([spec])
    ribfx = report.ribfx
    assert ribfx is not None
    # probability matches the GHBMC combined Weibull IRF at that tensile strain
    assert ribfx.probabilities[0] == pytest.approx(
        float(weibull_rib_risk(0.02, 64.0, coeffs=WEIBULL_COEFFS)))


def test_rib_risk_model_unknown_raises() -> None:
    from HBMToolbox.InjuryExtractor import rib_risk_model

    with pytest.raises(ValueError):
        rib_risk_model("nonesuch")


def _agg_pyplot():
    """Return matplotlib.pyplot with the headless Agg backend (or skip)."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def test_plot_hic_draws_curve_and_window() -> None:
    plt = _agg_pyplot()
    from HBMToolbox.InjuryExtractor import plot_hic

    t = np.linspace(0.0, 50.0, 501)
    accel = np.full_like(t, 100.0)
    result = hic(t, accel, g=100.0)
    ax = plot_hic(t, accel, result, g=100.0)
    assert ax.lines                       # the acceleration curve
    assert ax.patches                     # the shaded HIC window (axvspan)
    assert "HIC" in ax.get_title()
    plt.close(ax.figure)


def test_plot_bric_draws_three_components() -> None:
    plt = _agg_pyplot()
    from HBMToolbox.InjuryExtractor import plot_bric

    t = np.linspace(0.0, 50.0, 501)
    w = np.sin(np.pi * t / 50.0)
    ax = plot_bric(t, BRIC_CRITICAL[0] * w, BRIC_CRITICAL[1] * w,
                   BRIC_CRITICAL[2] * w)
    assert len(ax.lines) >= 3
    assert "BrIC" in ax.get_title()
    plt.close(ax.figure)


def test_plot_csdm_has_volume_and_fraction_axes() -> None:
    plt = _agg_pyplot()
    from HBMToolbox.InjuryExtractor import plot_csdm

    t = np.linspace(0.0, 50.0, 4)
    damaged_volume = np.array([0.0, 1.0, 1.0, 4.0])
    fraction = damaged_volume / 4.0
    ax = plot_csdm(t, damaged_volume, fraction, threshold=0.25)
    assert ax.lines                       # damaged volume on the primary axis
    assert "CSDM = 1.000" in ax.get_title()
    plt.close(ax.figure)


def test_plot_ribfx_bars_per_endpoint() -> None:
    plt = _agg_pyplot()
    from HBMToolbox.InjuryExtractor import plot_ribfx
    from HBMToolbox.InjuryExtractor.criteria import RibFractureResult

    res = RibFractureResult(
        probabilities=np.array([0.97, 0.99]), expected_nfr=1.97,
        pmf=np.array([0.0003, 0.0297, 0.9700]),
        endpoints=[("P(NFR=1)", 0.0297), ("P(NFR=2)", 0.9700), ("P(NFR>=3)", 0.0)],
        labels=["rib100", "rib200"], strains=np.array([0.05, 0.07]))
    ax = plot_ribfx(res)
    assert len(ax.patches) == 3                       # one bar per endpoint
    assert [t.get_text() for t in ax.get_xticklabels()] == \
        ["P(NFR=1)", "P(NFR=2)", "P(NFR>=3)"]
    assert "expected NFR = 1.97" in ax.get_title()
    plt.close(ax.figure)


def test_plot_ribfx_grouped_bars_per_age() -> None:
    plt = _agg_pyplot()
    from HBMToolbox.InjuryExtractor import plot_ribfx
    from HBMToolbox.InjuryExtractor.criteria import RibFractureResult

    def _res(age, p2):
        return RibFractureResult(
            probabilities=np.array([0.5, p2]), expected_nfr=0.5 + p2,
            pmf=np.array([0.25, 0.5, 0.25]),
            endpoints=[("P(NFR=1)", 0.4), ("P(NFR=2)", p2), ("P(NFR>=3)", 0.0)],
            labels=["r1", "r2"], strains=np.array([0.04, 0.05]), age=age)

    ax = plot_ribfx([_res(25.0, 0.3), _res(75.0, 0.6)])
    assert len(ax.patches) == 6                       # 3 endpoints x 2 ages
    assert len(ax.get_legend().get_texts()) == 2      # one legend entry per age
    plt.close(ax.figure)


class _FakeBinout:
    """Minimal Binout stand-in: maps a path tuple to a numpy array / listing.

    Takes ``columns`` as the real reader does, and applies it the same way --
    to the entity axis of a time-history array. The extractor asks for the
    columns it wants rather than slicing afterwards, so a stand-in that
    ignored them would hand every criterion the whole branch and the tests
    would stop being about what the code does.
    """

    def __init__(self, data):
        self._data = data

    def read(self, *path, columns=None):
        data = self._data[path]
        if columns is None or not isinstance(data, np.ndarray) or data.ndim < 2:
            return data
        return data[:, columns]


def test_extractor_handles_2d_elout_ids() -> None:
    # elout stores ids per state, so the reader returns a 2-D (n_states, n_ids)
    # array of identical rows; the extractor must collapse it to 1-D.
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    ids_2d = np.array([[10, 20, 30], [10, 20, 30]])
    inj = InjuryExtractor(_FakeBinout({("elout", "solid", "ids"): ids_2d}))
    assert inj._columns_for_ids(("elout", "solid"), [30, 10]) == [2, 0]
    assert inj._column_for_id(("elout", "solid"), 20) == 1


def test_brain_volume_sums_element_volumes() -> None:
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor import InjuryExtractor

    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             2.0             0.0             0.0\n"
        "       3             2.0             1.0             0.0\n"
        "       4             0.0             1.0             0.0\n"
        "       5             0.0             0.0             1.0\n"
        "       6             2.0             0.0             1.0\n"
        "       7             2.0             1.0             1.0\n"
        "       8             0.0             1.0             1.0\n"
        "*ELEMENT_SOLID\n"
        "       1       7       1       2       3       4       5       6       7       8\n"
        "*END\n"
    )
    inj = InjuryExtractor(None, deck=deck)  # brain_volume needs only the deck
    assert inj.brain_volume(part_ids=[7]) == pytest.approx(2.0)  # 2x1x1 hex


def test_extractor_bric_returns_result() -> None:
    from HBMToolbox.InjuryExtractor import BricResult
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    # one node (100), peak angular velocity about x equal to its critical value
    data = {
        ("nodout", "time"): np.array([0.0, 1.0]),
        ("nodout", "ids"): np.array([100]),
        ("nodout", "rx_velocity"): np.array([[0.0], [BRIC_CRITICAL[0]]]),
        ("nodout", "ry_velocity"): np.zeros((2, 1)),
        ("nodout", "rz_velocity"): np.zeros((2, 1)),
    }
    res = InjuryExtractor(_FakeBinout(data)).bric(100)
    assert isinstance(res, BricResult)
    assert res.value == pytest.approx(1.0)                 # peak == critical (x)
    assert res.peak == pytest.approx((BRIC_CRITICAL[0], 0.0, 0.0))
    assert res.critical == pytest.approx(BRIC_CRITICAL)
    assert res.time.tolist() == [0.0, 1.0]
    assert len(res.omega) == 3


def test_extractor_csdm_returns_result() -> None:
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor import CsdmResult
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_STRAIN, InjuryExtractor

    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             2.0             0.0             0.0\n"
        "       3             2.0             1.0             0.0\n"
        "       4             0.0             1.0             0.0\n"
        "       5             0.0             0.0             1.0\n"
        "       6             2.0             0.0             1.0\n"
        "       7             2.0             1.0             1.0\n"
        "       8             0.0             1.0             1.0\n"
        "*ELEMENT_SOLID\n"
        "       1       7       1       2       3       4       5       6       7       8\n"
        "*END\n"
    )
    n_states = 2
    data = {
        ("elout", "solid", "ids"): np.array([[1]] * n_states),
        ("elout", "solid", "time"): np.array([0.0, 1.0]),
    }
    for i, name in enumerate(ELOUT_STRAIN):
        comp = np.zeros((n_states, 1))
        if i == 0:                          # eps_xx 0.1 -> 0.3 (max principal)
            comp[:, 0] = [0.1, 0.3]
        data[("elout", "solid", name)] = comp

    res = InjuryExtractor(_FakeBinout(data), deck=deck).csdm(part_ids=[7],
                                                             threshold=0.25)
    assert isinstance(res, CsdmResult)
    assert res.value == pytest.approx(1.0)                 # element crosses 0.25
    assert res.total_volume == pytest.approx(2.0)          # 2x1x1 hex
    assert res.n_elements == 1
    assert res.threshold == 0.25
    assert res.time.tolist() == [0.0, 1.0]
    assert res.damaged_volume.tolist() == pytest.approx([0.0, 2.0])
    assert res.fraction.tolist() == pytest.approx([0.0, 1.0])


def _two_hex_csdm(strain_1, strain_2):
    """Two unit hexes (part 7, elements 1 and 2) with these eps_xx histories."""
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_STRAIN

    nodes = "".join(f"{i + 1:8d}{x:16.1f}{y:16.1f}{z:16.1f}\n" for i, (x, y, z) in
                    enumerate((x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1, 2)))
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n" + nodes + "*ELEMENT_SOLID\n"
        "       1       7       1       2       5       4       7       8      11      10\n"
        "       2       7       2       3       6       5       8       9      12      11\n"
        "*END\n")
    n = len(strain_1)
    data = {("elout", "solid", "ids"): np.array([[1, 2]] * n),
            ("elout", "solid", "time"): np.arange(n, dtype=float)}
    for name in ELOUT_STRAIN:
        data[("elout", "solid", name)] = np.zeros((n, 2))
    data[("elout", "solid", "eps_xx")] = np.column_stack([strain_1, strain_2])
    return deck, data


def test_csdm_functions_and_extractor_agree_on_an_eroded_element() -> None:
    """Element 1 passes 0.15 at state 1 and erodes at 2: damaged it stays. The
    public functions forgot it ([0, 1, 0], final 0); the extractor did not."""
    from HBMToolbox.InjuryExtractor.criteria import csdm, csdm_history
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    s1, s2 = [0.0, 0.2, np.nan], [0.0, 0.1, 0.1]
    volume, fraction = csdm_history(np.array([[0.0], [0.2], [np.nan]]), [1.0])
    assert volume.tolist() == [0.0, 1.0, 1.0]
    assert csdm(np.array([[0.0], [0.2], [np.nan]]), [1.0]) == 1.0
    deck, data = _two_hex_csdm(s1, s2)
    res = InjuryExtractor(_FakeBinout(data), deck=deck).csdm(part_ids=[7])
    volumes = np.ones(2)
    strain = np.column_stack([s1, s2])
    assert res.damaged_volume.tolist() == pytest.approx(csdm_history(strain, volumes)[0])
    assert res.value == pytest.approx(csdm(strain, volumes)) == pytest.approx(0.5)


def test_csdm_counts_an_element_named_twice_once() -> None:
    """[1, 2] is 50%; [1, 2, 1] counted element 1 twice (total 3, 66.7%)."""
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _two_hex_csdm([0.0, 0.2], [0.0, 0.1])
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    once = inj.csdm(element_ids=[1, 2])
    twice = inj.csdm(element_ids=[1, 2, 1])
    assert once.value == pytest.approx(0.5) and once.total_volume == pytest.approx(2.0)
    assert twice.value == once.value and twice.total_volume == once.total_volume
    assert twice.n_elements == 2 and twice.element_ids == [1, 2]
    assert inj.csdm(part_ids=[7, 7]).total_volume == pytest.approx(2.0)


def test_csdm_onsets_by_bisection_match_the_full_comparison() -> None:
    from HBMToolbox.InjuryExtractor.criteria import _csdm_curves

    rng = np.random.default_rng(3)
    peak = np.maximum.accumulate(rng.random((300, 500)) * 0.3, axis=0)
    peak[:, 7] = -np.inf                                    # never measured
    volumes = rng.random(500)
    for threshold in (0.05, 0.15, 0.29, 0.5):
        damaged = peak >= threshold
        volume, fraction, onset = _csdm_curves(peak, volumes, threshold)
        assert np.array_equal(onset, np.where(damaged.any(0), damaged.argmax(0), -1))
        assert np.allclose(volume, damaged @ volumes, rtol=0, atol=1e-9)
        assert np.allclose(fraction, volume / volumes.sum())


class _CountingBinout(_FakeBinout):
    """A FakeBinout that records every read path (to assert the single pass)."""

    def __init__(self, data):
        super().__init__(data)
        self.reads: list = []

    def read(self, *path, columns=None):
        self.reads.append(path)
        return super().read(*path, columns=columns)


def _nodout_fixture() -> dict:
    """nodout for node 100: an x-acceleration pulse and a critical x rotation."""
    data = {
        ("nodout", "time"): np.array([0.0, 1.0]),
        ("nodout", "ids"): np.array([100]),
    }
    for v in ("x_acceleration", "y_acceleration", "z_acceleration",
              "rx_velocity", "ry_velocity", "rz_velocity"):
        data[("nodout", v)] = np.zeros((2, 1))
    data[("nodout", "x_acceleration")] = np.array([[0.0], [100.0]])
    data[("nodout", "rx_velocity")] = np.array([[0.0], [BRIC_CRITICAL[0]]])
    return data


_HEX_PART7_DECK = (
    "*KEYWORD\n*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             2.0             0.0             0.0\n"
    "       3             2.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "       5             0.0             0.0             1.0\n"
    "       6             2.0             0.0             1.0\n"
    "       7             2.0             1.0             1.0\n"
    "       8             0.0             1.0             1.0\n"
    "*ELEMENT_SOLID\n"
    "       1       7       1       2       3       4       5       6       7       8\n"
    "*END\n"
)


def test_run_shares_nodout_read() -> None:
    from HBMToolbox.InjuryExtractor import BricResult, BricSpec, HicResult, HicSpec
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    binout = _CountingBinout(_nodout_fixture())
    report = InjuryExtractor(binout).run([HicSpec(node=100, g=1.0),
                                          BricSpec(node=100)])
    # HIC and BrIC on the same node must share a single nodout read
    assert binout.reads.count(("nodout", "time")) == 1
    assert binout.reads.count(("nodout", "ids")) == 1
    assert isinstance(report.hic, HicResult)
    assert isinstance(report.bric, BricResult)
    assert report.bric.value == pytest.approx(1.0)         # peak == critical (x)


def test_run_bundles_all_metrics_in_spec_order() -> None:
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor import (
        BricResult,
        BricSpec,
        CsdmResult,
        CsdmSpec,
        HicResult,
        HicSpec,
    )
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_STRAIN, InjuryExtractor

    data = _nodout_fixture()
    data[("elout", "solid", "ids")] = np.array([[1], [1]])
    data[("elout", "solid", "time")] = np.array([0.0, 1.0])
    for i, name in enumerate(ELOUT_STRAIN):
        comp = np.zeros((2, 1))
        if i == 0:
            comp[:, 0] = [0.1, 0.3]
        data[("elout", "solid", name)] = comp

    deck = DynaParser.read_string(_HEX_PART7_DECK)
    report = InjuryExtractor(_FakeBinout(data), deck=deck).run([
        HicSpec(node=100, g=1.0),
        BricSpec(node=100),
        CsdmSpec(part_ids=[7], threshold=0.25),
    ])
    assert [type(r).__name__ for r in report.results] == [
        "HicResult", "BricResult", "CsdmResult"]
    assert isinstance(report.hic, HicResult)
    assert isinstance(report.bric, BricResult)
    assert isinstance(report.csdm, CsdmResult)
    assert report.csdm.value == pytest.approx(1.0)
    assert report.csdm.total_volume == pytest.approx(2.0)
    assert report.ribfx is None


def test_report_plot_renders_from_results_without_rereading() -> None:
    plt = _agg_pyplot()
    from HBMToolbox.InjuryExtractor import BricSpec, HicSpec
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    binout = _CountingBinout(_nodout_fixture())
    report = InjuryExtractor(binout).run([HicSpec(node=100, g=1.0),
                                          BricSpec(node=100)])
    reads_after_run = len(binout.reads)

    fig, axes = report.plot()
    assert len(axes) == 2                                  # one panel per metric
    assert any("HIC" in ax.get_title() for ax in axes)
    assert any("BrIC" in ax.get_title() for ax in axes)
    # plotting must render from the stored results -- no further binout reads
    assert len(binout.reads) == reads_after_run
    plt.close(fig)


def test_prepare_csdm_threshold_sweep_without_reread() -> None:
    # prepare_csdm reads + reduces ONCE; re-evaluating at new thresholds must not
    # touch the binout again and must give the right CSDM at each threshold.
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_STRAIN, InjuryExtractor

    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             2.0             0.0             0.0\n"
        "       3             2.0             1.0             0.0\n"
        "       4             0.0             1.0             0.0\n"
        "       5             0.0             0.0             1.0\n"
        "       6             2.0             0.0             1.0\n"
        "       7             2.0             1.0             1.0\n"
        "       8             0.0             1.0             1.0\n"
        "*ELEMENT_SOLID\n"
        "       1       7       1       2       3       4       5       6       7       8\n"
        "*END\n"
    )
    n_states = 2
    data = {
        ("elout", "solid", "ids"): np.array([[1]] * n_states),
        ("elout", "solid", "time"): np.array([0.0, 1.0]),
    }
    for i, name in enumerate(ELOUT_STRAIN):
        comp = np.zeros((n_states, 1))
        if i == 0:                              # eps_xx 0.1 -> 0.3 (peak principal)
            comp[:, 0] = [0.1, 0.3]
        data[("elout", "solid", name)] = comp

    binout = _CountingBinout(data)
    cache = InjuryExtractor(binout, deck=deck).prepare_csdm(part_ids=[7])
    reads_after_prepare = len(binout.reads)

    assert cache.evaluate(0.25).value == pytest.approx(1.0)   # peak 0.3 >= 0.25
    assert cache.evaluate(0.5).value == pytest.approx(0.0)    # peak 0.3 <  0.5
    assert cache.evaluate(0.05).value == pytest.approx(1.0)
    # the whole threshold sweep happened with no further binout reads
    assert len(binout.reads) == reads_after_prepare


@pytest.mark.filterwarnings(
    "ignore::HBMToolbox.InjuryExtractor.criteria.RibProcessingWarning")
def test_prepare_rib_strains_switches_surface_and_filter_without_reread() -> None:
    # prepare_rib_strains precomputes lower/upper/mid peaks once; switching the
    # surface, filter or age must not re-read the binout.
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_SHELL_STRAIN, InjuryExtractor

    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_SHELL_LIST\n         1\n        10        20\n*END\n"
    )
    n_states = 2
    data = {("elout", "shell", "ids"): np.array([[10, 20]] * n_states)}
    # only xx non-zero (max principal == xx); lower/upper chosen so the three
    # surfaces have distinct per-rib maxima: mid=0.05, lower=0.04, upper=0.06
    xx = {"lower": (0.04, 0.01), "upper": (0.06, 0.03)}    # mid -> (0.05, 0.02)
    for surface in ("lower", "upper"):
        for i, name in enumerate(ELOUT_SHELL_STRAIN[surface]):
            comp = np.zeros((n_states, 2))
            if i == 0:
                comp[:, 0], comp[:, 1] = xx[surface]
            data[("elout", "shell", name)] = comp

    binout = _CountingBinout(data)
    inj = InjuryExtractor(binout, deck=deck)
    cache = inj.prepare_rib_strains([1])
    reads_after_prepare = len(binout.reads)

    assert cache.evaluate(45.0, strain_plane="mid").strains.tolist() == pytest.approx([0.05])
    assert cache.evaluate(45.0, strain_plane="lower").strains.tolist() == pytest.approx([0.04])
    assert cache.evaluate(45.0, strain_plane="upper").strains.tolist() == pytest.approx([0.06])
    sweep = cache.evaluate_ages([30.0, 60.0], mps_filter="none", strain_plane="mid")
    assert [r.age for r in sweep] == [30.0, 60.0]
    # surface/filter/age sweep happened with no further binout reads
    assert len(binout.reads) == reads_after_prepare

    # one-shot rib_fracture agrees with the cached evaluation
    assert inj.rib_fracture([1], 45.0, strain_plane="lower").strains.tolist() == pytest.approx(
        [0.04])


def test_mps_reduce_ignores_non_finite() -> None:
    # a single deleted/eroded shell (NaN/inf strain) must not poison the rib
    assert mps_reduce([0.04, np.nan, 0.03], "none") == pytest.approx(0.04)
    assert mps_reduce([0.04, np.inf, 0.03], "none") == pytest.approx(0.04)
    # the percentile is taken over the FINITE elements only
    assert mps_reduce([0.1, 0.2, np.nan, 0.4, 0.5], "MPS95") == pytest.approx(
        float(np.percentile([0.1, 0.2, 0.4, 0.5], 95.0)))
    # only when EVERY element is non-finite is the result NaN
    assert math.isnan(mps_reduce([np.nan, np.inf], "none"))


def test_principal_max_strain_f32_overflow_is_nonfinite() -> None:
    # huge sentinel strains from deleted elements overflow the f32 squares -> a
    # non-finite result, which the injury reductions then drop (not poison).
    eps = np.zeros((1, 6), dtype=np.float32)
    eps[0, 0] = 1e20
    assert not np.isfinite(principal_max_strain(eps)).all()


def test_principal_max_strain_tiny_f32_strain_is_finite() -> None:
    # 2p^3 underflows to zero in f32 long before p does (around p ~ 1e-15), and
    # det underflows with it -- the quotient was then 0/0 = NaN for elements
    # carrying a merely tiny strain, which the reductions dropped as if they were
    # deleted shells (and so biased any percentile filter upward).
    for mag in (1e-13, 1e-15, 1e-20, 1e-30):
        eps = np.zeros((1, 6), dtype=np.float32)
        eps[0, 0] = mag
        value = principal_max_strain(eps)
        assert np.isfinite(value).all(), f"uniaxial f32 strain {mag:g} -> {value}"
        # the fallback is exact to O(p), i.e. to well inside f32 resolution
        assert float(value[0]) == pytest.approx(mag, rel=0.1)


def test_principal_max_strain_tiny_strain_matches_numexpr_path(monkeypatch) -> None:
    # the numexpr kernel divides by the same 2p^3 and must agree with numpy
    from HBMToolbox.InjuryExtractor.criteria import (
        _NUMEXPR_MIN_SIZE,
        _numexpr,
        max_principal_from_components,
    )

    monkeypatch.delenv("HBMTOOLBOX_NO_NUMEXPR", raising=False)
    if _numexpr() is None:
        pytest.skip("numexpr not installed")

    n = _NUMEXPR_MIN_SIZE + 1000        # large enough to take the numexpr path
    comps = [np.full(n, 1e-20, dtype=np.float32)] + [
        np.zeros(n, dtype=np.float32) for _ in range(5)]
    fast = max_principal_from_components(*comps)
    monkeypatch.setenv("HBMTOOLBOX_NO_NUMEXPR", "1")
    slow = max_principal_from_components(*comps)
    assert np.isfinite(fast).all()
    assert np.allclose(fast, slow, rtol=1e-5)


def test_rib_risk_maps_nan_strain_to_nan_not_zero() -> None:
    # a rib with no surviving shells is UNKNOWN, not unloaded: falling through
    # the `strain > 0` branch would score the most-damaged rib as the safest.
    assert math.isnan(float(larsson_rib_risk(np.nan, 45.0)))
    assert math.isnan(float(weibull_rib_risk(np.nan, 45.0, coeffs=WEIBULL_COEFFS)))
    # non-positive strain is still a genuine zero
    assert float(larsson_rib_risk(0.0, 45.0)) == 0.0
    assert float(weibull_rib_risk(-0.1, 45.0, coeffs=WEIBULL_COEFFS)) == 0.0


def test_rib_fracture_without_measured_strain_is_nan_and_warns(caplog) -> None:
    # no shell of rib 2 has a finite strain: missing data, not erosion. It must
    # neither be scored as safe (0) nor as fractured (1): everything is NaN.
    with caplog.at_level("WARNING"):
        res = rib_fracture([0.03, np.nan, 0.05], age=45.0, labels=["a", "b", "c"])
    assert res.unmeasured.tolist() == [False, True, False]
    assert res.n_unmeasured == 1
    assert math.isnan(float(res.probabilities[1]))
    assert math.isnan(float(res.strains[1]))
    assert math.isnan(res.expected_nfr)
    assert np.isnan(res.pmf).all()
    assert all(math.isnan(p) for _, p in res.endpoints)
    assert any("(b)" in r.getMessage() for r in caplog.records)
    # the measured ribs keep their probabilities
    intact = rib_fracture([0.03, 0.05], age=45.0)
    assert res.probabilities[[0, 2]] == pytest.approx(intact.probabilities)
    assert rib_fracture([0.03, 0.05], age=45.0).n_unmeasured == 0


def test_poisson_binomial_and_endpoints_give_nan_for_a_nan_probability() -> None:
    from HBMToolbox.InjuryExtractor import endpoint_probabilities, poisson_binomial_pmf

    pmf = poisson_binomial_pmf([0.3, np.nan])
    assert pmf.shape == (3,) and np.isnan(pmf).all()
    assert all(math.isnan(p) for _, p in endpoint_probabilities(pmf, (1, 2, "3+")))


def test_rib_fracture_has_no_eroded_risk_any_more() -> None:
    with pytest.raises(TypeError):
        rib_fracture([0.03], age=45.0, eroded_risk=1.0)


def _rib_extractor(columns):
    """Two single-shell ribs (shells 10, 20); *columns* = (shell 10, shell 20) series."""
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_SHELL_STRAIN, InjuryExtractor

    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*SET_SHELL_LIST\n         1\n        10\n"
        "*SET_SHELL_LIST\n         2\n        20\n*END\n"
    )
    n_states = len(columns[0])
    data = {("elout", "shell", "ids"): np.array([[10, 20]] * n_states)}
    for surface in ("lower", "upper"):
        for i, name in enumerate(ELOUT_SHELL_STRAIN[surface]):
            comp = np.zeros((n_states, 2))
            if i == 0:
                comp[:, 0], comp[:, 1] = columns[0], columns[1]
            data[("elout", "shell", name)] = comp
    return InjuryExtractor(_FakeBinout(data), deck=deck)


def test_a_shell_counts_only_up_to_its_erosion() -> None:
    # finite, NaN, finite again: the 0.9 after the deletion must not count
    nan = np.nan
    inj = _rib_extractor(([0.02, 0.04, nan, 0.9], [0.03, 0.03, 0.03, 0.03]))
    res = inj.rib_fracture([1, 2], age=45.0)
    assert res.strains.tolist() == pytest.approx([0.04, 0.03])
    assert res.eroded_shells.tolist() == [1, 0]
    assert res.unmeasured_shells.tolist() == [0, 0]
    assert np.isfinite(res.probabilities).all()


def test_erosion_at_a_high_strain_keeps_that_peak_and_is_no_fracture() -> None:
    inj = _rib_extractor(([0.01, 0.08, np.inf, np.inf], [0.03] * 4))
    res = inj.rib_fracture([1, 2], age=45.0)
    assert res.strains[0] == pytest.approx(0.08)
    intact = rib_fracture([0.08, 0.03], age=45.0)
    assert res.probabilities == pytest.approx(intact.probabilities)   # not set to 1


def test_a_fully_eroded_rib_is_scored_on_its_strains_up_to_erosion(caplog) -> None:
    inj = _rib_extractor(([0.02, 0.05, np.nan], [0.03, 0.03, 0.03]))
    with caplog.at_level("INFO"):
        res = inj.rib_fracture([1, 2], age=45.0)
    assert res.eroded_shells.tolist() == [1, 0]           # every shell of rib 1
    assert res.n_unmeasured == 0
    assert res.strains.tolist() == pytest.approx([0.05, 0.03])
    assert np.isfinite(res.expected_nfr)
    warned = [r for r in caplog.records
              if r.levelname == "WARNING" and "all 1 shell(s) eroded" in r.getMessage()]
    assert warned and "rib1" in warned[0].getMessage()
    assert any(r.levelname == "INFO" and "eroded during the run" in r.getMessage()
               for r in caplog.records)


def test_extractor_rib_without_any_finite_strain_is_nan(caplog) -> None:
    # non-finite from the first state: nothing was ever measured
    inj = _rib_extractor(([0.03] * 3, [np.nan] * 3))
    with caplog.at_level("WARNING"):
        res = inj.rib_fracture([1, 2], age=45.0)
    assert res.labels == ["rib1", "rib2"]
    assert res.unmeasured.tolist() == [False, True]
    assert res.n_unmeasured == 1
    assert res.unmeasured_shells.tolist() == [0, 1]
    assert res.eroded_shells.tolist() == [0, 0]
    assert math.isnan(float(res.probabilities[1]))
    assert math.isnan(res.expected_nfr)
    assert any("rib2" in r.getMessage() and "measured strain" in r.getMessage()
               for r in caplog.records)


def test_up_to_erosion_masks_from_the_first_non_finite_state_on() -> None:
    from HBMToolbox.InjuryExtractor.extractor import (
        _eroded_during_run,
        _peak_over_states,
        _up_to_erosion,
    )

    nan = np.nan
    a = np.array([[1.0, nan, 1.0, 2.0],
                  [3.0, 2.0, nan, 2.0],
                  [2.0, 9.0, 7.0, 2.0],
                  [2.0, 9.0, np.inf, 2.0]])
    assert _peak_over_states(a).tolist() == [3.0, -np.inf, 1.0, 2.0]
    assert _eroded_during_run(a).tolist() == [False, False, True, False]
    finite = np.ones((3, 2))
    assert _up_to_erosion(finite) is finite                    # fast path, no copy
    assert np.isnan(a).any()                                   # input untouched
    b = a.copy()
    assert _up_to_erosion(b, inplace=True) is b and b[2, 2] == -np.inf


def test_every_weibull_preset_is_reachable_as_a_model() -> None:
    # A fit reachable only by setting `coeffs` by hand is a fit that arrives
    # without its strain processing -- so every preset needs a model entry.
    from HBMToolbox.InjuryExtractor import RIB_RISK_MODELS, RIB_WEIBULL_PRESETS
    from HBMToolbox.InjuryExtractor.criteria import _model_for_coeffs

    for key, coeffs in RIB_WEIBULL_PRESETS.items():
        model = _model_for_coeffs(coeffs)
        assert model is not None, f"preset {key!r} has no RibRiskModel"
    # and the preset names themselves resolve
    for key in RIB_WEIBULL_PRESETS:
        assert rib_risk_model(key).coeffs == RIB_WEIBULL_PRESETS[key]
    # every model's coeffs are distinct, so the reverse lookup is 1:1
    seen = [m.coeffs for m in RIB_RISK_MODELS.values()]
    assert len(seen) == len({(type(c).__name__, c) for c in seen})


def test_coeffs_bring_their_models_strain_processing() -> None:
    # THE FIX: choosing a risk function must not leave the processing behind on
    # the previous model's -- that evaluated the Heo IRF on Larsson's strain.
    m = resolve_rib_processing(coeffs=WEIBULL_COEFFS)
    assert (m.strain_measure, m.strain_plane, m.mps_filter) == ("tensile", "mid", "mps95")
    m = resolve_rib_processing(coeffs=LARSSON_COEFFS)
    assert (m.strain_measure, m.strain_plane, m.mps_filter) == ("tensile", "mid", "none")
    # no model and no coeffs is the Larsson model: tensile, at its per-rib peak
    m = resolve_rib_processing()
    assert (m.strain_measure, m.strain_plane, m.mps_filter) == ("tensile", "mid", "none")
    assert m.coeffs == LARSSON_COEFFS
    # the PMHS curve is Heo's Weibull form of it, and takes Heo's MPS95 tensile
    # processing with it (Table II: "BASED ON MPS95 TENSILE STRAIN")
    m = resolve_rib_processing("pmhs")
    assert (m.strain_measure, m.mps_filter) == ("tensile", "mps95")


def test_resolve_rib_processing_overrides_and_contradictions() -> None:
    from HBMToolbox.InjuryExtractor import RibProcessingWarning

    # an explicit override wins ...
    with pytest.warns(RibProcessingWarning, match="mps_filter"):
        m = resolve_rib_processing("ghbmc6", mps_filter="none")
    assert m.mps_filter == "none" and m.strain_measure == "tensile"
    assert "[overridden]" in m.name          # provenance records it
    # ... an alias of the model's own value is not a contradiction
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = resolve_rib_processing("larsson21", strain_plane="center",
                                   strain_measure="TENSILE")
    assert (m.strain_plane, m.strain_measure) == ("mid", "tensile")
    assert "[overridden]" not in m.name
    # model and different coeffs have no sensible reading -> raise
    with pytest.raises(ValueError, match="disagree"):
        resolve_rib_processing("ghbmc6", coeffs=LARSSON_COEFFS)
    # custom coefficients cannot inherit anything; fall back, do not warn
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = resolve_rib_processing(coeffs=LarssonCoeffs(alpha=0.4, beta_0=-3.0,
                                                        beta_1=-0.01))
    assert m.strain_measure == "tensile" and "custom" in m.name


def test_extractor_rib_model_routes_agree_and_default_is_unchanged() -> None:
    # the three ways to ask for GHBMC6 must give the same number, and the
    # no-argument default must stay the Larsson result it always was.
    from HBMToolbox.InjuryExtractor import RibfxSpec
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _rib_part_deck_and_data()
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)

    by_model = inj.rib_fracture(rib_parts=[100], age=45.0, model="GHBMC6")
    by_coeffs = inj.rib_fracture(rib_parts=[100], age=45.0, coeffs=WEIBULL_COEFFS)
    spec = RibfxSpec(rib_parts=[100], age=45.0).set_risk_function("GHBMC6")
    by_spec = inj.rib_fracture(rib_parts=[100], age=45.0, model=spec.model,
                               coeffs=spec.coeffs, strain_measure=spec.strain_measure,
                               strain_plane=spec.strain_plane,
                               mps_filter=spec.mps_filter)
    assert by_coeffs.probabilities == pytest.approx(by_model.probabilities)
    assert by_spec.probabilities == pytest.approx(by_model.probabilities)
    assert by_model.model == "GHBMC v6.0 (Heo 2026, combined)"

    # the Larsson default is untouched by all of this
    default = inj.rib_fracture(rib_parts=[100], age=45.0)
    explicit = inj.rib_fracture(rib_parts=[100], age=45.0, coeffs=LARSSON_COEFFS,
                                strain_measure="tensile", strain_plane="mid",
                                mps_filter="none")
    assert default.probabilities == pytest.approx(explicit.probabilities)
    assert default.model == "Larsson (2021)"


def test_ribfx_spec_model_field_flows_through_run() -> None:
    from HBMToolbox.InjuryExtractor import RibfxSpec
    from HBMToolbox.InjuryExtractor.criteria import RibFractureResult
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _rib_part_deck_and_data()
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    report = inj.run([RibfxSpec(rib_parts=[[100]], ages=(45.0,), model="thums41_lateral")])
    ribfx = [r for r in report.results if isinstance(r, RibFractureResult)]
    assert len(ribfx) == 1
    assert ribfx[0].model == "THUMS v4.1 (Heo 2026, lateral)"


def test_no_built_in_model_uses_the_absolute_principal_strain() -> None:
    """Heo et al. (2026) argue against it, and Larsson (2021a) did not use it.

    "unlike some other past studies, where the absolute value of the strain had
    been explored [...] it may be more appropriate to consider just the tensile
    strain [...] because cortical bone exhibits higher strength and stiffness
    under compressive loading than under tensile loading."
    """
    from HBMToolbox.InjuryExtractor import RIB_RISK_MODELS

    assert all(m.strain_measure == "tensile" for m in RIB_RISK_MODELS.values())
    # the Heo-fit models carry that paper's MPS95; Larsson's own is the raw peak
    assert RIB_RISK_MODELS["larsson21"].mps_filter == "none"
    for key in ("pmhs", "thums41", "ghbmc6", "thums41_frontal",
                "thums41_lateral", "ghbmc6_frontal", "ghbmc6_lateral"):
        assert RIB_RISK_MODELS[key].mps_filter == "mps95", key


def test_rib_fracture_warns_outside_the_admissible_age_range() -> None:
    from HBMToolbox.InjuryExtractor import RIB_AGE_RANGE, RibAgeWarning

    assert RIB_AGE_RANGE == (25.0, 80.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # inside the range: silent
        for age in (25.0, 45.0, 64.0, 80.0):
            rib_fracture([0.03], age=age)
    for age in (20.0, 85.0):
        with pytest.warns(RibAgeWarning, match="25-80"):
            rib_fracture([0.03], age=age)
    # the forgotten-age case is called out by name
    with pytest.warns(RibAgeWarning, match="was it meant to be set"):
        rib_fracture([0.03], age=0.0)


def test_rib_fracture_robust_to_deleted_element() -> None:
    # one rib shell is deleted (NaN strain at every state); the rib strain must
    # come from the surviving shell, not be NaN.
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_SHELL_STRAIN, InjuryExtractor

    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_SHELL_LIST\n         1\n        10        20\n*END\n"
    )
    n_states = 2
    data = {("elout", "shell", "ids"): np.array([[10, 20]] * n_states)}
    xx = {"lower": (0.05, np.nan), "upper": (0.05, np.nan)}   # shell 20 deleted
    for surface in ("lower", "upper"):
        for i, name in enumerate(ELOUT_SHELL_STRAIN[surface]):
            comp = np.zeros((n_states, 2))
            if i == 0:
                comp[:, 0], comp[:, 1] = xx[surface]
            data[("elout", "shell", name)] = comp

    res = InjuryExtractor(_FakeBinout(data), deck=deck).rib_fracture([1], age=45.0)
    assert res.strains.tolist() == pytest.approx([0.05])      # NaN shell ignored
    assert np.isfinite(res.probabilities).all()
    assert res.unmeasured_shells.tolist() == [1]              # ... and counted
    assert res.eroded_shells.tolist() == [0]
    assert res.n_unmeasured == 0                              # the rib is not lost


# --------------------------------------------------------------------------- #
# PVP -- peak virtual power
# --------------------------------------------------------------------------- #

def _uniaxial(n_states=3):
    """Uniaxial tension: sigma_xx = 2, eps_xx ramping at 0.1 per time unit.

    Virtual power is then sigma_xx * d(eps_xx)/dt = 2 * 0.1 = 0.2 for both
    formulations (no shear, and the principal directions coincide).
    """
    time = np.arange(n_states, dtype=float)
    zero = np.zeros((n_states, 1))
    sxx = np.full((n_states, 1), 2.0)
    exx = (0.1 * time)[:, None]
    stress = (sxx, zero, zero, zero, zero, zero)
    strain = (exx, zero, zero, zero, zero, zero)
    return time, stress, strain


def test_virtual_power_uniaxial_is_stress_times_strain_rate() -> None:
    from HBMToolbox.InjuryExtractor import pvp, virtual_power

    time, stress, strain = _uniaxial()
    for variant in ("tensor", "principal"):
        power = virtual_power(time, stress, strain, variant=variant)
        assert power.shape == (3, 1)
        assert power.ravel() == pytest.approx([0.2, 0.2, 0.2])
        assert pvp(power) == pytest.approx(0.2)


def test_virtual_power_tensor_counts_the_shear_work_and_principal_does_not() -> None:
    # pure shear: sigma_xy = 3, eps_xy ramping at 0.05 per time unit.
    # tensor:    sigma:eps_dot = 2 * 3 * 0.05 = 0.3  (the off-diagonal twice)
    # principal: sigma_1 = 3, eps_1 = eps_xy -> d/dt = 0.05, so 3 * 0.05 = 0.15
    from HBMToolbox.InjuryExtractor import virtual_power

    time = np.arange(3, dtype=float)
    zero = np.zeros((3, 1))
    sxy = np.full((3, 1), 3.0)
    exy = (0.05 * time)[:, None]
    stress = (zero, zero, zero, sxy, zero, zero)
    strain = (zero, zero, zero, exy, zero, zero)

    tensor = virtual_power(time, stress, strain, variant="tensor")
    principal = virtual_power(time, stress, strain, variant="principal")
    assert tensor.ravel() == pytest.approx([0.3, 0.3, 0.3])
    assert principal.ravel() == pytest.approx([0.15, 0.15, 0.15])

    # engineering shear strains (gamma = 2 eps) are halved first -> same as tensor/2
    eng = virtual_power(time, stress, (zero, zero, zero, 2.0 * exy, zero, zero),
                        variant="tensor", engineering_shear=True)
    assert eng.ravel() == pytest.approx([0.3, 0.3, 0.3])


def test_virtual_power_rejects_an_unknown_variant() -> None:
    from HBMToolbox.InjuryExtractor import virtual_power

    time, stress, strain = _uniaxial()
    with pytest.raises(ValueError, match="unknown PVP variant"):
        virtual_power(time, stress, strain, variant="deviatoric")


def test_pvp_filters_reduce_the_element_peaks() -> None:
    from HBMToolbox.InjuryExtractor import pvp

    # 2 states, 100 elements: one hot element at 10.0, the rest at 1.0
    power = np.ones((2, 100))
    power[1, 0] = 10.0
    assert pvp(power, "none") == pytest.approx(10.0)      # the outlier dominates
    assert pvp(power, "MPS95") == pytest.approx(1.0)      # ... and is filtered out
    assert pvp(power, "MPS98") == pytest.approx(1.0)


def test_pvp_ignores_deleted_elements() -> None:
    from HBMToolbox.InjuryExtractor import pvp

    power = np.array([[1.0, 5.0], [2.0, np.nan]])         # element 2 eroded
    assert pvp(power, "none") == pytest.approx(5.0)       # its last state ignored


def _pvp_deck_and_data(n_states=3):
    """One solid part (2 elements) with a uniaxial stress/strain history."""
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_STRAIN, ELOUT_STRESS

    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        + "".join(f"{i:8d}{0.0:16.6f}{0.0:16.6f}{0.0:16.6f}\n" for i in range(1, 9))
        + "*ELEMENT_SOLID\n"
        "       1       7       1       2       3       4       5       6       7       8\n"
        "       2       7       1       2       3       4       5       6       7       8\n"
        "*END\n"
    )
    time = np.arange(n_states, dtype=float)
    data = {("elout", "solid", "ids"): np.array([[1, 2]] * n_states),
            ("elout", "solid", "time"): time}
    for name in ELOUT_STRESS + ELOUT_STRAIN:
        data[("elout", "solid", name)] = np.zeros((n_states, 2))
    # element 1: sigma_xx = 2, eps_xx ramping 0.1/unit -> power 0.2
    # element 2: sigma_xx = 1, eps_xx ramping 0.1/unit -> power 0.1
    data[("elout", "solid", "sig_xx")] = np.array([[2.0, 1.0]] * n_states)
    data[("elout", "solid", "eps_xx")] = np.column_stack([0.1 * time, 0.1 * time])
    return deck, data


def _erosion_data():
    """The PVP solid data with element 1's eps_xx eroded after state 1 (a 0.9 returns)."""
    deck, data = _pvp_deck_and_data(n_states=4)
    eps = data[("elout", "solid", "eps_xx")].copy()
    eps[:, 0] = [0.0, 0.1, np.nan, 0.9]
    eps[:, 1] = [0.0, 0.05, 0.06, 0.07]
    data[("elout", "solid", "eps_xx")] = eps
    return deck, data


def test_mps_csdm_and_pvp_count_an_eroded_element_only_up_to_its_erosion() -> None:
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _erosion_data()
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    mps = inj.prepare_mps(part_ids=[7])
    assert mps.peak_per_element.tolist() == pytest.approx([0.1, 0.07])
    csdm = inj.prepare_csdm(part_ids=[7])
    assert csdm._running_peak[-1].tolist() == pytest.approx([0.1, 0.07])
    pvp = inj.prepare_pvp(part_ids=[7])
    assert np.isfinite(pvp.peak_per_element).all()
    # element 1's 0.9 jump after the deletion would have given a far larger power
    assert pvp.peak_per_element[0] < 0.5


def test_cfc_filtered_pvp_keeps_an_element_up_to_its_erosion() -> None:
    """60 valid states, then 20 in which element 1 is eroded (NaN strain). Filtered
    over the whole column, the NaN went back over the first 60 states: element 1
    read as never measured, and PVP was its neighbour's. Filtered up to the
    erosion it is the 60-state run's, exactly."""
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    def run(n_states, erode):
        deck, data = _pvp_deck_and_data(n_states)
        t = np.arange(n_states) * 0.1
        data[("elout", "solid", "time")] = t
        eps = np.column_stack([0.05 * np.sin(t / 2.0), 0.03 * np.sin(t / 2.0)])
        if erode:
            eps[60:, 0] = np.nan
        data[("elout", "solid", "eps_xx")] = eps
        return InjuryExtractor(_FakeBinout(data), deck=deck).pvp(part_ids=[7], cfc=180)

    whole, eroded = run(60, False), run(80, True)
    assert eroded.value == pytest.approx(whole.value, rel=1e-12)
    assert eroded.peak_per_element[0] == pytest.approx(whole.peak_per_element[0],
                                                       rel=1e-12)
    assert eroded.n_unmeasured == 0


def test_cfc_filter_up_to_erosion_leaves_too_short_an_element_out() -> None:
    from HBMToolbox.InjuryExtractor.filters import cfc_filter, cfc_filter_up_to_erosion

    t = np.arange(40) * 0.1
    v = np.column_stack([np.sin(t), np.cos(t), np.sin(2 * t)])
    v[30:, 1] = np.nan                      # eroded at state 30
    v[5:, 2] = np.nan                       # at state 5: too short to filter
    out, short = cfc_filter_up_to_erosion(t, v, 180)
    assert short == 1 and np.isnan(out[:, 2]).all()
    assert np.array_equal(out[:, 0], cfc_filter(t, v[:, 0], 180))
    assert np.array_equal(out[:30, 1], cfc_filter(t[:30], v[:30, 1], 180))
    assert np.isnan(out[30:, 1]).all()


def test_strain_rate_at_an_erosion_is_the_backward_difference() -> None:
    from HBMToolbox.InjuryExtractor.criteria import strain_rate

    rate = strain_rate([0.0, 1.0, 2.0, 3.0], np.array([[0.0], [0.1], [0.3], [np.nan]]))
    assert rate[:3, 0].tolist() == pytest.approx([0.1, 0.15, 0.2])
    assert np.isnan(rate[3, 0])


def test_extractor_pvp_end_to_end() -> None:
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _pvp_deck_and_data()
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)

    res = inj.pvp(part_ids=[7], threshold=0.5)
    assert res.variant == "tensor"
    assert res.n_elements == 2
    assert res.value == pytest.approx(0.2)               # the hotter element
    assert res.peak_per_element.tolist() == pytest.approx([0.2, 0.1])
    assert res.history[-1] == pytest.approx(0.2)
    assert res.threshold == 0.5                          # 0.2 <= 0.5 -> passes
    # kg-mm-ms: GPa/ms -> W/m^3
    assert res.value_si == pytest.approx(0.2e12)

    # the principal variant agrees here (uniaxial, no shear)
    assert inj.pvp(part_ids=[7], variant="principal").value == pytest.approx(0.2)


def test_prepare_pvp_reuses_the_read_across_filters_but_not_the_variant() -> None:
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _pvp_deck_and_data()
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    cache = inj.prepare_pvp(part_ids=[7])
    assert cache.variant == "tensor"
    # the threshold and the filter are re-evaluable on the prepared cache ...
    assert cache.evaluate(mps_filter="none").value == pytest.approx(0.2)
    assert cache.evaluate(mps_filter="MPS95").value == pytest.approx(0.195)
    assert cache.evaluate(threshold=0.1).threshold == 0.1
    # ... but every evaluation carries the variant the read was reduced with, and
    # the other one needs its own prepare
    assert {cache.evaluate(mps_filter=f).variant for f in ("none", "MPS95")} == {"tensor"}
    assert inj.prepare_pvp(part_ids=[7], variant="principal").variant == "principal"


def test_run_pvp_spec() -> None:
    from HBMToolbox.InjuryExtractor import PvpSpec
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _pvp_deck_and_data()
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    report = inj.run([PvpSpec(part_ids=[7], variant="principal", mps_filter="MPS95")])
    assert report.pvp is not None
    assert report.pvp.variant == "principal"
    assert report.pvp.mps_filter == "MPS95"


@pytest.mark.parametrize("spacing", ["uniform", "uneven", "float32"])
def test_strain_rate_is_numpys_gradient_bit_for_bit(spacing) -> None:
    """The strain rate is ``np.gradient``'s formula written in place, for the
    memory it saves on a brain -- and must stay the same number, to the bit,
    or every PVP computed before it would move."""
    from HBMToolbox.InjuryExtractor.criteria import strain_rate

    rng = np.random.default_rng(3)
    time = {"uniform": np.linspace(0.0, 10.0, 41),
            "uneven": np.cumsum(rng.uniform(0.1, 0.5, 41)),
            # what a binout holds: an even grid, rounded to single precision
            "float32": np.linspace(0.0, 150.0, 41).astype(np.float32)}[spacing]
    strain = rng.standard_normal((41, 7)).astype(np.float32)

    expected = np.gradient(np.asarray(strain, dtype=float),
                           np.asarray(time, dtype=float), axis=0)
    assert np.array_equal(strain_rate(time, strain), expected)
    # Two states: only the one-sided ends.
    assert np.array_equal(strain_rate(time[:2], strain[:2]),
                          np.gradient(np.asarray(strain[:2], dtype=float),
                                      np.asarray(time[:2], dtype=float), axis=0))


def test_virtual_power_is_the_same_whatever_the_block(monkeypatch) -> None:
    """The contraction is worked a block of elements at a time, for the cache
    and the memory. An element's power depends on no other element, so the
    block size must not show in the answer at all."""
    from HBMToolbox.InjuryExtractor import criteria

    rng = np.random.default_rng(4)
    time = np.cumsum(rng.uniform(0.1, 0.3, 25))
    stress = [rng.standard_normal((25, 101)).astype(np.float32) for _ in range(6)]
    strain = [rng.standard_normal((25, 101)).astype(np.float32) for _ in range(6)]

    whole = criteria.virtual_power(time, stress, strain)
    monkeypatch.setattr(criteria, "_POWER_BLOCK_VALUES", 25 * 7)   # 7 columns
    blocked = criteria.virtual_power(time, stress, strain)

    assert np.array_equal(whole, blocked)
    # ...and it is the contraction, component by component, in float64.
    expected = sum(np.gradient(np.asarray(e, dtype=float), time, axis=0)
                   * np.asarray(s, dtype=float) * (2.0 if i >= 3 else 1.0)
                   for i, (s, e) in enumerate(zip(stress, strain, strict=True)))
    assert np.allclose(whole, expected, rtol=1e-12, atol=0.0)


def test_virtual_power_takes_the_components_one_at_a_time() -> None:
    """PVP is the criterion that reads two tensors, and that is its whole cost.

    A brain-sized selection is a couple of hundred megabytes per component, so
    twelve of them in memory together is what made this the expensive one. The
    tensor contraction is a sum over components and needs one (stress, strain)
    pair at once, so ``virtual_power`` *indexes* its arguments rather than
    listing them up front -- which is what lets ``prepare_pvp`` read a
    component at the moment it is wanted and let go of it again.

    Pinned by the order the components are asked for: interleaved is streaming,
    six-then-six would be a caller that had already materialised both.
    """
    from HBMToolbox.InjuryExtractor.criteria import virtual_power

    time = np.array([0.0, 1.0, 2.0])
    asked: list[str] = []

    class _Source:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __len__(self) -> int:
            return 6

        def __getitem__(self, index: int):
            asked.append(f"{self.tag}{index}")
            return np.full((3, 2), 0.1 * (index + 1))

    power = virtual_power(time, _Source("s"), _Source("e"))

    assert power.shape == (3, 2)
    assert asked == ["e0", "s0", "e1", "s1", "e2", "s2",
                     "e3", "s3", "e4", "s4", "e5", "s5"]
    # ... and a plain list of arrays still works, which is the documented form.
    comps = [np.full((3, 2), 0.1 * (i + 1)) for i in range(6)]
    assert np.array_equal(virtual_power(time, comps, comps), power)


def test_prepare_pvp_asks_the_binout_for_the_columns_it_wants() -> None:
    """Not the whole branch, then a slice of it.

    ``elout`` carries every element the deck asked output for; a criterion
    wants one organ. Read whole and narrowed afterwards, the full-width array
    is built and thrown away once per channel -- and PVP does that twelve
    times, which is more memory than the criterion's own arrays.
    """
    from HBMToolbox.InjuryExtractor import InjuryExtractor

    n_states, n_all = 4, 5
    data = {("elout", "solid", "time"): np.linspace(0.0, 3.0, n_states),
            ("elout", "solid", "ids"): np.arange(1, n_all + 1)}
    for name in ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx",
                 "sig_xx", "sig_yy", "sig_zz", "sig_xy", "sig_yz", "sig_zx"):
        data[("elout", "solid", name)] = np.tile(
            np.arange(n_all, dtype=float), (n_states, 1))

    class _Narrow(_FakeBinout):
        def __init__(self, data) -> None:
            super().__init__(data)
            self.widths: list = []

        def read(self, *path, columns=None):
            out = super().read(*path, columns=columns)
            if path[-1].startswith(("eps_", "sig_")):
                self.widths.append(out.shape[1])
            return out

    binout = _Narrow(data)
    cache = InjuryExtractor(binout).prepare_pvp(element_ids=[2, 4])

    assert cache.element_ids == [2, 4]
    # Twelve channels, every one of them read two elements wide, not five.
    assert binout.widths == [2] * 12


# --------------------------------------------------------------------------- #
# DAMAGE -- Euro NCAP TB 035 / Gabler et al. (2019)
# --------------------------------------------------------------------------- #

def _damage_pulse(peak: float = 0.02, duration: float = 50.0,
                  end: float = 100.0, n: int = 1001):
    """A half-sine angular-velocity pulse in kg-mm-ms (rad/ms over ms)."""
    t = np.linspace(0.0, end, n)
    return t, peak * np.sin(np.pi * t / duration) * (t <= duration)


def test_damage_matrices_are_a_spring_network() -> None:
    """Assembled from six rates, so symmetry is a result and not a decision."""
    from HBMToolbox.InjuryExtractor import DAMAGE_A1, damage_matrices

    m, c, k = damage_matrices()
    assert np.allclose(m, np.eye(3))
    assert np.allclose(k, k.T)
    assert k.diagonal() == pytest.approx([33778.3, 23493.0, 18571.3])
    assert c == pytest.approx(DAMAGE_A1 * k)
    # Only x-z is coupled: TB 035 gives kxy = kyz = 0.
    assert k[0, 1] == 0.0 and k[1, 2] == 0.0
    assert k[0, 2] == pytest.approx(-1636.3)


def test_damage_response_matches_the_analytic_step_response() -> None:
    """The y axis is uncoupled, so it has a closed-form answer to check against."""
    from HBMToolbox.InjuryExtractor import damage_matrices, damage_response

    _, c, k = damage_matrices()
    ky, cy = k[1, 1], c[1, 1]
    omega = np.sqrt(ky)
    zeta = cy / (2.0 * omega)
    omega_d = omega * np.sqrt(1.0 - zeta ** 2)

    t = np.linspace(0.0, 0.2, 20001)                  # seconds
    amplitude = 1000.0                                # rad/s^2, applied as a step
    alpha = np.zeros((t.size, 3))
    alpha[:, 1] = amplitude

    exact = (amplitude / ky) * (
        1.0 - np.exp(-zeta * omega * t)
        * (np.cos(omega_d * t) + zeta / np.sqrt(1.0 - zeta ** 2)
           * np.sin(omega_d * t)))
    got = damage_response(t, alpha)[:, 1]
    assert np.abs(got - exact).max() < 1e-6 * np.abs(exact).max()
    assert got[-1] == pytest.approx(amplitude / ky, rel=1e-3)   # settles at A/k


def test_damage_is_the_same_number_in_any_unit_system() -> None:
    """The model is SI and does not scale with the deck.

    Angular velocity is rad per *model* time unit, so converting it needs both
    the differentiation and a division by time_unit. With only one of the two,
    every kg-mm-ms DAMAGE comes out a thousand times small -- which looks like a
    well-restrained occupant rather than like a bug.
    """
    from HBMToolbox.InjuryExtractor import damage

    t_ms, omega_ms = _damage_pulse()
    zero = np.zeros_like(t_ms)
    in_ms = damage(t_ms, zero, omega_ms, zero, time_unit=1e-3)
    in_s = damage(t_ms * 1e-3, zero, omega_ms * 1e3, zero, time_unit=1.0)
    assert in_ms.value == pytest.approx(in_s.value, rel=1e-9)
    assert in_ms.value == pytest.approx(0.16834, abs=5e-5)


def test_damage_of_a_still_head_is_zero() -> None:
    from HBMToolbox.InjuryExtractor import damage

    t = np.linspace(0.0, 100.0, 501)
    zero = np.zeros_like(t)
    result = damage(t, zero, zero, zero)
    assert result.value == 0.0
    assert result.risk_ais2 == 0.0
    assert result.modifier == 0


def test_damage_couples_x_with_z_and_leaves_y_alone() -> None:
    """kxz is the only off-diagonal rate, and it shows in the response."""
    from HBMToolbox.InjuryExtractor import damage

    t, pulse = _damage_pulse()
    zero = np.zeros_like(t)
    on_y = damage(t, zero, pulse, zero)
    on_x = damage(t, pulse, zero, zero)
    assert np.allclose(on_y.displacement[:, [0, 2]], 0.0)
    assert np.abs(on_x.displacement[:, 2]).max() > 0.0     # x drags z along
    assert np.allclose(on_x.displacement[:, 1], 0.0)


def test_damage_reads_the_shape_of_a_pulse_not_just_its_peak() -> None:
    """What separates it from BrIC: same peak velocity, different history."""
    from HBMToolbox.InjuryExtractor import bric, damage

    t, slow = _damage_pulse(duration=80.0)
    _, fast = _damage_pulse(duration=15.0)
    zero = np.zeros_like(t)
    assert bric(zero, slow, zero) == pytest.approx(bric(zero, fast, zero))
    assert damage(t, zero, fast, zero).value > damage(t, zero, slow, zero).value


def test_damage_value_is_the_peak_of_the_magnitude_it_carries() -> None:
    from HBMToolbox.InjuryExtractor import damage

    t, pulse = _damage_pulse()
    zero = np.zeros_like(t)
    result = damage(t, zero, pulse, zero)
    assert result.value == pytest.approx(result.magnitude.max())
    assert result.t_peak == pytest.approx(t[int(np.argmax(result.magnitude))])
    assert result.alpha.shape == (t.size, 3)
    assert result.displacement.shape == (t.size, 3)


def test_damage_risk_hits_the_bulletins_own_anchor() -> None:
    """TB 035 calls 0.42 the 50% AIS2 point, which is what pins the reading.

    The curve is written there as 1 - exp(-exp((1/b)ln(D*d + c) - a/b)); read
    with D as a multiplier it gives 50.4% at 0.42, and read as an exponent it
    does not.
    """
    from HBMToolbox.InjuryExtractor import damage_risk

    assert damage_risk(0.42) == pytest.approx(0.504, abs=1e-3)
    assert damage_risk(0.0) == 0.0
    values = [damage_risk(v) for v in (0.1, 0.2, 0.4, 0.6, 0.8)]
    assert values == sorted(values)
    assert 0.0 < values[0] < 0.1 and values[-1] > 0.95


def test_damage_modifier_bands() -> None:
    from HBMToolbox.InjuryExtractor import damage_modifier

    assert damage_modifier(0.41) == 0
    assert damage_modifier(0.42) == -1
    assert damage_modifier(0.4699) == -1
    assert damage_modifier(0.47) == -2


def test_damage_window_caps_at_200ms_and_cuts_on_a_secondary_contact() -> None:
    from HBMToolbox.InjuryExtractor import damage_window

    t = np.linspace(0.0, 300.0, 3001)              # ms
    quiet = np.zeros_like(t)
    assert damage_window(t, quiet, quiet) == (0.0, pytest.approx(200.0))

    # A late contact: -m*a + F drops below -500 N at 120 ms.
    accel = np.where(t >= 120.0, 200.0, 0.0)       # m/s^2 -> -4.2*200 = -840 N
    start, end = damage_window(t, accel, quiet)
    assert (start, end) == (0.0, pytest.approx(120.0))

    # The upper-neck force is part of the sum, and can hold it above the limit.
    held = np.full_like(t, 500.0)
    assert damage_window(t, accel, held)[1] == pytest.approx(200.0)


def test_damage_window_keeps_a_late_second_impact_out_of_the_criterion() -> None:
    """Without the window the criterion is the peak of *both* impacts."""
    from HBMToolbox.InjuryExtractor import damage

    t = np.linspace(0.0, 300.0, 3001)
    first = 0.02 * np.sin(np.pi * t / 50.0) * (t <= 50.0)
    second = 0.05 * np.sin(np.pi * (t - 220.0) / 30.0) * ((t >= 220.0) & (t <= 250.0))
    zero = np.zeros_like(t)
    whole = damage(t, zero, first + second, zero)
    windowed = damage(t, zero, first + second, zero, window=(0.0, 200.0))
    assert windowed.value < whole.value
    assert windowed.window == (0.0, pytest.approx(200.0))
    assert windowed.value == pytest.approx(damage(t, zero, first, zero,
                                                  window=(0.0, 200.0)).value)


def test_damage_window_carries_the_state_in_from_before_it_opens() -> None:
    """A window opening mid-pulse restricts the peak, not the integration."""
    from HBMToolbox.InjuryExtractor import damage

    t = np.linspace(0.0, 100.0, 1001)
    omega = 0.02 * np.sin(np.pi * t / 50.0) * (t <= 50.0)
    zero = np.zeros_like(t)
    whole = damage(t, zero, omega, zero)
    late = damage(t, zero, omega, zero, window=(25.0, 80.0))

    inside = (t >= 25.0) & (t <= 80.0)
    np.testing.assert_array_equal(late.time, t[inside])
    np.testing.assert_allclose(late.displacement, whole.displacement[inside])
    assert late.value == pytest.approx(whole.magnitude[inside].max())
    # The brain is already displaced when the window opens -- sliced before
    # the integration, it would have started from rest.
    assert np.linalg.norm(late.displacement[0]) > 0.0


def test_damage_refuses_input_it_cannot_read() -> None:
    from HBMToolbox.InjuryExtractor import damage, damage_response

    t = np.linspace(0.0, 10.0, 11)
    zero = np.zeros_like(t)
    with pytest.raises(ValueError, match="samples for"):
        damage(t, zero, zero[:-1], zero)
    with pytest.raises(ValueError, match="at least 3 samples"):
        damage(t[:2], zero[:2], zero[:2], zero[:2])
    with pytest.raises(ValueError, match="fewer than 3 samples"):
        damage(t, zero, zero, zero, window=(0.0, 0.5))
    with pytest.raises(ValueError, match=r"\(n, 3\)"):
        damage_response(t, np.zeros((t.size, 2)))
    backwards = t.copy()
    backwards[5], backwards[6] = backwards[6], backwards[5]
    with pytest.raises(ValueError, match="strictly increasing"):
        damage_response(backwards, np.zeros((t.size, 3)))


def test_damage_through_the_extractor() -> None:
    from HBMToolbox.InjuryExtractor import DamageResult
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    t, pulse = _damage_pulse()
    data = {
        ("nodout", "time"): t,
        ("nodout", "ids"): np.array([100]),
    }
    for name in ("x_acceleration", "y_acceleration", "z_acceleration",
                 "rx_velocity", "ry_velocity", "rz_velocity"):
        data[("nodout", name)] = np.zeros((t.size, 1))
    data[("nodout", "ry_velocity")] = pulse.reshape(-1, 1)

    result = InjuryExtractor(_CountingBinout(data)).damage(100, cfc=None)
    assert isinstance(result, DamageResult)
    assert result.value == pytest.approx(0.16834, abs=5e-5)
    assert result.risk_ais2 == pytest.approx(0.0247, abs=1e-3)
    assert result.modifier == 0


def test_damage_shares_the_nodout_read_with_hic_and_bric() -> None:
    from HBMToolbox.InjuryExtractor import (
        BricSpec,
        DamageResult,
        DamageSpec,
        HicSpec,
    )
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    t, pulse = _damage_pulse()
    data = {("nodout", "time"): t, ("nodout", "ids"): np.array([100])}
    for name in ("x_acceleration", "y_acceleration", "z_acceleration",
                 "rx_velocity", "ry_velocity", "rz_velocity"):
        data[("nodout", name)] = np.zeros((t.size, 1))
    data[("nodout", "ry_velocity")] = pulse.reshape(-1, 1)

    binout = _CountingBinout(data)
    report = InjuryExtractor(binout).run([HicSpec(node=100, g=1.0),
                                          BricSpec(node=100),
                                          DamageSpec(node=100, cfc=None)])
    assert binout.reads.count(("nodout", "time")) == 1
    assert isinstance(report.damage, DamageResult)
    assert report.damage.value == pytest.approx(0.16834, abs=5e-5)


# -- time-vector guards: what a concatenated restart does to a criterion --- #


def _restart_overlap_time() -> np.ndarray:
    """A binout time vector as a restart leaves it: run to 6 ms, resumed at 4 ms.

    LS-DYNA concatenates a restart into the same binout, so the states between
    the dump it resumed from and the point it had stopped are written twice and
    the vector steps backwards in the middle.
    """
    return np.concatenate([np.linspace(0.0, 6.0, 61), np.linspace(4.0, 10.0, 61)])


def test_check_monotonic_time_names_where_the_vector_turns_round() -> None:
    time = _restart_overlap_time()
    with pytest.raises(ValueError, match="strictly increasing"):
        check_monotonic_time(time)
    # A duplicated instant is the same failure: dt = 0 divides rather than sorts.
    with pytest.raises(ValueError, match="strictly increasing"):
        check_monotonic_time([0.0, 1.0, 1.0, 2.0])
    assert check_monotonic_time([0.0, 1.0, 2.0]).tolist() == [0.0, 1.0, 2.0]
    # Too short to have a step is not a violation.
    assert check_monotonic_time([3.0]).tolist() == [3.0]


def test_check_uniform_time_tolerates_output_jitter_but_not_a_changed_interval() -> None:
    # LS-DYNA writes at the first solver step at or after each output interval,
    # so the step it actually writes jitters. That must stay acceptable.
    rng = np.random.default_rng(0)
    jittered = np.cumsum(0.1 + 0.02 * rng.random(200))
    assert check_uniform_time(jittered) is not None
    # A doubled output interval halfway through is not jitter.
    changed = np.concatenate([np.arange(0.0, 5.0, 0.1), np.arange(5.0, 10.0, 0.5)])
    with pytest.raises(ValueError, match="not uniformly sampled"):
        check_uniform_time(changed)


def test_hic_refuses_a_restart_overlap_instead_of_scoring_it() -> None:
    # The window is located with a binary search, which returns an index for an
    # unsorted vector too -- so before this guard the overlap gave a number.
    time = _restart_overlap_time()
    with pytest.raises(ValueError, match="strictly increasing"):
        hic(time, np.full(time.size, 100.0), g=100.0)


def test_strain_rate_refuses_a_restart_overlap() -> None:
    time = _restart_overlap_time()
    with pytest.raises(ValueError, match="strictly increasing"):
        strain_rate(time, np.zeros((time.size, 2)))
    # Non-uniform is still fine -- np.gradient takes the vector itself.
    uneven = np.array([0.0, 1.0, 3.0])
    assert strain_rate(uneven, np.array([[0.0], [2.0], [6.0]])).ravel().tolist() == [
        2.0, 2.0, 2.0]


def test_cfc_filter_refuses_a_record_it_has_no_single_dt_for() -> None:
    pytest.importorskip("scipy.signal")
    time = _restart_overlap_time()
    with pytest.raises(ValueError, match="strictly increasing"):
        cfc_filter(time, np.zeros(time.size), cfc=60)
    # A changed output interval averages to a rate neither half was sampled at.
    changed = np.concatenate([np.arange(0.0, 5.0, 0.01), np.arange(5.0, 10.0, 0.05)])
    with pytest.raises(ValueError, match="not uniformly sampled"):
        cfc_filter(changed, np.zeros(changed.size), cfc=60)


# -- HIC: a signed channel is not a small HIC ------------------------------ #


def test_hic_rejects_a_signed_channel_rather_than_under_reporting() -> None:
    # abar ** 2.5 of a negative mean is NaN, and a NaN loses every comparison in
    # the window search -- so the intervals that happen to average positive used
    # to win it and the answer came back plausible and too small.
    time = np.linspace(0.0, 10.0, 101)
    signed = np.where(np.arange(101) % 7 == 0, -200.0, 100.0)
    with pytest.raises(ValueError, match="non-negative resultant"):
        hic(time, signed, g=100.0)


def test_hic_rejects_a_non_finite_sample() -> None:
    time = np.linspace(0.0, 10.0, 101)
    gappy = np.full(101, 100.0)
    gappy[50] = np.nan
    with pytest.raises(ValueError, match="all finite"):
        hic(time, gappy, g=100.0)


def test_hic_clips_filter_undershoot_rather_than_refusing_it() -> None:
    # Zero-phase filtering a true resultant can ring slightly below zero. That is
    # real and negligible; it must not be confused with the wrong channel.
    time = np.linspace(0.0, 10.0, 101)
    accel = np.full(101, 100.0)
    accel[0] = -1e-8          # 1e-10 of the peak, far inside HIC_ACCEL_RTOL
    assert hic(time, accel, g=100.0).value == pytest.approx(0.0099, abs=1e-4)


# -- SAE J211: filter the components, then form the resultant --------------- #


def test_resultant_acceleration_filters_the_components_not_the_resultant() -> None:
    pytest.importorskip("scipy.signal")
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    rng = np.random.default_rng(1)
    time = np.linspace(0.0, 60.0, 6001)                     # ms
    pulse = 40.0 * np.exp(-(((time - 20.0) / 6.0) ** 2))
    comps = [scale * pulse + 15.0 * rng.standard_normal(time.size)
             for scale in (1.0, 0.4, 0.25)]

    got = InjuryExtractor._resultant_accel(time, comps, 1000, 1e-3)
    want = resultant(*[cfc_filter(time, c, 1000, 1e-3) for c in comps])
    assert np.allclose(got, want)

    # ... and that is emphatically not the other order. Taking the resultant
    # first rectifies the channel noise through the square root, leaving a
    # positive bias the filter smooths instead of removing -- so the wrong order
    # reads high, and by more than a rounding difference.
    wrong = cfc_filter(time, resultant(*comps), 1000, 1e-3)
    assert wrong.max() > 1.05 * got.max()
    assert hic(time, wrong, g=9.81e-3).value > 1.2 * hic(time, got, g=9.81e-3).value


def test_a_filtered_resultant_is_non_negative_by_construction() -> None:
    # Which is what hic() requires of it: filtering a formed resultant can ring
    # below zero, filtering the components and then forming it cannot.
    pytest.importorskip("scipy.signal")
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    time = np.linspace(0.0, 20.0, 2001)
    spike = np.where(np.abs(time - 10.0) < 0.05, 500.0, 0.0)
    comps = [spike, np.zeros_like(spike), np.zeros_like(spike)]
    got = InjuryExtractor._resultant_accel(time, comps, 1000, 1e-3)
    assert got.min() >= 0.0
    # The old order does ring negative on the same input, which hic() now refuses.
    wrong = cfc_filter(time, resultant(*comps), 1000, 1e-3)
    assert wrong.min() < 0.0
    with pytest.raises(ValueError, match="non-negative resultant"):
        hic(time, wrong, g=9.81e-3)


# -- cross sections: a peak over states keeps every bit of the ringing ----- #


def _ringing_section(section_id: int = 5) -> dict:
    """A ``secforc`` branch whose loads carry mesh ringing on a clean pulse.

    A cross-section force is a sum of element forces, so it arrives with the
    high-frequency content of the mesh it was summed over -- and a peak over
    states is the one reduction that keeps all of it.
    """
    time = np.linspace(0.0, 60.0, 6001)                      # ms, 0.01 ms steps
    pulse = np.exp(-(((time - 25.0) / 8.0) ** 2))
    ring = 0.35 * np.sin(2.0 * np.pi * 3.0 * time) * pulse   # 3 cycles/ms = 3 kHz
    column = (pulse + ring)[:, None]
    data = {
        ("secforc", "ids"): np.array([section_id]),
        ("secforc", "time"): time,
    }
    for name, scale in (("x_force", 300.0), ("y_force", 200.0), ("z_force", 4000.0),
                        ("x_moment", 150_000.0), ("y_moment", 90_000.0),
                        ("z_moment", 20_000.0)):
        data[("secforc", name)] = scale * column
    return data


def test_secforc_can_filter_the_channels_and_says_which_class_it_used() -> None:
    pytest.importorskip("scipy.signal")
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    inj = InjuryExtractor(_FakeBinout(_ringing_section()))
    raw = inj.secforc(5)
    filtered = inj.secforc(5, cfc=600)

    # The default is still the raw channel, so an existing call is unchanged.
    assert raw.cfc is None
    assert filtered.cfc == 600
    # ... and the ringing is what the filter takes off the peak.
    assert filtered.peak_resultant_force < 0.95 * raw.peak_resultant_force
    assert filtered.peak_resultant_moment < 0.95 * raw.peak_resultant_moment


def test_tibia_index_reads_high_on_raw_channels_and_lower_at_its_defined_cfc() -> None:
    # The Tibia Index is defined on CFC 600 channels (SAE J211 / FMVSS 208); the
    # raw peak is the section's ringing as much as its load.
    pytest.importorskip("scipy.signal")
    from HBMToolbox.InjuryExtractor import TibiaFilterWarning
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    inj = InjuryExtractor(_FakeBinout(_ringing_section()))
    with warnings.catch_warnings():
        # The unfiltered read is the point of the comparison here; that it also
        # warns is the test below.
        warnings.simplefilter("ignore", TibiaFilterWarning)
        raw = inj.tibia_index(5, force_critical=8000.0, moment_critical=225_000.0)
    filtered = inj.tibia_index(5, force_critical=8000.0, moment_critical=225_000.0,
                               cfc=600)
    assert raw.cfc is None and filtered.cfc == 600
    assert filtered.value < raw.value
    # The history is the filtered one too, not just the scalar.
    assert filtered.history.max() == pytest.approx(filtered.value)


def test_a_secforc_cache_filters_once_and_every_evaluation_shares_it() -> None:
    # cfc belongs to the read, not the evaluation: it changes the histories the
    # peaks come from, so it cannot vary per limit the way force_limit can.
    pytest.importorskip("scipy.signal")
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    cache = InjuryExtractor(_FakeBinout(_ringing_section())).prepare_secforc(5, cfc=600)
    assert cache.cfc == 600
    assert cache.evaluate(force_limit=1.0).cfc == 600
    assert cache.evaluate(force_limit=2.0).cfc == 600
    assert cache.evaluate_tibia_index(8000.0, 225_000.0).cfc == 600


def test_the_cfc_of_a_section_spec_reaches_the_criterion() -> None:
    pytest.importorskip("scipy.signal")
    from HBMToolbox.InjuryExtractor import SecforcSpec, TibiaIndexSpec
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    inj = InjuryExtractor(_FakeBinout(_ringing_section()))
    report = inj.run([
        SecforcSpec(section_id=5, cfc=600),
        TibiaIndexSpec(section_id=5, force_critical=8000.0,
                       moment_critical=225_000.0, cfc=600),
    ])
    assert [r.cfc for r in report.results] == [600, 600]
    assert report.results[1].value == pytest.approx(
        inj.tibia_index(5, 8000.0, 225_000.0, cfc=600).value)


def test_an_unfiltered_tibia_index_says_it_is_not_the_defined_one() -> None:
    # Unfiltered stays the default here, as it is everywhere in this package,
    # so the warning is what keeps the number from passing for the criterion as
    # SAE J211 / FMVSS 208 define it.
    pytest.importorskip("scipy.signal")
    from HBMToolbox.InjuryExtractor import TibiaFilterWarning
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    inj = InjuryExtractor(_FakeBinout(_ringing_section()))
    with pytest.warns(TibiaFilterWarning, match="CFC 600"):
        inj.tibia_index(5, force_critical=8000.0, moment_critical=225_000.0)

    # Asked for, and it goes quiet.
    with warnings.catch_warnings():
        warnings.simplefilter("error", TibiaFilterWarning)
        inj.tibia_index(5, force_critical=8000.0, moment_critical=225_000.0,
                        cfc=600)


def test_only_the_tibia_index_warns_about_an_unfiltered_section() -> None:
    # secforc is a reading of a cross section, not a regulated criterion with a
    # class attached, so it says nothing.
    from HBMToolbox.InjuryExtractor import TibiaFilterWarning
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    with warnings.catch_warnings():
        warnings.simplefilter("error", TibiaFilterWarning)
        InjuryExtractor(_FakeBinout(_ringing_section())).secforc(5)


def test_plot_damage_draws_the_response_against_the_modifier_lines() -> None:
    plt = _agg_pyplot()
    from HBMToolbox.InjuryExtractor import damage, plot_damage, plot_damage_input

    t, pulse = _damage_pulse()
    zero = np.zeros_like(t)
    result = damage(t, zero, pulse, zero, window=(t[0], t[-1] / 2))
    ax = plot_damage(result)
    curve = ax.lines[0]
    assert np.allclose(curve.get_ydata(), result.magnitude)
    # the peak marker sits on the criterion itself
    assert ax.lines[1].get_ydata()[0] == pytest.approx(result.value)
    levels = sorted(ln.get_ydata()[0] for ln in ax.lines[2:])
    assert levels == [0.42, 0.47]
    assert ax.patches                                     # the rated window
    assert f"{result.value:.3f}" in ax.get_title()
    plt.close(ax.figure)

    ax = plot_damage_input(result)
    assert len(ax.lines) == 4                             # three axes + zero line
    assert np.allclose(ax.lines[1].get_ydata(), result.alpha[:, 1])
    plt.close(ax.figure)


def test_plot_damage_refuses_a_result_without_its_history() -> None:
    from HBMToolbox.InjuryExtractor import plot_damage
    from HBMToolbox.InjuryExtractor.criteria import DamageResult

    with pytest.raises(ValueError, match="history"):
        plot_damage(DamageResult(value=0.3, t_peak=1.0, risk_ais2=0.1, modifier=0))


def test_report_plot_includes_damage() -> None:
    plt = _agg_pyplot()
    from HBMToolbox.InjuryExtractor import damage
    from HBMToolbox.InjuryExtractor.extractor import Report

    t, pulse = _damage_pulse()
    zero = np.zeros_like(t)
    fig, axes = Report([damage(t, zero, pulse, zero)]).plot()
    assert len(axes) == 1 and "DAMAGE" in axes[0].get_title()
    plt.close(fig)


def test_the_unmeasured_warning_is_given_once_not_per_evaluation(caplog) -> None:
    from HBMToolbox.InjuryExtractor.extractor import MpsCache

    cache = MpsCache(np.array([0.0, 1.0]), np.array([0.3, -np.inf]),
                     np.array([0.1, 0.3]), [1, 2])
    caplog.clear()
    for threshold in (0.1, 0.2, 0.3):                   # a threshold sweep
        assert cache.evaluate(threshold).n_unmeasured == 1
    assert not [r for r in caplog.records if "no finite result" in r.message]


# -- chest deflection ------------------------------------------------------- #

def _chest_nodout(positions: dict, time=None, *, channels=None) -> dict:
    """nodout for nodes at *positions* ``{node: (n_states, 3)}``."""
    nodes = sorted(positions)
    n_states = len(next(iter(positions.values())))
    data = {
        ("nodout", "time"): (np.arange(n_states, dtype=float) if time is None
                             else np.asarray(time, dtype=float)),
        ("nodout", "ids"): np.array(nodes),
    }
    from HBMToolbox.InjuryExtractor import NODOUT_COORD
    for axis, name in enumerate(channels or NODOUT_COORD):
        data[("nodout", name)] = np.stack(
            [np.asarray(positions[n], dtype=float)[:, axis] for n in nodes], axis=1)
    return data


def test_chest_deflection_is_the_shortening_of_the_pair_distance() -> None:
    from HBMToolbox.InjuryExtractor import chest_deflection

    chest = [[[100.0, 0, 0]], [[90.0, 0, 0]], [[110.0, 0, 0]]]
    spine = [[[0.0, 0, 0]]] * 3
    deflection, initial = chest_deflection(chest, spine)
    assert initial.tolist() == [100.0]
    # compression positive, an expanding chest negative
    assert deflection[:, 0].tolist() == pytest.approx([0.0, 10.0, -10.0])
    with pytest.raises(ValueError, match="coincide"):
        chest_deflection(spine, spine)
    with pytest.raises(ValueError, match="n_points, 3"):
        chest_deflection([[1.0, 2.0, 3.0]], [[0.0, 0.0, 0.0]])


def test_extractor_chest_deflection_single_point() -> None:
    from HBMToolbox.InjuryExtractor import ChestDeflectionResult, InjuryExtractor

    data = _chest_nodout({
        10: [[100.0, 0, 0], [80.0, 0, 0], [95.0, 0, 0]],      # sternum
        20: [[0.0, 0, 0], [0.0, 0, 0], [0.0, 0, 0]],          # spine
    })
    res = InjuryExtractor(_FakeBinout(data)).chest_deflection(
        [(10, 20)], cfc=None, limit=25.0)
    assert isinstance(res, ChestDeflectionResult)
    assert res.labels == ("sternum",)
    assert res.value == pytest.approx(20.0)
    assert res.peak_time.tolist() == [1.0]
    assert res.ratio == pytest.approx(0.2)
    assert res.passed is True
    assert res.cfc is None
    assert res.deflection.shape == (3, 1)


def test_extractor_chest_deflection_four_points_reports_the_worst() -> None:
    from HBMToolbox.InjuryExtractor import CHEST_POINTS_4, InjuryExtractor

    still = [[0.0, 0, 0]] * 2
    data = _chest_nodout({
        1: [[100.0, 50, 0], [95.0, 50, 0]],       # upper left: 5
        2: [[100.0, -50, 0], [70.0, -50, 0]],     # upper right: 30
        3: [[100.0, 50, -80], [90.0, 50, -80]],   # lower left: 10
        4: [[100.0, -50, -80], [99.0, -50, -80]],  # lower right: 1
        11: still, 12: [[0.0, 0, -80]] * 2,       # upper, lower spine
    })
    pairs = [(1, 11), (2, 11), (3, 12), (4, 12)]
    res = InjuryExtractor(_FakeBinout(data)).chest_deflection(
        pairs, cfc=None, limit=20.0)
    assert res.labels == CHEST_POINTS_4
    assert res.chest_nodes == (1, 2, 3, 4)
    assert res.spine_nodes == (11, 11, 12, 12)
    assert res.worst_label == "upper right"
    # the distance, not the x component: the left/right offset is in it
    expected = math.hypot(100, 50) - math.hypot(70, 50)
    assert res.value == pytest.approx(expected)
    assert res.passed is False


def test_chest_deflection_ignores_a_rigid_motion_of_the_thorax() -> None:
    from HBMToolbox.InjuryExtractor import InjuryExtractor

    angle = math.radians(30.0)
    rot = np.array([[math.cos(angle), -math.sin(angle), 0.0],
                    [math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    shift = np.array([500.0, -20.0, 30.0])
    chest, spine = np.array([100.0, 0, 0]), np.array([0.0, 0, 0])
    data = _chest_nodout({10: [chest, rot @ chest + shift],
                          20: [spine, rot @ spine + shift]})
    res = InjuryExtractor(_FakeBinout(data)).chest_deflection([(10, 20)], cfc=None)
    assert res.value == pytest.approx(0.0, abs=1e-9)


def test_chest_deflection_reads_displacement_against_the_deck() -> None:
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor import NODOUT_DISP, InjuryExtractor

    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "      10           100.0             0.0             0.0\n"
        "      20             0.0             0.0             0.0\n"
        "*END\n")
    data = _chest_nodout({10: [[0.0, 0, 0], [-15.0, 0, 0]],
                          20: [[0.0, 0, 0], [5.0, 0, 0]]}, channels=NODOUT_DISP)
    with pytest.raises(KeyError, match="needs the keyword deck"):
        InjuryExtractor(_FakeBinout(data)).chest_deflection([(10, 20)], cfc=None)
    res = InjuryExtractor(_FakeBinout(data), deck=deck).chest_deflection(
        [(10, 20)], cfc=None)
    assert res.initial_length.tolist() == [100.0]
    assert res.value == pytest.approx(20.0)


def test_chest_deflection_filters_at_cfc_180_by_default() -> None:
    from HBMToolbox.InjuryExtractor import InjuryExtractor

    # 0.1 ms sampling over 60 ms: a smooth 20 mm compression with ringing on it
    time = np.arange(0.0, 60.0, 0.1)
    smooth = 20.0 * np.sin(np.pi * time / 60.0) ** 2
    ringing = 3.0 * np.sin(2 * np.pi * 2.0 * time)          # 2 kHz
    chest = np.stack([100.0 - smooth - ringing, 0 * time, 0 * time], axis=1)
    data = _chest_nodout({10: chest, 20: np.zeros_like(chest)}, time=time)
    inj = InjuryExtractor(_FakeBinout(data))
    raw = inj.chest_deflection([(10, 20)], cfc=None)
    filtered = inj.chest_deflection([(10, 20)])
    assert filtered.cfc == 180
    assert raw.value > 22.0                                # the ringing is in it
    assert filtered.value == pytest.approx(20.0, abs=0.3)  # and filtered out


def test_run_evaluates_a_chest_deflection_spec_at_the_id_offset() -> None:
    from HBMToolbox.InjuryExtractor import ChestDeflectionSpec, InjuryExtractor

    data = _chest_nodout({1_000_010: [[100.0, 0, 0], [75.0, 0, 0]],
                          1_000_020: [[0.0, 0, 0], [0.0, 0, 0]]})
    report = InjuryExtractor(_FakeBinout(data), id_offset=1_000_000).run(
        [ChestDeflectionSpec(points=[(10, 20)], cfc=None, labels=["mid"])])
    assert report.chest is not None
    assert report.chest.labels == ("mid",)
    assert report.chest.chest_nodes == (10,)          # model ids back out
    assert report.chest.value == pytest.approx(25.0)
    with pytest.raises(ValueError, match="label"):
        InjuryExtractor(_FakeBinout(data), id_offset=1_000_000).chest_deflection(
            [(10, 20)], labels=["a", "b"])


def test_report_plot_includes_chest_deflection() -> None:
    plt = _agg_pyplot()
    from HBMToolbox.InjuryExtractor import InjuryExtractor
    from HBMToolbox.InjuryExtractor.extractor import Report

    data = _chest_nodout({10: [[100.0, 0, 0], [80.0, 0, 0]],
                          20: [[0.0, 0, 0], [0.0, 0, 0]]})
    res = InjuryExtractor(_FakeBinout(data)).chest_deflection(
        [(10, 20)], cfc=None, limit=30.0)
    fig, axes = Report([res]).plot()
    assert len(axes) == 1 and "Chest deflection" in axes[0].get_title()
    assert "PASS" in axes[0].get_title()
    plt.close(fig)


def test_csdm_cache_derives_exactly_the_mps_cache_of_its_elements() -> None:
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_STRAIN, InjuryExtractor

    nodes = [(i + 1, x, y, z) for i, (x, y, z) in enumerate(
        (x, y, z) for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0, 2.0))]
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        + "".join(f"{n:8d}{x:16.1f}{y:16.1f}{z:16.1f}\n" for n, x, y, z in nodes)
        + "*ELEMENT_SOLID\n"
        "       1       7       1       2       5       4       7       8      11      10\n"
        "       2       7       2       3       6       5       8       9      12      11\n"
        "       3       7       1       2       5       4       7       8      11      10\n"
        "*END\n")
    # Three elements over four states: peaks at different times, one that
    # falls back after its peak, and one deleted from the start (NaN).
    xx = np.array([[0.10, 0.05, np.nan],
                   [0.30, 0.02, np.nan],
                   [0.20, 0.25, np.nan],
                   [0.15, 0.10, np.nan]])
    data = {("elout", "solid", "ids"): np.array([[1, 2, 3]] * 4),
            ("elout", "solid", "time"): np.array([0.0, 1.0, 2.0, 3.0])}
    for i, name in enumerate(ELOUT_STRAIN):
        data[("elout", "solid", name)] = xx if i == 0 else np.zeros_like(xx)
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)

    derived = inj.prepare_csdm(part_ids=[7]).to_mps()
    read = inj.prepare_mps(part_ids=[7])
    assert derived.element_ids == read.element_ids == [1, 2, 3]
    np.testing.assert_array_equal(derived.peak_per_element, read.peak_per_element)
    np.testing.assert_array_equal(derived.history, read.history)
    assert derived.n_unmeasured == read.n_unmeasured == 1
    for mps_filter in ("none", "mps95"):
        assert (derived.evaluate(0.2, mps_filter).value
                == read.evaluate(0.2, mps_filter).value)


# -- a node's history ------------------------------------------------------- #

def _nodal_nodout(quantity: str = "acceleration") -> dict:
    """nodout for nodes 5 and 7: node 7 swings negative along x."""
    from HBMToolbox.InjuryExtractor import NODOUT_CHANNELS

    t = np.linspace(0.0, 100.0, 1001)
    pulse = np.sin(np.pi * t / 100.0) ** 2
    data = {("nodout", "time"): t, ("nodout", "ids"): np.array([5, 7])}
    for axis, name in enumerate(NODOUT_CHANNELS[quantity]):
        scale = (-3.0, 4.0, 0.0)[axis]
        data[("nodout", name)] = np.stack([0.5 * pulse, scale * pulse], axis=1)
    return data


def test_nodal_history_reports_signed_peaks_and_a_resultant() -> None:
    from HBMToolbox.InjuryExtractor import InjuryExtractor, NodalHistoryResult

    res = InjuryExtractor(_FakeBinout(_nodal_nodout())).nodal_history(7)
    assert isinstance(res, NodalHistoryResult)
    assert res.components == ("x", "y", "z", "resultant")
    # x goes backwards and keeps its sign; the resultant is |(-3, 4, 0)|.
    assert res.peak.tolist() == pytest.approx([-3.0, 4.0, 0.0, 5.0])
    assert res.peak_time[0] == pytest.approx(50.0)
    assert res.worst_label == "resultant" and res.value == pytest.approx(5.0)
    assert res.history.shape == (1001, 4)
    assert res.cfc is None


def test_nodal_history_reads_the_quantity_asked_for() -> None:
    from HBMToolbox.InjuryExtractor import InjuryExtractor

    for quantity in ("displacement", "velocity", "acceleration"):
        inj = InjuryExtractor(_FakeBinout(_nodal_nodout(quantity)))
        res = inj.nodal_history(7, quantity, ("x",))
        assert res.quantity == quantity and res.peak.tolist() == pytest.approx([-3.0])
    with pytest.raises(ValueError, match="unknown quantity"):
        InjuryExtractor(_FakeBinout(_nodal_nodout())).nodal_history(7, "jerk")
    with pytest.raises(ValueError, match="unknown component"):
        InjuryExtractor(_FakeBinout(_nodal_nodout())).nodal_history(7, components=("w",))


def test_nodal_history_selection_is_a_view_of_the_same_read() -> None:
    from HBMToolbox.InjuryExtractor import InjuryExtractor

    every = InjuryExtractor(_FakeBinout(_nodal_nodout())).nodal_history(7)
    some = every.select(["resultant", "x"])
    assert some.components == ("resultant", "x")
    assert some.peak.tolist() == pytest.approx([5.0, -3.0])
    np.testing.assert_array_equal(some.history[:, 1], every.history[:, 0])
    with pytest.raises(ValueError):
        every.select(["w"])
    with pytest.raises(ValueError):
        every.select([])


def test_nodal_history_filters_the_components_before_the_resultant() -> None:
    """J211's order: a resultant of filtered components, not a filtered
    resultant -- so the resultant column is exactly the norm of the others."""
    from HBMToolbox.InjuryExtractor import InjuryExtractor

    data = _nodal_nodout()
    rng = np.random.default_rng(3)
    for name in ("x_acceleration", "y_acceleration", "z_acceleration"):
        data[("nodout", name)] = data[("nodout", name)] + rng.normal(0, 0.3, (1001, 2))
    res = InjuryExtractor(_FakeBinout(data)).nodal_history(7, cfc=180)
    assert res.cfc == 180
    np.testing.assert_allclose(res.history[:, 3],
                               np.linalg.norm(res.history[:, :3], axis=1))


def test_nodal_history_runs_from_a_spec_and_plots_with_its_references() -> None:
    from HBMToolbox.InjuryExtractor import InjuryExtractor, NodalHistorySpec

    report = InjuryExtractor(_FakeBinout(_nodal_nodout())).run(
        [NodalHistorySpec(7, components=("y",))])
    assert report.nodal.peak.tolist() == pytest.approx([4.0])

    plt = _agg_pyplot()
    from HBMToolbox.InjuryExtractor import plot_nodal_history
    ax = plot_nodal_history(report.nodal, references=[("test", [0, 50, 100],
                                                        [0, 4.2, 0])])
    reference = [line for line in ax.lines if line.get_label() == "test"]
    assert reference and reference[0].get_color() == "black"
    fig, _axes = report.plot()
    assert fig is not None
    plt.close("all")


def _two_rib_deck_and_data(n_states: int = 3):
    """Two ribs of three shells each in a branch of 8 whose ids are NOT in
    order (and one repeated), with distinct strains everywhere."""
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import ELOUT_SHELL_STRAIN

    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*PART\nrib1\n       100         1         1\n"
        "*PART\nrib2\n       200         1         1\n"
        "*ELEMENT_SHELL\n"
        "      50     100       1       2       3       4\n"
        "      10     100       1       2       3       4\n"
        "      30     100       1       2       3       4\n"
        "      70     200       1       2       3       4\n"
        "      20     200       1       2       3       4\n"
        "      60     200       1       2       3       4\n"
        "*END\n")
    branch_ids = np.array([60, 5, 10, 20, 30, 40, 50, 70])
    rng = np.random.default_rng(3)
    data = {("elout", "shell", "ids"): np.array([branch_ids] * n_states)}
    for surface in ("lower", "upper"):
        for name in ELOUT_SHELL_STRAIN[surface]:
            data[("elout", "shell", name)] = rng.normal(0.0, 0.02, (n_states, 8))
    return deck, data


def test_the_id_lookup_is_built_once_per_binout_and_branch() -> None:
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _two_rib_deck_and_data()
    binout = _CountingBinout(data)
    first = InjuryExtractor(binout, deck=deck)
    ids = data[("elout", "shell", "ids")][0].tolist()
    wanted = [50, 10, 70, 20]
    assert first._columns_for_ids(("elout", "shell"), wanted) == [
        ids.index(e) for e in wanted]
    first._columns_for_ids(("elout", "shell"), [30, 60])
    # a second extractor over the same file shares it, and so does the offset
    second = InjuryExtractor(binout, deck=deck, id_offset=-10)
    assert second._columns_for_ids(("elout", "shell"), [40, 30]) == [
        ids.index(30), ids.index(20)]
    assert binout.reads.count(("elout", "shell", "ids")) == 1


def test_a_repeated_id_keeps_its_last_column_and_a_missing_one_is_named() -> None:
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    data = {("elout", "shell", "ids"): np.array([[7, 3, 7, 9]])}
    inj = InjuryExtractor(_FakeBinout(data))
    assert inj._columns_for_ids(("elout", "shell"), [7, 3]) == [2, 1]
    with pytest.raises(KeyError, match=r"1 of 2 element\(s\) not found.*\[4\]"):
        inj._columns_for_ids(("elout", "shell"), [9, 4])


@pytest.mark.filterwarnings(
    "ignore::HBMToolbox.InjuryExtractor.criteria.RibProcessingWarning")
def test_the_ribs_are_read_once_and_peak_as_when_read_one_by_one() -> None:
    from HBMToolbox.InjuryExtractor.extractor import (
        ELOUT_SHELL_STRAIN,
        InjuryExtractor,
    )

    deck, data = _two_rib_deck_and_data()
    binout = _CountingBinout(data)
    inj = InjuryExtractor(binout, deck=deck)
    cache = inj.prepare_rib_strains(rib_parts=[100, 200])
    channels = [n for surface in ("lower", "upper")
                for n in ELOUT_SHELL_STRAIN[surface]]
    for name in channels:                         # one pass per channel, not per rib
        # (the first channel is also asked for one column, to size the pieces)
        assert binout.reads.count(("elout", "shell", name)) == (
            2 if name == channels[0] else 1)

    path = ("elout", "shell")
    for (label, peaks), (_, eids) in zip(
            cache._ribs, inj._iter_ribs(None, [100, 200]), strict=True):
        single = inj._rib_surface_peaks(path, inj._columns_for_ids(path, eids), None)
        for surface in single:
            for measure in single[surface]:
                np.testing.assert_allclose(
                    peaks[surface][measure], single[surface][measure],
                    rtol=1e-12, err_msg=f"{label} {surface} {measure}")
    assert cache.element_ids.tolist() == [50, 10, 30, 70, 20, 60]


def test_report_timings_follow_the_specs() -> None:
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor
    from HBMToolbox.InjuryExtractor.specs import BricSpec, HicSpec

    data = _nodout_fixture()
    report = InjuryExtractor(_FakeBinout(data)).run(
        [HicSpec(node=100), BricSpec(node=100)])
    assert len(report.timings) == 2 and all(t >= 0 for t in report.timings)
    assert report.shared_read_seconds >= 0


@pytest.mark.filterwarnings(
    "ignore::HBMToolbox.InjuryExtractor.criteria.RibProcessingWarning")
def test_rib_strains_in_pieces_are_exactly_the_whole_and_respect_the_budget(monkeypatch) -> None:
    from HBMToolbox.InjuryExtractor import extractor as ex

    deck, data = _two_rib_deck_and_data()
    whole = ex.InjuryExtractor(_CountingBinout(data), deck=deck).prepare_rib_strains(
        rib_parts=[100, 200])

    calls = []
    real = ex.InjuryExtractor._rib_surface_peaks

    def counting(self, path, cols, strain_vars):
        calls.append(len(cols))
        return real(self, path, cols, strain_vars)

    monkeypatch.setattr(ex.InjuryExtractor, "_rib_surface_peaks", counting)
    # 3 states x float64: 3 * (18*8 + 72) = 648 bytes an element -> 2 per piece
    monkeypatch.setattr(ex, "_RIB_CHUNK_BUDGET", 2 * 648)
    pieces = ex.InjuryExtractor(_CountingBinout(data), deck=deck).prepare_rib_strains(
        rib_parts=[100, 200])
    assert calls == [2, 2, 2]               # six shells, never more than 2 at once
    for (_, a), (_, b) in zip(whole._ribs, pieces._ribs, strict=True):
        for surface in a:
            for measure in a[surface]:
                assert np.array_equal(a[surface][measure], b[surface][measure])


# --- rib-fracture input checks -------------------------------------------------


@pytest.mark.parametrize("n", [6, 60_000], ids=["numpy", "numexpr"])
@pytest.mark.parametrize("slot", range(3))
def test_a_nan_shear_component_gives_a_nan_principal_strain(n, slot) -> None:
    from HBMToolbox.InjuryExtractor.criteria import (
        _NUMEXPR_MIN_SIZE,
        _numexpr,
        abs_max_principal_from_components,
        max_principal_from_components,
    )

    if n >= _NUMEXPR_MIN_SIZE and _numexpr() is None:
        pytest.skip("numexpr not installed")
    comps = [np.zeros(n, dtype=np.float32) for _ in range(6)]
    comps[0][:] = 0.03
    comps[3 + slot][:] = np.nan
    assert np.isnan(max_principal_from_components(*comps)).all()
    assert np.isnan(abs_max_principal_from_components(*comps)).all()


@pytest.mark.parametrize("n", [6, 60_000])
def test_an_isotropic_tensor_still_gives_its_mean(n) -> None:
    from HBMToolbox.InjuryExtractor.criteria import max_principal_from_components

    z = np.zeros(n, dtype=np.float32)
    iso = np.full(n, 0.02, dtype=np.float32)
    assert max_principal_from_components(iso, iso, iso, z, z, z) == pytest.approx(0.02)


@pytest.mark.parametrize("ep", [-1, "-1", "-1+", (-1, "+"), [-2]])
def test_a_negative_endpoint_count_is_rejected(ep) -> None:
    with pytest.raises(ValueError, match=">= 0"):
        endpoint_probabilities(np.array([0.5, 0.3, 0.2]), endpoints=(ep,))
    with pytest.raises(ValueError, match=">= 0"):
        rib_fracture([0.03, 0.05], age=45.0, endpoints=(ep,))


def test_risk_of_at_least_a_non_positive_count_is_certain() -> None:
    res = rib_fracture([0.03, 0.05, 0.04], age=45.0)
    assert res.risk_of_at_least(0) == pytest.approx(1.0)
    assert res.risk_of_at_least(-1) == pytest.approx(1.0)
    assert res.risk_of_at_least(-5) == pytest.approx(1.0)
    assert res.risk_of_at_least(1) == pytest.approx(1.0 - res.pmf[0])
    assert res.risk_of_at_least(4) == 0.0
    assert res.risk_of_exactly(-1) == 0.0


def test_the_same_part_in_two_ribs_is_rejected() -> None:
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _rib_part_deck_and_data()
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    with pytest.raises(ValueError, match=r"'rib100' and 'rib100' share 2 shell"):
        inj.rib_fracture(rib_parts=[100, 100], age=45.0)
    with pytest.raises(ValueError, match="share 2 shell"):
        inj.prepare_rib_strains(rib_parts=[100, 100])


def test_the_same_part_twice_in_one_rib_is_rejected() -> None:
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    deck, data = _rib_part_deck_and_data()
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    with pytest.raises(ValueError, match=r"rib 'rib100\+100' share 2 shell"):
        inj.rib_fracture(rib_parts=[[100, 100]], age=45.0)
    # distinct parts remain fine
    inj.rib_fracture(rib_parts=[[100, 200]], age=45.0)


def test_a_set_and_a_part_over_the_same_shells_are_rejected() -> None:
    from HBMToolbox import DynaParser
    from HBMToolbox.InjuryExtractor.extractor import InjuryExtractor

    _, data = _rib_part_deck_and_data()
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*PART\nrib1 cortical\n       100         1         1\n"
        "*PART\nrib2 cortical\n       200         1         1\n"
        "*ELEMENT_SHELL\n"
        "      10     100       1       2       3       4\n"
        "      20     100       1       2       3       4\n"
        "      30     200       1       2       3       4\n"
        "*SET_SHELL_LIST\n         7\n        10        20\n"
        "*END\n"
    )
    inj = InjuryExtractor(_FakeBinout(data), deck=deck)
    with pytest.raises(ValueError, match=r"'rib7' and 'rib100' share 2 shell"):
        inj.rib_fracture(rib_sets=[7], rib_parts=[100], age=45.0)
    inj.rib_fracture(rib_sets=[7], rib_parts=[200], age=45.0)


# --- max and min principal strain from one pass --------------------------------


def _sym_tensors(comps):
    xx, yy, zz, xy, yz, zx = comps
    t = np.empty(xx.shape + (3, 3), dtype=np.float64)
    t[..., 0, 0], t[..., 1, 1], t[..., 2, 2] = xx, yy, zz
    t[..., 0, 1] = t[..., 1, 0] = xy
    t[..., 1, 2] = t[..., 2, 1] = yz
    t[..., 0, 2] = t[..., 2, 0] = zx
    return t


@pytest.mark.parametrize("n", [500, 60_000], ids=["numpy", "numexpr"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_principal_extremes_match_eigvalsh(n, dtype) -> None:
    from HBMToolbox.InjuryExtractor.criteria import (
        _NUMEXPR_MIN_SIZE,
        _numexpr,
        principal_extremes_from_components,
    )

    if n >= _NUMEXPR_MIN_SIZE and _numexpr() is None:
        pytest.skip("numexpr not installed")
    comps = [np.random.default_rng(i).normal(0, 0.05, n).astype(dtype) for i in range(6)]
    hi, lo = principal_extremes_from_components(*comps)
    assert hi.dtype == dtype and lo.dtype == dtype
    ev = np.linalg.eigvalsh(_sym_tensors([c.astype(np.float64) for c in comps]))
    tol = 1e-12 if dtype == np.float64 else 1e-5 * float(np.abs(ev).max())
    assert np.abs(hi - ev[:, 2]).max() <= tol
    assert np.abs(lo - ev[:, 0]).max() <= tol
    # abs is the old two-pass formula
    from HBMToolbox.InjuryExtractor.criteria import (
        abs_max_principal_from_components,
        max_principal_from_components,
    )
    old = np.maximum(max_principal_from_components(*comps),
                     max_principal_from_components(*(-c for c in comps)))
    assert np.abs(abs_max_principal_from_components(*comps) - old).max() <= 2 * tol


@pytest.mark.parametrize("n", [6, 60_000], ids=["numpy", "numexpr"])
def test_principal_extremes_isotropic_nan_and_tiny(n) -> None:
    from HBMToolbox.InjuryExtractor.criteria import (
        _NUMEXPR_MIN_SIZE,
        _numexpr,
        principal_extremes_from_components,
    )

    if n >= _NUMEXPR_MIN_SIZE and _numexpr() is None:
        pytest.skip("numexpr not installed")
    z = np.zeros(n, dtype=np.float32)
    iso = np.full(n, 0.02, dtype=np.float32)
    hi, lo = principal_extremes_from_components(iso, iso, iso, z, z, z)
    assert hi == pytest.approx(0.02) and lo == pytest.approx(0.02)
    nan = np.full(n, np.nan, dtype=np.float32)
    hi, lo = principal_extremes_from_components(iso, z, z, nan, z, z)
    assert np.isnan(hi).all() and np.isnan(lo).all()
    # tiny strains: 2p^3 underflows in f32 while p does not; both roots stay
    # finite and within O(p) of the mean
    tiny = np.float32(1e-16)
    a = np.full(n, tiny, dtype=np.float32)
    b = np.full(n, -tiny, dtype=np.float32)
    hi, lo = principal_extremes_from_components(a, b, z, a, z, z)
    assert np.isfinite(hi).all() and np.isfinite(lo).all()
    assert (hi >= lo).all() and np.abs(hi).max() < 1e-15 and np.abs(lo).max() < 1e-15


def test_rib_irfs_keep_small_probabilities() -> None:
    age = 45.0
    c = WEIBULL_COEFFS
    scale = math.exp(c.beta_0 + c.beta_1 * age)
    ratio = 1e-6
    assert float(weibull_rib_risk(ratio * scale, age)) == pytest.approx(
        ratio ** c.alpha, rel=1e-9)
    lc = LARSSON_COEFFS
    mu = lc.beta_0 + lc.beta_1 * age
    z = -10.0
    strain = math.exp(mu + z * math.sqrt(2.0) * lc.alpha)
    got = float(larsson_rib_risk(strain, age))
    assert got > 0.0
    assert got == pytest.approx(0.5 * math.erfc(10.0), rel=1e-6)
    assert float(larsson_rib_risk(0.0, age)) == 0.0
    assert float(weibull_rib_risk(-1.0, age)) == 0.0
    assert math.isnan(float(larsson_rib_risk(np.nan, age)))
    assert math.isnan(float(weibull_rib_risk(np.nan, age)))


def _euroncap_binout(unit: str, contact_ms: float | None, *, section_id: int = 7):
    """nodout + secforc of a head in ``unit`` ("ms" = kg-mm-ms, "s" = t-mm-s).

    The head decelerates at 200 m/s^2 from ``contact_ms`` on (an external force
    of -4.2 * 200 = -840 N for a 4.2 kg head); with none it never does.
    """
    t_ms = np.linspace(0.0, 300.0, 3001)
    time = t_ms if unit == "ms" else t_ms * 1e-3
    accel_si = np.zeros_like(t_ms) if contact_ms is None \
        else np.where(t_ms >= contact_ms, 200.0, 0.0)          # m/s^2
    accel = accel_si * (1e-3 if unit == "ms" else 1e3)         # mm/ms^2, mm/s^2
    omega = 0.02 * np.sin(np.pi * t_ms / 50.0) * (t_ms <= 50.0)  # rad/ms
    omega = omega if unit == "ms" else omega * 1e3                # rad/s
    zero = np.zeros((time.size, 1))
    data = {("nodout", "time"): time, ("nodout", "ids"): np.array([100]),
            ("secforc", "time"): time, ("secforc", "ids"): np.array([section_id])}
    for name in ("x_acceleration", "y_acceleration", "z_acceleration",
                 "rx_velocity", "ry_velocity", "rz_velocity"):
        data[("nodout", name)] = zero
    data[("nodout", "x_acceleration")] = accel[:, None]
    data[("nodout", "ry_velocity")] = omega[:, None]
    for name in ("x_force", "y_force", "z_force", "x_moment", "y_moment",
                 "z_moment"):
        data[("secforc", name)] = zero
    return data


@pytest.mark.parametrize("unit", ["ms", "s"])
def test_damage_euroncap_window_ends_at_the_head_contact(unit) -> None:
    from HBMToolbox.InjuryExtractor import InjuryExtractor
    from HBMToolbox.InjuryExtractor.criteria import KG_MM_MS, T_MM_S

    us, scale = (KG_MM_MS, 1.0) if unit == "ms" else (T_MM_S, 1e-3)
    inj = InjuryExtractor(_FakeBinout(_euroncap_binout(unit, 120.0)),
                          unit_system=us)
    result = inj.damage(100, euroncap_window=True, neck_section=7,
                        head_mass=4.2, neck_cfc=None)
    # The same window in physical time in either unit system.
    assert result.window[0] == 0.0
    assert result.window[1] / scale == pytest.approx(120.0, abs=0.2)
    assert result.window_basis == "euroncap contact"
    assert result.value > 0.0

    # With the default CFC 1000 the step is smoothed, the contact barely moves.
    filtered = inj.damage(100, euroncap_window=True, neck_section=7,
                          head_mass=4.2)
    assert filtered.window[1] / scale == pytest.approx(120.0, abs=3.0)


@pytest.mark.parametrize("unit", ["ms", "s"])
def test_damage_euroncap_window_without_a_contact_is_200_ms(unit) -> None:
    from HBMToolbox.InjuryExtractor import InjuryExtractor
    from HBMToolbox.InjuryExtractor.criteria import KG_MM_MS, T_MM_S

    us, scale = (KG_MM_MS, 1.0) if unit == "ms" else (T_MM_S, 1e-3)
    inj = InjuryExtractor(_FakeBinout(_euroncap_binout(unit, None)),
                          unit_system=us)
    result = inj.damage(100, euroncap_window=True, neck_section=7,
                        head_mass=4.2)
    assert result.window[1] / scale == pytest.approx(200.0)
    assert result.window_basis == "euroncap 200 ms"


def test_damage_euroncap_window_says_when_the_neck_force_starts_late(caplog) -> None:
    """secforc from 10 ms on, nodout from 0: the window opens at 10 ms -- said."""
    import logging

    from HBMToolbox.InjuryExtractor import InjuryExtractor

    data = _euroncap_binout("ms", 120.0)
    late = data[("secforc", "time")] >= 10.0
    data[("secforc", "time")] = data[("secforc", "time")][late]
    for name in ("x_force", "y_force", "z_force", "x_moment", "y_moment", "z_moment"):
        data[("secforc", name)] = data[("secforc", name)][late]
    with caplog.at_level(logging.WARNING):
        result = InjuryExtractor(_FakeBinout(data)).damage(
            100, euroncap_window=True, neck_section=7, head_mass=4.2, neck_cfc=None)
    assert result.window[0] == pytest.approx(10.0)
    assert "opens there, not at the start of the run" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        InjuryExtractor(_FakeBinout(_euroncap_binout("ms", 120.0))).damage(
            100, euroncap_window=True, neck_section=7, head_mass=4.2, neck_cfc=None)
    assert "opens there" not in caplog.text          # same start: nothing to say


def test_damage_euroncap_window_uses_the_neck_force_and_the_mass() -> None:
    from HBMToolbox.InjuryExtractor import InjuryExtractor

    data = _euroncap_binout("ms", 120.0)
    inj = InjuryExtractor(_FakeBinout(data))
    # A light head: -1 kg * 200 m/s^2 = -200 N, never below -500 N.
    result = inj.damage(100, euroncap_window=True, neck_section=7, head_mass=1.0,
                        neck_cfc=None)
    assert result.window_basis == "euroncap 200 ms"
    # A neck force of +1 kN (kN in kg-mm-ms) holds the sum above the limit.
    data[("secforc", "x_force")] = np.full((3001, 1), 1.0)
    held = InjuryExtractor(_FakeBinout(data)).damage(
        100, euroncap_window=True, neck_section=7, head_mass=4.2, neck_cfc=None)
    assert held.window_basis == "euroncap 200 ms"


def test_damage_euroncap_window_is_off_by_default_and_asks_for_its_inputs() -> None:
    from HBMToolbox.InjuryExtractor import DamageSpec, InjuryExtractor

    inj = InjuryExtractor(_FakeBinout(_euroncap_binout("ms", 120.0)))
    assert inj.damage(100).window is None
    assert inj.damage(100, window=(0.0, 60.0)).window_basis == "given"
    assert DamageSpec(node=100).euroncap_window is False
    with pytest.raises(ValueError, match="neck_section"):
        inj.damage(100, euroncap_window=True, head_mass=4.2)
    with pytest.raises(ValueError, match="head_mass"):
        inj.damage(100, euroncap_window=True, neck_section=7)
    # And through run(), where the spec carries the inputs.
    (result,) = inj.run([DamageSpec(node=100, euroncap_window=True,
                                    neck_section=7, head_mass=4.2,
                                    neck_cfc=None)]).results
    assert result.window_basis == "euroncap contact"


def test_hic_takes_full_windows_that_end_between_two_samples():
    # constant 100 g over 20 ms: HIC15 = 0.015 s * 100 ** 2.5, however coarse the samples
    for t in (np.arange(0.0, 20.1, 4.0), np.array([0.0, 20.0]), np.linspace(0.0, 20.0, 2001)):
        r = hic(t, np.full(t.size, 100.0), g=1.0)
        assert r.value == pytest.approx(0.015 * 100 ** 2.5, rel=1e-9)
        assert r.t2 - r.t1 == pytest.approx(15.0)
    # a ramp: the window back from the last sample starts between two samples, exactly
    t = np.array([0.0, 10.0, 20.0])
    a = np.array([0.0, 100.0, 100.0])
    r = hic(t, a, g=1.0)
    abar = (0.5 * 5.0 * (50.0 + 100.0) + 10.0 * 100.0) / 15.0       # mean over 5 .. 20
    assert (r.t1, r.t2) == (5.0, 20.0)
    assert r.value == pytest.approx(0.015 * abar ** 2.5)


def test_hic_search_with_its_bound_finds_what_a_scan_of_every_interval_finds():
    # the starts that cannot reach the best value are skipped; a brute-force scan of all
    # sample-to-sample intervals and all full windows must agree on the value
    rng = np.random.default_rng(7)
    for trial in range(60):
        n = int(rng.integers(3, 160))
        t = np.cumsum(rng.uniform(0.05, 1.5, n))
        a = np.abs(rng.normal(size=n)) * 0.05
        a[rng.integers(0, n)] += rng.uniform(0, 10)          # a pulse over a quiet record
        window = float(rng.uniform(0.5, 30.0))
        integ = np.concatenate(([0.0], np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(t))))
        best = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if t[j] - t[i] <= window:
                    abar = (integ[j] - integ[i]) / (t[j] - t[i])
                    best = max(best, (t[j] - t[i]) * 1e-3 * abar ** 2.5)

        def at(v, t=t, a=a):                # the integral from t[0] to v, the record linear
            x = np.r_[t[t < v], v]
            return np.trapezoid(np.interp(x, t, a), x)

        for s in t:
            for lo, hi in ((s, s + window), (s - window, s)):
                if lo >= t[0] and hi <= t[-1]:
                    abar = (at(hi) - at(lo)) / window
                    best = max(best, window * 1e-3 * max(abar, 0.0) ** 2.5)
        assert hic(t, a, window=window, g=1.0).value == pytest.approx(best, rel=1e-9), trial
