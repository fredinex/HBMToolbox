"""Tools.smoothing and the MeshSmoother additions: spikes, skew, pass band, calibration.

The test surface is what a model's worst patches look like: a plate folded 90
degrees (a real edge to keep), a few percent of its nodes pushed out of the
surface by 0.6 edge lengths, every node slid within it by up to 0.35 edge
lengths (skewed, warped quads).
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser import Deck, EndMarker, KeywordMarker
from HBMToolbox.Tools import (
    MeshQuality,
    MeshSmoother,
    calibrate_smoothing,
    smooth_surface,
)
from HBMToolbox.Tools.smoother import check_stable, passband_for, taubin_mu

_N, _H = 20, 2.0          # elements per side, edge length


def _folded(seed=0, *, noisy=True, spikes=0.05, spike=0.6, skew=0.35):
    rng = np.random.default_rng(seed)
    half = _N // 2
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    ids = {}
    for j in range(_N + 1):
        for i in range(_N + 1):
            ids[(i, j)] = len(ids) + 1
    for (i, j), nid in ids.items():
        du, dv = rng.uniform(-skew, skew, 2)
        pushed = rng.random() < spikes
        sign = rng.choice([-1.0, 1.0])
        if not (noisy and 0 < i < _N and 0 < j < _N and i != half):
            du = dv = 0.0
            pushed = False
        u, v, n = i + du, j + dv, (spike * sign if pushed else 0.0)
        xyz = ([u * _H, v * _H, n * _H] if u <= half
               else [half * _H + n * _H, v * _H, (u - half) * _H])
        deck.add_node(nid, xyz)
    deck.add_part(5).secid = 1
    for j in range(_N):
        for i in range(_N):
            deck.add_element_shell(j * _N + i + 1, 5,
                                   [ids[(i, j)], ids[(i + 1, j)], ids[(i + 1, j + 1)],
                                    ids[(i, j + 1)]])
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck


def _off_surface(deck) -> np.ndarray:
    """Each node's distance from the folded plate it should lie on."""
    ids = np.array(sorted(deck.get_nodes()))
    x = deck.geometry.coordinates_of(ids)
    edge = _N // 2 * _H
    return np.minimum(np.abs(x[:, 2]) + np.maximum(x[:, 0] - edge, 0),
                      np.abs(x[:, 0] - edge) + np.maximum(-x[:, 2], 0))


def _findings(deck) -> int:
    return sum(MeshQuality(deck).run().counts().values())


@pytest.mark.parametrize("seed", range(6))
def test_spikes_go_back_and_the_crease_stays(seed):
    deck = _folded(seed)
    assert _off_surface(deck).max() == pytest.approx(0.6 * _H)
    moved = MeshSmoother(deck, parts=[5], angle=45.0).remove_spikes()
    assert moved > 0
    assert _off_surface(deck).max() < 0.1 * _H             # every spike, the crease kept


def test_a_smooth_curved_surface_has_no_spikes():
    import math

    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    n, m = 32, 10
    for j in range(m + 1):
        for i in range(n):
            t = 2 * math.pi * i / n
            deck.add_node(j * n + i + 1, [50 * math.cos(t), 50 * math.sin(t), 10.0 * j])
    deck.add_part(1).secid = 1
    for j in range(m):
        for i in range(n):
            a, b = j * n + i + 1, j * n + (i + 1) % n + 1
            deck.add_element_shell(j * n + i + 1, 1, [a, b, b + n, a + n])
    assert MeshSmoother(deck, parts=[1]).remove_spikes() == 0


def test_tangential_passes_even_out_elements_and_keep_the_shape():
    deck = _folded(0, spikes=0.0)
    before = _findings(deck)
    MeshSmoother(deck, parts=[5], angle=45.0).run(iterations=10, tangential=True)
    assert before > 5 and _findings(deck) == 0
    assert _off_surface(deck).max() < 1e-6                 # on the plate, exactly


def test_smooth_surface_reports_before_and_after():
    deck = _folded(1)
    report = smooth_surface(deck, [5], angle=45.0, spikes=0.1, tangential=10)
    assert report.spikes > 0 and report.ok
    assert report.before.issues > 20 and report.after.issues == 0
    assert report.after.roughness < report.before.roughness / 5
    assert "findings" in report.text() and report.plan["tangential"] == 10


def test_calibration_finds_a_plan_and_leaves_the_deck_alone():
    deck = _folded(2)
    ids = np.array(sorted(deck.get_nodes()))
    start = deck.geometry.coordinates_of(ids).copy()
    fit = calibrate_smoothing(deck, [5], angle=45.0)
    assert np.array_equal(deck.geometry.coordinates_of(ids), start)
    assert fit.ok and fit.plan["spikes"] is not None and fit.result.after.issues == 0
    assert fit.feasible <= fit.tried and fit.result.after.deviation <= fit.tolerance
    smooth_surface(deck, [5], **fit.plan)
    assert _findings(deck) == 0 and _off_surface(deck).max() < 0.1 * _H


def test_calibration_against_a_reference():
    deck, clean = _folded(3), _folded(3, noisy=False)
    fit = calibrate_smoothing(deck, [5], angle=45.0, reference=clean)
    assert fit.result.after.reference_rms < fit.result.before.reference_rms / 5


def test_length_sets_the_pass_band_and_unstable_pairs_are_refused():
    assert passband_for(20.0, 2.0) == pytest.approx(1 - np.cos(2 * np.pi / 10))
    assert passband_for(200.0, 2.0) == pytest.approx(1 - np.cos(2 * np.pi / 100))
    assert taubin_mu(0.5, 0.1) == pytest.approx(-0.5 / (1 - 0.05))
    check_stable(0.5, taubin_mu(0.5, 0.1))
    with pytest.raises(ValueError, match="unstable"):
        check_stable(0.9, taubin_mu(0.9, 0.1))
    deck = _folded(0)
    with pytest.raises(ValueError, match="unstable"):
        MeshSmoother(deck, parts=[5]).run(lam=0.9)
    with pytest.raises(ValueError, match="not both"):
        MeshSmoother(deck, parts=[5]).run(mu=-0.6, length=5.0)
    smoother = MeshSmoother(deck, parts=[5])
    smoother.run(iterations=1, length=10.0)
    assert smoother.last_mu["shell"] == pytest.approx(
        taubin_mu(0.5, passband_for(10.0, 2.0)), rel=0.1)   # edge length ~2
