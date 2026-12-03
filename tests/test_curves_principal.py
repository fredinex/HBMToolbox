"""HBMToolbox.Curves.tree: the principal values of elout's stress and strain tensors."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.Curves import tree as tr
from HBMToolbox.Tools.binout import Lsda

STATES, ELEMENTS = 5, 4
COMPONENTS = tr.TENSOR_COMPONENTS


def tensors(seed=1):
    """``{component: (states, elements)}`` of random symmetric tensors."""
    rng = np.random.default_rng(seed)
    return {c: rng.normal(size=(STATES, ELEMENTS)) for c in COMPONENTS}


def write_binout(path, sig, missing=None):
    """``elout/solid`` with all six ``sig_`` components (but *missing*) and ``eps_xx`` only;
    ``elout/shell`` with ``lower_eps_`` -- all six."""
    lsda = Lsda(path, "w")
    for sub, base in (("solid", 100), ("shell", 200)):
        lsda.cd(f"/elout/{sub}/metadata", 1)
        lsda.write("version", Lsda.R8, [1.0])
        for s in range(STATES):
            lsda.cd(f"/elout/{sub}/d{s + 1:06d}", 1)
            lsda.write("time", Lsda.R8, [0.1 * s])
            lsda.write("ids", Lsda.I4, [base + e for e in range(ELEMENTS)])
            for c in COMPONENTS:
                if sub == "solid" and c != missing:
                    lsda.write(f"sig_{c}", Lsda.R8, sig[c][s].tolist())
                if sub == "shell":
                    lsda.write(f"lower_eps_{c}", Lsda.R8, (0.01 * sig[c][s]).tolist())
            if sub == "solid":
                lsda.write("eps_xx", Lsda.R8, [0.0] * ELEMENTS)
    lsda.close()


def eigen(sig):
    """The eigenvalues, largest first, ``(states, elements, 3)``, by numpy."""
    xx, yy, zz, xy, yz, zx = (sig[c] for c in COMPONENTS)
    matrix = np.stack([np.stack([xx, xy, zx], -1), np.stack([xy, yy, yz], -1),
                       np.stack([zx, yz, zz], -1)], -2)
    return np.linalg.eigvalsh(matrix)[..., ::-1]


@pytest.fixture
def sig():
    return tensors()


@pytest.fixture
def tree(tmp_path, sig):
    path = tmp_path / "binout"
    write_binout(str(path), sig)
    with tr.BinoutTree.open(path) as t:
        yield t


def variable_names(tree, *branch):
    return [n.label for n in tree.children(tr.Node(tr.BRANCH, branch[-1], branch))]


def test_a_complete_tensor_gets_its_three_principal_values(tree):
    assert variable_names(tree, "elout", "solid") == [
        "eps_xx", "sig_principal_1", "sig_principal_2", "sig_principal_3",
        "sig_xx", "sig_xy", "sig_yy", "sig_yz", "sig_zx", "sig_zz"]
    assert {"lower_eps_principal_1", "lower_eps_principal_3"} <= set(
        variable_names(tree, "elout", "shell"))


def test_a_tensor_missing_a_component_gets_none(tmp_path, sig):
    write_binout(str(tmp_path / "binout"), sig, missing="yz")
    with tr.BinoutTree.open(tmp_path / "binout") as t:
        assert not any("principal" in n for n in variable_names(t, "elout", "solid"))


def test_the_principal_values_are_the_eigenvalues_largest_first(tree, sig):
    expected = eigen(sig)
    for k in range(3):
        for e in range(ELEMENTS):
            t, y = tree.read_curve(("elout", "solid", f"sig_principal_{k + 1}"), e)
            np.testing.assert_allclose(t, 0.1 * np.arange(STATES))
            np.testing.assert_allclose(y, expected[:, e, k], atol=1e-9)
    _t, block = tree.read_all(("elout", "solid", "sig_principal_2"), columns=[1, 3])
    np.testing.assert_allclose(block, expected[:, [1, 3], 1], atol=1e-9)
    _t, lower = tree.read_curve(("elout", "shell", "lower_eps_principal_1"), 2)
    np.testing.assert_allclose(lower, 0.01 * expected[:, 2, 0], atol=1e-11)


def test_read_curves_solves_a_selection_once(tree, sig, monkeypatch):
    calls, many = [], []
    read, read_many = tree.binout.read, tree.binout.read_many
    monkeypatch.setattr(tree.binout, "read", lambda *a, **kw: calls.append(
        (a, kw.get("columns"))) or read(*a, **kw))
    monkeypatch.setattr(tree.binout, "read_many", lambda *a, **kw: many.append(
        (kw["names"], kw.get("columns"))) or read_many(*a, **kw))
    targets = [(("elout", "solid", f"sig_principal_{k}"), e) for k in (1, 2, 3) for e in (0, 2)]
    got = tr.read_curves(tree, targets)
    expected = eigen(sig)
    for ((_path, e), (_t, y)), k in zip(zip(targets, got, strict=True),
                                       (0, 0, 1, 1, 2, 2), strict=True):
        np.testing.assert_allclose(y, expected[:, e, k], atol=1e-9)
    assert [c for c in calls if c[0][-1] != "time"] == []
    # the six components in one pass over the states, only the two elements' columns
    assert len(many) == 1
    names, columns = many[0]
    assert sorted(names) == sorted(f"sig_{c}" for c in COMPONENTS)
    assert list(columns) == [0, 2]


def test_opening_and_browsing_reads_no_component(tmp_path, sig, monkeypatch):
    write_binout(str(tmp_path / "binout"), sig)
    with tr.BinoutTree.open(tmp_path / "binout") as t:
        calls = []
        read = t.binout.read
        monkeypatch.setattr(t.binout, "read", lambda *a, **kw: calls.append(a) or read(*a, **kw))
        variable = next(n for n in t.children(tr.Node(tr.BRANCH, "solid", ("elout", "solid")))
                        if n.label == "sig_principal_1")
        assert [n.label for n in t.children(variable)] == ["100", "101", "102", "103"]
        assert [h.path[-1] for h in t.matching("sig_principal")[0]] == [
            "sig_principal_1", "sig_principal_2", "sig_principal_3"]
        assert not any(str(a[-1]).startswith("sig_") for a in calls)


def test_a_read_curve_is_not_the_kept_solve(tree):
    path = ("elout", "solid", "sig_principal_1")
    _t, y = tree.read_curve(path, 0)
    first = y.copy()
    y[:] = 0.0
    np.testing.assert_array_equal(tree.read_curve(path, 0)[1], first)


def test_principal_values_of_special_tensors():
    one = np.ones(3)
    zero = np.zeros(3)
    # hydrostatic: a triple root
    first, second, third = tr.principal_values(2 * one, 2 * one, 2 * one, zero, zero, zero)
    np.testing.assert_allclose([first, second, third], 2.0, atol=1e-12)
    # pure shear in xy: +-tau and 0
    first, second, third = tr.principal_values(zero, zero, zero, 3 * one, zero, zero)
    np.testing.assert_allclose([first, second, third], [3 * one, zero, -3 * one], atol=1e-12)
    # a NaN (an eroded element) stays NaN, the others are untouched
    xx = np.array([1.0, np.nan, 0.0])
    first, _second, _third = tr.principal_values(xx, zero, zero, zero, zero, zero)
    assert first[0] == pytest.approx(1.0) and np.isnan(first[1]) and first[2] == 0.0


def test_principal_values_agree_with_numpy_on_many_tensors():
    sig = {c: v.reshape(-1) for c, v in tensors(7).items()}
    rng = np.random.default_rng(3)
    big = {c: rng.normal(size=200_000) for c in COMPONENTS}       # the numexpr path, if any
    for comps in (sig, big):
        got = np.stack(tr.principal_values(*(comps[c] for c in COMPONENTS)), -1)
        np.testing.assert_allclose(got, eigen(comps), atol=1e-8)
