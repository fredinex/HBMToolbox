"""Focused checks for the keyword-deck curve source (Curves.keyword)."""


import numpy as np
from HBMToolbox.Curves.keyword import KeywordTree


def test_keyword_includes_tables_and_scaling(tmp_path):
    child = tmp_path / "curves.inc"
    child.write_text("*KEYWORD\n*PARAMETER\nRfac       2.0\n"
                     "*DEFINE_CURVE\n"
                     "       100       0.0      &fac       3.0       4.0       5.0\n"
                     "                 0.0                10.0\n"
                     "                 1.0                20.0\n*END\n")
    main = tmp_path / "model.k"
    main.write_text("*KEYWORD\n*INCLUDE\ncurves.inc\n"
                    "*DEFINE_TABLE_2D\n       901\n"
                    "                 7.0                 100\n"
                    "*DEFINE_TABLE_3D\n       902\n"
                    "                 8.0                 901\n*END\n")
    tree = KeywordTree.open(main)
    node = next(n for n in tree.children(tree.root) if n.path == ("table", "902"))
    assert tree.children(node)[0].path == ("table", "901")
    assert tree.bulk(node) == (None, [(("curve", "100"), None)])
    x, y = tree.read_curve(("curve", "100"))
    np.testing.assert_allclose(x, [4, 6])
    np.testing.assert_allclose(y, [35, 65])


def test_missing_parameter_is_reported_and_shown(tmp_path):
    path = tmp_path / "part.inc"
    path.write_text("*KEYWORD\n*DEFINE_CURVE\n"
                    "       101       0.0    &scale\n"
                    "                 0.0                 1.0\n*END\n")
    tree = KeywordTree.open(path)
    assert any("&scale" in note for note in tree.diagnostics)
    assert tree.children(tree.root)[0].path == ("curve", "101")
    assert "&scale" in tree.children(tree.root)[0].label


def test_parameters_in_table_entries_and_points_and_missing_references(tmp_path):
    path = tmp_path / "parameters.k"
    path.write_text("*KEYWORD\n*PARAMETER\nRrate      2.5\nIcid       100\n"
                    "Rxval      1.5\nRyval      4.0\n"
                    "*DEFINE_CURVE\n       100\n"
                    f"{'&xval':>20}{'&yval':>20}\n"
                    "*DEFINE_TABLE_2D\n       901\n"
                    f"{'&rate':>20}{'&cid':>20}\n"
                    f"{'&missing':>20}{999:>20}\n"
                    "*DEFINE_TABLE_3D\n       902\n"
                    f"{1.0:>20}{998:>20}\n*END\n")
    tree = KeywordTree.open(path)
    roots = tree.children(tree.root)
    assert [n.path[0] for n in roots] == ["table", "table", "curve"]
    table = next(n for n in roots if n.path == ("table", "901"))
    children = tree.children(table)
    assert children[0].label.startswith("2.5:")
    assert children[0].path == ("curve", "100")
    assert children[1].kind == "missing" and "&missing" in children[1].label
    assert any("missing curve 999" in note for note in tree.diagnostics)
    assert any("missing table 998" in note for note in tree.diagnostics)
    assert any("&missing" in note for note in tree.diagnostics)
    x, y = tree.read_curve(("curve", "100"))
    np.testing.assert_allclose(x, [1.5])
    np.testing.assert_allclose(y, [4.0])


def test_table_3d_axes_preserve_entries_and_scaled_curves(tmp_path):
    path = tmp_path / "table.k"
    path.write_text("*KEYWORD\n*DEFINE_CURVE\n"
                    "       100       0.0       2.0       3.0       4.0       5.0\n"
                    f"{0.0:20}{10.0:20}\n{1.0:20}{20.0:20}\n"
                    "*DEFINE_TABLE_2D\n"
                    f"{901:10}{2.0:10}{3.0:10}\n"
                    f"{7.0:20}{100:20}\n{9.0:20}{100:20}\n"
                    "*DEFINE_TABLE_3D\n       902\n"
                    f"{8.0:20}{901:20}\n*END\n")
    tree = KeywordTree.open(path)
    lines = tree.read_table_3d(("table", "901"))
    assert len(lines) == 2
    assert [line[0] for line in lines] == ["20", "24"]
    for (_, x, y, z), value in zip(lines, (20, 24), strict=True):
        np.testing.assert_allclose(x, [value, value])
        np.testing.assert_allclose(y, [4, 6])
        np.testing.assert_allclose(z, [35, 65])
    nested = tree.read_table_3d(("table", "902"))
    assert nested[0][0] == "20"
    np.testing.assert_allclose(nested[0][1], lines[0][1])


def test_table_3d_rejects_missing_curve(tmp_path):
    import pytest

    path = tmp_path / "missing.k"
    path.write_text("*KEYWORD\n*DEFINE_TABLE_2D\n       901\n"
                    f"{7.0:20}{999:20}\n*END\n")
    with pytest.raises(ValueError, match="missing curve 999"):
        KeywordTree.open(path).read_table_3d(("table", "901"))


def test_deck_curves_are_not_labelled_time():
    from HBMToolbox.Curves.keyword import KeywordTree

    assert KeywordTree.x_name == "abscissa"


def test_zero_scale_factors_mean_one(tmp_path):
    # LS-DYNA reads SFA/SFO = 0.0 as 1.0; multiplying by 0 drew vertical lines
    path = tmp_path / "zero.k"
    path.write_text("*KEYWORD\n*PARAMETER\nRzero      0.0\n*DEFINE_CURVE\n"
                    "       100         0     &zero       0.0       1.0       2.0\n"
                    f"{0.0:20}{10.0:20}\n{1.0:20}{20.0:20}\n"
                    "*DEFINE_TABLE\n"
                    f"{901:10}{0.0:10}{3.0:10}\n{7.0:20}\n*DEFINE_CURVE\n"
                    "       101\n"
                    f"{0.0:20}{1.0:20}\n{1.0:20}{2.0:20}\n*END\n")
    tree = KeywordTree.open(path)
    x, y = tree.read_curve(("curve", "100"))
    np.testing.assert_allclose(x, [1, 2])
    np.testing.assert_allclose(y, [12, 22])
    lines = tree.read_table_3d(("table", "901"))
    assert lines[0][0] == "10"
    np.testing.assert_allclose(lines[0][1], [10, 10])
