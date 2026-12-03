"""HBMToolbox.Tools.Binout: round-trip a tiny binout through the optimized reader."""

from __future__ import annotations

import numpy as np
from HBMToolbox.Tools import Binout
from HBMToolbox.Tools.binout import Lsda


def _make_binout(path: str) -> None:
    """Write a minimal binout: one branch 'glstat' with metadata ids and two
    states written out of time order (to exercise time sorting)."""
    lsda = Lsda(path, "w")
    lsda.cd("/glstat/metadata", 1)
    lsda.write("ids", Lsda.I4, [10, 20])
    # state 2 first (time 1.0), then state 1 (time 0.0) -- deliberately unsorted
    lsda.cd("/glstat/d000002", 1)
    lsda.write("time", Lsda.R8, [1.0])
    lsda.write("x", Lsda.R8, [3.0, 4.0])
    lsda.cd("/glstat/d000001", 1)
    lsda.write("time", Lsda.R8, [0.0])
    lsda.write("x", Lsda.R8, [1.0, 2.0])
    lsda.close()


def test_binout_read_structure_and_time_ordering(tmp_path):
    path = str(tmp_path / "binout0000")
    _make_binout(path)

    binout = Binout(path)
    assert binout.read() == ["glstat"]
    assert set(binout.read("glstat")) == {"ids", "time", "x"}

    # metadata id array (read straight via numpy)
    assert binout.read("glstat", "ids").tolist() == [10, 20]

    # time-history: written unsorted, returned in time order
    assert binout.read("glstat", "time").tolist() == [0.0, 1.0]
    x = binout.read("glstat", "x")
    assert x.shape == (2, 2)
    assert x.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert x.dtype == np.float64


def test_binout_as_df(tmp_path):
    path = str(tmp_path / "binout0000")
    _make_binout(path)
    binout = Binout(path)

    df = binout.as_df("glstat", "x")
    assert list(df.index) == [0.0, 1.0]
    assert list(df.columns) == ["10", "20"]
    assert df["10"].tolist() == [1.0, 3.0]
    assert df["20"].tolist() == [2.0, 4.0]


def test_as_df_takes_one_row_of_ids_a_branch_repeats_in_every_state(tmp_path):
    """rbdout and elout write their ids into each state: read() gives them
    as (n_states, n_ids), and the frame's columns are one row of that."""
    path = str(tmp_path / "binout0000")
    _make_elout(path, width=4)
    binout = Binout(path)

    df = binout.as_df("elout", "solid", "x")
    assert list(df.columns) == ["100", "101", "102", "103"]
    assert list(df.index) == [0.0, 1.0, 2.0]
    assert df["101"].tolist() == [1.0, 11.0, 21.0]


def test_a_column_selection_is_taken_as_the_states_are_read(tmp_path):
    """Reading a narrow selection must not build the wide array first.

    A branch carries every entity the deck asked output for and a criterion
    usually wants one organ out of it, so ``read(..., columns=...)`` narrows
    each state as it is read rather than slicing a finished array. The result
    is the slice either way -- that is what this pins -- but only one of the
    two ever holds the full width in memory, and PVP reads twelve channels.
    """
    path = str(tmp_path / "binout0000")
    _make_binout(path)
    binout = Binout(path)

    whole = binout.read("glstat", "x")
    assert np.array_equal(binout.read("glstat", "x", columns=[1]),
                          whole[:, [1]])
    # Order and repeats are the caller's, as with any fancy index.
    assert np.array_equal(binout.read("glstat", "x", columns=[1, 0]),
                          whole[:, [1, 0]])
    # A 1-D variable has no entity axis to narrow, and is handed back whole.
    assert np.array_equal(binout.read("glstat", "time", columns=[0]),
                          binout.read("glstat", "time"))


def test_the_column_selection_is_converted_once_not_once_per_state(tmp_path):
    """The list this arrives as is what made narrow reads slower than wide ones.

    ``_columns_for_ids`` hands back a ``list[int]``, and indexing an array
    with a *list* re-converts it every time: over a couple of hundred states
    that conversion costs twenty times the gather it is for. Converted once,
    a narrow read is faster than a wide one, which is the whole point of
    asking for one.
    """
    path = str(tmp_path / "binout0000")
    _make_binout(path)
    binout = Binout(path)

    class _CountingList(list):
        """A list that says how often numpy was handed it."""

        def __init__(self, *args) -> None:
            super().__init__(*args)
            self.iterated = 0

        def __iter__(self):
            self.iterated += 1
            return super().__iter__()

    columns = _CountingList([1, 0])
    binout.read("glstat", "x", columns=columns)
    # Two states in the fixture; the selection is turned into an array once.
    assert columns.iterated == 1


def _make_elout(path: str, width: int = 6, states: int = 3) -> None:
    """An ``elout/solid`` the way LS-DYNA writes one: the ids repeated in
    every state rather than kept in the metadata, states out of time order."""
    lsda = Lsda(path, "w")
    lsda.cd("/elout/solid/metadata", 1)
    lsda.write("title", Lsda.I1, list(b"t"))
    for state in reversed(range(states)):
        lsda.cd(f"/elout/solid/d{state + 1:06d}", 1)
        lsda.write("time", Lsda.R8, [float(state)])
        lsda.write("ids", Lsda.I4, [100 + e for e in range(width)])
        lsda.write("x", Lsda.R8, [10.0 * state + e for e in range(width)])
    lsda.close()


def test_a_contiguous_selection_reads_the_same_as_an_index_array(tmp_path):
    """One ascending run of columns -- a part's elements, usually -- is taken
    as a slice of each state rather than gathered. The answer must be the
    gather's exactly, runs and non-runs alike."""
    path = str(tmp_path / "binout0000")
    _make_elout(path)
    binout = Binout(path)
    whole = binout.read("elout", "solid", "x")

    for columns in ([1, 2, 3], [0], [5], list(range(6)), [1, 3], [3, 2]):
        assert np.array_equal(
            binout.read("elout", "solid", "x", columns=columns),
            whole[:, columns]), columns


def test_a_run_is_only_a_run_when_it_is_one():
    from HBMToolbox.Tools.binout import _as_run

    assert _as_run(np.array([2, 3, 4])) == slice(2, 5)
    assert _as_run(np.array([7])) == slice(7, 8)
    for not_a_run in ([1, 3], [3, 2], [2, 3, 3], [-1, 0], []):
        assert _as_run(np.array(not_a_run, dtype=int)) is None, not_a_run


def test_read_first_is_the_first_state_in_time_order(tmp_path):
    """``elout`` writes its ids into every state; the extractor needs one row
    of them, and reading them all is an (n_states, n_ids) array over every
    element the branch carries."""
    path = str(tmp_path / "binout0000")
    _make_elout(path, width=4)
    binout = Binout(path)

    first = binout.read_first("elout", "solid", "ids")
    assert first.tolist() == [100, 101, 102, 103]
    assert np.array_equal(binout.read_first("elout", "solid", "x"),
                          binout.read("elout", "solid", "x")[0])


def _make_family(directory, restart_names: bool) -> str:
    """Two continuation files of five states each; the second file's states
    are named either on from the first's or from d000001 again."""
    for k in range(2):
        lsda = Lsda(str(directory / f"binout000{k}"), "w")
        if k == 0:
            lsda.cd("/glstat/metadata", 1)
            lsda.write("ids", Lsda.I4, [1])
        for s in range(5):
            number = s + 1 if restart_names else 5 * k + s + 1
            lsda.cd(f"/glstat/d{number:06d}", 1)
            lsda.write("time", Lsda.R8, [float(5 * k + s)])
            lsda.write("x", Lsda.R8, [0.0])
        lsda.close()
    return str(directory / "binout000*")


def test_the_end_time_is_the_last_time_whichever_way_the_family_numbers_states(tmp_path):
    for restart in (False, True):
        directory = tmp_path / f"restart{restart}"
        directory.mkdir()
        binout = Binout(_make_family(directory, restart))
        assert binout.end_time("glstat") == 9.0
        if not restart:              # restarted names collide in the merged tree
            assert binout.read("glstat", "time")[-1] == 9.0


def test_the_end_time_reads_one_state_per_file_not_every_state(tmp_path, monkeypatch):
    from HBMToolbox.Tools.binout import Symbol

    binout = Binout(_make_family(tmp_path, restart_names=False))
    reads = []
    original = Symbol.read_array
    monkeypatch.setattr(Symbol, "read_array",
                        lambda self, *a, **k: reads.append(self.name) or original(self, *a, **k))
    assert binout.end_time("glstat") == 9.0
    assert len(reads) == 2           # one per file, of ten states


def test_a_branch_with_no_states_has_no_end_time(tmp_path):
    lsda = Lsda(str(tmp_path / "binout0000"), "w")
    lsda.cd("/glstat/metadata", 1)
    lsda.write("ids", Lsda.I4, [1])
    lsda.close()
    assert Binout(str(tmp_path / "binout0000")).end_time("glstat") is None


def test_a_string_variable_reads_back_as_text(tmp_path):
    path = str(tmp_path / "binout0000")
    lsda = Lsda(path, "w")
    lsda.cd("/glstat/metadata", 1)
    lsda.write("title", Lsda.I1, list(b"crash run 7  "))
    lsda.cd("/glstat/d000001", 1)
    lsda.write("time", Lsda.R8, [0.0])
    lsda.close()
    with Binout(path) as binout:
        assert binout.read("glstat", "title") == "crash run 7  "


def test_close_and_the_context_manager_release_the_files(tmp_path):
    path = str(tmp_path / "binout0000")
    _make_binout(path)
    with Binout(path) as binout:
        assert binout.read("glstat", "time").tolist() == [0.0, 1.0]
        assert binout.lsda.files
    assert not binout.lsda.files

    binout = Binout(path)
    binout.read("glstat", "x")
    handles = [f.fp for f in binout.lsda.files]
    binout.close()
    assert all(fp.closed for fp in handles)
    binout.close()                   # idempotent


def test_threads_reading_through_one_file_get_their_own_bytes(tmp_path):
    """A worker reading a run's criteria and the GUI reading its health share
    one file pointer. Strings, links and an unmapped file go through
    seek+read, and a seek in one thread between another's seek and read hands
    that one the other's bytes -- unless the pair is held together."""
    import threading

    path = str(tmp_path / "binout0000")
    lsda = Lsda(path, "w")
    lsda.cd("/glstat/metadata", 1)
    lsda.write("title", Lsda.I1, list(b"glstat title " * 20))
    lsda.cd("/matsum/metadata", 1)
    lsda.write("title", Lsda.I1, list(b"MATSUM-TITLE-" * 20))
    for k in range(1, 41):
        lsda.cd(f"/glstat/d{k:06d}", 1)
        lsda.write("time", Lsda.R8, [float(k)])
        lsda.write("x", Lsda.R8, [float(k)] * 64)
    lsda.close()

    with Binout(path) as binout:
        for f in binout.lsda.files:          # force the seek+read path
            f.mv = None
        want_x = binout.read("glstat", "x")
        wrong: list = []

        def strings() -> None:
            for _ in range(300):
                if binout.read("glstat", "title") != "glstat title " * 20:
                    wrong.append("glstat title")
                if binout.read("matsum", "title") != "MATSUM-TITLE-" * 20:
                    wrong.append("matsum title")

        def numbers() -> None:
            for _ in range(30):
                if not np.array_equal(binout.read("glstat", "x"), want_x):
                    wrong.append("x")

        # Switch threads as often as the interpreter can, so the gap between
        # a seek and its read is actually hit rather than hoped for.
        import sys
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            threads = [threading.Thread(target=t) for t in (strings, numbers) * 3]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            sys.setswitchinterval(interval)
    assert wrong == []


def test_as_df_keeps_a_branch_of_one_entity_a_column(tmp_path):
    """read() hands one entity back 1-D, the shape of a variable with no
    entities; as_df still names its column by the id."""
    path = str(tmp_path / "binout0000")
    lsda = Lsda(path, "w")
    lsda.cd("/rbdout/metadata", 1)
    lsda.write("ids", Lsda.I4, [7])
    for s in range(3):
        lsda.cd(f"/rbdout/d{s + 1:06d}", 1)
        lsda.write("time", Lsda.R8, [float(s)])
        lsda.write("gx", Lsda.R8, [10.0 * s])
    lsda.close()

    df = Binout(path).as_df("rbdout", "gx")
    assert list(df.columns) == ["7"]
    assert df["7"].tolist() == [0.0, 10.0, 20.0]


def test_a_state_without_the_variable_keeps_its_row(tmp_path):
    """Skipped, the rows after it sat against the next state's time."""
    path = str(tmp_path / "binout0000")
    lsda = Lsda(path, "w")
    for s in range(3):
        lsda.cd(f"/x/d{s + 1:06d}", 1)
        lsda.write("time", Lsda.R8, [float(s)])
        if s != 1:
            lsda.write("v", Lsda.I4, [10 * s, 1])
    lsda.close()

    v = Binout(path).read("x", "v")
    assert v.shape == (3, 2)
    assert v[0].tolist() == [0.0, 1.0] and v[2].tolist() == [20.0, 1.0]
    assert np.isnan(v[1]).all()


def test_a_member_numbering_its_states_afresh_does_not_overwrite_the_first(tmp_path):
    """Both members name their states from d000001; the second wrote its
    variables over the first's, and three states were gone."""
    pattern = _make_family(tmp_path, restart_names=True)
    binout = Binout(pattern)
    assert binout.read("glstat", "time").tolist() == [float(t) for t in range(10)]
    assert binout.read("glstat", "ids").tolist() == [1]      # metadata stays shared
    assert binout.end_time("glstat") == 9.0


def test_a_variable_that_stops_early_is_shorter_not_padded(tmp_path):
    """Its rows line up with the states as they are; the length is how a
    reader (SolverHealth) tells it stopped."""
    path = str(tmp_path / "binout0000")
    lsda = Lsda(path, "w")
    for s in range(3):
        lsda.cd(f"/x/d{s + 1:06d}", 1)
        lsda.write("time", Lsda.R8, [float(s)])
        if s == 0:
            lsda.write("v", Lsda.R8, [5.0, 6.0])
    lsda.close()

    assert Binout(path).read("x", "v").tolist() == [[5.0, 6.0]]


# --------------------------------------------------------------------------- #
# read_many / coalesced reads
# --------------------------------------------------------------------------- #

def _make_split_family(tmp_path, dtype=None, width=9, states=12, missing=(), drop_tail=0):
    """A binout family of three files holding interleaved states, written out of
    time order. ``missing`` states lack channel ``b``; the last ``drop_tail``
    states lack channel ``c``."""
    dtype = Lsda.R8 if dtype is None else dtype
    order = list(range(states))
    order = order[1::2][::-1] + order[0::2]        # out of time order
    files = [Lsda(str(tmp_path / f"binout{i:04d}"), "w") for i in range(3)]
    for k, state in enumerate(order):
        lsda = files[k % 3]
        lsda.cd(f"/elout/solid/d{state + 1:06d}", 1)
        lsda.write("time", Lsda.R8, [float(state)])
        lsda.write("a", dtype, [state * 100.0 + e + 0.25 for e in range(width)])
        if state not in missing:
            lsda.write("b", dtype, [-state * 10.0 - e for e in range(width)])
        if state < states - drop_tail:
            lsda.write("c", dtype, [state + 0.5 * e for e in range(width)])
        lsda.write("s", dtype, [float(state)])
    for lsda in files:
        lsda.close()
    return str(tmp_path / "binout*")


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


COLUMN_CASES = [None, [2, 3, 4, 5], [7, 1, 4], [0], np.array([1, 2, 3])]


def test_read_many_equals_read_for_every_variable(tmp_path):
    for dtype in (Lsda.R8, Lsda.R4):
        sub = tmp_path / str(dtype)
        sub.mkdir()
        pattern = _make_split_family(sub, dtype=dtype, missing=(3, 7), drop_tail=2)
        for columns in COLUMN_CASES:
            # "s" is one value per state: no columns to take from it
            names = ["a", "b", "c"] + (["s"] if columns is None else [])
            with Binout(pattern) as bo, Binout(pattern) as ref:
                got = bo.read_many("elout", "solid", names=names, columns=columns)
                assert list(got) == names
                for name, value in got.items():
                    ref_value = ref.read("elout", "solid", name, columns=columns)
                    assert _same(value, ref_value), (dtype, columns, name)
                    # the single read goes through the same machinery
                    assert _same(bo.read("elout", "solid", name, columns=columns),
                                 ref_value)


def test_coalesced_equals_mapped_path(tmp_path, monkeypatch):
    pattern = _make_split_family(tmp_path, missing=(0, 5), drop_tail=1)
    for columns in COLUMN_CASES:
        with Binout(pattern) as bo:
            new = bo.read_many("elout", "solid", names=["a", "b", "c"], columns=columns)
        monkeypatch.setenv("HBMTOOLBOX_BINOUT_COALESCE", "0")
        with Binout(pattern) as bo:
            old = bo.read_many("elout", "solid", names=["a", "b", "c"], columns=columns)
        monkeypatch.delenv("HBMTOOLBOX_BINOUT_COALESCE")
        for name in new:
            assert _same(new[name], old[name]), (columns, name)


def test_read_many_missing_state_is_nan_and_tail_is_trimmed(tmp_path):
    pattern = _make_split_family(tmp_path, missing=(3,), drop_tail=2)
    with Binout(pattern) as bo:
        got = bo.read_many("elout", "solid", names=["b", "c"], columns=[1, 2])
    assert got["b"].shape == (12, 2) and np.isnan(got["b"][3]).all()
    assert got["c"].shape == (10, 2)


def test_read_many_metadata_time_and_one_per_state(tmp_path):
    pattern = _make_split_family(tmp_path)
    with Binout(pattern) as bo:
        got = bo.read_many("elout", "solid", names=["time", "s", "a"])
        assert got["time"].tolist() == [float(i) for i in range(12)]
        assert got["s"].shape == (12,)            # width 1 collapses, as in read
        assert got["a"].shape == (12, 9)


def test_read_many_out_of_range_columns_raise_as_read_does(tmp_path):
    import pytest
    pattern = _make_split_family(tmp_path)
    with Binout(pattern) as bo:
        with pytest.raises(IndexError) as e1:
            bo.read("elout", "solid", "a", columns=[2, 99])
        with pytest.raises(IndexError) as e2:
            bo.read_many("elout", "solid", names=["a"], columns=[2, 99])
        assert str(e1.value) == str(e2.value)
        with pytest.raises(IndexError):
            bo.read_many("elout", "solid", names=["a"], columns=[7, 8, 9])


def test_read_many_follows_links(tmp_path):
    lsda = Lsda(str(tmp_path / "binout0000"), "w")
    for state in range(3):
        lsda.cd(f"/elout/solid/d{state + 1:06d}", 1)
        lsda.write("time", Lsda.R8, [float(state)])
        lsda.write("a", Lsda.R8, [state + 0.1, state + 0.2, state + 0.3])
    lsda.cd("/elout/solid/d000002", 1)
    try:
        lsda.write("alias", Lsda.LINK, "/elout/solid/d000001/a")
    except Exception:
        lsda.close()
        import pytest
        pytest.skip("writer cannot make links")
    lsda.close()
    with Binout(str(tmp_path / "binout0000")) as bo, Binout(str(tmp_path / "binout0000")) as ref:
        got = bo.read_many("elout", "solid", names=["alias"], columns=[1, 2])
        assert _same(got["alias"], ref.read("elout", "solid", "alias", columns=[1, 2]))


def test_coalescing_merges_reads(tmp_path, monkeypatch):
    from HBMToolbox.Tools import binout as bmod

    # What is counted is the coalesced path's preads: on whatever the
    # environment says, as the safety valve may be set where this runs.
    monkeypatch.setenv("HBMTOOLBOX_BINOUT_COALESCE", "1")
    pattern = _make_split_family(tmp_path, states=60, width=20)
    calls = []
    real = bmod.os.pread
    monkeypatch.setattr(bmod.os, "pread", lambda fd, n, pos: (calls.append(n), real(fd, n, pos))[1])
    with Binout(pattern) as bo:
        bo.read_many("elout", "solid", names=["a", "b", "c"], columns=[3, 4, 5])
    # 60 states x 3 variables = 180 extents; one block per file of the family
    assert 0 < len(calls) <= 3
    # a gap larger than the limit is not bridged, a smaller block cap splits
    monkeypatch.setattr(bmod, "COALESCE_GAP", 0)
    calls.clear()
    with Binout(pattern) as bo:
        bo.read_many("elout", "solid", names=["a"], columns=[3, 4, 5])
    assert len(calls) > 10


def test_entities_far_apart_are_read_as_small_ranges_not_the_span(tmp_path, monkeypatch):
    from HBMToolbox.Tools import binout as bmod

    monkeypatch.setenv("HBMTOOLBOX_BINOUT_COALESCE", "1")
    width, states = 20000, 12
    # rows of 160 kB; a gap that small stands for 100 000 entities against the default
    monkeypatch.setattr(bmod, "COALESCE_GAP", 4096)
    pattern = _make_split_family(tmp_path, states=states, width=width)
    asked = []
    real = bmod.os.pread
    monkeypatch.setattr(bmod.os, "pread",
                        lambda fd, n, pos: (asked.append(n), real(fd, n, pos))[1])

    def requested(columns):
        asked.clear()
        with Binout(pattern) as bo:
            got = bo.read_many("elout", "solid", names=["a", "b"], columns=columns)
        return sum(asked), got

    near, _ = requested([0, 1])
    far, got = requested([width - 1, 0, width - 1])     # unordered, a column twice
    span = states * 2 * width * 8                        # what reading the span costs
    assert far < span / 50 and far < 4 * near + 64 * 1024
    with Binout(pattern) as bo:
        for name in ("a", "b"):
            ref = bo.read("elout", "solid", name)
            assert np.array_equal(got[name], ref[:, [width - 1, 0, width - 1]])


def test_a_family_with_an_unreadable_member_raises_the_real_error(tmp_path):
    """A member cut short (or still being written) must be named in the error;
    a half-built Lsda must not add an AttributeError from __del__."""
    import gc
    import sys

    import pytest
    from HBMToolbox.Tools.binout import LsdaError

    pattern = _make_split_family(tmp_path)
    (tmp_path / "binout0001").write_bytes(b"\x08\x08")      # truncated header
    seen = []
    old_hook = sys.unraisablehook
    sys.unraisablehook = lambda u: seen.append(u)
    try:
        with pytest.raises(LsdaError, match="binout0001"):
            Binout(pattern)
        gc.collect()
    finally:
        sys.unraisablehook = old_hook
    assert seen == []


def test_a_member_cut_in_the_middle_is_named_in_the_error(tmp_path):
    import pytest
    from HBMToolbox.Tools.binout import LsdaError

    pattern = _make_split_family(tmp_path)
    member = tmp_path / "binout0001"
    data = member.read_bytes()
    member.write_bytes(data[: len(data) // 2])
    with pytest.raises(LsdaError, match="binout0001"):
        Binout(pattern)


def test_a_restart_repeating_the_state_it_starts_from_gives_each_time_once(tmp_path):
    """The second member starts at the first one's last time; the curve has that time
    once, with the later member's values -- strictly increasing, so it can be
    interpolated and differentiated."""
    for k, times in enumerate((range(0, 5), range(4, 9))):
        lsda = Lsda(str(tmp_path / f"binout000{k}"), "w")
        lsda.cd("/nodout/metadata", 1)
        lsda.write("ids", Lsda.I4, [1, 2])
        for n, t in enumerate(times):
            lsda.cd(f"/nodout/d{n + 1:06d}", 1)
            lsda.write("time", Lsda.R8, [float(t)])
            lsda.write("x", Lsda.R8, [10.0 * t + k, 20.0 * t + k])
        lsda.close()
    binout = Binout(str(tmp_path / "binout000*"))
    time = binout.read("nodout", "time")
    assert time.tolist() == [float(t) for t in range(9)]
    x = binout.read("nodout", "x")
    assert x.shape == (9, 2) and x[4].tolist() == [41.0, 81.0]      # the restart's state
    assert binout.read("nodout", "x", columns=[1])[:, 0].tolist() == x[:, 1].tolist()
    assert np.all(np.diff(time) > 0)
