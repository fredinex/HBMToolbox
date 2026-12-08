"""Results.run.Run: a run's facts only; what a viewer adds goes in a subclass."""

from __future__ import annotations

import dataclasses

from HBMToolbox.Results.run import Run, discover


@dataclasses.dataclass(frozen=True)
class ShownRun(Run):
    shown: bool = True


def test_the_library_run_carries_no_viewer_state() -> None:
    names = {f.name for f in dataclasses.fields(Run)}
    assert "key" in names and "units" in names
    assert not names & {"shown", "translucent", "colour"}


def test_the_with_methods_keep_a_subclass(tmp_path) -> None:
    (tmp_path / "d3plot").write_bytes(b"")
    run = ShownRun("R1", discover(tmp_path), shown=False)
    for changed in (run.with_units("t-mm-s"), run.with_time_shift(0.5),
                    run.with_id_offset(10), run.with_model(None)):
        assert type(changed) is ShownRun and changed.shown is False
    assert run.with_units("t-mm-s").units.name == "t-mm-s"


def test_a_compressed_d3plot_family_is_found_where_there_is_no_d3plot(tmp_path):
    from HBMToolbox.Results.run import discover

    for name in ("cpr_d3plot", "cpr_d3plot01", "cpr_d3plot02", "mes0000", "mes0001"):
        (tmp_path / name).write_bytes(b"")
    files = discover(tmp_path)
    assert [p.name for p in files.d3plot_members] == ["cpr_d3plot", "cpr_d3plot01", "cpr_d3plot02"]
    assert [p.name for p in files.mes] == ["mes0000", "mes0001"]
    (tmp_path / "d3plot").write_bytes(b"")
    assert discover(tmp_path).d3plot.name == "d3plot"     # the uncompressed one first
