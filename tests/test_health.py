"""HBMToolbox.Tools.SolverHealth: reading a run's global output for soundness.

The binouts here are written by hand, one channel at a time, because that is the
only way to test the thing this check is actually for: what it does when a
channel is *missing*. A deck that never asked for ``*DATABASE_MATSUM`` must make
the per-part hourglass check say "not looked at", not "no part has a problem",
and a synthetic binout is how you arrange for a channel not to exist.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.Tools import Binout, HealthLimits, SolverHealth
from HBMToolbox.Tools.binout import Lsda


def write_binout(path, glstat=None, matsum=None, matsum_ids=None):
    """Write a binout holding exactly the channels asked for, and no others.

    *glstat* and *matsum* map channel name -> array over states (1-D for glstat,
    ``(n_states, n_parts)`` for matsum). ``time`` is expected in *glstat*.
    """
    lsda = Lsda(str(path), "w")
    if glstat:
        n = len(glstat["time"])
        lsda.cd("/glstat/metadata", 1)
        lsda.write("ids", Lsda.I4, [1])
        for state in range(n):
            lsda.cd(f"/glstat/d{state + 1:06d}", 1)
            for name, values in glstat.items():
                lsda.write(name, Lsda.R8, [float(np.asarray(values)[state])])
    if matsum:
        ids = list(matsum_ids or [])
        lsda.cd("/matsum/metadata", 1)
        lsda.write("ids", Lsda.I4, ids)
        n = len(next(iter(matsum.values())))
        for state in range(n):
            lsda.cd(f"/matsum/d{state + 1:06d}", 1)
            lsda.write("time", Lsda.R8, [float(state)])
            for name, values in matsum.items():
                lsda.write(name, Lsda.R8,
                           [float(v) for v in np.asarray(values)[state]])
    lsda.close()
    return Binout(str(path))


def healthy_glstat(n=11):
    """A run with nothing wrong with it."""
    t = np.linspace(0.0, 10.0, n)
    internal = 100.0 * t / t[-1]
    return {
        "time": t,
        "internal_energy": internal,
        "kinetic_energy": 100.0 - internal,
        "hourglass_energy": 0.01 * internal,
        "sliding_interface_energy": 0.02 * internal,
        "external_work": np.zeros(n),
        "energy_ratio": np.ones(n),
        "time_step": np.full(n, 1e-3),
        "percent_increase": np.zeros(n),
        "added_mass": np.zeros(n),
        "eroded_internal_energy": np.zeros(n),
        "eroded_kinetic_energy": np.zeros(n),
        "element_id": np.full(n, 4711.0),
    }


def run(tmp_path, name="binout0000", **kwargs):
    return SolverHealth(write_binout(tmp_path / name, **kwargs)).run()


# --------------------------------------------------------------------------- #
# a sound run
# --------------------------------------------------------------------------- #

def test_a_healthy_run_is_ok_and_complete(tmp_path):
    report = run(tmp_path, glstat=healthy_glstat(),
                 matsum={"internal_energy": np.outer(np.linspace(0, 50, 11), [1.0, 1.0]),
                         "hourglass_energy": np.outer(np.linspace(0, 1, 11), [1.0, 1.0])},
                 matsum_ids=[1, 2])
    assert report.ok
    assert report.complete, report.coverage()
    assert report.n_states == 11
    assert report.end_time == pytest.approx(10.0)
    assert report.metrics["peak_internal_energy"] == pytest.approx(100.0)
    assert report.metrics["hourglass_fraction"] == pytest.approx(0.01)


def test_a_clean_report_still_says_what_a_binout_cannot_cover(tmp_path):
    """`complete` is about channels; the permanent gap is named every time."""
    report = run(tmp_path, glstat=healthy_glstat())
    assert "negative volumes" in report.summary()
    assert "error termination" in report.summary()
    assert SolverHealth.NOT_COVERED == ("negative volumes", "error termination")


def test_warn_is_silent_only_when_sound_and_complete(tmp_path):
    lines = []
    good = run(tmp_path, glstat=healthy_glstat(),
               matsum={"internal_energy": np.outer(np.linspace(0, 50, 11), [1.0]),
                       "hourglass_energy": np.zeros((11, 1))}, matsum_ids=[1])
    assert good.warn(log=lines.append) is False
    assert lines == []
    # No matsum: nothing is wrong, but something was not looked at.
    quiet_gap = run(tmp_path, "binout0001", glstat=healthy_glstat())
    assert quiet_gap.ok and not quiet_gap.complete
    assert quiet_gap.warn(log=lines.append) is True
    assert lines and "WARNING" in lines[0]


# --------------------------------------------------------------------------- #
# the coverage contract -- a missing channel is not a pass
# --------------------------------------------------------------------------- #

def test_no_glstat_at_all_reports_every_check_as_unread(tmp_path):
    lsda = Lsda(str(tmp_path / "binout0000"), "w")
    lsda.cd("/secforc/metadata", 1)
    lsda.write("ids", Lsda.I4, [1])
    lsda.close()
    report = SolverHealth(Binout(str(tmp_path / "binout0000"))).run()
    assert report.ok            # nothing was flagged ...
    assert not report.complete  # ... because nothing was read
    assert any("glstat" in s.what for s in report.skipped)


@pytest.mark.parametrize("channel,expected", [
    ("hourglass_energy", "hourglass"),
    ("sliding_interface_energy", "sliding"),
    ("time_step", "time_step"),
    ("percent_increase", "percent_increase"),
])
def test_a_missing_channel_is_recorded_not_assumed_sound(tmp_path, channel, expected):
    glstat = healthy_glstat()
    del glstat[channel]
    report = run(tmp_path, glstat=glstat)
    assert report.ok
    assert not report.complete
    assert any(expected in s.what for s in report.skipped), report.coverage()


def test_missing_matsum_is_a_skip_not_a_clean_bill_for_every_part(tmp_path):
    report = run(tmp_path, glstat=healthy_glstat())
    assert not report.complete
    assert any("matsum" in s.what for s in report.skipped)
    assert "DATABASE_MATSUM" in " ".join(s.why for s in report.skipped)


def test_zero_internal_energy_is_a_skip_not_a_division(tmp_path):
    glstat = healthy_glstat()
    glstat["internal_energy"] = np.zeros(11)
    report = run(tmp_path, glstat=glstat)
    assert not report.complete
    assert any("internal_energy" in s.what for s in report.skipped)
    assert "hourglass_fraction" not in report.metrics


# --------------------------------------------------------------------------- #
# the individual findings
# --------------------------------------------------------------------------- #

def test_energy_ratio_drift_is_flagged(tmp_path):
    glstat = healthy_glstat()
    glstat["energy_ratio"] = np.linspace(1.0, 1.25, 11)
    report = run(tmp_path, glstat=glstat)
    assert not report.ok
    issue = report.by_kind("energy_balance")[0]
    assert issue.value == pytest.approx(1.25)
    assert issue.time == pytest.approx(10.0)
    assert report.metrics["energy_ratio_final"] == pytest.approx(1.25)


def test_energy_ratio_is_derived_when_absent_and_the_derivation_is_declared(tmp_path):
    glstat = healthy_glstat()
    del glstat["energy_ratio"]
    report = run(tmp_path, glstat=glstat)
    assert "energy_ratio_final" in report.metrics
    assert not report.complete
    assert any("derived" in s.why for s in report.skipped)


def test_hourglass_above_the_limit_is_flagged(tmp_path):
    glstat = healthy_glstat()
    glstat["hourglass_energy"] = 0.12 * glstat["internal_energy"]
    report = run(tmp_path, glstat=glstat)
    issue = report.by_kind("hourglass")[0]
    assert issue.value == pytest.approx(0.12)
    assert issue.limit == pytest.approx(0.10)


def test_negative_sliding_energy_is_its_own_finding(tmp_path):
    """A contact giving energy back is wrong in a way a large one is not."""
    glstat = healthy_glstat()
    glstat["sliding_interface_energy"] = -0.3 * glstat["internal_energy"]
    report = run(tmp_path, glstat=glstat)
    assert report.by_kind("negative_sliding")
    assert report.by_kind("sliding_energy")
    assert report.metrics["sliding_energy_min"] < 0.0


def test_mass_scaling_above_the_limit_is_flagged(tmp_path):
    glstat = healthy_glstat()
    glstat["percent_increase"] = np.linspace(0.0, 9.0, 11)
    report = run(tmp_path, glstat=glstat)
    issue = report.by_kind("added_mass")[0]
    assert issue.value == pytest.approx(9.0)


def test_timestep_collapse_names_the_controlling_element(tmp_path):
    glstat = healthy_glstat()
    dt = np.full(11, 1e-3)
    dt[7] = 1e-4
    glstat["time_step"] = dt
    glstat["element_id"] = np.full(11, 90210.0)
    report = run(tmp_path, glstat=glstat)
    issue = report.by_kind("timestep_collapse")[0]
    assert issue.value == pytest.approx(0.1)
    assert "90210" in issue.detail
    assert report.metrics["timestep_min"] == pytest.approx(1e-4)


def test_eroded_energy_above_the_limit_is_flagged(tmp_path):
    glstat = healthy_glstat()
    glstat["eroded_internal_energy"] = 0.09 * glstat["internal_energy"]
    report = run(tmp_path, glstat=glstat)
    assert report.by_kind("erosion")
    assert report.metrics["eroded_fraction"] == pytest.approx(0.09)


def test_limits_are_the_callers_to_set(tmp_path):
    glstat = healthy_glstat()
    glstat["hourglass_energy"] = 0.03 * glstat["internal_energy"]
    binout = write_binout(tmp_path / "binout0000", glstat=glstat)
    assert SolverHealth(binout).run().ok                       # 3% under the 5% default
    strict = SolverHealth(binout, HealthLimits(hourglass_fraction=0.01)).run()
    assert strict.by_kind("hourglass")


# --------------------------------------------------------------------------- #
# per part
# --------------------------------------------------------------------------- #

def test_one_bad_part_is_found_though_the_global_number_is_clean(tmp_path):
    """The whole reason for reading matsum at all."""
    n = 11
    ramp = np.linspace(0.0, 1.0, n)
    internal = np.column_stack([100.0 * ramp, 50.0 * ramp])
    hourglass = np.column_stack([0.5 * ramp, 20.0 * ramp])   # part 2 is 40% of its own
    glstat = healthy_glstat(n)
    glstat["internal_energy"] = internal.sum(axis=1)
    glstat["hourglass_energy"] = hourglass.sum(axis=1)
    report = SolverHealth(
        write_binout(tmp_path / "binout0000", glstat=glstat,
                     matsum={"internal_energy": internal,
                             "hourglass_energy": hourglass},
                     matsum_ids=[101, 202]),
        HealthLimits(hourglass_fraction=1.0),   # global check deliberately blind
    ).run()
    flagged = report.by_kind("part_hourglass")
    assert [i.part for i in flagged] == [202]
    assert flagged[0].value == pytest.approx(0.4)


def test_a_low_energy_part_is_judged_against_the_model_not_dropped(tmp_path):
    """It would otherwise divide two small numbers -- or vanish silently."""
    n = 11
    ramp = np.linspace(0.0, 1.0, n)
    # Part 2 barely deforms, but hourglasses a fifth of the model's energy.
    internal = np.column_stack([1000.0 * ramp, 0.5 * ramp])
    hourglass = np.column_stack([1.0 * ramp, 200.0 * ramp])
    glstat = healthy_glstat(n)
    glstat["internal_energy"] = internal.sum(axis=1)
    # The global hourglass number stays clean on its own: glstat carries 1% of
    # internal energy, so nothing here is blinded to make the point.
    report = SolverHealth(
        write_binout(tmp_path / "binout0000", glstat=glstat,
                     matsum={"internal_energy": internal,
                             "hourglass_energy": hourglass},
                     matsum_ids=[101, 202])).run()
    assert not report.by_kind("hourglass")
    flagged = report.by_kind("part_hourglass")
    assert [i.part for i in flagged] == [202]
    assert "carries almost none" in flagged[0].detail
    assert report.metrics["parts_above_energy_floor"] == 1.0
    # Judged, not skipped: an HBM would otherwise put hundreds of parts here.
    assert not any("part" in s.what for s in report.skipped)


# --------------------------------------------------------------------------- #
# the report object
# --------------------------------------------------------------------------- #

def test_report_grouping_and_ordering(tmp_path):
    glstat = healthy_glstat()
    glstat["hourglass_energy"] = 0.30 * glstat["internal_energy"]
    glstat["percent_increase"] = np.linspace(0.0, 20.0, 11)
    report = run(tmp_path, glstat=glstat)
    # The ramp says two things about the mass, not one: 20% is over the total
    # limit, and all 20 points of it went in during the run.
    assert report.counts() == {"hourglass": 1, "added_mass": 1,
                               "added_mass_growth": 1}
    assert report.worst("hourglass")[0].value == pytest.approx(0.30)
    assert report.by_kind("nothing_like_this") == []
    text = report.summary()
    assert "3 issue(s)" in text and "measured:" in text
    assert "hourglass" in str(report.by_kind("hourglass")[0])


# --------------------------------------------------------------------------- #
# mass scaling over time -- the signal a constant timestep hides
# --------------------------------------------------------------------------- #

def test_the_mass_increase_history_is_carried(tmp_path):
    """A single percentage cannot say when the mass went in."""
    glstat = healthy_glstat()
    glstat["percent_increase"] = np.linspace(0.0, 2.0, 11)
    report = run(tmp_path, glstat=glstat)
    time, percent = report.added_mass_history
    assert time.size == percent.size == 11
    assert percent[-1] == pytest.approx(2.0)


def test_mass_added_at_initialisation_is_not_mass_added_during_the_run(tmp_path):
    """Same total, different fault -- which is the whole point of splitting it."""
    upfront = healthy_glstat()
    upfront["percent_increase"] = np.full(11, 3.0)     # all of it before t0
    creeping = healthy_glstat()
    creeping["percent_increase"] = np.linspace(0.0, 3.0, 11)

    a = run(tmp_path, "binout0000", glstat=upfront)
    b = run(tmp_path, "binout0001", glstat=creeping)
    assert a.metrics["added_mass_percent"] == b.metrics["added_mass_percent"]
    assert a.metrics["added_mass_percent_growth"] == pytest.approx(0.0)
    assert b.metrics["added_mass_percent_growth"] == pytest.approx(3.0)
    assert a.by_kind("added_mass_growth") == []
    assert b.by_kind("added_mass_growth")


def test_the_growth_finding_says_when_the_mass_went_in(tmp_path):
    """The midpoint of the growth, not the last state, which is always the end."""
    glstat = healthy_glstat()
    percent = np.zeros(11)
    percent[6:] = 2.0                       # it all arrives at t = 6
    glstat["percent_increase"] = percent
    report = run(tmp_path, glstat=glstat)
    issue = report.by_kind("added_mass_growth")[0]
    assert issue.value == pytest.approx(2.0)
    assert issue.time == pytest.approx(6.0)
    assert "during* the run" in issue.detail


def test_a_constant_timestep_says_nothing_but_the_mass_still_does(tmp_path):
    """The case the report exists for: dt held flat by the mass scaling."""
    glstat = healthy_glstat()
    glstat["time_step"] = np.full(11, 1e-3)           # constant by construction
    glstat["percent_increase"] = np.linspace(0.0, 4.0, 11)
    report = run(tmp_path, glstat=glstat)
    assert report.by_kind("timestep_collapse") == []
    assert report.metrics["timestep_ratio"] == pytest.approx(1.0)
    assert report.by_kind("added_mass_growth")


def test_the_growth_limit_is_the_callers(tmp_path):
    glstat = healthy_glstat()
    glstat["percent_increase"] = np.linspace(0.0, 0.5, 11)
    binout = write_binout(tmp_path / "binout0000", glstat=glstat)
    assert SolverHealth(binout).run().by_kind("added_mass_growth") == []
    strict = SolverHealth(binout, HealthLimits(added_mass_growth_percent=0.1)).run()
    assert strict.by_kind("added_mass_growth")


def test_no_mass_channel_leaves_no_history_and_a_skip(tmp_path):
    glstat = healthy_glstat()
    del glstat["percent_increase"]
    report = run(tmp_path, glstat=glstat)
    assert report.added_mass_history is None
    assert "added_mass_percent_growth" not in report.metrics
    assert any("percent_increase" in s.what for s in report.skipped)


def _ragged_binout(path, glstat, channel: str, states: int):
    """A binout where *channel* stops after *states* states, as a run that died
    mid-write or a pair of concatenated restarts leaves it."""
    lsda = Lsda(str(path), "w")
    n = len(glstat["time"])
    lsda.cd("/glstat/metadata", 1)
    lsda.write("ids", Lsda.I4, [1])
    for state in range(n):
        lsda.cd(f"/glstat/d{state + 1:06d}", 1)
        for name, values in glstat.items():
            if name == channel and state >= states:
                continue
            lsda.write(name, Lsda.R8, [float(np.asarray(values)[state])])
    lsda.close()
    return Binout(str(path))


def test_a_channel_that_stops_early_does_not_take_the_check_down(tmp_path):
    # Deriving the ratio meant adding external work to a total it no longer
    # lines up with, which raised a broadcast ValueError out of run() -- the one
    # thing a check whose job is to report what it could not read must not do.
    glstat = healthy_glstat()
    del glstat["energy_ratio"]                     # force the derived path
    binout = _ragged_binout(tmp_path / "binout0000", glstat, "external_work", 5)
    report = SolverHealth(binout).run()            # must not raise
    # Derived without the ragged term, exactly as an absent one is: the total is
    # kinetic + internal + hourglass + sliding over a base of its own first
    # state, so a healthy run lands at 1.03 rather than the channel's own 1.0.
    assert report.metrics["energy_ratio_worst"] == pytest.approx(1.03)
    assert report.by_kind("energy_balance") == []       # 3 % is inside the limit
    assert any("energy_ratio" in s.what for s in report.skipped)


def test_a_required_energy_that_stops_early_leaves_the_ratio_underived(tmp_path):
    # Same hazard on a channel the derivation cannot do without: the answer is
    # that there is no ratio, said out loud, rather than an exception.
    glstat = healthy_glstat()
    del glstat["energy_ratio"]
    binout = _ragged_binout(tmp_path / "binout0000", glstat, "kinetic_energy", 5)
    report = SolverHealth(binout).run()
    assert "energy_ratio_worst" not in report.metrics
    assert any(s.what == "energy balance" for s in report.skipped)


# --------------------------------------------------------------------------- #
# the evaluation window
# --------------------------------------------------------------------------- #

def two_phase_glstat(n=21):
    """A settling pass, then a crash ten times its size.

    The settling pass hourglasses 12 % of *its own* internal energy, which is
    2 % of the crash's -- so the whole-run check passes and the windowed one
    does not. That is the whole argument for the window in one fixture.
    """
    t = np.linspace(0.0, 20.0, n)
    settling = t <= 10.0
    internal = np.where(settling, 10.0, 100.0)
    return {
        "time": t,
        "internal_energy": internal,
        "kinetic_energy": 100.0 - internal,
        "hourglass_energy": np.where(settling, 1.2, 2.0),
        "sliding_interface_energy": np.zeros(n),
        "external_work": np.zeros(n),
        "energy_ratio": np.ones(n),
        "time_step": np.full(n, 1e-3),
        "percent_increase": np.zeros(n),
        "added_mass": np.zeros(n),
        "eroded_internal_energy": np.zeros(n),
        "eroded_kinetic_energy": np.zeros(n),
        "element_id": np.full(n, 4711.0),
    }


def test_the_window_defaults_to_the_whole_run(tmp_path):
    report = run(tmp_path, glstat=two_phase_glstat())
    assert report.window is None
    assert report.window_states == 0
    assert report.metrics["peak_internal_energy"] == pytest.approx(100.0)
    assert "energy over" not in report.summary()


def test_a_phase_is_judged_against_its_own_energy(tmp_path):
    """The finding the whole-run normaliser hides."""
    binout = write_binout(tmp_path / "binout0000", glstat=two_phase_glstat())
    health = SolverHealth(binout)

    assert health.run().by_kind("hourglass") == []     # 2 % of the crash's peak
    settling = health.run(window=(0.0, 10.0))
    assert settling.metrics["peak_internal_energy"] == pytest.approx(10.0)
    assert settling.metrics["hourglass_fraction"] == pytest.approx(0.12)
    assert len(settling.by_kind("hourglass")) == 1
    # The window added no skip of its own; the one there is, is the absent
    # matsum this fixture never wrote.
    assert [s.what for s in settling.skipped] == ["matsum"]


def test_the_report_says_which_states_it_judged(tmp_path):
    report = SolverHealth(write_binout(tmp_path / "binout0000",
                                       glstat=two_phase_glstat()),
                          window=(4.5, 10.0)).run()
    # The interval covered, not the one asked for: the run has no state at 4.5.
    assert report.window == pytest.approx((5.0, 10.0))
    assert report.window_states == 6
    assert report.n_states == 21                       # the run is still the run
    assert "energy over t=5..10 (6 state(s))" in report.summary()


def test_an_open_end_runs_to_the_end_of_the_run(tmp_path):
    binout = write_binout(tmp_path / "binout0000", glstat=two_phase_glstat())
    late = SolverHealth(binout, window=(10.0, None)).run()
    early = SolverHealth(binout, window=(None, 10.0)).run()
    assert late.window == pytest.approx((10.0, 20.0))
    assert early.window == pytest.approx((0.0, 10.0))
    assert late.metrics["peak_internal_energy"] == pytest.approx(100.0)
    assert early.metrics["peak_internal_energy"] == pytest.approx(10.0)


def test_mass_and_timestep_are_not_windowed(tmp_path):
    """They are statements about the run, and a window would silently retell
    them as statements about a part of it."""
    glstat = two_phase_glstat()
    glstat["percent_increase"] = np.linspace(0.0, 8.0, len(glstat["time"]))
    glstat["time_step"] = np.linspace(1e-3, 1e-4, len(glstat["time"]))
    report = SolverHealth(write_binout(tmp_path / "binout0000", glstat=glstat),
                          window=(0.0, 2.0)).run()
    assert report.metrics["added_mass_percent_final"] == pytest.approx(8.0)
    assert report.metrics["timestep_min"] == pytest.approx(1e-4)
    assert report.by_kind("added_mass") and report.by_kind("timestep_collapse")


def test_the_window_reaches_the_per_part_check_on_matsum_s_own_time(tmp_path):
    """matsum carries its own DT, so the window is applied by time, not index."""
    n = 21
    # One part that hourglasses hard only in the first half of the run, written
    # at half glstat's output interval -- 11 matsum states against 21 glstat.
    matsum_internal = np.full((11, 1), 10.0)
    matsum_hourglass = np.where(np.arange(11)[:, None] <= 5, 5.0, 0.0)
    binout = write_binout(tmp_path / "binout0000", glstat=two_phase_glstat(n),
                          matsum={"internal_energy": matsum_internal,
                                  "hourglass_energy": matsum_hourglass},
                          matsum_ids=[7])
    # matsum's own time is 0..10 in whole steps (see write_binout), so a window
    # of 6..10 holds its last five states -- the ones with no hourglass in them.
    quiet = SolverHealth(binout, window=(6.0, 10.0)).run()
    assert quiet.by_kind("part_hourglass") == []
    loud = SolverHealth(binout, window=(0.0, 5.0)).run()
    assert [i.part for i in loud.by_kind("part_hourglass")] == [7]


def test_a_window_holding_no_state_is_skipped_not_passed(tmp_path):
    """The coverage contract: what was not looked at never reads as sound."""
    report = SolverHealth(write_binout(tmp_path / "binout0000",
                                       glstat=two_phase_glstat()),
                          window=(100.0, 200.0)).run()
    assert not report.complete
    assert "peak_internal_energy" not in report.metrics
    assert "hourglass_fraction" not in report.metrics
    assert "no state falls in the evaluation window" in report.coverage()


def test_a_channel_that_stops_early_cannot_be_windowed_and_says_so(tmp_path):
    """A window is placed by state, so a channel that is short of the time
    vector is one this run did not judge -- not one it judged whole."""
    glstat = two_phase_glstat()
    binout = _ragged_binout(tmp_path / "binout0000", glstat,
                            "hourglass_energy", 5)
    report = SolverHealth(binout, window=(0.0, 10.0)).run()
    assert "hourglass_fraction" not in report.metrics
    assert any(s.what == "glstat/hourglass_energy" and "window" in s.why
               for s in report.skipped)
    # Without a window it is still judged over everything it carries.
    assert "hourglass_fraction" in SolverHealth(binout).run().metrics


def test_a_window_that_is_not_an_interval_is_an_error(tmp_path):
    binout = write_binout(tmp_path / "binout0000", glstat=two_phase_glstat())
    with pytest.raises(ValueError, match="t_start must come before"):
        SolverHealth(binout, window=(10.0, 1.0))
    with pytest.raises(ValueError, match=r"\(t_start, t_end\)"):
        SolverHealth(binout, window=5.0)
    with pytest.raises(ValueError, match="t_start must come before"):
        SolverHealth(binout).run(window=(3.0, 3.0))


def test_run_takes_a_window_of_its_own_so_one_run_can_be_read_in_phases(tmp_path):
    health = SolverHealth(write_binout(tmp_path / "binout0000",
                                       glstat=two_phase_glstat()),
                          window=(0.0, 10.0))
    assert health.run().window == pytest.approx((0.0, 10.0))
    assert health.run(window=(10.0, 20.0)).window == pytest.approx((10.0, 20.0))
    assert health.run(window=None).window is None      # the whole run, explicitly
    assert health.run().window == pytest.approx((0.0, 10.0))   # and unchanged


def test_the_curves_are_the_whole_run_even_where_the_checks_were_not(tmp_path):
    """What says whether the window was the right one is what lies outside it."""
    report = SolverHealth(write_binout(tmp_path / "binout0000",
                                       glstat=two_phase_glstat()),
                          window=(0.0, 10.0)).run()
    time, values = report.curve("internal_energy")
    assert time.size == 21
    assert values.max() == pytest.approx(100.0)


# --------------------------------------------------------------------------- #
# the curves behind the per-part verdict
# --------------------------------------------------------------------------- #

def part_binout(tmp_path, n=11, parts=12, hourglass=None, name="binout0000",
                ids=None, **kwargs):
    """A run whose parts carry rising internal energy, part *i* more than *i-1*.

    *hourglass* is the per-part hourglass history; zeros by default, so a test
    puts a problem exactly where it wants one.
    """
    internal = np.outer(np.linspace(0, 50, n), np.linspace(1.0, float(parts), parts))
    if hourglass is None:
        hourglass = np.zeros((n, parts))
    return write_binout(tmp_path / name, glstat=healthy_glstat(n),
                        matsum={"internal_energy": internal,
                                "hourglass_energy": hourglass},
                        matsum_ids=list(ids or range(100, 100 + parts)),
                        **kwargs)


def test_the_per_part_check_keeps_the_curves_it_judged(tmp_path):
    """The one check read from matsum used to reach a verdict and leave no
    history behind it -- the part the report names being the part you could
    not see."""
    hourglass = np.zeros((11, 12))
    hourglass[:, 3] = np.linspace(0.0, 30.0, 11)
    report = SolverHealth(part_binout(tmp_path, hourglass=hourglass)).run()
    curves = report.part_curves
    assert curves is not None
    assert curves.time.size == 11
    assert curves.internal.shape == (11, curves.n_drawn)
    assert curves.hourglass.shape == curves.internal.shape
    # The part the verdict named is the first one drawn.
    assert int(curves.ids[0]) == 103 and bool(curves.flagged[0])
    # And its history is the one the check measured, not a second reading.
    np.testing.assert_allclose(curves.part(0)["hourglass"], hourglass[:, 3])


def test_a_thousand_part_model_does_not_carry_a_thousand_curves(tmp_path):
    """The budget, and the count that keeps the set from reading as the model."""
    report = SolverHealth(part_binout(tmp_path, parts=40)).run()
    curves = report.part_curves
    assert curves.n_drawn == 8                      # PART_CURVES
    assert curves.n_parts == 40 and curves.n_hidden == 32
    # The largest by internal energy, which is how the fixture orders them.
    assert list(curves.ids) == list(range(139, 131, -1))


def test_the_flagged_parts_come_first_and_survive_the_budget(tmp_path):
    """Past the budget it is the *worst* flagged parts that are kept, not the
    first by id -- and never the merely large ones."""
    n, parts = 11, 12
    hourglass = np.zeros((n, parts))
    internal = np.linspace(1.0, float(parts), parts)
    # Ten parts over the limit, worst at the low ids: their fraction of their
    # own internal energy falls as the parts get larger.
    for part in range(10):
        hourglass[:, part] = np.linspace(0.0, 50.0 * internal[part], n)
    report = SolverHealth(part_binout(tmp_path, hourglass=hourglass)).run()
    curves = report.part_curves

    assert len(report.by_kind("part_hourglass")) == 10
    assert curves.n_drawn == 8
    assert all(curves.flagged), "a large clean part displaced a flagged one"
    # Worst first: every part here is at the same multiple of its own limit,
    # so what pins the order is that no unflagged part got in.
    assert set(curves.ids) <= set(range(100, 110))


def test_the_curves_carry_the_line_the_verdict_drew(tmp_path):
    """A part below the energy floor is judged against the *model*, so the
    limit on its panel is not the limit on its neighbour's."""
    n, parts = 11, 12
    # glstat's peak internal energy is 100 (see `healthy_glstat`), so the energy
    # floor is 1 % of that and part 101, at half of it, falls under.
    internal = np.zeros((n, parts))
    internal[:, 0] = np.linspace(0.0, 1000.0, n)          # well above the floor
    internal[:, 1] = np.linspace(0.0, 0.5, n)             # under it
    hourglass = np.zeros((n, parts))
    hourglass[:, 1] = np.linspace(0.0, 30.0, n)           # flagged on the model
    binout = write_binout(tmp_path / "binout0000", glstat=healthy_glstat(n),
                          matsum={"internal_energy": internal,
                                  "hourglass_energy": hourglass},
                          matsum_ids=list(range(100, 100 + parts)))
    report = SolverHealth(binout).run()
    curves = report.part_curves
    by_id = {int(curves.ids[i]): curves.part(i) for i in range(curves.n_drawn)}

    floor_part = by_id[101]
    assert not floor_part["by_own"] and floor_part["flagged"]
    # 10 % of the *model's* peak internal energy, not of this part's own half.
    assert floor_part["limit"] == pytest.approx(0.10 * 100.0)
    big = by_id[100]
    assert big["by_own"]
    # 10 % of its own, which is a different line on a different panel.
    assert big["limit"] == pytest.approx(0.10 * 1000.0)


def test_the_part_curves_are_windowed_with_the_check(tmp_path):
    """What is drawn is what was measured."""
    hourglass = np.zeros((11, 12))
    hourglass[:, 3] = np.linspace(0.0, 30.0, 11)
    report = SolverHealth(part_binout(tmp_path, hourglass=hourglass),
                          window=(2.0, 6.0)).run()
    curves = report.part_curves
    assert list(curves.time) == [2.0, 3.0, 4.0, 5.0, 6.0]
    assert curves.internal.shape[0] == 5
    np.testing.assert_allclose(curves.part(0)["hourglass"], hourglass[2:7, 3])


def test_asking_for_no_part_curves_keeps_none(tmp_path):
    """The verdict is unchanged; only the evidence is left in the file."""
    hourglass = np.zeros((11, 12))
    hourglass[:, 3] = np.linspace(0.0, 30.0, 11)
    binout = part_binout(tmp_path, hourglass=hourglass)
    with_curves = SolverHealth(binout).run()
    without = SolverHealth(binout, part_curves=0).run()
    assert without.part_curves is None
    assert with_curves.part_curves is not None
    assert [str(i) for i in without.issues] == [str(i) for i in with_curves.issues]


def test_no_matsum_time_means_no_part_curves_and_no_finding(tmp_path):
    """A history that cannot be placed in time is not one anything can draw --
    and no more a finding than an absent channel is."""
    lsda = Lsda(str(tmp_path / "binout0000"), "w")
    glstat = healthy_glstat()
    lsda.cd("/glstat/metadata", 1)
    lsda.write("ids", Lsda.I4, [1])
    for state in range(len(glstat["time"])):
        lsda.cd(f"/glstat/d{state + 1:06d}", 1)
        for name, values in glstat.items():
            lsda.write(name, Lsda.R8, [float(np.asarray(values)[state])])
    lsda.cd("/matsum/metadata", 1)
    lsda.write("ids", Lsda.I4, [7])
    for state in range(11):                     # no time channel written
        lsda.cd(f"/matsum/d{state + 1:06d}", 1)
        lsda.write("internal_energy", Lsda.R8, [50.0])
        lsda.write("hourglass_energy", Lsda.R8, [30.0])
    lsda.close()

    report = SolverHealth(Binout(str(tmp_path / "binout0000"))).run()
    assert report.part_curves is None
    assert [i.part for i in report.by_kind("part_hourglass")] == [7]
    assert not any("time" in s.what for s in report.skipped)




# --------------------------------------------------------------------------- #
# the run's message files
# --------------------------------------------------------------------------- #

def _messages(tmp_path, text):
    from HBMToolbox.Results.messages import read_messages

    directory = tmp_path / "run"
    directory.mkdir(exist_ok=True)
    (directory / "messag").write_text(text)
    return read_messages(directory)


def test_messages_turn_the_uncovered_failures_into_findings(tmp_path):
    msgs = _messages(tmp_path,
                     "     negative volume in solid element # 474 cycle 5857 time 1.9296E-01\n"
                     " E r r o r   t e r m i n a t i o n   12/08/26 10:00:02\n")
    binout = write_binout(tmp_path / "binout0000", glstat=healthy_glstat())
    report = SolverHealth(binout, messages=msgs).run()
    assert report.counts() == {"error_termination": 1, "negative_volume": 1}
    assert report.by_kind("negative_volume")[0].time == pytest.approx(0.19296)
    assert report.messages is msgs
    assert "not covered by a binout" not in report.summary()
    assert "messages: error termination" in report.summary()


def test_a_normal_ending_adds_nothing(tmp_path):
    msgs = _messages(tmp_path, " N o r m a l    t e r m i n a t i o n   12/08/26 10:00:01\n")
    binout = write_binout(tmp_path / "binout0000", glstat=healthy_glstat())
    report = SolverHealth(binout, messages=msgs).run()
    assert report.ok
    assert all(s.what != "messages" for s in report.skipped)   # matsum's skip stays


def test_messages_asked_for_but_absent_are_a_skip(tmp_path):
    from HBMToolbox.Results.messages import RunMessages

    binout = write_binout(tmp_path / "binout0000", glstat=healthy_glstat())
    report = SolverHealth(binout, messages=RunMessages()).run()
    assert report.ok
    assert "no d3hsp, messag or mes* file" in report.coverage()


def test_messages_without_files_still_name_what_is_not_covered(tmp_path):
    from HBMToolbox.Results.messages import RunMessages

    binout = write_binout(tmp_path / "binout0000", glstat=healthy_glstat())
    assert "not covered by a binout" in SolverHealth(binout, messages=RunMessages()).run().summary()


def test_out_of_range_forces_are_a_finding(tmp_path):
    msgs = _messages(tmp_path, " *** termination due to out-of-range forces\n   11   12\n\n"
                               " E r r o r   t e r m i n a t i o n   12/08/26 10:00:02\n")
    binout = write_binout(tmp_path / "binout0000", glstat=healthy_glstat())
    report = SolverHealth(binout, messages=msgs).run()
    (issue,) = report.by_kind("out_of_range")
    assert issue.value == 2.0
