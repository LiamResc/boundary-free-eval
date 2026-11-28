"""Checks on the G7 experiment's pieces: the GLR detector, the change-size knob, and the experiment's plumbing (tuning
picks the best candidate, runs are saved and picked up again, the summary statistics)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from boundary_free.arm_experiment import (VERSIONS, Comparison, Results, Run, candidates, controller_maker,
                                          run_experiment, snr, training_runs, tune)
from boundary_free.arm_stream import arm_schedule
from boundary_free.arm_world import ArmWorld
from boundary_free.detection import Cusum, Glr

# ---- GLR ---------------------------------------------------------------------------------------------


def test_glr_worked_example():
    """The example given to Liam: no alarm after 0.3, 1.8, 1.5, 2.1 (best start 3 back, z^2/2 = 4.86); the next
    error, 1.9, raises one (best start 4 back: sum 7.3, z = 3.65, z^2/2 = 6.66)."""
    glr = Glr()
    assert not any(glr.check(e) for e in (0.3, 1.8, 1.5, 2.1))
    assert glr.statistic == pytest.approx(5.4**2 / 6) and glr.since == 3
    assert glr.check(1.9)
    assert glr.statistic == pytest.approx(7.3**2 / 8) and glr.since == 4
    assert len(glr.errors) == 0   # restarted


def test_glr_false_alarms_match_cusum():
    """On pure noise, GLR at its default threshold raises false alarms about as often as the CUSUM (about 21 per
    10 000 readings each), which is what makes their detection delays comparable."""
    errors = np.random.default_rng(0).normal(size=50_000)
    glr, cusum = Glr(), Cusum()
    glr_alarms = sum(glr.check(e) for e in errors) / 5
    cusum_alarms = sum(cusum.check(e) for e in errors) / 5
    assert 5 < glr_alarms < 40 and 5 < cusum_alarms < 40
    assert 0.6 < glr_alarms / cusum_alarms < 1.6


@pytest.mark.parametrize("shift", [3.0, -3.0])
def test_glr_catches_a_clear_shift_within_a_few_readings(shift):
    rng = np.random.default_rng(1)
    delays = []
    for _ in range(100):
        glr = Glr()
        for e in rng.normal(size=30):   # some ordinary readings first
            glr.check(e)
        glr.errors.clear()             # (a false alarm in the warm-up would muddle the count)
        delays.append(next(k for k in range(1, 50) if glr.check(rng.normal() + shift)))
    assert np.mean(delays) < 3.5


def test_glr_looks_back_only_over_its_window():
    glr = Glr(window=100)
    for e in np.random.default_rng(2).normal(size=500) * 0.1:
        glr.check(e)
    assert len(glr.errors) == 100


# ---- The change-size knob -------------------------------------------------------------------------------


def test_change_size_scales_every_change_from_0_3():
    full, half, none = (arm_schedule(seed=3, change_size=s) for s in (1.0, 0.5, 0.0))
    assert full == arm_schedule(seed=3)                                   # 1.0 is the schedule as it was
    times = (10, 50, 69, 78, 90, 130)
    assert [half.friction(t) for t in times] == pytest.approx([0.3, 0.375, 0.4, 0.425, 0.375, 0.325])
    assert all(none.friction(t) == 0.3 for t in times)
    assert half.change_moments() == full.change_moments() and half.targets == full.targets


def test_snr_of_the_first_jump():
    assert snr(0.01, 1.0) == pytest.approx(0.15 / (np.sqrt(2) * 0.01 / (9.81 * 0.05)), rel=1e-3)   # about 5.2
    assert snr(0.01, 0.5) == pytest.approx(snr(0.01, 1.0) / 2)


# ---- The experiment's plumbing -------------------------------------------------------------------------


def test_candidates_and_controllers():
    assert len(candidates("told")) == len(candidates("forgetting only")) == 4
    assert len(candidates("CUSUM")) == len(candidates("GLR")) == 12
    world = ArmWorld()
    cusum = controller_maker("CUSUM", 0.9, 2.5)(world, None)
    glr = controller_maker("GLR", 0.95, 9.0)(world, None)
    told = controller_maker("told", 0.8, None)(world, None)
    assert isinstance(cusum.detector, Cusum) and cusum.detector.threshold == 2.5
    assert isinstance(glr.detector, Glr) and glr.detector.threshold == 9.0
    assert told.trigger == "told" and told.detector is None and told.estimator.forgetting == 0.8
    assert controller_maker("static", None, None)(world, None).friction_belief == 0.3


def fake_measure(run):
    """A stand-in for measure() that takes no time: regret is smallest at forgetting 0.9 and, for the detectors, at the
    middle threshold, and told's is lowest."""
    middle = {"CUSUM": 5.0, "GLR": 6.0}.get(run.version)
    regret = 0.0 if run.version == "static" else abs(run.forgetting - 0.9) + (abs(run.threshold - middle) if middle else 0)
    regret += {"told": 0.01, "static": 0.1}.get(run.version, 0.02) + 0.001 * run.change_size + 1e-5 * run.seed
    return run, [0.0, 2.0], [regret, regret]


def test_runs_are_saved_and_picked_up_again(tmp_path):
    runs = training_runs(noises=(0.01,), sizes=(0.5,), seeds=(100,))
    path = tmp_path / "runs.jsonl"
    with ThreadPoolExecutor(2) as pool:
        Results(path).run_missing(runs, pool, work=fake_measure)
        reloaded = Results(path)
        assert all(run in reloaded for run in runs) and len(path.read_text().splitlines()) == len(runs)
        assert reloaded.rate(runs[0]) == fake_measure(runs[0])[2][0]
        calls = []
        reloaded.run_missing(runs, pool, work=lambda run: calls.append(run) or fake_measure(run))
    assert calls == []   # nothing run twice


def test_tuning_picks_each_versions_best_and_the_cells_compare_against_told(tmp_path):
    with ThreadPoolExecutor(4) as pool:
        results = Results(tmp_path / "runs.jsonl")
        results.run_missing(training_runs((0.01,), (0.5, 1.0), (100, 101)), pool, work=fake_measure)
        assert tune(results, 0.01, "CUSUM", (0.5, 1.0), (100, 101)) == (0.9, 5.0)
        assert tune(results, 0.01, "forgetting only", (0.5, 1.0), (100, 101)) == (0.9, None)
        tuned, cells = run_experiment(results, pool, noises=(0.01,), sizes=(0.5, 1.0), training=(100, 101),
                                      test=(300, 301, 302), work=fake_measure)
    assert tuned[(0.01, "GLR")] == (0.9, 6.0) and set(cells) == {(0.01, 0.5), (0.01, 1.0)}
    cell = cells[(0.01, 0.5)]
    assert set(cell.rates) == {"static", *VERSIONS} and len(cell.rates["told"]) == 3
    assert cell.against_told("CUSUM").mean == pytest.approx(0.01)
    assert cell.against_told("CUSUM").told_better == 1.0


def test_comparison_statistics():
    c = Comparison(np.array([0.3, -0.1, 0.2, 0.2, 1.0]))
    assert c.mean == pytest.approx(0.32) and c.median == 0.2 and c.told_better == 0.8 and c.worst == 1.0
    low, high = c.interval()
    assert low < c.mean < high
