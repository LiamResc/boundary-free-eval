"""The boundary-gap experiment on the arm: how much is it worth to be told *when* friction changes, and when is it
worth most?

Four adaptive versions share the shove rule, the estimator and one response to a change (become unsure); they differ
only in what triggers it: told (the benchmark's announcement), CUSUM or GLR (the agent's own change detector), or
nothing (forgetting only). The boundary gap is a self-detecting version's regret minus told's. It is measured for
every combination of speed noise and change size:
  1. Tune. Each version gets its own settings (forgetting factor, and the detectors' threshold): for each noise level,
     the candidate with the lowest mean regret on the training streams, over every change size (a designer knows the
     sensor's noise, but not how big future changes will be). The test streams play no part.
  2. Compare. Every version, with its tuned settings, runs on the same fresh test streams, and the versions are
     compared stream by stream (paired). Static runs too, as a reference.
  3. Summarise. For each combination: the mean difference with a 95% interval, the median, the share of streams on
     which told did better, and the worst stream.

Every finished run is saved at once (one line per run in a results file), so a long experiment can be stopped and
picked up again, and tables and figures can be redrawn without running anything.
"""
import json
from concurrent.futures import as_completed
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from boundary_free.arm_stream import ARM_FRICTION_CHANGES, ARM_FRICTION_START, arm_schedule, measure_arm_regret
from boundary_free.arm_world import ArmWorld
from boundary_free.controllers import WINDOW
from boundary_free.detection import Cusum, Glr
from boundary_free.shove_controllers import AdaptiveShover, reading_noise, static_shover

# ---- 1. The plan ------------------------------------------------------------------------

NOISES = (0.0, 0.005, 0.01, 0.02)           # speed noise, m/s
CHANGE_SIZES = (0.1, 0.25, 0.5, 1.0)        # how far each change moves friction from 0.3, as a share of the schedule's
POSITION_NOISE = 0.002                      # m, the same in every run
VERSIONS = ("told", "CUSUM", "GLR", "forgetting only")
# Memory of about 2 / 3 / 5 / 10 / 20 / 50 / 100 readings. The first full run (2026-11-28) had 0.8-0.98 and three
# thresholds each, and the tuning landed on the edges, so both lists were widened.
FORGETTINGS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)
THRESHOLDS = {"CUSUM": (1.5, 2.5, 5.0, 7.5), "GLR": (3.0, 6.0, 9.0, 12.0)}   # the detectors' thresholds (CUSUM's k stays 0.5)
TRAINING_STREAMS = tuple(range(100, 108))
TEST_STREAMS = tuple(range(300, 340))
CHECK_EVERY = 2.0   # seconds between regret checkpoints: sparser than the demos, as there are thousands of runs


def candidates(version):
    """Every (forgetting, threshold) a version can be tuned to; threshold is None for versions without a detector."""
    return [(f, h) for f in FORGETTINGS for h in THRESHOLDS.get(version, (None,))]


class Run(NamedTuple):
    """One run: a controller with its settings on one stream."""
    version: str            # one of VERSIONS, or "static"
    forgetting: float       # None for static
    threshold: float        # None for versions without a detector
    noise: float            # speed noise, m/s
    change_size: float
    seed: int               # which targets and which noise


# ---- 2. One run ----------------------------------------------------------------------------

def controller_maker(version, forgetting, threshold):
    """The make_controller(world, sensor) that measure_arm_regret needs, for one version and its settings."""
    def make(world, sensor):
        if version == "static":
            return static_shover(world, sensor=sensor)
        if version in ("told", "forgetting only"):
            return AdaptiveShover(world, trigger=version, forgetting=forgetting, sensor=sensor)
        detector = {"CUSUM": Cusum, "GLR": Glr}[version](threshold=threshold)
        return AdaptiveShover(world, trigger="self-detected", forgetting=forgetting, detector=detector, sensor=sensor)
    return make


def measure(run):
    """Regret against the oracle at each checkpoint (m) for one run. Returns (run, checkpoint times, regret)."""
    schedule = arm_schedule(run.seed, speed_noise=run.noise, position_noise=POSITION_NOISE,
                            change_size=run.change_size)
    record = measure_arm_regret(schedule, controller_maker(run.version, run.forgetting, run.threshold),
                                told=(run.version == "told"), check_every=CHECK_EVERY)
    return run, list(record.times), list(record.regret)


# ---- 3. Keeping the results ------------------------------------------------------------------

class Results:
    """Every finished run, in a file with one JSON line per run, so nothing is lost if the experiment stops."""

    def __init__(self, path):
        self.path = Path(path)
        self.regret = {}     # Run -> regret at each checkpoint (m)
        self.times = None    # the checkpoint times (s), the same for every run
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                entry = json.loads(line)
                self.regret[Run(*entry["run"])] = np.array(entry["regret"])
                self.times = np.array(entry["times"])

    def __contains__(self, run):
        return run in self.regret

    def rate(self, run):
        """The run's regret rate (m): its average regret over the checkpoints."""
        return float(self.regret[run].mean())

    def run_missing(self, runs, pool, work=measure, progress=None):
        """Run every run not already in the file, spread over `pool` (an executor), saving each as it finishes.
        progress(done, total), if given, is called after each. With pool=None nothing is run: it only checks that
        everything is already there (for redrawing from saved runs)."""
        todo = [run for run in dict.fromkeys(runs) if run not in self.regret]
        if pool is None:
            if todo:
                raise LookupError(f"{len(todo)} of {len(set(runs))} runs are not done yet")
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as file:
            futures = [pool.submit(work, run) for run in todo]
            for done, future in enumerate(as_completed(futures), 1):
                run, times, regret = future.result()
                file.write(json.dumps({"run": list(run), "times": times, "regret": regret}) + "\n")
                file.flush()
                self.regret[run], self.times = np.array(regret), np.array(times)
                if progress is not None:
                    progress(done, len(todo))


# ---- 4. Tuning, then comparing -----------------------------------------------------------------

def training_runs(noises=NOISES, sizes=CHANGE_SIZES, seeds=TRAINING_STREAMS):
    """Every candidate setting of every version, on every training stream."""
    return [Run(version, f, h, noise, size, seed) for noise in noises for version in VERSIONS
            for f, h in candidates(version) for size in sizes for seed in seeds]


def tune(results, noise, version, sizes=CHANGE_SIZES, seeds=TRAINING_STREAMS):
    """The version's candidate with the lowest mean regret rate on the training streams at this noise level,
    averaged over every change size."""
    def mean_rate(candidate):
        f, h = candidate
        return np.mean([results.rate(Run(version, f, h, noise, size, seed)) for size in sizes for seed in seeds])
    return min(candidates(version), key=mean_rate)


def test_runs(tuned, noises=NOISES, sizes=CHANGE_SIZES, seeds=TEST_STREAMS):
    """Static and every version, with its tuned (forgetting, threshold), on every test stream."""
    runs = []
    for noise in noises:
        for size in sizes:
            for seed in seeds:
                runs.append(Run("static", None, None, noise, size, seed))
                runs += [Run(version, *tuned[(noise, version)], noise, size, seed) for version in VERSIONS]
    return runs


def run_experiment(results, pool, noises=NOISES, sizes=CHANGE_SIZES, training=TRAINING_STREAMS, test=TEST_STREAMS,
                   progress=None, work=measure):
    """The whole experiment, running whatever is not already in `results`. Returns the tuned settings
    {(noise, version): (forgetting, threshold)} and the cells {(noise, change size): Cell}."""
    # 1. Tune on the training streams.
    results.run_missing(training_runs(noises, sizes, training), pool, work, progress)
    tuned = {(noise, version): tune(results, noise, version, sizes, training)
             for noise in noises for version in VERSIONS}

    # 2. Run everything with its tuned settings on the test streams.
    results.run_missing(test_runs(tuned, noises, sizes, test), pool, work, progress)

    # 3. Gather each combination of noise and change size.
    return tuned, {(noise, size): cell(results, tuned, noise, size, test) for noise in noises for size in sizes}


# ---- 5. Summarising -------------------------------------------------------------------------------

@dataclass(frozen=True)
class Comparison:
    """One version against told on the test streams: positive differences mean told did better."""
    differences: np.ndarray   # the version's regret rate minus told's, stream by stream (m)

    @property
    def mean(self):
        return float(self.differences.mean())

    @property
    def median(self):
        return float(np.median(self.differences))

    @property
    def told_better(self):
        """The share of streams on which told did better."""
        return float(np.mean(self.differences > 0))

    @property
    def worst(self):
        """The stream where the version did worst against told."""
        return float(self.differences.max())

    def interval(self, draws=5000, seed=0):
        """A 95% interval for the mean, by resampling the streams (the bootstrap)."""
        rng = np.random.default_rng(seed)
        means = [rng.choice(self.differences, len(self.differences)).mean() for _ in range(draws)]
        return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


@dataclass(frozen=True)
class Cell:
    """One noise level and change size, on the test streams."""
    noise: float
    change_size: float
    rates: dict          # "static" and each version -> its regret rate (m) on each test stream, in seed order
    over_time: dict      # the same keys -> regret at each checkpoint, averaged over the test streams (m)

    def against_told(self, version):
        return Comparison(self.rates[version] - self.rates["told"])

    @property
    def snr(self):
        return snr(self.noise, self.change_size)


def cell(results, tuned, noise, size, seeds=TEST_STREAMS):
    def run(version, seed):
        settings = (None, None) if version == "static" else tuned[(noise, version)]
        return Run(version, *settings, noise, size, seed)
    names = ("static",) + VERSIONS
    rates = {name: np.array([results.rate(run(name, seed)) for seed in seeds]) for name in names}
    over_time = {name: np.mean([results.regret[run(name, seed)] for seed in seeds], axis=0) for name in names}
    return Cell(noise, size, rates, over_time)


@cache
def _timestep():
    return ArmWorld().timestep


def snr(noise, change_size):
    """The signal-to-noise ratio of the schedule's first jump: its size over the reading noise a detector assumes."""
    first_jump = change_size * abs(ARM_FRICTION_CHANGES[0].to - ARM_FRICTION_START)
    return first_jump / reading_noise(noise, WINDOW, _timestep())
