"""Change detection on standardized prediction errors: a two-sided CUSUM and a GLR test.

Each prediction error is divided by its typical size when nothing has changed, so 1 means "as far off as a reading
usually is". Both detectors watch that stream of errors and raise an alarm when it stops looking like pure noise; both
restart after an alarm. They differ in what they assume about the change. Each has a check(error) method that returns
True on an alarm, so the adaptive controller can use either.
"""
from collections import deque

import numpy as np

# ---- 1. CUSUM ------------------------------------------------------------------------------

ALLOWANCE = 0.5   # the reference value k, in units of the noise
THRESHOLD = 5.0   # the decision threshold h


class Cusum:
    """A two-sided CUSUM. Two statistics add the errors up, minus the reference value k each time: the upper one
    collects errors leaning positive, the lower one errors leaning negative. When either passes the decision threshold
    h, it raises an alarm and both restart from zero. k is about half the smallest shift worth detecting, so CUSUM is
    built for shifts of a particular size; h trades detection delay against false alarms (see playground/16_cusum.py).
    """

    def __init__(self, allowance=ALLOWANCE, threshold=THRESHOLD):
        self.allowance, self.threshold = allowance, threshold
        self.upper = self.lower = 0.0

    def check(self, error):
        """Add one standardized prediction error; True if that raises an alarm (both statistics then restart)."""
        self.upper = max(0.0, self.upper + error - self.allowance)  # evidence that the errors lean positive
        self.lower = max(0.0, self.lower - error - self.allowance)  # evidence that they lean negative
        if self.upper > self.threshold or self.lower > self.threshold:
            self.upper = self.lower = 0.0
            return True
        return False


# ---- 2. GLR (generalized likelihood ratio) ---------------------------------------------------

GLR_THRESHOLD = 6.0   # raises false alarms about as often as CUSUM with k 0.5 and h 5 (about 21 per 10 000 readings)
GLR_WINDOW = 100      # how many recent errors it looks back over


class Glr:
    """A GLR test: "was there a moment in the recent past after which the errors have kept leaning one way?"

    After each error, for every possible start point s among the last GLR_WINDOW errors, it takes the n errors since s.
    With nothing changed their sum has a standard deviation of sqrt(n), so sum / sqrt(n) is a z-score for "the average
    since s is off". The statistic is the largest z^2 / 2 over all start points: how much better "it changed at s, by
    the average since then" explains the errors than "nothing changed". An alarm when it passes the threshold (6 is
    |z| > 3.46: stricter than the usual 1.96 because it runs up to GLR_WINDOW tests after every error), then a restart.
    Unlike CUSUM it assumes no shift size: the start point and size that fit best are taken from the errors.
    """

    def __init__(self, threshold=GLR_THRESHOLD, window=GLR_WINDOW):
        self.threshold = threshold
        self.errors = deque(maxlen=window)
        self.statistic = 0.0      # the largest z^2 / 2 after the last check, for plotting and tests
        self.since = 0            # how many errors back that best start point was

    def check(self, error):
        """Add one standardized prediction error; True if that raises an alarm (it then forgets the errors so far)."""
        self.errors.append(error)
        newest_first = np.fromiter(reversed(self.errors), float)
        sums = np.cumsum(newest_first)                          # the sum since each start point, nearest first
        statistic = sums**2 / (2 * np.arange(1, len(sums) + 1))  # z^2 / 2 for each start point
        best = int(np.argmax(statistic))
        self.statistic, self.since = float(statistic[best]), best + 1
        if self.statistic > self.threshold:
            self.errors.clear()
            return True
        return False
