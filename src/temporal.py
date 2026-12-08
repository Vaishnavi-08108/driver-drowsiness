"""Experimental time-weighted eye closure; gaps are excluded."""
from collections import deque
from math import isfinite

class TimeClosure:
    def __init__(self, window=10.0, max_gap=0.5):
        self.window = window
        self.max_gap = max_gap
        self.previous = None
        self.intervals = deque()

    def update(self, timestamp, closed):
        if not isfinite(timestamp):
            raise ValueError("Invalid timestamp")
        if self.previous is not None:
            t, state = self.previous
            dt = timestamp - t
            if dt < 0:
                raise ValueError("Nonmonotonic timestamp")
            if 0 < dt <= self.max_gap and state is not None and closed is not None:
                self.intervals.append((t, timestamp, state))
        self.previous = (timestamp, closed)
        cutoff = timestamp - self.window
        while self.intervals and self.intervals[0][1] <= cutoff:
            self.intervals.popleft()
        observed = total = 0.0
        for start, end, state in self.intervals:
            duration = end - max(start, cutoff)
            observed += duration
            if state:
                total += duration
        return (total / observed if observed else None, observed)
