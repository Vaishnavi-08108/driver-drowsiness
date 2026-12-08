"""Experimental open-eye baseline calibration; not clinically validated."""
from statistics import median
from math import isfinite

def calibrated_threshold(samples, fraction=0.75):
    if not 0.5 <= fraction <= 0.9:
        raise ValueError("Invalid threshold fraction")
    values = [v for v in samples if v is not None and isfinite(v) and 0.1 <= v <= 0.6]
    if len(values) < 30:
        raise ValueError("At least 30 valid open-eye samples required")
    return max(0.10, min(0.40, median(values) * fraction))
