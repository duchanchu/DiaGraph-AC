from typing import Any

import numpy as np

from .endpoints import Indices, Outcomes, logit_fit, ratio


def limits(sample: Outcomes) -> dict[str, Any]:
    observed_expected = sample.oe()
    _, slope = logit_fit(sample)
    area = sample.auc()
    outside = None if observed_expected is None else not 0.75 <= observed_expected <= 1.25
    slope_low = None if slope is None else slope < 0.75
    area_low = None if area is None else area < 0.80
    flags = (outside, slope_low, area_low)
    return {
        "n": len(sample),
        "observed_expected": observed_expected,
        "auroc": area,
        "slope": slope,
        "oe_outside": outside,
        "low_slope": slope_low,
        "low_auroc": area_low,
        "methods_recalibration_flag": (
            any(flags) if all(f is not None for f in flags) else True if any(flags) else None
        ),
        "results_off_switch_flag": (
            bool(slope_low or area_low)
            if slope_low or area_low or None not in (slope_low, area_low)
            else None
        ),
    }


def rolling_counts(sample: Outcomes, width: int = 100) -> dict[str, Any]:
    if width < 1:
        raise ValueError("Positive rolling width required")
    if len(sample) < width:
        return {"windows": 0, "width": width, "flagged": 0, "undefined": 0, "first_flag_end": None}

    def sums(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        cumulative = np.concatenate(([0.0], x.cumsum()))
        return np.asarray(cumulative[width:] - cumulative[:-width])

    events = sums(sample.y)
    expected = sums(sample.p)
    valid = expected > 0
    ratios = np.divide(events, expected, out=np.zeros_like(expected), where=valid)
    flags = valid & ((ratios < 0.75) | (ratios > 1.25))
    hits = np.flatnonzero(flags)
    return {
        "windows": int(events.size),
        "width": width,
        "flagged": int(hits.size),
        "undefined": int((~valid).sum()),
        "first_flag_end": int(hits[0] + width) if hits.size else None,
        "minimum": float(ratios[valid].min()) if valid.any() else None,
        "maximum": float(ratios[valid].max()) if valid.any() else None,
    }


def calendar_windows(sample: Outcomes, days: Indices, through: int) -> dict[str, Any]:
    if days.shape != sample.y.shape or np.any(days < 0) or np.any(days >= through):
        raise ValueError("Study day outside audited interval")
    history = []
    pauses = []
    previous_low = False
    for start in range(0, through, 14):
        end = min(start + 14, through)
        complete = end - start == 14
        selected = (days >= start) & (days < end)
        events = int(sample.y[selected].sum())
        expected = float(sample.p[selected].sum())
        oe = ratio(events, expected)
        low = complete and oe is not None and oe < 0.70
        if low and previous_low:
            pauses.append(end)
        history.append(
            {
                "from_day": start,
                "until_day_exclusive": end,
                "n": int(selected.sum()),
                "events": events,
                "expected": expected,
                "observed_expected": oe,
                "complete": complete,
            }
        )
        previous_low = low
    return {"blocks": history, "two_low_windows_end": pauses}


def monitor(sample: Outcomes, days: Indices, through: int, linkage_errors: int) -> dict[str, Any]:
    if np.any(np.diff(days) < 0):
        raise ValueError("Monitoring requires chronological order")
    return {
        "whole_period": limits(sample),
        "rolling": rolling_counts(sample),
        "fortnightly": calendar_windows(sample, days, through),
        "linkage_rollback_flag": linkage_errors > 0,
    }
