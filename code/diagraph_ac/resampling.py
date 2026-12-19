from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import rankdata

from .endpoints import Outcomes, Vector, table
from .protocol import Study


@dataclass(frozen=True)
class Interval:
    lower: float | None
    upper: float | None
    retained: int
    attempted: int


def percentile(values: list[float], attempted: int) -> Interval:
    if not values:
        return Interval(None, None, 0, attempted)
    low, high = np.quantile(values, [0.025, 0.975])
    return Interval(float(low), float(high), len(values), attempted)


def rank_area(y: Vector, p: Vector) -> float:
    n = y.sum()
    pairs = n * (len(y) - n)
    if not pairs:
        raise ValueError("Two outcome classes required")
    ranks = rankdata(p, method="average")
    return float((np.dot(y, ranks) - n * (n + 1) / 2) / pairs)


def bootstrap_area(
    sample: Outcomes, draws: int, seed: int, comparator: Outcomes | None = None
) -> Interval:
    if comparator is not None and not np.array_equal(comparator.y, sample.y):
        raise ValueError("Paired resampling needs identical endpoint order")
    generator = np.random.default_rng(seed)
    results = []
    for _ in range(draws):
        index = generator.integers(len(sample), size=len(sample))
        draw = sample.take(index)
        if draw.both:
            value = rank_area(draw.y, draw.p)
            if comparator is not None:
                value -= rank_area(draw.y, comparator.p[index])
            results.append(value)
    return percentile(results, draws)


def bootstrap_operating(sample: Outcomes, study: Study) -> dict[str, Any]:
    generator = np.random.default_rng(study.engineering.resampling_seed + 1)
    threshold = study.reported.risk
    draws = study.reported.point_draws
    values: dict[str, list[float]] = {
        key: [] for key in table(sample, threshold).statistics(threshold)
    }
    for _ in range(draws):
        draw = sample.take(generator.integers(len(sample), size=len(sample)))
        if not draw.both:
            continue
        measures = table(draw, threshold).statistics(threshold)
        for name, value in measures.items():
            if value is not None:
                values[name].append(value)
    return {key: asdict(percentile(data, draws)) for key, data in values.items()}
