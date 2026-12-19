from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

Vector = NDArray[np.float64]
Indices = NDArray[np.int64]
Mask = NDArray[np.bool_]


def ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator else None


def difference(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


@dataclass(frozen=True)
class Outcomes:
    y: Vector
    p: Vector

    @classmethod
    def check(cls, y: ArrayLike, p: ArrayLike) -> "Outcomes":
        labels = np.asarray(y, dtype=np.float64)
        probabilities = np.asarray(p, dtype=np.float64)
        if labels.shape != probabilities.shape or labels.ndim != 1 or not labels.size:
            raise ValueError("Expected paired nonempty vectors")
        if not np.isin(labels, [0, 1]).all():
            raise ValueError("Binary endpoints required")
        if not np.isfinite(probabilities).all() or np.any(
            (probabilities < 0) | (probabilities > 1)
        ):
            raise ValueError("Probabilities outside unit interval")
        return cls(labels, probabilities)

    def __len__(self) -> int:
        return self.y.size

    @property
    def events(self) -> int:
        return int(self.y.sum())

    @property
    def both(self) -> bool:
        return 0 < self.events < len(self)

    def take(self, indices: Indices | Mask) -> "Outcomes":
        return Outcomes(self.y[indices], self.p[indices])

    def auc(self) -> float | None:
        if not self.both:
            return None
        return float(roc_auc_score(self.y, self.p))

    def discrimination(self) -> dict[str, Any]:
        return {
            "n": len(self),
            "events": self.events,
            "auroc": self.auc(),
            "auprc": float(average_precision_score(self.y, self.p)) if self.both else None,
        }

    def curve(self) -> tuple[Vector, Vector]:
        if not self.both:
            return np.array([], float), np.array([], float)
        x, y, _ = roc_curve(self.y, self.p, drop_intermediate=False)
        return x, y

    def oe(self) -> float | None:
        return ratio(self.events, float(self.p.sum()))


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    def benefit(self, t: float) -> float:
        if not 0 < t < 1 or not self.n:
            raise ValueError("Net benefit requires a cohort and an interior threshold")
        return (self.tp - self.fp * t / (1 - t)) / self.n

    def statistics(self, t: float) -> dict[str, float | None]:
        return {
            "sensitivity": ratio(self.tp, self.tp + self.fn),
            "specificity": ratio(self.tn, self.tn + self.fp),
            "ppv": ratio(self.tp, self.tp + self.fp),
            "npv": ratio(self.tn, self.tn + self.fn),
            "alert_rate": (self.tp + self.fp) / self.n,
            "net_benefit": self.benefit(t),
            "missed_per_100": 100 * self.fn / self.n,
            "false_alerts_per_100": 100 * self.fp / self.n,
        }


def table(sample: Outcomes, t: float) -> Counts:
    positive = sample.p >= t
    truth = sample.y == 1
    tp = int(np.sum(positive & truth))
    fp = int(positive.sum()) - tp
    fn = sample.events - tp
    return Counts(tp, fp, fn, len(sample) - tp - fp - fn)


def operating_point(sample: Outcomes, t: float) -> dict[str, Any]:
    cells = table(sample, t)
    return {"counts": asdict(cells), "threshold": t, **cells.statistics(t)}


def calibration_bins(sample: Outcomes, k: int) -> list[dict[str, Any]]:
    assignment = np.minimum((sample.p * k).astype(int), k - 1)
    points = []
    for group in range(k):
        selected = assignment == group
        if selected.any():
            points.append(
                {
                    "bin": group,
                    "n": int(selected.sum()),
                    "predicted": float(sample.p[selected].mean()),
                    "observed": float(sample.y[selected].mean()),
                }
            )
    return points


def logit_fit(sample: Outcomes) -> tuple[float | None, float | None]:
    if not sample.both or np.ptp(sample.p) == 0:
        return None, None
    linear = logit(np.clip(sample.p, 1e-12, 1 - 1e-12))
    design = np.column_stack([np.ones(len(sample)), linear])
    if np.linalg.matrix_rank(design) < 2:
        return None, None
    positive = linear[sample.y == 1]
    negative = linear[sample.y == 0]
    if positive.min() >= negative.max() or negative.min() >= positive.max():
        return None, None
    coeff = np.zeros(2)
    for _ in range(80):
        fitted = expit(coeff[0] + linear * coeff[1])
        weights = fitted * (1 - fitted)
        off_diagonal = np.sum(weights * linear)
        information = np.array(
            [[weights.sum(), off_diagonal], [off_diagonal, np.sum(weights * linear**2)]]
        )
        if np.linalg.cond(information) > 1e12:
            return None, None
        residual = sample.y - fitted
        gradient = np.array([residual.sum(), np.sum(residual * linear)])
        change = np.linalg.solve(information, gradient)
        coeff += change
        if np.max(np.abs(change)) < 1e-9:
            return float(coeff[0]), float(coeff[1])
    return None, None


def calibration(sample: Outcomes, k: int) -> dict[str, Any]:
    bins = calibration_bins(sample, k)
    error = sum(v["n"] * abs(v["predicted"] - v["observed"]) for v in bins)
    intercept, slope = logit_fit(sample)
    return {
        "intercept": intercept,
        "slope": slope,
        "brier": float(((sample.p - sample.y) ** 2).mean()),
        "ece": error / len(sample),
        "points": bins,
        "observed_expected": sample.oe(),
    }


def decision_curve(sample: Outcomes, thresholds: Vector) -> dict[str, list[float]]:
    if np.any((thresholds <= 0) | (thresholds >= 1)):
        raise ValueError("Decision curve thresholds must be inside (0,1)")
    prevalence = sample.events / len(sample)
    all_strategy = prevalence - (1 - prevalence) * thresholds / (1 - thresholds)
    values = [table(sample, float(t)).benefit(float(t)) for t in thresholds]
    return {
        "threshold": thresholds.tolist(),
        "model": values,
        "all": all_strategy.tolist(),
        "none": [0.0] * thresholds.size,
    }


def success_criteria(
    auroc: float | None, lower: float | None, slope: float | None, coverage: float | None
) -> dict[str, bool | None]:
    decisions = {
        "auroc": None if auroc is None else auroc >= 0.80,
        "lower_bound": None if lower is None else lower > 0.75,
        "slope": None if slope is None else 0.80 <= slope <= 1.20,
        "coverage": None if coverage is None else coverage >= 0.90,
    }
    values = list(decisions.values())
    decisions["joint"] = False if False in values else None if None in values else True
    return decisions


def meaningful_change(candidate: Outcomes, reference: Outcomes, t: float) -> dict[str, Any]:
    if not np.array_equal(candidate.y, reference.y):
        raise ValueError("Paired outcomes differ")
    baseline = table(reference, t)
    gain = table(candidate, t).benefit(t) - baseline.benefit(t)
    specificity = baseline.statistics(t)["specificity"]
    sensitivity = baseline.statistics(t)["sensitivity"]
    delta = None
    if specificity is not None and sensitivity is not None:
        fpr, tpr = candidate.curve()
        bound = 1 - specificity
        delta = float(tpr[fpr <= bound + 1e-12].max()) - sensitivity
    alerts = baseline.tp + baseline.fp
    order = np.argsort(-candidate.p, kind="stable")
    tied = 0 < alerts < len(order) and candidate.p[order[alerts - 1]] == candidate.p[order[alerts]]
    matched = None
    if not tied:
        tp = int(candidate.y[order[:alerts]].sum())
        fp = alerts - tp
        matched = Counts(
            tp, fp, candidate.events - tp, len(candidate) - candidate.events - fp
        ).benefit(t)
    return {
        "net_gain": gain,
        "reference_specificity": specificity,
        "sensitivity_gain": delta,
        "minimum_gain_reached": gain >= 0.02 or (delta is not None and delta >= 0.02),
        "net_gain_at_equal_alerts": difference(matched, baseline.benefit(t)),
        "boundary_tie": bool(tied),
    }
