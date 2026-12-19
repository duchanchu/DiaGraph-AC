import warnings
from typing import Any

import numpy as np
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

from .endpoints import Indices, Vector, ratio
from .enrolment import CLINICAL
from .sweeps import Measurements

ADJUST = ("age", "male", "sofa", "rsbi", "ventilation_days")


def quantiles(x: Vector, parts: int) -> tuple[Vector, Indices]:
    if not x.size or parts < 2:
        raise ValueError("Nonempty data and multiple groups required")
    cuts = np.quantile(x, np.arange(1, parts) / parts)
    groups = np.searchsorted(cuts, x, side="left")
    return cuts.astype(np.float64), groups.astype(np.int64)


def risk_groups(lag: Vector, events: Vector, parts: int) -> tuple[dict[str, Any], Indices]:
    cuts, groups = quantiles(lag, parts)
    summary = []
    for k in range(parts):
        selected = groups == k
        n = int(selected.sum())
        failures = int(events[selected].sum())
        summary.append({"n": n, "events": failures, "risk": ratio(failures, n)})
    return {"cutpoints_ms": cuts.tolist(), "groups": summary}, groups


def adjusted_tertiles(tertiles: Indices, clinical: Vector, tf: Vector, y: Vector) -> dict[str, Any]:
    design = clinical[:, [CLINICAL.index(name) for name in ADJUST]]
    predictors = np.column_stack([design, tf])
    sd = predictors.std(axis=0)
    if np.any(sd == 0) or len(set(tertiles)) < 3:
        return {"estimable": False, "reason": "Missing group or constant covariate"}
    centered = (predictors - predictors.mean(axis=0)) / sd
    columns = np.column_stack([np.ones(y.size), tertiles == 1, tertiles == 2, centered])
    if np.linalg.matrix_rank(columns) < columns.shape[1] or y.size <= columns.shape[1]:
        return {"estimable": False, "reason": "Insufficient independent observations"}
    if not all(np.unique(y[tertiles == j]).size == 2 for j in range(3)):
        return {"estimable": False, "reason": "Separated tertile"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PerfectSeparationWarning)
        model = sm.GLM(y, columns, family=sm.families.Binomial()).fit(maxiter=150)
    if not model.converged or any(issubclass(w.category, PerfectSeparationWarning) for w in caught):
        return {"estimable": False, "reason": "Separation or nonconvergence"}
    log_odds = float(model.params[2])
    se = float(model.bse[2])
    endpoints = log_odds + norm.ppf([0.025, 0.975]) * se
    if not np.isfinite(endpoints).all() or np.abs(endpoints).max() > 700 or se <= 0:
        return {"estimable": False, "reason": "Nonfinite Wald interval"}
    return {
        "estimable": True,
        "high_vs_low_or": float(np.exp(log_odds)),
        "ci95": np.exp(endpoints).tolist(),
        "p_two_sided": float(2 * norm.sf(abs(log_odds / se))),
        "adjusted_for": [*ADJUST, "mean_tf_pct"],
    }


def phenotype(data: Measurements) -> dict[str, Any]:
    data.require_full()
    lag = data.lag.numpy().astype(float)
    target = data.target.numpy().astype(float)
    tf = data.regions[:, :, 0].double().mean(1).numpy()
    preserved = tf >= 25
    quintiles, _ = risk_groups(lag, target, 5)
    risks = [item["risk"] for item in quintiles["groups"]]
    ordered = all(a <= b for a, b in zip(risks, risks[1:])) if None not in risks else None
    output: dict[str, Any] = {
        "quintiles": quintiles,
        "nondecreasing": ordered,
        "preserved_count": int(preserved.sum()),
        "events": int(target[preserved].sum()),
    }
    if not preserved.any():
        return output
    tertiles, labels = risk_groups(lag[preserved], target[preserved], 3)
    low, _, high = tertiles["groups"]
    rr = (
        ratio(high["risk"], low["risk"])
        if high["risk"] is not None and low["risk"] is not None
        else None
    )
    output.update(
        {
            "preserved_tertiles": tertiles,
            "high_vs_low_rr": rr,
            "adjusted": adjusted_tertiles(
                labels, data.clinical.numpy()[preserved], tf[preserved], target[preserved]
            ),
        }
    )
    return output
