from collections.abc import Iterator
from typing import Any

import numpy as np

from .endpoints import Indices, Mask, Outcomes, Vector
from .enrolment import BINARY, CLINICAL, SITES
from .mechanism import quantiles
from .partition import Cohort
from .protocol import Study
from .sweeps import MECHANICS


def summary(values: Vector, binary: bool) -> dict[str, Any]:
    if not values.size:
        return {"n": 0}
    if binary:
        return {
            "n": int(values.size),
            "positive": int(values.sum()),
            "percentage": float(100 * values.mean()),
        }
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if values.size > 1 else None,
    }


def baseline(cohort: Cohort) -> dict[str, Any]:
    groups = cohort.split.groups()
    raw = cohort.raw
    variables = {
        label: raw.clinical[:, index].double().numpy() for index, label in enumerate(CLINICAL)
    }
    for index, name in enumerate(MECHANICS):
        variables[name] = raw.regions[:, :, index].double().mean(1).numpy()
    variables["lag_ms"] = raw.lag.double().numpy()
    full = raw.available.all(1).numpy()
    result = {}
    for period in ("retrospective", "prospective"):
        positions = groups[period].numpy()
        y = raw.target.numpy()[positions]
        for event in (0, 1):
            selected = positions[y == event]
            name = period + ("_failure" if event else "_no_failure")
            result[name] = {
                key: (
                    {"n": int(full[selected].sum()), "mean": None, "sd": None, "status": "BLOCKED"}
                    if key in MECHANICS and not full[selected].all()
                    else summary(values[selected], key in BINARY)
                )
                for key, values in variables.items()
            }
    return result


def sites(cohort: Cohort, indices: Indices) -> Iterator[tuple[str, Indices]]:
    records = cohort.register.included
    codes = np.array([records[i].screen.site for i in indices])
    for site in SITES:
        yield site, indices[codes == site]


def membership(cohort: Cohort, indices: Indices, study: Study) -> Iterator[tuple[str, Indices]]:
    for site, subset in sites(cohort, indices):
        yield "site_" + site, subset
    clinical = cohort.raw.clinical.numpy()[indices]
    tf = cohort.raw.regions.double().mean(1).numpy()[indices, 0]
    lag = cohort.raw.lag.numpy()[indices]
    _, tertiles = quantiles(lag, 3)

    def field(key: str) -> Vector:
        values: Vector = clinical[:, CLINICAL.index(key)].astype(float)
        return values

    binary: dict[str, Mask] = {
        "age_ge65": field("age") >= 65,
        "male": field("male") == 1,
        "sofa_ge7": field("sofa") >= 7,
        "copd": field("copd") == 1,
        "ventilation_long": field("ventilation_days") >= study.engineering.duration_cut_days,
        "tf_preserved": tf >= 25,
    }
    for label, mask in binary.items():
        yield label, indices[mask]
        yield "complement_" + label, indices[~mask]
    for i in range(3):
        yield f"lag_{i+1}", indices[tertiles == i]


def subgroup_panel(cohort: Cohort, models: dict[str, Outcomes], study: Study) -> dict[str, Any]:
    prospective = cohort.split.groups()["prospective"].numpy()
    if not prospective.size:
        return {}
    return {
        name: {model: data.take(subset).discrimination() for model, data in models.items()}
        for name, subset in membership(cohort, prospective, study)
    }
