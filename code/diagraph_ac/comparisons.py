from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .acquisition import Evaluation, entropy, graph_evaluation
from .endpoints import (
    Outcomes,
    calibration,
    decision_curve,
    difference,
    meaningful_change,
    operating_point,
    success_criteria,
)
from .fit import frozen_panel
from .mechanism import phenotype
from .partition import Cohort
from .protocol import Study
from .references import references
from .resampling import bootstrap_area, bootstrap_operating
from .strata import baseline, sites, subgroup_panel


@dataclass(frozen=True)
class Panel:
    predictions: dict[str, Outcomes]
    adaptive: Evaluation
    validation: dict[str, Any]


def evaluate_models(cohort: Cohort, study: Study, folder: Path, processes: int) -> Panel:
    x = cohort.transform.apply(cohort.raw)
    anatomical = frozen_panel(study, cohort, folder, True, processes)
    complete = frozen_panel(study, cohort, folder, False, processes)
    scores = references(x, cohort.split.derivation.numpy(), study)
    fixed = graph_evaluation(anatomical, x, study, False)
    ablation = graph_evaluation(complete, x, study, False)
    adaptive = graph_evaluation(anatomical, x, study, True)
    scores["complete"] = ablation.probability.numpy()
    scores["anatomical"] = fixed.probability.numpy()
    scores["adaptive"] = adaptive.probability.numpy()
    models = {name: Outcomes.check(x.target.numpy(), values) for name, values in scores.items()}
    _, internal = cohort.training_pair()
    with torch.no_grad():
        short = torch.stack([model(internal.initial()).sigmoid() for model in anatomical])
        uncertainty = entropy(short.mean(0))
    check = {
        "frozen_threshold": study.reported.entropy,
        "internal_entropy_2_3_quantile": float(torch.quantile(uncertainty, 2 / 3)),
        "internal_burden": adaptive.subset(cohort.split.internal).burden(),
    }
    return Panel(models, adaptive, check)


def assessment(sample: Outcomes, study: Study, intervals: bool) -> dict[str, Any]:
    summary = sample.discrimination()
    if len(sample) == 0:
        return summary
    summary["calibration"] = calibration(sample, study.engineering.bins)
    summary["operating"] = operating_point(sample, study.reported.risk)
    if intervals:
        ci = bootstrap_area(sample, study.reported.roc_draws, study.engineering.resampling_seed)
        summary["auroc_ci95"] = asdict(ci)
        summary["operating_ci95"] = bootstrap_operating(sample, study)
    return summary


def compare_sites(cohort: Cohort, study: Study, panel: Panel) -> dict[str, Any]:
    groups = cohort.split.groups()
    adaptive = panel.predictions["adaptive"]
    past = dict(sites(cohort, groups["retrospective"].numpy()))
    results = {}
    for site, indices in sites(cohort, groups["prospective"].numpy()):
        old = adaptive.take(past[site])
        new = adaptive.take(indices)
        item = assessment(new, study, False)
        item["retrospective_auroc"] = old.auc()
        item["prospective_minus_retrospective"] = difference(new.auc(), old.auc())
        if indices.size:
            item["acquisition"] = panel.adaptive.subset(torch.from_numpy(indices)).burden()
        results[site] = item
    return results


def curves(sample: Outcomes, study: Study) -> dict[str, Any]:
    fpr, tpr = sample.curve()
    thresholds = np.arange(0.01, 0.35, study.engineering.curve_step)
    grid = np.unique(np.round(np.append(thresholds, [study.reported.risk, 0.35]), 10))
    return {
        "false_positive_rate": fpr.tolist(),
        "true_positive_rate": tpr.tolist(),
        "decision": decision_curve(sample, grid),
    }


def prospective_contrasts(panel: Panel, cohort: Cohort, study: Study) -> dict[str, Any]:
    indices = cohort.split.groups()["prospective"].numpy()
    samples = {model: values.take(indices) for model, values in panel.predictions.items()}
    adaptive = samples["adaptive"]
    out = {}
    for name, reference in samples.items():
        if name == "adaptive":
            continue
        comparison = meaningful_change(adaptive, reference, study.reported.risk)
        comparison["auroc_difference"] = difference(adaptive.auc(), reference.auc())
        ci = bootstrap_area(
            adaptive, study.reported.roc_draws, study.engineering.resampling_seed, reference
        )
        comparison["paired_auroc_ci95"] = asdict(ci)
        out[name] = comparison
    return out


def tables(study: Study, cohort: Cohort, panel: Panel) -> dict[str, Any]:
    flow = cohort.register.flow()
    groups = cohort.split.groups()
    results: dict[str, Any] = {
        "flow": flow,
        "baseline": baseline(cohort),
        "validation": panel.validation,
        "sites": compare_sites(cohort, study, panel),
        "subgroups": subgroup_panel(cohort, panel.predictions, study),
    }
    by_split = {}
    burdens = {}
    for name, subset in groups.items():
        if not subset.numel():
            continue
        values = {}
        for key, sample in panel.predictions.items():
            segment = sample.take(subset.numpy())
            intervals = name == "prospective" or name == "retrospective" and key == "adaptive"
            row = assessment(segment, study, intervals)
            if name == "prospective":
                row["curves"] = curves(segment, study)
            values[key] = row
        by_split[name] = values
        burdens[name] = panel.adaptive.subset(subset).burden()
    results.update({"performance": by_split, "burden": burdens})
    results["lag_analysis"] = {
        period: phenotype(cohort.raw.select(groups[period]))
        for period in ("retrospective", "prospective")
        if groups[period].numel()
    }
    if "prospective" in by_split:
        primary = by_split["prospective"]["adaptive"]
        coverage = flow["strata"]["prospective_pooled"]["coverage"]
        results["criteria"] = success_criteria(
            primary["auroc"],
            primary["auroc_ci95"]["lower"],
            primary["calibration"]["slope"],
            coverage,
        )
        results["comparisons"] = prospective_contrasts(panel, cohort, study)
        previous = by_split["retrospective"]["adaptive"]
        results["overall_gap"] = difference(primary["auroc"], previous["auroc"])
    return results
