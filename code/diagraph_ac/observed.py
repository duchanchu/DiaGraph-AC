from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .acquisition import Resolution, resolve_batch
from .comparisons import assessment
from .endpoints import Outcomes
from .fit import frozen_panel
from .partition import Cohort
from .protocol import Study
from .strata import sites


def acquisition_summary(
    target: Tensor, scores: Resolution, indices: Tensor, study: Study, intervals: bool
) -> dict[str, Any]:
    requested = scores.requested[indices]
    resolved = scores.resolved[indices]
    missing = ~resolved
    n = len(indices)
    total = int(requested.sum())
    result: dict[str, Any] = {
        "included": n,
        "requested_eight": total,
        "resolved": int(resolved.sum()),
        "unavailable_extensions": int(missing.sum()),
        "events_without_estimate": int(target[indices][missing].sum()),
        "requested_zone_mean": 4 + 4 * total / n,
        "escalation_rate": total / n,
    }
    if missing.any():
        result["status"] = "BLOCKED"
        result["reason"] = (
            "Missing required regional measurements. Whole-cohort performance withheld."
        )
    else:
        sample = Outcomes.check(target[indices].numpy(), scores.scores[indices].numpy())
        result["status"] = "PASS"
        result["adaptive"] = assessment(sample, study, intervals)
    return result


@torch.no_grad()
def observed_analysis(cohort: Cohort, study: Study, folder: Path, processes: int) -> dict[str, Any]:
    models = frozen_panel(study, cohort, folder, True, processes)
    data = cohort.transform.apply(cohort.raw)
    chunks = [
        resolve_batch(models, batch, study.reported.entropy)
        for batch in data.chunks(study.engineering.evaluation_batch)
    ]
    scores = Resolution(
        torch.cat([x.scores for x in chunks]),
        torch.cat([x.requested for x in chunks]),
        torch.cat([x.resolved for x in chunks]),
    )
    groups = cohort.split.groups()
    subsets = {name: index for name, index in groups.items() if index.numel()}
    for site, indices in sites(cohort, groups["prospective"].numpy()):
        if indices.size:
            subsets["prospective_" + site] = torch.from_numpy(indices)
    outputs = {
        key: acquisition_summary(data.target, scores, indices, study, key == "prospective")
        for key, indices in subsets.items()
    }
    return {
        "paired_full_sweep_comparison": "BLOCKED",
        "mode": "available_zone_audit",
        "input_digests": cohort.inputs,
        "flow": cohort.register.flow(),
        "groups": outputs,
    }
