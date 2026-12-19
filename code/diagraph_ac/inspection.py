from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .accrual import cohort_comparison
from .anatomy import DiaphragmGraph, layout
from .enrolment import CLINICAL
from .partition import Cohort
from .protocol import Study
from .records import digest
from .sweeps import MECHANICS, REGIONS


def model_sizes(study: Study) -> dict[str, Any]:
    output = {}
    for key, anatomical in (("anatomical", True), ("complete", False)):
        model = DiaphragmGraph(study, anatomical)
        groups = {
            name: sum(p.numel() for p in child.parameters())
            for name, child in model.named_children()
        }
        prior, lagged = layout(study.reported, anatomical)
        total = sum(groups.values())
        output[key] = {
            "groups": groups,
            "parameters": total,
            "optimizer_gradient_weight_bytes_fp32": total * 16,
            "undirected_edges": int((prior > 0).sum()) // 2,
            "homologous_lag_edges": int(lagged.sum()) // 2,
        }
    return output


def workload(study: Study, train_n: int) -> dict[str, int]:
    batch = study.reported.batch_size
    batches = (train_n + batch - 1) // batch
    updates = batches * study.reported.epochs
    return {
        "records_per_epoch": train_n,
        "global_batches_per_epoch": batches,
        "maximum_updates_per_seed": updates,
        "maximum_panel_updates": updates * (study.reported.seeds + study.reported.ablation_seeds),
        "maximum_training_graphs": train_n
        * study.reported.epochs
        * (2 * study.reported.seeds + study.reported.ablation_seeds),
    }


def standardized_shift(cohort: Cohort) -> dict[str, Any]:
    values = cohort.transform.apply(cohort.raw)
    results = {}
    for group, indices in cohort.split.groups().items():
        if not indices.numel():
            continue
        batch = values.select(indices)
        variables = torch.cat([batch.clinical, batch.regions.mean(dim=1)], dim=1)
        complete = batch.available.all(1)
        shifts: dict[str, Any] = {}
        for name, values_i in zip((*CLINICAL, *MECHANICS), variables.T, strict=True):
            if name in MECHANICS:
                values_i = values_i[complete]
            if not len(values_i):
                shifts[name] = {"n": 0, "status": "BLOCKED"}
                continue
            shifts[name] = {
                "n": len(values_i),
                "standardized_mean": float(values_i.mean()),
                "standardized_sd": float(values_i.std(correction=0)),
                "outside_three_sd": int((values_i.abs() > 3).sum()),
            }
        results[group] = shifts
    return results


def measurement_profile(cohort: Cohort) -> dict[str, Any]:
    x = cohort.raw.regions.numpy()
    mask = cohort.raw.available.numpy()
    regions = {}
    for i, (side, zone) in enumerate(REGIONS):
        measures = {}
        for j, name in enumerate(MECHANICS):
            values = x[mask[:, i], i, j]
            measures[name] = {
                "n": len(values),
                "quartiles": np.quantile(values, [0.25, 0.5, 0.75]).tolist(),
                "distinct": int(np.unique(values).size),
            }
        regions[side + "_" + zone] = measures
    pairs = {}
    for i, (_, zone) in enumerate(REGIONS[:4]):
        paired = mask[:, i] & mask[:, i + 4]
        delta = x[paired, i] - x[paired, i + 4]
        pairs[zone] = {
            "n": len(delta),
            **{label: float(v) for label, v in zip(MECHANICS, np.abs(delta).mean(0), strict=True)},
        }
    return {"zone_profile": regions, "bilateral_absolute_differences": pairs}


def input_report(cohort: Cohort, study: Study, folder: Path) -> dict[str, Any]:
    files = {
        name: {"sha256": checksum, "bytes": (folder / name).stat().st_size}
        for name, checksum in cohort.inputs.items()
    }
    audit = folder / "workflow.csv"
    if audit.exists():
        files[audit.name] = {"sha256": digest(audit), "bytes": audit.stat().st_size}
    partitions = {}
    for label, indices in {"derivation": cohort.split.derivation, **cohort.split.groups()}.items():
        labels = cohort.raw.target[indices]
        partitions[label] = {"n": len(indices), "events": int(labels.sum())}
    return {
        "protocol": asdict(study),
        "protocol_digest": study.fingerprint(),
        "input_files": files,
        "partitions": partitions,
        "flow": cohort.register.flow(),
        "models": model_sizes(study),
        "paper_cohort_check": cohort_comparison(cohort),
        "reference_sweeps": {
            "full": int(cohort.raw.available.all(1).sum()),
            "incomplete_extension": int((~cohort.raw.available.all(1)).sum()),
        },
        "workload": workload(study, len(cohort.split.derivation)),
        "shift": standardized_shift(cohort),
        "mechanics": measurement_profile(cohort),
    }
