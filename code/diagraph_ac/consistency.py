import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .article import Printed, extract
from .protocol import Study


@dataclass(frozen=True)
class Feasibility:
    item: str
    status: str
    possible: list[int]
    total: int


def count_range(value: Printed, base: int) -> list[int]:
    if base <= 0:
        raise ValueError("A positive denominator is required")
    radius = value.tolerance + 1e-12
    lower = math.ceil((value.value - radius) * base)
    upper = math.floor((value.value + radius) * base)
    return list(range(max(0, lower), min(upper, base) + 1))


def from_ratio(name: str, cell: Printed, base: int) -> Feasibility:
    candidates = count_range(cell, base)
    return Feasibility(name, "PASS" if candidates else "FAIL", candidates, base)


def accepts(cell: Printed, x: float) -> bool:
    return abs(cell.value - x) <= cell.tolerance + 1e-12


def constraints(
    cells: dict[str, Printed], prefix: str, n: int, events: int, t: float
) -> dict[str, Any]:
    sens = cells[prefix + "sensitivity"]
    spec = cells[prefix + "specificity"]
    positives = count_range(sens, events)
    negatives = count_range(spec, n - events)
    feasible = []
    conflicts: set[str] = set()
    for hit in positives:
        for correct in negatives:
            false = n - events - correct
            missed = events - hit
            point = {
                "alert_rate": (hit + false) / n,
                "net_benefit": hit / n - false / n * (t / (1 - t)),
            }
            if hit + false:
                point["ppv"] = hit / (hit + false)
            if missed + correct:
                point["npv"] = correct / (missed + correct)
            failures = [
                name
                for name, value in point.items()
                if prefix + name in cells and not accepts(cells[prefix + name], value)
            ]
            if not failures:
                feasible.append({"tp": hit, "tn": correct, "fp": false, "fn": missed})
            conflicts.update(failures)
    if not positives:
        conflicts.add("sensitivity")
    if not negatives:
        conflicts.add("specificity")
    return {
        "status": "PASS" if feasible else "FAIL",
        "possible_counts": feasible,
        "conflicting_measures": [] if feasible else sorted(conflicts),
    }


def printed_consistency(file: Path, study: Study) -> dict[str, Any]:
    all_cells = extract(file)
    cells = {item.path: item for item in all_cells}
    sites = {}
    reach = []
    total = 0
    events = 0
    site_sums = {(0, 0)}
    for site in ("A", "B", "C"):
        prefix = f"sites.{site}."
        n = int(cells[prefix + "n"].value)
        failures = int(cells[prefix + "events"].value)
        total += n
        events += failures
        sites[site] = constraints(cells, prefix + "operating.", n, failures, study.reported.risk)
        allowed = sites[site]["possible_counts"]
        site_sums = {(tp + c["tp"], tn + c["tn"]) for tp, tn in site_sums for c in allowed}
        rate = cells[prefix + "acquisition.escalation_rate"]
        reach.append(asdict(from_ratio(site, rate, n)))
    operating = {}
    for model in ("global", "histogram", "complete", "anatomical", "adaptive"):
        prefix = f"performance.prospective.{model}.operating."
        operating[model] = constraints(cells, prefix, total, events, study.reported.risk)
    pooled = operating["adaptive"]["possible_counts"]
    matches = [row for row in pooled if (row["tp"], row["tn"]) in site_sums]
    cross_site = "PASS" if matches else "FAIL"
    base = []
    for status, size in (("failure", events), ("no_failure", total - events)):
        for field in ("male", "copd", "heart_failure", "neuromuscular"):
            prefix = f"baseline.prospective_{status}.{field}."
            k = cells[prefix + "positive"].value
            pct = cells[prefix + "percentage"]
            compatible = accepts(pct, k * 100 / size)
            base.append(
                {"outcome": status, "field": field, "status": "PASS" if compatible else "FAIL"}
            )
    return {
        "extracted": len(cells),
        "by_table": {str(i): sum(item.table == i for item in all_cells) for i in range(1, 5)},
        "prospective_n": total,
        "events": events,
        "site_counts": sites,
        "escalation_counts": reach,
        "model_counts": operating,
        "site_pooling": cross_site,
        "baseline_percentages": base,
        "scope": "Internal arithmetic of printed cells only. Exact integer feasibility within half the printed unit.",
    }
