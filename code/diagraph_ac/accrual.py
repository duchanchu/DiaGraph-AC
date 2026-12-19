import re
from pathlib import Path
from typing import Any

from .article import Printed, baseline_cells, manuscript, site_cells
from .disclosure import load_object
from .enrolment import SITES
from .partition import Cohort
from .records import digest
from .strata import baseline

REFERENCE = Path(__file__).resolve().parents[2] / "protocol" / "published_cohort.json"


def counts(text: str, pattern: str) -> tuple[int, ...]:
    match = re.search(pattern, text)
    if match is None:
        raise ValueError("Source cohort statement absent")
    return tuple(int(n.replace(",", "")) for n in match.groups())


def published_cohort(file: Path) -> dict[str, Any]:
    pages = manuscript(file)
    method = " ".join(pages[12].replace("-\n", "").split())
    retrospective, a, b, c = counts(
        method,
        r"cohort comprised ([\d,]+) records: Site A .*?n = ([\d,]+)\), Site B \(n = (\d+)\) and Site C \(n = (\d+)\)",
    )
    scored, eligible, silent, silent_events = counts(
        method,
        r"([\d,]+) scored encounters from ([\d,]+) eligible encounters; (\d+) encounters \((\d+) events\)",
    )
    visible, visible_events = counts(
        method, r"and (\d+) encounters \((\d+) events\) in the visible phase"
    )
    incomplete, outside, transfer = counts(
        method,
        r"(\d+) had no complete four-zone sweep, (\d+) fell outside the scoring window and (\d+) had an image-transfer failure",
    )
    train, hold = counts(
        method, r"Site A \((\d+) records\) with a 20% internal validation split \((\d+)\s*records\)"
    )
    header = pages[3].split("Age, years")[0]
    historical_events, prospective_negatives, prospective_events, historical_negatives = counts(
        " ".join(header.split()),
        r"failure \(n=(\d+)\) failure \(n=(\d+)\) failure \(n=(\d+)\) \(n=(\d+)\)",
    )
    site_counts = {
        cell.path: int(cell.value)
        for cell in site_cells(pages[7])
        if cell.path.rsplit(".", 1)[1] in {"n", "events"}
    }
    checks = {
        "retrospective_centres": retrospective == a + b + c,
        "derivation_holdout": a == train + hold,
        "retrospective_outcomes": retrospective == historical_negatives + historical_events,
        "prospective_outcomes": scored == prospective_negatives + prospective_events,
        "screening": eligible == scored + incomplete + outside + transfer,
        "phase_n": scored == silent + visible,
        "phase_events": prospective_events == silent_events + visible_events,
        "site_n": scored == sum(site_counts[f"sites.{s}.n"] for s in SITES),
        "site_events": prospective_events == sum(site_counts[f"sites.{s}.events"] for s in SITES),
    }
    if not all(checks.values()):
        raise ValueError("Printed screening or outcome totals disagree")
    expected = {
        "retrospective.included": retrospective,
        "retrospective.events": historical_events,
        "retrospective.A": a,
        "retrospective.B": b,
        "retrospective.C": c,
        "derivation": train,
        "internal": hold,
        "prospective.eligible": eligible,
        "prospective.included": scored,
        "prospective.events": prospective_events,
        "silent.included": silent,
        "silent.events": silent_events,
        "visible.included": visible,
        "visible.events": visible_events,
        "excluded.sweep_incomplete": incomplete,
        "excluded.outside_window": outside,
        "excluded.transfer_failure": transfer,
        **site_counts,
    }
    return {
        "scope": "Published aggregate reference only. No individual measurements.",
        "sha256": digest(file),
        "sources": {
            "outcomes_and_characteristics": "Table 1 p.4",
            "prospective_sites": "Table 4 p.8",
            "accrual_and_split": "Sections 4.1 and 4.3 p.13",
        },
        "checks": {k: "PASS" for k in checks},
        "counts": expected,
        "characteristics": {cell.path: cell.text for cell in baseline_cells(pages[3])},
    }


def measured_counts(cohort: Cohort) -> dict[str, int | None]:
    flow = cohort.register.flow()["strata"]
    result: dict[str, int | None] = {
        "derivation": len(cohort.split.derivation),
        "internal": len(cohort.split.internal),
    }
    for phase in ("retrospective", "prospective", "silent", "visible"):
        total = flow[phase + "_pooled"]
        for item in ("included", "events"):
            result[f"{phase}.{item}"] = total[item]
    for site in SITES:
        result[f"retrospective.{site}"] = flow[f"retrospective_{site}"]["included"]
        row = flow[f"prospective_{site}"]
        result[f"sites.{site}.n"] = row["included"]
        result[f"sites.{site}.events"] = row["events"]
    prospective = flow["prospective_pooled"]
    result["prospective.eligible"] = prospective["eligible"]
    for reason in ("sweep_incomplete", "outside_window", "transfer_failure"):
        excluded = prospective["exclusions"]
        result["excluded." + reason] = None if excluded is None else excluded.get(reason, 0)
    return result


def cohort_comparison(cohort: Cohort) -> dict[str, Any]:
    reference = load_object(REFERENCE)
    observed = measured_counts(cohort)
    counts_report = {}
    for field, expected in reference["counts"].items():
        actual = observed[field]
        status = "BLOCKED" if actual is None else "PASS" if actual == expected else "FAIL"
        counts_report[field] = {"expected": expected, "observed": actual, "status": status}
    clinical = {"baseline": baseline(cohort)}
    checks = [
        Printed(1, path, value).compare(clinical)
        for path, value in reference["characteristics"].items()
    ]
    return {
        "source_sha256": reference["sha256"],
        "counts": counts_report,
        "characteristics": checks,
        "scope": "Aggregate agreement cannot establish participant identity or authorize data use.",
        "split_origin": (
            "supplied"
            if any(c.screen.split for c in cohort.register.included)
            else "engineering_seed"
        ),
        "repeat_subject_check": (
            "PASS" if all(c.screen.subject for c in cohort.register.included) else "BLOCKED"
        ),
    }
