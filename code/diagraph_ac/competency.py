from pathlib import Path
from typing import Any

from .endpoints import ratio
from .enrolment import SITES
from .records import choice, count, rows

TRAINING_COLUMNS = ("site", "session_minutes", "participants", "first_pass", "passed_after_repeat")


def attainment(n: int, first: int, repeated: int) -> dict[str, Any]:
    if not 0 <= first <= repeated <= n:
        raise ValueError("Inconsistent competency totals")
    return {
        "participants": n,
        "first_pass": first,
        "cumulative_pass": repeated,
        "repeat_required": n - first,
        "additional_passes": repeated - first,
        "first_pass_rate": ratio(first, n),
        "final_pass_rate": ratio(repeated, n),
        "recovery_rate": ratio(repeated - first, n - first),
    }


def competency(file: Path) -> dict[str, Any]:
    reports = {}
    for row in rows(file, TRAINING_COLUMNS):
        site = choice(row, "site", (*SITES, "pooled"))
        if site in reports:
            raise ValueError("Repeated training site")
        if count(row, "session_minutes") != 90:
            raise ValueError("Session duration differs from study protocol")
        reports[site] = attainment(
            count(row, "participants", 1),
            count(row, "first_pass"),
            count(row, "passed_after_repeat"),
        )
    if not reports:
        raise ValueError("No training session totals")
    if "pooled" in reports:
        if len(reports) != 1:
            raise ValueError("Choose pooled or site-level training totals")
        return {"pooled": reports["pooled"]}
    total = sum(info["participants"] for info in reports.values())
    passed = sum(info["first_pass"] for info in reports.values())
    final = sum(info["cumulative_pass"] for info in reports.values())
    return {"sites": reports, "pooled": attainment(total, passed, final)}
