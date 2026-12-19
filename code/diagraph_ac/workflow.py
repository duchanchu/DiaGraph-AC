from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .endpoints import Outcomes, operating_point, ratio, table
from .enrolment import END, SITES, Encounter, Register
from .records import Row, choice, code, count, flag, number, rows
from .surveillance import monitor

AUDIT = (
    "encounter",
    "logged_risk",
    "zones",
    "seconds",
    "review",
    "ack_min",
    "action",
    "action_min",
    "course",
    "arrest",
    "death",
    "duplicates",
    "blocked_link",
    "wrong_person",
    "minutes",
)
ACTIONS = ("none", "imaging", "defer", "airway_plan", "other")
COURSES = ("none", "uncomplicated", "delayed", "vasopressor", "prolonged", "other")


@dataclass(frozen=True)
class Entry:
    case: Encounter
    risk: float
    zones: int
    seconds: float | None
    review: bool
    acknowledgement: float | None
    action: str
    decision_minutes: float | None
    course: str
    arrest: bool
    death: bool
    duplicates: int
    blocked: bool
    wrong: bool
    staff_minutes: float

    @property
    def timely(self) -> bool:
        return self.acknowledgement is not None and self.acknowledgement <= 30

    @property
    def visible(self) -> bool:
        return self.case.screen.phase == "visible"

    @property
    def action_taken(self) -> bool:
        return self.action != "none"


def optional_duration(row: Row, name: str) -> float | None:
    return number(row, name, 0) if row[name] else None


def parse_log(case: Encounter, row: Row, t: float) -> Entry:
    risk = number(row, "logged_risk", 0, 1)
    zones = count(row, "zones")
    if zones not in (4, 8):
        raise ValueError("Unexpected logged sweep size")
    ack = optional_duration(row, "ack_min")
    decision = optional_duration(row, "action_min")
    action = choice(row, "action", ACTIONS)
    if case.screen.phase != "visible" or risk < t:
        if ack is not None or action != "none" or decision is not None:
            raise ValueError("Response without a visible alert")
    if action == "none" and decision is not None:
        raise ValueError("Decision timestamp lacks documented action")
    course = choice(row, "course", COURSES)
    if (course != "none") != (risk < t and case.failed):
        raise ValueError("Missed event course inconsistent with endpoint")
    return Entry(
        case,
        risk,
        zones,
        optional_duration(row, "seconds"),
        flag(row, "review"),
        ack,
        action,
        decision,
        course,
        flag(row, "arrest"),
        flag(row, "death"),
        count(row, "duplicates"),
        flag(row, "blocked_link"),
        flag(row, "wrong_person"),
        number(row, "minutes", 0),
    )


def read_log(file: Path, register: Register, t: float) -> list[Entry]:
    expected = {c.screen.key: c for c in register.included if c.screen.prospective}
    entries = []
    for row in rows(file, AUDIT):
        key = code(row, "encounter")
        if key not in expected:
            raise ValueError("Duplicate or unpaired workflow entry")
        entries.append(parse_log(expected.pop(key), row, t))
    if expected or not entries:
        raise ValueError("Incomplete prospective audit")
    return sorted(entries, key=lambda item: item.case.screen.day)


def durations(data: list[float | None]) -> dict[str, Any]:
    values = [d for d in data if d is not None]
    if not values:
        return {"available": 0, "missing": len(data)}
    q1, median, q3, p95 = np.percentile(values, [25, 50, 75, 95])
    return {
        "available": len(values),
        "missing": len(data) - len(values),
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "p95": float(p95),
    }


def audit_sample(entries: list[Entry]) -> Outcomes:
    return Outcomes.check([e.case.failed for e in entries], [e.risk for e in entries])


def staffing(entries: list[Entry], alerts: int, tp: int, rate: float) -> dict[str, Any]:
    minutes = sum(item.staff_minutes for item in entries)
    hours = minutes / 60
    cost = rate * hours
    return {
        "minutes_per_encounter": minutes / len(entries),
        "total_hours": hours,
        "usd_per_hour": rate,
        "total_usd": cost,
        "usd_per_encounter": cost / len(entries),
        "usd_per_alert": ratio(cost, alerts),
        "usd_per_true_alert": ratio(cost, tp),
    }


def action_counts(entries: list[Entry], t: float) -> dict[str, Any]:
    visible = [e for e in entries if e.visible]
    alerts = [e for e in visible if e.risk >= t]
    acted = [e for e in alerts if e.action_taken]
    acknowledged = sum(e.timely for e in alerts)
    groups = Counter(e.action for e in acted)
    return {
        "visible_n": len(visible),
        "alerts": len(alerts),
        "acknowledged": acknowledged,
        "fraction_acknowledged": ratio(acknowledged, len(alerts)),
        "not_acknowledged_in_30": len(alerts) - acknowledged,
        "changed": len(acted),
        "changed_fraction": ratio(len(acted), len(visible)),
        "per_thousand": ratio(1000 * len(acted), len(visible)),
        "actions": dict(groups),
        "actions_per_thousand": {k: ratio(1000 * v, len(visible)) for k, v in groups.items()},
        "decision_minutes": durations([e.decision_minutes for e in acted]),
    }


def safety(entries: list[Entry], t: float) -> dict[str, Any]:
    missed = [e for e in entries if e.risk < t and e.case.failed]
    missed_rate = 100 * len(missed) / len(entries)
    return {
        "missed": len(missed),
        "missed_per_100": missed_rate,
        "above_reported_boundary": missed_rate > 2.2,
        "courses": dict(Counter(item.course for item in missed)),
        "arrests": sum(item.arrest for item in missed),
        "deaths": sum(item.death for item in missed),
        "duplicate_cards": sum(item.duplicates for item in entries),
        "delayed_displays": sum(
            item.seconds is not None and item.seconds > 300 for item in entries
        ),
        "blocked_linkages": sum(item.blocked for item in entries),
        "wrong_linkages": sum(item.wrong for item in entries),
    }


def audit_group(entries: list[Entry], t: float, eligible: int) -> dict[str, Any]:
    if not entries:
        return {"eligible": eligible, "scored": 0, "coverage": ratio(0, eligible)}
    sample = audit_sample(entries)
    alerts = [e for e in entries if e.risk >= t]
    count_review = sum(e.review for e in alerts)
    return {
        "eligible": eligible,
        "scored": len(entries),
        "coverage": len(entries) / eligible,
        "alert_rate_per_100": 100 * len(alerts) / len(entries),
        "under_review": count_review,
        "review_fraction": ratio(count_review, len(alerts)),
        "discrimination": sample.discrimination(),
        "operating": operating_point(sample, t),
        "safety": safety(entries, t),
        "latency_seconds": durations([e.seconds for e in entries]),
        "escalation": sum(e.zones == 8 for e in entries) / len(entries),
        "mean_zones": sum(e.zones for e in entries) / len(entries),
    }


def audit(file: Path, register: Register, t: float) -> dict[str, Any]:
    entries = read_log(file, register, t)
    eligible = [s for s in register.eligible if s.prospective]
    pooled = audit_group(entries, t, len(eligible))
    phases = {}
    sites = {}
    for phase in ("silent", "visible"):
        subset = [e for e in entries if e.case.screen.phase == phase]
        phases[phase] = audit_group(subset, t, sum(s.phase == phase for s in eligible))
    for site in SITES:
        subset = [e for e in entries if e.case.screen.site == site]
        base = [s for s in eligible if s.site == site]
        groups = Counter(s.disposition for s in base)
        result = audit_group(subset, t, len(base))
        transfer = ratio(groups["transfer_failure"], len(base))
        complete = ratio(len(base) - groups["sweep_incomplete"], len(base))
        result.update(
            {
                "transfer_failure_rate": transfer,
                "initial_completion_proxy": complete,
                "transfer_over_5pct": None if transfer is None else transfer > 0.05,
                "completion_under_80pct": None if complete is None else complete < 0.8,
            }
        )
        sites[site] = result
    sample = audit_sample(entries)
    counts = table(sample, t)
    alerts = counts.tp + counts.fp
    days = np.asarray([e.case.screen.day for e in entries], dtype=np.int64)
    errors = sum(e.wrong for e in entries)
    return {
        "pooled": pooled,
        "phases": phases,
        "sites": sites,
        "safety_monitoring": monitor(sample, days, END, errors),
        "response": action_counts(entries, t),
        "staffing": staffing(entries, alerts, counts.tp, 42.0),
        "per_site_month": {"scored": len(entries) / 30, "alerts": alerts / 30},
        "alerts_per_site_day": alerts / (len(SITES) * END),
    }
