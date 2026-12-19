from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .records import Row, choice, code, count, flag, number, rows

CLINICAL = (
    "age",
    "male",
    "bmi",
    "sofa",
    "rsbi",
    "pf_ratio",
    "paco2",
    "ventilation_days",
    "copd",
    "heart_failure",
    "neuromuscular",
    "fluid_l",
    "sedation",
    "cuff_leak",
)
BINARY = ("male", "copd", "heart_failure", "neuromuscular")
FIELDS = (
    "encounter",
    "person",
    "site",
    "year",
    "month",
    "day",
    "planned",
    "tracheostomy",
    "died_before",
    "followup_h",
    "reintubation_h",
    "disposition",
    "lag_ms",
    *CLINICAL,
)
EXCLUSIONS = ("sweep_incomplete", "outside_window", "transfer_failure")
SITES = ("A", "B", "C")
PHASES = ("retrospective", "silent", "visible")
ANCHOR = date(2026, 1, 1)
END = (date(2026, 11, 1) - ANCHOR).days


@dataclass(frozen=True)
class Screen:
    key: str
    subject: str
    site: str
    phase: str
    day: int
    disposition: str
    split: str = ""

    @property
    def prospective(self) -> bool:
        return self.phase != "retrospective"

    @property
    def included(self) -> bool:
        return self.disposition == "included"


@dataclass(frozen=True)
class Encounter:
    screen: Screen
    values: tuple[float, ...]
    lag_ms: float
    failed: bool

    def feature(self, name: str) -> float:
        return self.values[CLINICAL.index(name)]


@dataclass(frozen=True)
class Register:
    included: tuple[Encounter, ...]
    eligible: tuple[Screen, ...]
    exclusions: dict[str, int]
    screening_known: bool = True

    def flow(self) -> dict[str, Any]:
        groups: dict[str, Any] = {}
        for phase in (*PHASES, "prospective"):
            for site in (*SITES, "pooled"):
                subset = [
                    s
                    for s in self.eligible
                    if (s.site == site or site == "pooled")
                    and (s.phase == phase or phase == "prospective" and s.prospective)
                ]
                keys = {s.key for s in subset if s.included}
                events = sum(c.failed for c in self.included if c.screen.key in keys)
                causes = Counter(s.disposition for s in subset if not s.included)
                groups[f"{phase}_{site}"] = {
                    "eligible": len(subset) if self.screening_known else None,
                    "included": len(keys),
                    "events": events,
                    "coverage": (
                        len(keys) / len(subset) if subset and self.screening_known else None
                    ),
                    "exclusions": dict(causes) if self.screening_known else None,
                }
        return {
            "screening_known": self.screening_known,
            "screen_failures": self.exclusions if self.screening_known else None,
            "strata": groups,
        }


def phase_for(year: int, month: int) -> str:
    if not 1 <= month <= 12:
        raise ValueError("Invalid study month")
    if 2021 <= year <= 2025:
        return "retrospective"
    if year != 2026 or month > 10:
        raise ValueError("Outside study calendar")
    return "silent" if month <= 6 else "visible"


def screen_failure(row: Row) -> str | None:
    if number(row, "age", 0) < 18:
        return "age"
    if number(row, "ventilation_days", 0) < 1:
        return "ventilation"
    if not flag(row, "planned"):
        return "unplanned"
    if flag(row, "tracheostomy"):
        return "tracheostomy"
    if flag(row, "died_before"):
        return "died_before"
    return None


def endpoint(row: Row) -> bool:
    duration = number(row, "followup_h", 0)
    elapsed = number(row, "reintubation_h", 0) if row["reintubation_h"] else None
    if elapsed is not None and elapsed <= 48:
        if elapsed > duration:
            raise ValueError("Event outside observed follow-up")
        return True
    if duration < 48:
        raise ValueError("Incomplete outcome ascertainment")
    return False


def make_screen(row: Row, key: str) -> Screen:
    phase = phase_for(count(row, "year"), count(row, "month"))
    if phase == "retrospective":
        if row["day"]:
            raise ValueError("Prospective day offset on historical record")
        offset = -1
        allowed: tuple[str, ...] = ("included",)
    else:
        offset = count(row, "day", 0, END - 1)
        if (ANCHOR + timedelta(days=offset)).month != count(row, "month"):
            raise ValueError("Study day and month disagree")
        allowed = ("included", *EXCLUSIONS)
    return Screen(
        key,
        code(row, "person"),
        choice(row, "site", SITES),
        phase,
        offset,
        choice(row, "disposition", allowed),
    )


def clinical(row: Row) -> tuple[float, ...]:
    values = []
    for name in CLINICAL:
        if name in BINARY:
            value = float(flag(row, name))
        elif name in {"fluid_l", "sedation"}:
            value = number(row, name)
        else:
            value = number(row, name, 0)
        values.append(value)
    return tuple(values)


def read_register(file: Path) -> Register:
    seen: set[str] = set()
    people: set[str] = set()
    exclusions: Counter[str] = Counter()
    eligible = []
    cases = []
    for row in rows(file, FIELDS):
        key = code(row, "encounter")
        if key in seen:
            raise ValueError("Repeated encounter")
        seen.add(key)
        failure = screen_failure(row)
        if failure:
            exclusions[failure] += 1
            continue
        screen = make_screen(row, key)
        if screen.subject in people:
            raise ValueError("Repeated person requires grouped adjudication")
        people.add(screen.subject)
        eligible.append(screen)
        if screen.included:
            cases.append(Encounter(screen, clinical(row), number(row, "lag_ms", 0), endpoint(row)))
    if not cases:
        raise ValueError("No included encounters")
    return Register(
        tuple(sorted(cases, key=lambda c: c.screen.key)), tuple(eligible), dict(exclusions)
    )
