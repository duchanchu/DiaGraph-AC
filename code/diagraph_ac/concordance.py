from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .comparisons import Panel
from .enrolment import SITES
from .partition import Cohort
from .protocol import Study
from .workflow import Entry, read_log


@dataclass(frozen=True)
class Comparison:
    observed: float
    calculated: float
    booked: int
    selected: int
    event: bool
    site: str
    phase: str

    @property
    def absolute_error(self) -> float:
        return abs(self.observed - self.calculated)

    @property
    def additional(self) -> int:
        return self.selected - self.booked

    def alert_transition(self, t: float) -> str:
        if self.observed >= t:
            return "both" if self.calculated >= t else "logged_only"
        return "calculated_only" if self.calculated >= t else "neither"


@dataclass(frozen=True)
class Transitions:
    both: int
    logged_only: int
    calculated_only: int
    neither: int

    def agreement(self) -> float | None:
        agreed = self.both + self.neither
        total = agreed + self.logged_only + self.calculated_only
        return agreed / total if total else None


def join(entries: list[Entry], cohort: Cohort, panel: Panel) -> list[Comparison]:
    prospective = {
        row.screen.key: i
        for i, row in enumerate(cohort.register.included)
        if row.screen.prospective
    }
    assembled = []
    adaptive = panel.adaptive
    if len(cohort.raw) != len(adaptive.probability):
        raise ValueError("Evaluation population mismatch")
    for record in entries:
        case = record.case
        if case.screen.key not in prospective:
            raise ValueError("Unpaired encounter in workflow comparison")
        i = prospective.pop(case.screen.key)
        if bool(cohort.raw.target[i]) != case.failed:
            raise ValueError("Inconsistent outcome linkage")
        derived = float(adaptive.probability[i])
        if not np.isfinite(derived) or not 0 <= derived <= 1:
            raise ValueError("Invalid paired risk")
        assembled.append(
            Comparison(
                record.risk,
                derived,
                record.zones,
                int(adaptive.zones[i]),
                case.failed,
                case.screen.site,
                case.screen.phase,
            )
        )
    if prospective:
        raise ValueError("Missing workflow entries")
    return assembled


def transition_table(records: list[Comparison], threshold: float) -> dict[str, Any]:
    codes = [row.alert_transition(threshold) for row in records]
    changes = Transitions(
        codes.count("both"),
        codes.count("logged_only"),
        codes.count("calculated_only"),
        codes.count("neither"),
    )
    return {"cells": asdict(changes), "agreement": changes.agreement()}


def agreement_group(records: list[Comparison], threshold: float) -> dict[str, Any]:
    if not records:
        return {"n": 0}
    delta = [row.calculated - row.observed for row in records]
    absolute = [row.absolute_error for row in records]
    q1, median, upper = np.percentile(absolute, [25, 50, 75])
    more = sum(row.additional > 0 for row in records)
    fewer = sum(row.additional < 0 for row in records)
    same = len(records) - more - fewer
    events = [row for row in records if row.event]
    nonevents = [row for row in records if not row.event]
    return {
        "n": len(records),
        "events": len(events),
        "risk_difference": {
            "mean_signed": float(np.mean(delta)),
            "mean_absolute": float(np.mean(absolute)),
            "q1_absolute": float(q1),
            "median_absolute": float(median),
            "q3_absolute": float(upper),
            "maximum_absolute": max(absolute),
        },
        "alerts": transition_table(records, threshold),
        "in_events": transition_table(events, threshold),
        "in_nonevents": transition_table(nonevents, threshold),
        "zones": {
            "more": more,
            "fewer": fewer,
            "same": same,
            "difference": sum(row.additional for row in records),
        },
    }


def agreement(file: Path, cohort: Cohort, panel: Panel, study: Study) -> dict[str, Any]:
    t = study.reported.risk
    entries = read_log(file, cohort.register, t)
    pairs = join(entries, cohort, panel)
    phases = {}
    for phase in ("silent", "visible"):
        phases[phase] = agreement_group([item for item in pairs if item.phase == phase], t)
    sites = {}
    for site in SITES:
        sites[site] = agreement_group([item for item in pairs if item.site == site], t)
    return {
        "scope": "Engineering comparison of historical records and fitted cohort estimates",
        "pooled": agreement_group(pairs, t),
        "phases": phases,
        "sites": sites,
    }
