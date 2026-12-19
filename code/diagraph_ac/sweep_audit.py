from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .endpoints import ratio
from .enrolment import PHASES, SITES, Register, Screen
from .sweeps import INITIAL, REGIONS, ZONES, measured_clips


@dataclass
class ClipLedger:
    screened: Screen
    received: int = 0
    valid: Counter[int] = field(default_factory=Counter)

    def add(self, region: int, usable: bool) -> None:
        self.received += 1
        if usable:
            self.valid[region] += 1

    def complete(self, minimum: int, initial: bool) -> bool:
        zones = INITIAL if initial else tuple(range(8))
        return all(self.valid[z] >= minimum for z in zones)

    def state(self) -> str:
        if not self.received:
            return "absent"
        if not self.complete(1, True):
            return "partial_initial"
        if not self.complete(3, True):
            return "initial_missing_repeats"
        if not self.complete(1, False):
            return "initial_only_or_partial_extension"
        if not self.complete(3, False):
            return "extension_missing_repeats"
        return "all_triplicates"


def classify(file: Path, roster: Register) -> list[ClipLedger]:
    ledgers = {s.key: ClipLedger(s) for s in roster.eligible}
    for key, region, _, values in measured_clips(file, roster):
        ledgers[key].add(region, values is not None)
    return list(ledgers.values())


def symmetry(rows_for_group: list[ClipLedger], region: int) -> dict[str, int]:
    right = region
    left = region + 4
    tally = Counter((row.valid[right] > 0, row.valid[left] > 0) for row in rows_for_group)
    return {
        "paired": tally[True, True],
        "right_only": tally[True, False],
        "left_only": tally[False, True],
        "neither": tally[False, False],
    }


def acquisition_group(ledgers: list[ClipLedger]) -> dict[str, Any]:
    counts = Counter(item.state() for item in ledgers)
    total = len(ledgers)
    received = sum(entry.received for entry in ledgers)
    valid = sum(sum(entry.valid.values()) for entry in ledgers)
    complete = {}
    region_counts = {}
    for tier, initial in (("initial", True), ("full", False)):
        at_least_one = sum(item.complete(1, initial) for item in ledgers)
        triplets = sum(item.complete(3, initial) for item in ledgers)
        complete[tier] = {
            "with_valid_clip": at_least_one,
            "with_triplets": triplets,
            "fraction_with_valid_clip": ratio(at_least_one, total),
            "fraction_with_triplets": ratio(triplets, total),
        }
    for index, (side, zone) in enumerate(REGIONS):
        repetitions = Counter(item.valid[index] for item in ledgers)
        region_counts[side + "_" + zone] = {str(i): repetitions[i] for i in range(4)}
    return {
        "n": total,
        "received": received,
        "valid": valid,
        "invalid": received - valid,
        "states": dict(counts),
        "completion": complete,
        "valid_repetitions": region_counts,
        "bilateral": {zone: symmetry(ledgers, i) for i, zone in enumerate(ZONES)},
    }


def missingness(ledgers: list[ClipLedger]) -> dict[str, Any]:
    eligible = len(ledgers)
    transfers = sum(s.screened.disposition == "transfer_failure" for s in ledgers)
    missing = sum(not s.received for s in ledgers)
    confirmed = sum(s.complete(1, True) for s in ledgers)
    unknown = sum(not s.received and s.screened.disposition != "sweep_incomplete" for s in ledgers)
    low = ratio(confirmed, eligible)
    high = ratio(confirmed + unknown, eligible)
    if low is None or high is None or low < 0.8 <= high:
        evidence = None
    else:
        evidence = high < 0.8
    return {
        "eligible": eligible,
        "no_acquisition_rows": missing,
        "transfer_failures": transfers,
        "initial_coverage_lower": low,
        "initial_coverage_upper": high,
        "below_80_percent": evidence,
        "transfer_above_5_percent": transfers / eligible > 0.05 if eligible else None,
    }


def audit_sweeps(file: Path, roster: Register) -> dict[str, Any]:
    records = classify(file, roster)
    included = [entry for entry in records if entry.screened.included]
    prospective = [entry for entry in records if entry.screened.prospective]
    reasons = {}
    for reason in sorted({r.screened.disposition for r in prospective}):
        selected = [r for r in prospective if r.screened.disposition == reason]
        reasons[reason] = acquisition_group(selected)
    phases = {}
    for phase in PHASES:
        phases[phase] = acquisition_group([r for r in included if r.screened.phase == phase])
    by_site = {}
    for site in SITES:
        site_rows = [entry for entry in prospective if entry.screened.site == site]
        by_site[site] = missingness(site_rows)
    return {
        "included": acquisition_group(included),
        "included_by_phase": phases,
        "prospective_site_bounds": by_site,
        "by_disposition": reasons,
        "discrepancies": {
            "included_without_initial": sum(not s.complete(1, True) for s in included),
            "included_without_triplicates": sum(not s.complete(3, False) for s in included),
            "recorded_incomplete_but_observed_initial": sum(
                s.complete(1, True)
                for s in prospective
                if s.screened.disposition == "sweep_incomplete"
            ),
        },
    }
