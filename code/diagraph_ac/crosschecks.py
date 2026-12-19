from collections import Counter
from decimal import Decimal
from itertools import product
from pathlib import Path
from typing import Any

from .enrolment import END, EXCLUSIONS, SITES
from .narrative import Reading, readings

PHASES = ("silent", "visible")
LAG = "lag_analysis.prospective."
FLOW = "workflow."


def ratios(reading: Reading, denominator: int) -> list[int]:
    if denominator <= 0:
        raise ValueError("Empty denominator in printed distribution")
    return [i for i in range(denominator + 1) if reading.contains(Decimal(i) / denominator)]


def candidate_sums(groups: list[list[int]]) -> set[int]:
    totals = {0}
    for choices in groups:
        totals = {subtotal + n for subtotal in totals for n in choices}
    return totals


class SourceReview:
    def __init__(
        self, values: dict[str, Reading], cohort: dict[str, Any], tables: dict[str, Any]
    ) -> None:
        self.values = values
        self.counts: dict[str, int] = cohort["counts"]
        self.tables = tables
        self.records: dict[str, dict[str, Any]] = {}
        self.scored = self.counts["prospective.included"]
        self.eligible = self.counts["prospective.eligible"]
        self.events = self.counts["prospective.events"]
        self.confusion = {
            key: self.number(FLOW + "pooled.operating.counts." + key)
            for key in ("tp", "fp", "fn", "tn")
        }
        self.alerts = self.confusion["tp"] + self.confusion["fp"]

    def number(self, path: str) -> int:
        item = self.values[path]
        if not item.exact:
            raise ValueError("A rounded measurement cannot serve as an exact count")
        return int(item.amount)

    def record(self, name: str, valid: bool | None, **detail: Any) -> None:
        if name in self.records:
            raise ValueError("Duplicate arithmetic check")
        status = "BLOCKED" if valid is None else "PASS" if valid else "FAIL"
        self.records[name] = {"status": status, **detail}

    def rate(self, path: str, numerator: int, denominator: int) -> None:
        if denominator <= 0:
            self.record(path, None, denominator=denominator)
            return
        item = self.values[path]
        computed = Decimal(numerator) / denominator
        self.record(
            path,
            item.contains(computed),
            source_page=item.page,
            printed=item.printed,
            numerator=numerator,
            denominator=denominator,
            calculated_in_printed_units=float(computed * item.factor),
        )

    def coverage(self) -> None:
        self.record("eligible_population", self.eligible == self.number(FLOW + "pooled.eligible"))
        self.record("scored_population", self.scored == self.number(FLOW + "pooled.scored"))
        self.rate(FLOW + "pooled.coverage", self.scored, self.eligible)
        excluded = self.eligible - self.scored
        candidates = {}
        for phase in PHASES:
            n = self.counts[phase + ".included"]
            rate = self.values[f"workflow.phases.{phase}.coverage"]
            candidates[phase] = [
                m for m in range(n, n + excluded + 1) if rate.contains(Decimal(n) / m)
            ]
        feasible = [pair for pair in product(*candidates.values()) if sum(pair) == self.eligible]
        self.record(
            "phase_denominators", bool(feasible), possible=candidates, joint_solutions=len(feasible)
        )
        for reason in EXCLUSIONS:
            review = self.number("flow.strata.prospective_pooled.exclusions." + reason)
            source = self.counts["excluded." + reason]
            self.record("excluded." + reason, review == source, review=review, screening=source)

    def acquisition(self) -> None:
        by_site = [r["possible"] for r in self.tables["escalation_counts"]]
        site_sums = candidate_sums(by_site)
        by_phase = []
        for phase in PHASES:
            n = self.counts[phase + ".included"]
            base = "burden." + phase + "."
            possible = ratios(self.values[base + "escalation_rate"], n)
            by_phase.append(possible)
            means = [Decimal(4) + Decimal(4) * count / n for count in possible]
            label = self.values[base + "mean_zones"]
            self.record(
                base + "mean_zones",
                any(label.contains(m) for m in means),
                phase_n=n,
                extensions=possible,
                mean_zones=[float(x) for x in means],
                figure=label.printed,
            )
        prefix = "burden.prospective."
        pooled = set(ratios(self.values[prefix + "escalation_rate"], self.scored))
        phase_sums = candidate_sums(by_phase)
        joint = site_sums & phase_sums & pooled
        self.record(
            "extensions",
            bool(joint),
            site_totals=sorted(site_sums),
            phase_totals=sorted(phase_sums),
            pooled=sorted(pooled),
        )
        totals = [4 * self.scored + 4 * n for n in joint]
        full = 8 * self.scored
        for key in ("mean_zones", "fraction_saved"):
            target = self.values[prefix + key]
            computed = [
                Decimal(z) / self.scored if key == "mean_zones" else Decimal(full - z) / full
                for z in totals
            ]
            valid = any(target.contains(x) for x in computed) if joint else None
            self.record(
                prefix + key,
                valid,
                printed=target.printed,
                calculated=[float(x * target.factor) for x in computed],
            )

    def operating(self) -> None:
        reported = self.confusion
        candidates = self.tables["model_counts"]["adaptive"]["possible_counts"]
        self.record("table_three_vs_workflow", reported in candidates, counts=reported)
        self.record("scored_total", sum(reported.values()) == self.scored)
        self.record("failure_total", reported["tp"] + reported["fn"] == self.events)
        pooled = FLOW + "pooled."
        self.rate(pooled + "alert_rate_per_100", 100 * self.alerts, self.scored)
        self.rate(pooled + "operating.false_alerts_per_100", 100 * reported["fp"], self.scored)
        self.rate(pooled + "review_fraction", self.number(pooled + "under_review"), self.alerts)
        self.rate(pooled + "safety.missed_per_100", 100 * reported["fn"], self.scored)
        phases = [self.number(f"workflow.phases.{k}.safety.missed") for k in PHASES]
        missed = self.number(pooled + "safety.missed")
        self.record("phase_misses", sum(phases) == missed == reported["fn"])
        severity = {
            key: self.number(pooled + "safety.courses." + key)
            for key in ("uncomplicated", "delayed", "vasopressor", "prolonged")
        }
        self.record("classified_misses", sum(severity.values()) == missed, categories=severity)
        self.rate(FLOW + "per_site_month.scored", self.scored, len(SITES) * 10)
        self.rate(FLOW + "per_site_month.alerts", self.alerts, len(SITES) * 10)
        self.rate(FLOW + "alerts_per_site_day", self.alerts, len(SITES) * END)

    def response(self) -> None:
        root = FLOW + "response."
        n = self.number(root + "visible_n")
        alerts = self.number(root + "alerts")
        timely = self.number(root + "acknowledged")
        remaining = self.number(root + "not_acknowledged_in_30")
        changed = self.number(root + "changed")
        self.record("visible_population", n == self.counts["visible.included"])
        self.record("acknowledgements", timely + remaining == alerts <= n)
        self.rate(root + "fraction_acknowledged", timely, alerts)
        self.rate(root + "changed_fraction", changed, n)
        self.rate(root + "per_thousand", 1000 * changed, n)
        total = 0
        for action in ("imaging", "defer", "airway_plan", "other"):
            count = self.number(root + "actions." + action)
            total += count
            self.rate(root + "actions_per_thousand." + action, 1000 * count, n)
        self.record("action_categories", total == changed <= alerts, total=total, changed=changed)
        q1, median, q3 = [
            self.values[root + "decision_minutes." + key].amount for key in ("q1", "median", "q3")
        ]
        self.record("decision_quartiles", 0 <= q1 <= median <= q3)

    def expense(self) -> None:
        root = FLOW + "staffing."
        hourly = self.number(root + "usd_per_hour")
        factors = {
            "minutes_per_encounter": Decimal(hourly * self.scored) / 60,
            "total_hours": Decimal(hourly),
            "total_usd": Decimal(1),
            "usd_per_encounter": Decimal(self.scored),
            "usd_per_alert": Decimal(self.alerts),
            "usd_per_true_alert": Decimal(self.confusion["tp"]),
        }
        bounds = {}
        for key, factor in factors.items():
            item = self.values[root + key]
            lower = (item.amount - item.radius) * factor
            upper = (item.amount + item.radius) * factor
            bounds[key] = (lower, upper)
        floor = max(a for a, b in bounds.values())
        ceiling = min(b for a, b in bounds.values())
        self.record(
            "common_staff_cost",
            floor <= ceiling,
            minimum_usd=float(floor),
            maximum_usd=float(ceiling),
            implied_bounds={k: [float(a), float(b)] for k, (a, b) in bounds.items()},
        )

    def phase_lag(self) -> None:
        quintiles = [self.values[LAG + f"quintiles.groups.{i}.risk"] for i in range(5)]
        reversals = [
            i
            for i, (a, b) in enumerate(zip(quintiles, quintiles[1:]), 1)
            if a.amount - a.radius > b.amount + b.radius
        ]
        self.record(
            "nondecreasing_quintiles",
            not reversals,
            declines_after=reversals,
            percentages=[item.printed for item in quintiles],
        )
        sizes = []
        possible = []
        for i in range(3):
            prefix = LAG + f"preserved_tertiles.groups.{i}."
            size = self.number(prefix + "n")
            sizes.append(size)
            possible.append(ratios(self.values[prefix + "risk"], size))
        self.record(
            "preserved_total", sum(sizes) == self.number(LAG + "preserved_count"), sizes=sizes
        )
        events = self.number(LAG + "events")
        admissible = [group for group in product(*possible) if sum(group) == events]
        self.record("preserved_failures", bool(admissible), per_tertile=possible, joint=admissible)
        ratios_hl = [
            Decimal(high * sizes[0]) / (low * sizes[2])
            for low, middle, high in admissible
            if low > 0
        ]
        rr = self.values[LAG + "high_vs_low_rr"]
        self.record(
            "preserved_risk_ratio",
            any(rr.contains(r) for r in ratios_hl) if ratios_hl else None,
            calculated=[float(r) for r in ratios_hl],
            printed=rr.printed,
        )
        low, point, high = [
            self.values[LAG + "adjusted." + k].amount
            for k in ("ci95.0", "high_vs_low_or", "ci95.1")
        ]
        self.record("adjusted_interval_order", 0 < low <= point <= high)

    def results(self) -> dict[str, Any]:
        self.coverage()
        self.acquisition()
        self.operating()
        self.response()
        self.expense()
        self.phase_lag()
        totals = Counter(item["status"] for item in self.records.values())
        return {
            "scope": "Consistency of published aggregate quantities at their printed precision.",
            "readings_by_page": dict(Counter(str(item.page) for item in self.values.values())),
            "summary": dict(totals),
            "checks": self.records,
        }


def crosscheck(file: Path, cohort: dict[str, Any], tables: dict[str, Any]) -> dict[str, Any]:
    return SourceReview(readings(file), cohort, tables).results()
