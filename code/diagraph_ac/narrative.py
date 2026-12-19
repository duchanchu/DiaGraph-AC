import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from .article import manuscript


@dataclass(frozen=True)
class Reading:
    page: int
    path: str
    printed: str
    exact: bool

    @property
    def amount(self) -> Decimal:
        return Decimal(self.printed.rstrip("%"))

    @property
    def factor(self) -> int:
        return 100 if self.printed.endswith("%") else 1

    @property
    def radius(self) -> Decimal:
        if self.exact:
            return Decimal(0)
        precision = len(self.printed.rstrip("%").partition(".")[2])
        return Decimal("0.5").scaleb(-precision)

    def contains(self, measurement: Decimal) -> bool:
        return abs(measurement * self.factor - self.amount) <= self.radius

    def compare(self, report: dict[str, Any]) -> dict[str, Any]:
        item: dict[str, Any] = {
            "page": self.page,
            "field": self.path,
            "printed": self.printed,
            "status": "NOT_RUN",
        }
        part: Any = report
        for key in self.path.split("."):
            if isinstance(part, list) and key.isdecimal() and int(key) < len(part):
                part = part[int(key)]
            elif isinstance(part, dict) and key in part:
                part = part[key]
            else:
                return item
        if part is None:
            item["status"] = "BLOCKED"
            return item
        if type(part) not in (float, int):
            raise ValueError("Expected a numerical summary field")
        observed = Decimal(str(part))
        if not observed.is_finite():
            raise ValueError("Nonfinite summary field")
        item["observed"] = part
        item["status"] = "PASS" if self.contains(observed) else "FAIL"
        return item


class Section:
    def __init__(self, pages: list[str], page: int, root: str) -> None:
        content = pages[page - 1].replace("-\n", "")
        self.text = " ".join(content.split())
        self.root = root
        self.page = page
        self.values: list[Reading] = []

    def record(self, key: str, raw: str, exact: bool) -> None:
        text = raw.replace(",", "")
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?%?", text):
            raise ValueError("Unexpected numerical format in manuscript")
        if exact and not text.isdecimal():
            raise ValueError("Expected an integer in manuscript")
        self.values.append(Reading(self.page, self.root + "." + key, text, exact))

    def read(self, pattern: str, fields: str, *, exact: bool = False) -> None:
        matches = list(re.finditer(pattern, self.text))
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous statement on page {self.page}")
        for name, value in zip(fields.split(), matches[0].groups(), strict=True):
            self.record(name, value, exact)


def acquisition_readings(pages: list[str]) -> list[Reading]:
    burden = Section(pages, 5, "burden")
    burden.read(
        r"Escalation occurred in ([\d.]+%) of prospective encounters "
        r"\(([\d.]+%) in silent mode and ([\d.]+%) in visible mode\)",
        "prospective.escalation_rate silent.escalation_rate visible.escalation_rate",
    )
    burden.read(
        r"mean acquisition was ([\d.]+) of 8 zones. Despite using ([\d.]+%) fewer zones",
        "prospective.mean_zones prospective.fraction_saved",
    )
    phase = Section(pages, 8, "burden")
    panel = phase.text.partition("Test-time compute allocation")[2].partition("Score latency")[0]
    labels = re.findall(r"\b\d\.\d{2}\b", panel)
    for name, value in zip(("silent", "visible"), labels, strict=True):
        phase.record(name + ".mean_zones", value, False)
    return burden.values + phase.values


def lag_readings(pages: list[str]) -> list[Reading]:
    lag = Section(pages, 5, "lag_analysis.prospective")
    lag.read(
        r"bilateral phase-lag quintiles: ([\d.]+%), ([\d.]+%), ([\d.]+%), "
        r"([\d.]+%) and ([\d.]+%) from the first",
        " ".join(f"quintiles.groups.{k}.risk" for k in range(5)),
    )
    lag.read(r"mean at least 25%; n = (\d+); (\d+) events", "preserved_count events", exact=True)
    lag.read(
        r"risk ratio of ([\d.]+) and an adjusted odds ratio of ([\d.]+) "
        r"\(95% CI ([\d.]+)–([\d.]+); p = ([\d.]+)\)",
        "high_vs_low_rr adjusted.high_vs_low_or adjusted.ci95.0 adjusted.ci95.1 adjusted.p_two_sided",
    )
    figure = Section(pages, 7, "lag_analysis.prospective.preserved_tertiles.groups")
    chart = pages[6].partition("Fig. 3")[0].splitlines()
    split = next(line.index("Signal within") for line in chart if "Signal within" in line)
    right = " ".join(" ".join(line[split:] for line in chart).split())
    labels = re.findall(r"(\d+\.\d+%) \(n=(\d+)\)", right)
    for i, (rate, size) in zip((2, 1, 0), labels, strict=True):
        figure.record(f"{i}.n", size, True)
        figure.record(f"{i}.risk", rate, False)
    historical = Section(pages, 5, "lag_analysis.retrospective")
    historical.read(
        r"high-lag tertile had ([\d.]+%) risk versus ([\d.]+%) in the low-lag tertile",
        "preserved_tertiles.groups.2.risk preserved_tertiles.groups.0.risk",
    )
    historical.read(r"in the low-lag tertile \(n = ([\d,]+)\)", "preserved_count", exact=True)
    return lag.values + figure.values + historical.values


def reach_readings(pages: list[str]) -> list[Reading]:
    flow = Section(pages, 7, "workflow")
    flow.read(
        r"months: ([\d,]+) eligible encounters occurred and ([\d,]+) received a score",
        "pooled.eligible pooled.scored",
        exact=True,
    )
    flow.read(
        r"([\d.]+%) coverage; ([\d.]+%) in silent mode and ([\d.]+%) in visible mode",
        "pooled.coverage phases.silent.coverage phases.visible.coverage",
    )
    flow.read(r"Overall, (\d+)/\d+ alerts", "pooled.under_review", exact=True)
    flow.read(r"alerts \(([\d.]+%)\) landed", "pooled.review_fraction")
    flow.read(
        r"At ([\d.]+) scored encounters per site per month, ([\d.]+) alerts per 100 encounters is "
        r"([\d.]+) alerts per site per month \(([\d.]+) per day\)",
        "per_site_month.scored pooled.alert_rate_per_100 per_site_month.alerts alerts_per_site_day",
    )
    flow.read(
        r"with (\d+) true positives, (\d+) false positives, (\d+) missed failures and (\d+) true negatives",
        " ".join("pooled.operating.counts." + k for k in ("tp", "fp", "fn", "tn")),
        exact=True,
    )
    return flow.values


def response_readings(pages: list[str]) -> list[Reading]:
    cascade = Section(pages, 7, "workflow.response")
    cascade.read(
        r"visible phase, (\d+) of (\d+) alerts",
        "acknowledged alerts",
        exact=True,
    )
    cascade.read(r"alerts \(([\d.]+%)\) were acknowledged", "fraction_acknowledged")
    cascade.read(
        r"management changed in (\d+) of (\d+) encounters", "changed visible_n", exact=True
    )
    cascade.read(r"encounters \(([\d.]+%)\), including", "changed_fraction")
    actions = (
        r"(\d+) additional diaphragm imaging requests, (\d+) deferred extubations, "
        r"(\d+) changes to the spontaneous-breathing or airway plan and (\d+) other documented actions"
    )
    fields = ("imaging", "defer", "airway_plan", "other")
    cascade.read("including " + actions, " ".join("actions." + a for a in fields), exact=True)
    cascade.read(
        r"corresponded to (\d+) management changes, " + actions,
        "per_thousand " + " ".join("actions_per_thousand." + a for a in fields),
    )
    cascade.read(
        r"decision from alert was (\d+) minutes \(IQR (\d+)–\s*(\d+)\)",
        "decision_minutes.median decision_minutes.q1 decision_minutes.q3",
    )
    return cascade.values


def cost_readings(pages: list[str]) -> list[Reading]:
    expense = Section(pages, 7, "workflow.staffing")
    expense.read(
        r"required ([\d.]+) additional staff minutes per scored encounter, or "
        r"([\d.]+) hours and USD ([\d,]+) over",
        "minutes_per_encounter total_hours total_usd",
    )
    expense.read(r"blended USD (\d+) per hour", "usd_per_hour", exact=True)
    expense.read(
        r"equivalent to USD ([\d.]+) per scored encounter, USD ([\d.]+) per alert and "
        r"USD ([\d.]+) per true-positive alert",
        "usd_per_encounter usd_per_alert usd_per_true_alert",
    )
    return expense.values


def safety_readings(pages: list[str]) -> list[Reading]:
    missed = Section(pages, 8, "workflow")
    missed.read(
        r"identified (\d+) missed failures \((\d+) silent mode, (\d+) visible mode\)",
        "pooled.safety.missed phases.silent.safety.missed phases.visible.safety.missed",
        exact=True,
    )
    missed.read(
        r"([\d.]+) false positive alerts per 100 encounters and ([\d.]+) missed failures per 100",
        "pooled.operating.false_alerts_per_100 pooled.safety.missed_per_100",
    )
    missed.read(
        r"(\d+) reintubated without complication within 12 hours, (\d+) with reintubation delayed "
        r"to 12–24 hours, (\d+) requiring vasopressor escalation and (\d+) with ventilation prolonged",
        " ".join(
            "pooled.safety.courses." + k
            for k in ("uncomplicated", "delayed", "vasopressor", "prolonged")
        ),
        exact=True,
    )
    review = Section(pages, 9, "workflow")
    review.read(
        r"(\d+) duplicate cards, (\d+) displays delayed beyond 5 minutes, "
        r"(\d+) wrong-bed linkages blocked before display and (\d+) alerts not acknowledged",
        "pooled.safety.duplicate_cards pooled.safety.delayed_displays "
        "pooled.safety.blocked_linkages response.not_acknowledged_in_30",
        exact=True,
    )
    omissions = Section(pages, 9, "flow.strata.prospective_pooled.exclusions")
    omissions.read(
        r"review found (\d+) encounters without a complete sweep, (\d+) requested "
        r"outside the scoring window, (\d+) image-transfer failures",
        "sweep_incomplete outside_window transfer_failure",
        exact=True,
    )
    return missed.values + review.values + omissions.values


def readings(file: Path) -> dict[str, Reading]:
    pages = manuscript(file)
    sections = (
        acquisition_readings,
        lag_readings,
        reach_readings,
        response_readings,
        cost_readings,
        safety_readings,
    )
    results = {}
    for read in sections:
        for item in read(pages):
            if item.path in results:
                raise ValueError("Duplicate manuscript statement")
            results[item.path] = item
    return results


def narrative_comparison(file: Path, report: dict[str, Any]) -> dict[str, Any]:
    checks = [value.compare(report) for value in readings(file).values()]
    summary = {
        key: sum(c["status"] == key for c in checks)
        for key in ("PASS", "FAIL", "BLOCKED", "NOT_RUN")
    }
    return {"summary": summary, "fields": checks}
