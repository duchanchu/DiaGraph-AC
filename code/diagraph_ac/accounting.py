import math
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Finding:
    location: str
    quantity: str
    observed: float | None
    expected: float | None


@dataclass
class Book:
    checked: int = 0
    failed: list[Finding] = field(default_factory=list)

    def compare(
        self, location: str, quantity: str, observed: float | None, expected: float | None
    ) -> None:
        self.checked += 1
        if observed is None or expected is None:
            agree = observed is expected
        else:
            agree = math.isclose(observed, expected, rel_tol=1e-9, abs_tol=1e-12)
        if not agree:
            self.failed.append(Finding(location, quantity, observed, expected))

    def finish(self) -> dict[str, Any]:
        return {
            "status": "FAIL" if self.failed else "PASS" if self.checked else "NOT_RUN",
            "checked": self.checked,
            "disagreements": [asdict(row) for row in self.failed],
        }


def fractions(book: Book, where: str, operating: dict[str, Any], n: int, events: int) -> None:
    cells = operating["counts"]
    detected = cells["tp"]
    missed = cells["fn"]
    spurious = cells["fp"]
    correct = cells["tn"]
    total = detected + missed + spurious + correct
    book.compare(where, "n", n, total)
    book.compare(where, "events", events, detected + missed)
    for quantity, positive, negative in (
        ("sensitivity", detected, missed),
        ("specificity", correct, spurious),
        ("ppv", detected, spurious),
        ("npv", correct, missed),
        ("alert_rate", detected + spurious, correct + missed),
    ):
        denom = positive + negative
        book.compare(where, quantity, operating[quantity], positive / denom if denom else None)
    cut = operating["threshold"]
    utility = (detected - cut * (detected + spurious)) / ((1 - cut) * n)
    book.compare(where, "net_benefit", operating["net_benefit"], utility)
    book.compare(where, "false_per_100", operating["false_alerts_per_100"], 100 * spurious / n)
    book.compare(where, "missed_per_100", operating["missed_per_100"], 100 * missed / n)


def calibration_support(book: Book, where: str, row: dict[str, Any]) -> None:
    calibration = row["calibration"]
    points = calibration["points"]
    mass = sum(p["n"] for p in points)
    observed = sum(p["observed"] * p["n"] for p in points)
    expected = sum(p["predicted"] * p["n"] for p in points)
    deviations = [abs(p["observed"] * p["n"] - p["predicted"] * p["n"]) for p in points]
    book.compare(where, "bin support", mass, row["n"])
    book.compare(where, "bin events", observed, row["events"])
    book.compare(where, "ece", calibration["ece"], sum(deviations) / row["n"])
    book.compare(
        where,
        "observed_expected",
        calibration["observed_expected"],
        observed / expected if expected else None,
    )


def integrate_roc(book: Book, where: str, row: dict[str, Any]) -> None:
    curve = row["curves"]
    fpr = curve["false_positive_rate"]
    recall = curve["true_positive_rate"]
    if not fpr:
        book.compare(where, "auroc", row["auroc"], None)
        return
    pairs = list(zip(fpr, recall, strict=True))
    area = 0.0
    for (x0, y0), (x1, y1) in zip(pairs, pairs[1:]):
        area += (x1 - x0) * (y1 + y0) / 2
    book.compare(where, "trapezoidal_auroc", row["auroc"], area)
    decision = curve["decision"]
    threshold = row["operating"]["threshold"]
    index = decision["threshold"].index(threshold)
    book.compare(
        where, "frozen_decision", decision["model"][index], row["operating"]["net_benefit"]
    )
    prevalence = row["events"] / row["n"]
    book.compare(where, "all", decision["all"][index], (prevalence - threshold) / (1 - threshold))


def check_acquisition(book: Book, where: str, burden: dict[str, Any], n: int) -> None:
    escalated = burden["escalations"]
    total = (n - escalated) * 4 + escalated * 8
    book.compare(where, "zone_mean", burden["mean_zones"], total / n)
    book.compare(where, "zone_saving", burden["fraction_saved"], (n - escalated) / (2 * n))
    book.compare(where, "escalated", burden["escalation_rate"], escalated / n)


def check_phases(book: Book, report: dict[str, Any]) -> None:
    performance = report["performance"]
    if "prospective" not in performance:
        return
    phases = [performance[key] for key in ("silent", "visible") if key in performance]
    for name, pooled in performance["prospective"].items():
        for field_name in ("n", "events"):
            summed = sum(phase[name][field_name] for phase in phases)
            book.compare(name, field_name, pooled[field_name], summed)
        for cell, value in pooled["operating"]["counts"].items():
            subtotal = sum(phase[name]["operating"]["counts"][cell] for phase in phases)
            book.compare(name, cell, value, subtotal)
    sites = [s for s in report["sites"].values() if s["n"]]
    adaptive = performance["prospective"]["adaptive"]
    for field_name in ("n", "events"):
        book.compare("sites", field_name, sum(s[field_name] for s in sites), adaptive[field_name])
    for cell, value in adaptive["operating"]["counts"].items():
        subtotal = sum(site["operating"]["counts"][cell] for site in sites)
        book.compare("sites", cell, value, subtotal)
    escalations = sum(s["acquisition"]["escalations"] for s in sites)
    book.compare(
        "sites", "escalations", escalations, report["burden"]["prospective"]["escalations"]
    )


def check_flow(book: Book, report: dict[str, Any]) -> None:
    flow = report["flow"]["strata"]
    for name, item in flow.items():
        if item["eligible"] is None:
            book.compare(name, "unknown coverage", item["coverage"], None)
            continue
        omitted = sum(item["exclusions"].values())
        book.compare(name, "screened", item["eligible"], item["included"] + omitted)
        expected = item["included"] / item["eligible"] if item["eligible"] else None
        book.compare(name, "coverage", item["coverage"], expected)
    for period, analysis in report["lag_analysis"].items():
        total = flow[period + "_pooled"]
        quintiles = analysis["quintiles"]["groups"]
        book.compare(period, "quintile_count", sum(g["n"] for g in quintiles), total["included"])
        book.compare(
            period, "quintile_events", sum(g["events"] for g in quintiles), total["events"]
        )
        if "preserved_tertiles" in analysis:
            tertiles = analysis["preserved_tertiles"]["groups"]
            book.compare(
                period, "preserved_n", sum(g["n"] for g in tertiles), analysis["preserved_count"]
            )
            book.compare(
                period, "preserved_events", sum(g["events"] for g in tertiles), analysis["events"]
            )


def check_workflow(book: Book, workflow: dict[str, Any]) -> None:
    pooled = workflow["pooled"]
    staff = workflow["staffing"]
    n = pooled["scored"]
    alerts = pooled["operating"]["counts"]["tp"] + pooled["operating"]["counts"]["fp"]
    hours = n * staff["minutes_per_encounter"] / 60
    book.compare("staffing", "hours", staff["total_hours"], hours)
    book.compare("staffing", "cost", staff["total_usd"], hours * staff["usd_per_hour"])
    if alerts:
        book.compare("staffing", "alert_cost", staff["usd_per_alert"] * alerts, staff["total_usd"])
    response = workflow["response"]
    book.compare("response", "changed", response["changed"], sum(response["actions"].values()))
    book.compare(
        "response",
        "acknowledgement",
        response["alerts"],
        response["acknowledged"] + response["not_acknowledged_in_30"],
    )
    for name, phase in {"pooled": pooled, **workflow["phases"]}.items():
        if phase["scored"]:
            counts = phase["operating"]["counts"]
            book.compare(name, "missed", sum(phase["safety"]["courses"].values()), counts["fn"])
            book.compare(name, "mean_zones", phase["mean_zones"], 4 + phase["escalation"] * 4)
            clock = phase["latency_seconds"]
            book.compare(
                name, "timing_records", clock["available"] + clock["missing"], phase["scored"]
            )


def reconcile_tables(report: dict[str, Any]) -> dict[str, Any]:
    book = Book()
    check_flow(book, report)
    check_phases(book, report)
    if "workflow" in report:
        check_workflow(book, report["workflow"])
    for name, group in report["performance"].items():
        primary = group["adaptive"]
        check_acquisition(book, name, report["burden"][name], primary["n"])
        for model, row in group.items():
            where = f"{name}.{model}"
            book.compare(where, "common_n", row["n"], primary["n"])
            book.compare(where, "common_events", row["events"], primary["events"])
            fractions(book, where, row["operating"], row["n"], row["events"])
            calibration_support(book, where, row)
            if "curves" in row:
                integrate_roc(book, where, row)
    return book.finish()
