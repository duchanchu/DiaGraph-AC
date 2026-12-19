import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

from .disclosure import load_object
from .enrolment import CLINICAL
from .records import digest


@dataclass(frozen=True)
class Printed:
    table: int
    path: str
    text: str

    @property
    def value(self) -> float:
        return float(self.text.rstrip("%")) / (100 if self.text.endswith("%") else 1)

    @property
    def tolerance(self) -> float:
        raw = self.text.rstrip("%")
        decimals = len(raw.partition(".")[2])
        if self.table == 1 and self.path.endswith((".mean", ".sd")) and not decimals:
            return 0.5
        return 0.5 * 10 ** (-decimals) / (100 if self.text.endswith("%") else 1) if decimals else 0

    def compare(self, report: dict[str, Any]) -> dict[str, Any]:
        part: Any = report
        for name in self.path.split("."):
            if not isinstance(part, dict) or name not in part:
                return {**asdict(self), "status": "NOT_RUN"}
            part = part[name]
        if part is None:
            return {**asdict(self), "status": "BLOCKED"}
        delta = float(part) - self.value
        match = abs(delta) <= self.tolerance + 1e-12
        return {
            **asdict(self),
            "observed": float(part),
            "difference": delta,
            "status": "PASS" if match else "FAIL",
        }


ROWS = {
    "Clinical [48]": "clinical",
    "Clinical + global": "global",
    "Clinical + full": "histogram",
    "Graph without": "complete",
    "Anatomy-aware graph": "anatomical",
    "Adaptive anatomy-aware": "adaptive",
}
BASELINE = (*CLINICAL[:12], "tf_pct", "excursion_cm", "lag_ms")


def manuscript(file: Path) -> list[str]:
    config = Path(__file__).resolve().parents[2] / "study_context.json"
    expected = load_object(config)["paper_sha256"]
    if digest(file) != expected:
        raise ValueError("Source digest mismatch")
    command = ["pdftotext", "-layout", "-", "-"]
    with file.open("rb") as stream:
        raw = subprocess.run(
            command, stdin=stream, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True
        )
    return raw.stdout.decode().split("\f")


def baseline_cells(page: str) -> Iterator[Printed]:
    groups = (
        "retrospective_no_failure",
        "retrospective_failure",
        "prospective_no_failure",
        "prospective_failure",
    )
    measures = []
    for line in page.split("2.2 Anatomy-aware")[0].splitlines():
        pairs = re.findall(r"(\d+(?:\.\d+)?)\s*\((\d+(?:\.\d+)?%?)\)", line)
        if len(pairs) == 4:
            measures.append(pairs)
    if len(measures) != len(BASELINE):
        raise ValueError("Unexpected Table 1 row count")
    for label, row in zip(BASELINE, measures, strict=True):
        for group, (first, second) in zip(groups, row, strict=True):
            fields = ("positive", "percentage") if second.endswith("%") else ("mean", "sd")
            key = f"baseline.{group}.{label}."
            yield Printed(1, key + fields[0], first)
            yield Printed(1, key + fields[1], second.rstrip("%"))


def estimates(text: str) -> list[str]:
    return re.findall(r"\d+\.\d+%?", text)


def model_rows(page: str) -> Iterator[tuple[str, list[str], list[str]]]:
    lines = page.splitlines()
    for i, line in enumerate(lines):
        for prefix, model in ROWS.items():
            if line.strip().startswith(prefix):
                columns = estimates(line)
                if len(columns) == 6:
                    yield model, columns, lines[i + 1 : i + 3]


def discrimination_cells(page: str) -> Iterator[Printed]:
    for model, values, _ in model_rows(page):
        for group, value in zip(
            ("internal", "external_B", "external_C", "prospective"), values[:4], strict=True
        ):
            yield Printed(2, f"performance.{group}.{model}.auroc", value)
        yield Printed(2, f"performance.prospective.{model}.auprc", values[4])
        yield Printed(2, f"performance.prospective.{model}.calibration.ece", values[5])


def point_cells(page: str) -> Iterator[Printed]:
    measures = ("sensitivity", "specificity", "ppv", "npv", "alert_rate", "net_benefit")
    for model, values, bounds in model_rows(page.partition("Table 3")[2]):
        key = f"performance.prospective.{model}."
        for field, value in zip(measures, values, strict=True):
            yield Printed(3, key + "operating." + field, value)
        for side, line in zip(("lower", "upper"), bounds, strict=True):
            for field, value in zip(measures[:2], estimates(line), strict=True):
                yield Printed(3, key + "operating_ci95." + field + "." + side, value)


def site_cells(page: str) -> Iterator[Printed]:
    fields = (
        "n",
        "events",
        "auroc",
        "operating.sensitivity",
        "operating.specificity",
        "operating.ppv",
        "operating.net_benefit",
        "acquisition.escalation_rate",
    )
    for line in page.splitlines():
        match = re.match(r"^Site ([ABC])\s+(\d+)\s+\((\d+)\)", line)
        if match:
            site, n, events = match.groups()
            values = [n, events, *estimates(line)]
            for name, value in zip(fields, values, strict=True):
                yield Printed(4, f"sites.{site}.{name}", value)


def extract(file: Path) -> list[Printed]:
    pages = manuscript(file)
    cells = [
        *baseline_cells(pages[3]),
        *discrimination_cells(pages[4]),
        *point_cells(pages[5]),
        *site_cells(pages[7]),
    ]
    totals = [sum(c.table == k for c in cells) for k in (1, 2, 3, 4)]
    if totals != [120, 36, 50, 24] or len({item.path for item in cells}) != len(cells):
        raise ValueError("Missing or duplicate numeric manuscript cells")
    return cells


def reconcile(file: Path, report: dict[str, Any]) -> dict[str, Any]:
    items = [cell.compare(report) for cell in extract(file)]
    counts = {
        label: sum(item["status"] == label for item in items)
        for label in ("PASS", "FAIL", "BLOCKED", "NOT_RUN")
    }
    return {
        "counts": counts,
        "cells": items,
        "rule": "Half the printed unit for decimal results. Exact counts.",
    }
