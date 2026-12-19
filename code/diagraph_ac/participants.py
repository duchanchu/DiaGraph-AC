import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .disclosure import load_object
from .enrolment import CLINICAL, PHASES, SITES, Encounter, Register, Screen, clinical
from .records import Row, choice, code, flag, number, rows
from .sweeps import MECHANICS, REGIONS, Measurements, pack_measurements

REGIONAL_FIELDS = tuple(
    tuple(f"{side}_{zone}_{name}" for name in MECHANICS) for side, zone in REGIONS
)
REQUIRED = (
    "encounter",
    "site",
    "phase",
    "reintubated_48h",
    "lag_ms",
    *CLINICAL,
    *(column for region in REGIONAL_FIELDS for column in region),
)
OPTIONAL = ("person", "split")


@dataclass(frozen=True)
class ColumnMap:
    names: dict[str, str]
    categories: dict[str, dict[str, str]]
    unused: tuple[str, ...]

    @classmethod
    def from_file(cls, source: Path, dictionary: Path) -> "ColumnMap":
        with source.open(encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle), [])
        if not header:
            raise ValueError("Missing participant header")
        config: dict[str, Any] = load_object(dictionary) if dictionary.exists() else {}
        if set(config) - {"columns", "categories", "ignore"}:
            raise ValueError("Unexpected participant mapping keys")
        bindings = config.get("columns", {})
        categories = config.get("categories", {})
        ignored = config.get("ignore", [])
        allowed = set(REQUIRED + OPTIONAL)
        if not isinstance(bindings, dict) or set(bindings) - allowed:
            raise ValueError("Unknown canonical field")
        if not isinstance(ignored, list) or not all(isinstance(s, str) for s in ignored):
            raise ValueError("Expected a list of unused columns")
        names = {
            key: bindings.get(key, key)
            for key in REQUIRED + OPTIONAL
            if key in REQUIRED or key in bindings or key in header
        }
        if not all(isinstance(name, str) and name for name in names.values()):
            raise ValueError("Column names must be nonempty strings")
        columns = [*names.values(), *ignored]
        if len(columns) != len(set(columns)) or sorted(columns) != sorted(header):
            missing = [key for key, name in names.items() if name not in header]
            raise ValueError(f"Check unique mapping, unused columns and missing fields {missing}")
        permitted = {
            "phase",
            "site",
            "male",
            "copd",
            "heart_failure",
            "neuromuscular",
            "split",
            "reintubated_48h",
        }
        if not isinstance(categories, dict) or set(categories) - permitted.intersection(names):
            raise ValueError("Invalid categorical mapping")
        for values in categories.values():
            if not isinstance(values, dict) or not all(isinstance(v, str) for v in values.values()):
                raise ValueError("Category translations must use strings")
        return cls(names, categories, tuple(ignored))

    def translate(self, row: Row) -> Row:
        translated = {canonical: row[source] for canonical, source in self.names.items()}
        for name, mapping in self.categories.items():
            value = translated[name]
            if value not in mapping:
                raise ValueError(f"Undeclared category for {name}")
            translated[name] = mapping[value]
        return translated


def region_means(row: Row) -> list[list[float] | None]:
    regions: list[list[float] | None] = []
    for fields in REGIONAL_FIELDS:
        count = sum(bool(row[field]) for field in fields)
        if count == 0:
            regions.append(None)
        elif count != len(MECHANICS):
            raise ValueError("Incomplete regional feature vector")
        else:
            values = [number(row, key) for key in fields]
            if values[2] <= 0:
                raise ValueError("Thickness must be positive")
            regions.append(values)
    return regions


def read_participants(source: Path, dictionary: Path) -> tuple[Register, Measurements]:
    mapping = ColumnMap.from_file(source, dictionary)
    header = tuple(mapping.names.values()) + mapping.unused
    subjects: set[str] = set()
    cases: dict[str, Encounter] = {}
    zones: dict[str, list[list[float] | None]] = {}
    for original in rows(source, header):
        row = mapping.translate(original)
        key = code(row, "encounter")
        if key in cases:
            raise ValueError("Duplicate participant encounter")
        person = code(row, "person") if "person" in row else ""
        if person and person in subjects:
            raise ValueError("Repeated person requires grouped adjudication")
        if person:
            subjects.add(person)
        site = choice(row, "site", SITES)
        phase = choice(row, "phase", PHASES)
        role = ""
        if "split" in row:
            if site == "A" and phase == "retrospective":
                role = choice(row, "split", ("derivation", "internal"))
            elif row["split"]:
                raise ValueError("Only retrospective Site A can carry split assignments")
        if number(row, "age") < 18 or number(row, "ventilation_days") < 1:
            raise ValueError("Published analysis row violates eligibility")
        screening = Screen(key, person, site, phase, -1, "included", role)
        cases[key] = Encounter(
            screening, clinical(row), number(row, "lag_ms", 0), flag(row, "reintubated_48h")
        )
        zones[key] = region_means(row)
    if not cases:
        raise ValueError("No analysis records")
    ordered = tuple(cases[key] for key in sorted(cases))
    registry = Register(ordered, tuple(c.screen for c in ordered), {}, False)
    values = torch.zeros(len(cases), 8, 4)
    present = torch.zeros(len(cases), 8, dtype=torch.bool)
    for i, case in enumerate(ordered):
        for j, mean in enumerate(zones[case.screen.key]):
            if mean is not None:
                values[i, j] = torch.tensor(mean)
                present[i, j] = True
    return registry, pack_measurements(registry, values, present)
