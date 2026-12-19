import csv
import json
import math
import os
import re
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO, Any, Iterator, Mapping

from .disclosure import check_aggregate, check_headers

Row = dict[str, str]


def rows(file: Path, columns: tuple[str, ...]) -> Iterator[Row]:
    with file.open(encoding="utf-8-sig", newline="") as handle:
        stream = csv.reader(handle, strict=True)
        header = next(stream, [])
        check_headers(header)
        if sorted(header) != sorted(columns):
            raise ValueError("Incorrect column set. Check required fields and unused columns")
        for index, values in enumerate(stream, 2):
            if len(values) != len(header):
                raise ValueError(f"Incorrect field count at line {index}")
            yield dict(zip(header, map(str.strip, values), strict=True))


def code(row: Row, key: str) -> str:
    value = row[key]
    if not re.fullmatch("[A-Za-z0-9_-]{1,48}", value):
        raise ValueError(f"Expected de-identified code in {key}")
    return value


def number(row: Row, key: str, lower: float | None = None, upper: float | None = None) -> float:
    try:
        value = float(row[key])
    except ValueError:
        raise ValueError(f"Expected number for {key}") from None
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {key}")
    if (lower is not None and value < lower) or (upper is not None and value > upper):
        raise ValueError(f"Out of range {key}")
    return value


def count(row: Row, key: str, minimum: int = 0, maximum: int | None = None) -> int:
    value = number(row, key, minimum, maximum)
    if not value.is_integer():
        raise ValueError(f"Non-integral value for {key}")
    return int(value)


def flag(row: Row, key: str) -> bool:
    if row[key] not in {"0", "1"}:
        raise ValueError(f"Expected 0 or 1 for {key}")
    return row[key] == "1"


def choice(row: Row, key: str, choices: tuple[str, ...]) -> str:
    answer = row[key]
    if answer not in choices:
        raise ValueError(f"Invalid category for {key}")
    return answer


def digest(file: Path) -> str:
    with file.open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(262144), b""):
            h.update(block)
        return h.hexdigest()


@contextmanager
def replacement(file: Path) -> Iterator[IO[bytes]]:
    file.parent.mkdir(exist_ok=True, parents=True)
    stream = NamedTemporaryFile(mode="w+b", dir=file.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, file)
    finally:
        temp.unlink(missing_ok=True)


def publish(file: Path, data: Mapping[str, Any]) -> None:
    check_aggregate(data)
    encoded = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)
    with replacement(file) as handle:
        handle.write((encoded + "\n").encode())
