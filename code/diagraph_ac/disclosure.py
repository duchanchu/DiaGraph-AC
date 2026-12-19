import ipaddress
import json
import math
import re
import unicodedata
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import unquote

CONTACT = re.compile(r"[\w.+%-]+@(?:[\w-]+\.)+[a-z]{2,}", re.IGNORECASE)
LOCATION = re.compile(
    r"""(?:^|[\s'"(=:\[])(?:[a-z]:[\\/]|[/\\]{2}[\w.-]+[/\\]|~[/\\]|/[\w.-]+/)""",
    re.IGNORECASE,
)
CREDENTIAL = re.compile(
    r"""(?:access[_-]?key|passw[o]rd|api[_-]?key|secret[_-]?key|access[_-]?token)"""
    r"""['"]?\s*[:=]\s*['"]?[\w./+=-]{4,}|-----BEG[I]N [A-Z ]*PRIV[A]TE K[E]Y-----"""
    r"""|\bauthorization\s*:\s*bearer\s+\S+""",
    re.IGNORECASE,
)
NETWORK = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
URI = re.compile(r"\b(?:https?|file|ssh|sftp|ftp|mailto):[/\w]", re.IGNORECASE)
PHONE = re.compile(r"(?<![\w.])\+\d{1,3}(?:[- ()]*\d){9,13}(?![\w.])")
IDENTIFIER = re.compile(
    r"(?:patient|person|subject|encounter|record|visit|case|participant|staff|operator)"
    r"(?:id|ids|key|keys|name|names|code|codes|number|numbers)|"
    r"(?:first|last|full|given|family|user)name|dateofbirth|birthdate|dob|ssn|mrn|"
    r"medicalrecordnumber|nationalid|socialsecuritynumber|email|phone|mobile|"
    r"homeaddress|streetaddress|postalcode|accessionnumber|studyinstanceuid|"
    r"seriesinstanceuid|sopinstanceuid|institutionname|referringphysician"
)
ROW_FIELDS = frozenset(
    {"person", "encounter", "subject", "patient", "loggedrisk", "reintubationh", "followuph"}
)


def normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def field_name(text: str) -> str:
    return "".join(c for c in normalized(text) if c.isalnum())


def opaque_controls(text: str) -> bool:
    return any(
        ch not in "\t\r\n" and unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Co"} for ch in text
    )


def sensitive_strings(text: str) -> set[str]:
    results: set[str] = set()
    if opaque_controls(text):
        results.add("hidden characters")
    canonical = unicodedata.normalize("NFKC", text)
    if "%" in canonical:
        canonical = unquote(canonical)
    for kind, pattern in (
        ("contact", CONTACT),
        ("phone", PHONE),
        ("local path", LOCATION),
        ("authentication material", CREDENTIAL),
        ("external location", URI),
    ):
        if pattern.search(canonical):
            results.add(kind)
    for match in NETWORK.finditer(canonical):
        try:
            ipaddress.IPv4Address(match[0])
        except ipaddress.AddressValueError:
            continue
        results.add("network address")
    return results


def check_headers(header: Iterable[str]) -> None:
    seen: set[str] = set()
    for raw in header:
        if not raw.strip() or raw != raw.strip() or any(ch in raw for ch in "\r\n\t"):
            raise ValueError("Invalid column label")
        label = normalized(raw)
        if label in seen:
            raise ValueError("Indistinguishable column labels")
        if sensitive_strings(raw):
            raise ValueError("Private metadata in column header")
        if IDENTIFIER.fullmatch(field_name(raw)):
            raise ValueError("Remove direct identifier columns before import")
        seen.add(label)


def check_public_field(name: str) -> None:
    tag = field_name(name)
    if tag in ROW_FIELDS or IDENTIFIER.fullmatch(tag):
        raise ValueError("A record-level key cannot be included in aggregate output")
    if sensitive_strings(name):
        raise ValueError("Private metadata in output label")


def check_aggregate(value: object) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("An aggregate contains a nonfinite measurement")
        return
    if isinstance(value, str):
        if sensitive_strings(value):
            raise ValueError("An aggregate contains private metadata")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("Aggregate labels must be strings")
            check_public_field(key)
            check_aggregate(item)
        return
    if isinstance(value, (list, tuple)):
        for element in value:
            check_aggregate(element)
        return
    raise TypeError("Unsupported aggregate value type")


def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    distinct: dict[str, Any] = {}
    for key, value in pairs:
        if key in distinct:
            raise ValueError("Duplicate field in structured input")
        distinct[key] = value
    return distinct


def reject_constant(value: str) -> NoReturn:
    raise ValueError("Nonfinite number in structured input")


def load_object(file: Path) -> dict[str, Any]:
    value = json.loads(
        file.read_text(encoding="utf8"),
        object_pairs_hook=unique_fields,
        parse_constant=reject_constant,
    )
    if not isinstance(value, dict):
        raise ValueError("Expected a structured object")
    return value
