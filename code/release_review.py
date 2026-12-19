import re
from collections import Counter
from dataclasses import fields
from decimal import Decimal
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Any

from diagraph_ac.article import BASELINE
from diagraph_ac.competency import TRAINING_COLUMNS
from diagraph_ac.disclosure import check_aggregate, check_headers, load_object, sensitive_strings
from diagraph_ac.enrolment import BINARY, EXCLUSIONS, FIELDS, SITES
from diagraph_ac.participants import REQUIRED
from diagraph_ac.protocol import Engineering, Reported, load_study
from diagraph_ac.sweeps import CLIPS
from diagraph_ac.workflow import AUDIT

STATES = {"PASS", "FAIL", "NOT_RUN", "BLOCKED"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def documents(root: Path, title: str, paths: set[str]) -> None:
    page = (root / "README.md").read_text(encoding="utf8")
    require(page.splitlines()[0] == "# " + title, "Title differs from the source document")
    require(all(ord(c) < 128 or c in "·–—×≥≤’" for c in page), "Review document character set")
    words = re.sub(r"[\s_-]+", "_", page.upper())
    for state in STATES | {"PARTIALLY_VERIFIED", "UNVERIFIED"}:
        require(
            not re.search(rf"(?<![A-Z]){state}(?![A-Z])", words), "Review status in introduction"
        )
    require("<" not in page and "![" not in page, "Unexpected embedded resource")
    labels = re.findall(r"\[([^\]]+)\]\(([^)]+)\)", page)
    require(len(labels) == page.count("]("), "Malformed document link")
    for label, target in labels:
        path = PurePosixPath(target)
        require(bool(label.strip()), "Empty document label")
        require(".." not in path.parts and not path.is_absolute(), "Nonlocal document link")
        require(target in paths, "Unresolved document link")
        require((root / target).stat().st_size > 0, "Document link points to an empty file")
    guide = (root / "protocol/analysis.txt").read_text()
    for item in re.findall(r"\b(?:code|protocol)/[\w.-]+\b", guide):
        require(item in paths, "Missing analysis resource")


def measurement_contract(root: Path) -> None:
    document = (root / "protocol/measurements.txt").read_text()
    entries = {
        "participants": REQUIRED,
        "encounters": FIELDS,
        "clips": CLIPS,
        "workflow": AUDIT,
        "competency": TRAINING_COLUMNS,
    }
    for name, expected in entries.items():
        title = name + ".csv"
        marker = re.compile(r"^" + re.escape(title) + r"\n-+\n", re.MULTILINE)
        sections = marker.split(document)
        require(len(sections) == 2, "Missing or repeated measurement definition")
        body = re.split(r"\n[^\n]+\n-+\n", sections[1], maxsplit=1)[0]
        candidates = [line for line in body.splitlines() if re.fullmatch(r"[\w]+(?:,[\w]+)+", line)]
        require(len(candidates) == 1, "Missing or ambiguous field list")
        columns = tuple(candidates[0].split(","))
        check_headers(columns)
        require(columns == expected, "Field definitions differ from the reader for " + title)


def file_policy(root: Path, files: list[Path]) -> set[str]:
    paths = {file.relative_to(root).as_posix() for file in files}
    public = {
        "NOTICE",
        "README.md",
        "requirements.txt",
        "requirements-dev.txt",
        "environment.yml",
        "pyproject.toml",
        ".dockerignore",
        ".gitignore",
        ".pre-commit-config.yaml",
        "study_context.json",
        "claim_to_code.json",
        "verification_report.json",
        "dataset_urls.txt",
        "protocol/decisions.json",
        "protocol/sweep.yaml",
        "protocol/measurements.txt",
        "protocol/analysis.txt",
        "protocol/published_cohort.json",
        "code/Dockerfile",
        "code/quality.py",
        "code/release_review.py",
    }
    require(public <= paths, "Missing release resource")
    for name in paths - public - {"integrity_manifest.json"}:
        require(
            bool(re.fullmatch(r"code/diagraph_ac/[a-z_][a-z_0-9]*\.py", name)),
            "Unlisted release artifact",
        )
    for file in files:
        require(file.stat().st_nlink == 1, "External hard link to a release file")
        require(not file.is_symlink(), "Unresolved symbolic link")
        require(not sensitive_strings(file.name), "Unreviewed filename")
        if file.suffix == ".json" and file.name != "integrity_manifest.json":
            check_aggregate(load_object(file))
    return paths


def dependency_sources(root: Path) -> None:
    registered: dict[str, str] = {}
    for file in ("requirements.txt", "requirements-dev.txt"):
        lines = (root / file).read_text().splitlines()
        for line in lines:
            if file == "requirements-dev.txt" and line == "-r requirements.txt":
                continue
            match = re.fullmatch(r"([\w.-]+)==(\d+(?:\.\d+)+)", line)
            if match is None:
                raise ValueError("Review dependency source or version")
            distribution, version = match.groups()
            name = re.sub(r"[-_.]+", "-", distribution.lower())
            require(name not in registered, "Repeated package declaration")
            registered[name] = version
    recipe = (root / "code/Dockerfile").read_text()
    instructions = [line.split() for line in recipe.splitlines() if line.strip()]
    selected = set()
    for args in instructions:
        if args[0] in {"ADD", "ARG", "VOLUME"}:
            raise ValueError("Review container input")
        if args[0] == "COPY":
            selected.update(args[1:-1])
    require(
        selected
        == {
            "requirements.txt",
            "code/diagraph_ac/*.py",
            "protocol/sweep.yaml",
            "protocol/published_cohort.json",
            "study_context.json",
            "pyproject.toml",
        },
        "Container sources differ from the research package",
    )
    exclusions = (root / ".dockerignore").read_text().splitlines()
    require(exclusions[0] == "**", "Container context must be explicit")
    require(set(exclusions[1:]) == {"!" + name for name in selected}, "Unexpected container inputs")
    ignores = set((root / ".gitignore").read_text().splitlines())
    require(
        {"cohort/", "runs/", "*.csv", "*.pt", "columns.json"} <= ignores, "Unprotected local inputs"
    )


def counts_contract(counts: dict[str, int]) -> dict[str, int]:
    required = {"derivation", "internal", "prospective.eligible"}
    required.update(f"excluded.{name}" for name in EXCLUSIONS)
    required.update(f"retrospective.{site}" for site in SITES)
    required.update(f"sites.{site}.{metric}" for site in SITES for metric in ("events", "n"))
    for period in ("retrospective", "prospective", "silent", "visible"):
        required.update({period + ".included", period + ".events"})
    require(required == counts.keys(), "Unexpected cohort denominator")
    for number in counts.values():
        require(type(number) is int and number >= 0, "Invalid cohort count")
    denominators = {}
    for period in ("retrospective", "prospective"):
        included = counts[period + ".included"]
        cases = counts[period + ".events"]
        require(0 < cases < included, "Invalid outcome distribution")
        denominators[period + "_failure"] = cases
        denominators[period + "_no_failure"] = included - cases
    require(
        sum(counts["retrospective." + s] for s in SITES) == counts["retrospective.included"],
        "Retrospective sites do not pool",
    )
    require(
        counts["derivation"] + counts["internal"] == counts["retrospective.A"],
        "Development sizes disagree",
    )
    for metric in ("included", "events"):
        field = "n" if metric == "included" else metric
        total = counts["prospective." + metric]
        require(
            total == sum(counts[f"sites.{s}.{field}"] for s in SITES),
            "Prospective sites do not pool",
        )
        require(
            total == counts["silent." + metric] + counts["visible." + metric],
            "Study phases do not pool",
        )
    excluded = sum(counts["excluded." + key] for key in EXCLUSIONS)
    require(
        counts["prospective.eligible"] - counts["prospective.included"] == excluded,
        "Inconsistent prospective exclusions",
    )
    return denominators


def descriptors(reference: dict[str, Any]) -> None:
    denominators = counts_contract(reference["counts"])
    data: dict[str, str] = reference["characteristics"]
    remaining = set(data)
    for group, size in denominators.items():
        for name in BASELINE:
            prefix = f"baseline.{group}.{name}."
            binary = name in BINARY
            keys = ("positive", "percentage") if binary else ("mean", "sd")
            values = []
            for key in keys:
                field = prefix + key
                require(field in remaining, "Missing descriptive statistic")
                remaining.remove(field)
                raw = data[field]
                require(
                    bool(re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", raw)), "Unexpected baseline content"
                )
                values.append(Decimal(raw))
            first, second = values
            if binary:
                require(first == int(first) and 0 <= first <= size, "Invalid binary count")
                unit = Decimal(1).scaleb(-len(data[prefix + "percentage"].partition(".")[2]))
                require(
                    abs(100 * first - size * second) <= size * unit / 2,
                    "Baseline percentage disagrees",
                )
            else:
                require(second >= 0, "Negative standard deviation")
                require(name == "fluid_l" or first >= 0, "Unexpected negative mean")
    require(not remaining, "Unexpected measurement or individual value")


def source_evidence(root: Path, context: dict[str, Any], mapping: dict[str, Any]) -> None:
    evidence = load_object(root / "verification_report.json")
    review = evidence["source_review"]
    provenance = review["aggregate_reference"]
    file = root / "protocol/published_cohort.json"
    require(file.relative_to(root).as_posix() == provenance["file"], "Unexpected summary source")
    require(sha256(file.read_bytes()).hexdigest() == provenance["sha256"], "Cohort digest changed")
    data = load_object(file)
    require(
        data["sha256"] == review["source_sha256"] == context["paper_sha256"],
        "Source digests disagree",
    )
    require(len(data["counts"]) == provenance["cohort_counts"], "Incorrect count inventory")
    require(
        len(data["characteristics"]) == provenance["baseline_cells"], "Incorrect baseline inventory"
    )
    require(data["checks"] == provenance["cross_checks"], "Inconsistent cohort review")
    descriptors(data)
    claims = Counter(item["status"] for item in mapping["claims"])
    require(
        set(claims) <= STATES and dict(claims) == review["mapped_claims"],
        "Claim inventory mismatch",
    )
    statuses = set(evidence["checks"].values())
    require(statuses <= STATES, "Unknown verification state")
    if statuses - {"PASS"}:
        require(
            evidence["status"] in {"PARTIALLY_VERIFIED", "UNVERIFIED"},
            "Unsupported verification level",
        )
    tables = review["internal_arithmetic"]
    numeric = review["numeric_cells"]
    require(tables["by_table"] == numeric["counts_by_table"], "Table inventory changed")
    require(
        tables["extracted"] == sum(tables["by_table"].values()) == numeric["total"],
        "Wrong extraction total",
    )
    require(
        tables["prospective_n"] == data["counts"]["prospective.included"],
        "Scored denominator differs",
    )
    require(tables["events"] == data["counts"]["prospective.events"], "Event denominator differs")
    audit = review["narrative_arithmetic"]
    outcomes = Counter(item["status"] for item in audit["checks"].values())
    require(
        set(outcomes) <= STATES and dict(outcomes) == audit["summary"],
        "Inconsistent narrative arithmetic",
    )


def review_release(root: Path, files: list[Path]) -> None:
    paths = file_policy(root, files)
    context = load_object(root / "study_context.json")
    mapping = load_object(root / "claim_to_code.json")
    require(context["title"] == mapping["paper"], "Publication title mismatch")
    documents(root, context["title"], paths)
    measurement_contract(root)
    dependency_sources(root)
    study = load_study()
    reported = {item.name for item in fields(Reported)}
    defaults = {item.name for item in fields(Engineering)}
    require(not reported.intersection(defaults), "Ambiguous setting ownership")
    decisions = load_object(root / "protocol/decisions.json")
    require(
        all(isinstance(v, str) and v.strip() for v in decisions.values()),
        "Missing parameter rationale",
    )
    source_evidence(root, context, mapping)
    counts = load_object(root / "protocol/published_cohort.json")["counts"]
    train_size = int(study.reported.fraction * counts["retrospective.A"])
    require(train_size == counts["derivation"], "Protocol fraction differs from source sizes")
