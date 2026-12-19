import ast
import json
import logging
import subprocess
import sys
import tokenize
from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

from diagraph_ac.disclosure import load_object, sensitive_strings
from diagraph_ac.records import publish
from release_review import review_release

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "code"
MANIFEST = "integrity_manifest.json"
MAPPING = "claim_to_code.json"
EVIDENCE = "verification_report.json"
LOGGER = logging.getLogger("quality")


def names(tree: ast.Module) -> dict[str, int]:
    symbols = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols[node.name] = node.lineno
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, ast.FunctionDef):
                        symbols[node.name + "." + child.name] = child.lineno
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    symbols[target.id] = node.lineno
    return symbols


def inventory() -> list[Path]:
    paths = []
    for data in ROOT.rglob("*"):
        relative = data.relative_to(ROOT)
        if any(
            part
            in {
                ".git",
                ".venv",
                "runs",
                "cohort",
                ".mypy_cache",
                ".ruff_cache",
                "__pycache__",
            }
            for part in relative.parts
        ):
            continue
        if data.is_symlink():
            raise ValueError("Unexpected symlink")
        if data.is_file():
            paths.append(data)
    return sorted(paths)


def relative(file: Path) -> str:
    return file.relative_to(ROOT).as_posix()


def dependencies(tree: ast.Module) -> set[str]:
    targets = set()
    for import_node in ast.walk(tree):
        if isinstance(import_node, ast.ImportFrom) and import_node.level and import_node.module:
            targets.add(import_node.module.split(".")[0])
    return targets


def count_code(file: Path) -> tuple[int, int]:
    with file.open("rb") as handle:
        tokens = list(tokenize.tokenize(handle.readline))
    comments = sum(t.type == tokenize.COMMENT for t in tokens)
    eligible = {tokenize.NAME, tokenize.NUMBER, tokenize.STRING}
    meaningful = {t.start[0] for t in tokens if t.type in eligible}
    return len(meaningful), comments


def functions(tree: ast.Module) -> list[ast.FunctionDef]:
    return [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]


def standalone_call(tree: ast.Module, target: str) -> bool:
    return any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == target
        for node in ast.walk(tree)
    )


@dataclass
class Review:
    concerns: list[str] = field(default_factory=list)
    lines: int = 0
    comments: int = 0
    files: int = 0
    code_symbols: dict[str, dict[str, int]] = field(default_factory=dict)
    functions_by_hash: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    imports: dict[str, set[str]] = field(default_factory=dict)
    statuses: dict[str, str] = field(default_factory=dict)

    def concern(self, file: Path, label: str) -> None:
        self.concerns.append(relative(file) + " " + label)

    def inspect_code(self, file: Path) -> None:
        if SOURCE not in file.parents:
            self.concern(file, "outside source folder")
        tree = ast.parse(file.read_text(encoding="utf8"))
        self.files += 1
        n, c = count_code(file)
        self.lines += n
        self.comments += c
        self.code_symbols[relative(file)] = names(tree)
        if file.parent.name == "diagraph_ac":
            self.imports[file.stem] = dependencies(tree)
            if standalone_call(tree, "print"):
                self.concern(file, "unstructured output")
        for node in functions(tree):
            self.inspect_function(node, file)
        for token in ast.walk(tree):
            if isinstance(token, (ast.If, ast.While)) and isinstance(token.test, ast.Constant):
                self.concern(file, f"constant branch at {token.lineno}")
            if isinstance(token, ast.Pass):
                self.concern(file, f"empty block at {token.lineno}")
            if isinstance(token, ast.Raise) and token.exc is not None:
                if "NotImplementedError" in ast.unparse(token.exc):
                    self.concern(file, "unimplemented exception")

    def inspect_function(self, node: ast.FunctionDef, file: Path) -> None:
        if node.returns is None:
            self.concern(file, "missing return type " + node.name)
        if len(node.body) == 1:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                self.concern(file, "constant expression body " + node.name)
            if isinstance(first, ast.Return) and first.value is None:
                self.concern(file, "empty return " + node.name)
        statements = ast.Module(body=node.body, type_ignores=[])
        serialized = ast.dump(statements, include_attributes=False)
        key = sha256(serialized.encode()).hexdigest()
        location = f"{relative(file)}.{node.name}"
        self.functions_by_hash[key].append(location)

    def check_dependencies(self) -> None:
        pending = ["__main__", "__init__"]
        reached = set()
        while pending:
            mod = pending.pop()
            if mod in reached:
                continue
            reached.add(mod)
            pending.extend(self.imports.get(mod, set()) - reached)
        for name in self.imports.keys() - reached:
            self.concerns.append("Unreachable module " + name)
        for locations in self.functions_by_hash.values():
            if len(locations) > 1:
                self.concerns.append("Duplicate function bodies " + ", ".join(locations))

    def check_format(self, file: Path) -> None:
        name = relative(file)
        if file.name == "dataset_urls.txt" and file.read_text().strip():
            self.concern(file, "source requires independent access review")
        text = file.read_text(encoding="utf8")
        if str(ROOT) in text:
            self.concern(file, "absolute workspace")
        for finding in sorted(sensitive_strings(text)):
            self.concerns.append(name + " " + finding)

    def map_claims(self, entries: list[dict[str, Any]]) -> None:
        seen = set()
        for item in entries:
            identifier = item["id"]
            if identifier in seen:
                self.concerns.append("Duplicate claim " + identifier)
            seen.add(identifier)
            if not item["source"] or not item["statement"]:
                self.concerns.append("Missing evidence " + identifier)
            for ref in item["code"]:
                file, symbol = ref.split("::")
                catalog = self.code_symbols.get(file, {})
                if symbol not in catalog:
                    self.concerns.append(identifier + " unknown target " + ref)
            if not item["code"] and item["status"] == "PASS":
                self.concerns.append("Missing implementation " + identifier)

    def scan(self, files: list[Path]) -> None:
        for file in files:
            self.check_format(file)
            if file.suffix == ".py":
                self.inspect_code(file)
        self.check_dependencies()
        try:
            review_release(ROOT, files)
        except (KeyError, OSError, TypeError, IndexError, AttributeError):
            self.concerns.append("Unreadable or incomplete release metadata")
        except ValueError as exc:
            self.concerns.append(
                str(exc) if not sensitive_strings(str(exc)) else "Sensitive metadata"
            )
        if (ROOT / MAPPING).exists():
            self.map_claims(load_object(ROOT / MAPPING)["claims"])
        else:
            self.concerns.append("Missing traceability")
        if self.comments:
            self.concerns.append("Unexpected code comments")
        if self.lines < 4500:
            self.concerns.append("Insufficient substantive lines")

    def summary(self) -> dict[str, Any]:
        return {
            "status": "FAIL" if self.concerns else "PASS",
            "findings": self.concerns,
            "python_files": self.files,
            "substantive_lines": self.lines,
            "comments": self.comments,
            "modules": len(self.imports),
            "function_bodies": sum(map(len, self.functions_by_hash.values())),
            "checks": self.statuses,
        }

    def run_tools(self) -> None:
        commands = {
            "ruff": ["ruff", "check", "code"],
            "black": ["black", "--check", "code"],
            "isort": ["isort", "--check-only", "code"],
            "typing": [
                "mypy",
                "--strict",
                "--python-executable",
                sys.executable,
                "code",
            ],
        }
        for name, command in commands.items():
            result = subprocess.run(command, cwd=ROOT, check=False)
            self.statuses[name] = "PASS" if result.returncode == 0 else "FAIL"
            if result.returncode:
                self.concerns.append(name + " failed")


def file_hashes(files: list[Path]) -> dict[str, dict[str, Any]]:
    result = {}
    for path in files:
        if relative(path) != MANIFEST:
            content = path.read_bytes()
            result[relative(path)] = {"bytes": len(content), "sha256": sha256(content).hexdigest()}
    return result


def verify_manifest(files: list[Path]) -> list[str]:
    manifest = load_object(ROOT / MANIFEST)
    recorded = manifest["files"]
    actual = file_hashes(files)
    different = []
    for name in sorted(set(actual) | set(recorded)):
        if recorded.get(name) != actual.get(name):
            different.append(name)
    return different


def main() -> None:
    import argparse

    command = argparse.ArgumentParser(description="Study release checks")
    command.add_argument("--static", action="store_true")
    command.add_argument("--seal", action="store_true")
    options = command.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report = Review()
    files = inventory()
    report.scan(files)
    if not options.static:
        report.run_tools()
    if options.seal:
        if not (ROOT / EVIDENCE).is_file():
            report.concerns.append("Missing verification report")
        if not report.concerns:
            payload = {
                "algorithm": "SHA-256",
                "excludes": [MANIFEST],
                "files": file_hashes(files),
                "inspection": report.summary(),
                "line_rule": "Python rows carrying a name, number or string token",
            }
            publish(ROOT / MANIFEST, payload)
    if (ROOT / MANIFEST).is_file():
        for name in verify_manifest(files):
            report.concerns.append("Manifest mismatch " + name)
    LOGGER.info(json.dumps(report.summary(), indent=2))
    if report.concerns:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
