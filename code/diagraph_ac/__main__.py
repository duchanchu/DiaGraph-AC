import argparse
import csv
import logging
import subprocess
from pathlib import Path
from typing import Any, NoReturn

import torch
from omegaconf.errors import OmegaConfBaseException

from .accounting import reconcile_tables
from .accrual import published_cohort
from .article import reconcile
from .atlas import render
from .comparisons import evaluate_models, tables
from .competency import competency
from .concordance import agreement
from .consistency import printed_consistency
from .crosschecks import crosscheck
from .disclosure import check_aggregate, load_object, sensitive_strings
from .enrolment import read_register
from .fit import train_panel
from .inspection import input_report
from .narrative import narrative_comparison
from .observed import observed_analysis
from .parallel import distributed
from .partition import load_cohort
from .protocol import Study, load_study
from .records import publish
from .sweep_audit import audit_sweeps
from .workflow import audit


class StudyCommand(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage()
        self.exit(2, "Invalid command or option. Use --help to check the arguments.\n")


def parser() -> argparse.ArgumentParser:
    command = StudyCommand(
        prog="diagraph_ac", description="Cohort-level diaphragm mechanics research"
    )
    actions = command.add_subparsers(required=True, dest="task")
    for name in ("sweeps", "inspect", "train", "evaluate", "audit", "compare", "paper-check"):
        action = actions.add_parser(name)
        action.add_argument("--run", type=Path, required=True)
        if name in ("compare", "paper-check"):
            action.add_argument("--paper", type=Path, required=True)
        else:
            action.add_argument("--data", type=Path, required=True)
            action.add_argument("--set", action="append", default=[], dest="overrides")
        if name == "train":
            action.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
            action.add_argument("--resume", action="store_true")
        if name == "evaluate":
            action.add_argument("--figures", action="store_true")
    return command


def execute(options: argparse.Namespace, study: Study) -> dict[str, Any]:
    run: Path = options.run
    if options.task == "paper-check":
        consistency = printed_consistency(options.paper, study)
        cohort_totals = published_cohort(options.paper)
        arithmetic = crosscheck(options.paper, cohort_totals, consistency)
        publish(run / "source_crosschecks.json", arithmetic)
        publish(run / "published_cohort.json", cohort_totals)
        publish(run / "printed_arithmetic.json", consistency)
        return {"tables": consistency["by_table"], "source_arithmetic": arithmetic["summary"]}
    if options.task == "compare":
        index = run / "evaluation_index.json"
        if index.exists() and load_object(index)["paired"] != "PASS":
            raise ValueError("Current analysis has no paired eight-zone comparison")
        report = load_object(run / "tables.json")
        comparison = reconcile(options.paper, report)
        comparison["narrative"] = narrative_comparison(options.paper, report)
        publish(run / "article_comparison.json", comparison)
        return {"tables": comparison["counts"], "narrative": comparison["narrative"]["summary"]}
    data: Path = options.data
    torch.set_num_threads(study.engineering.threads)
    if options.task == "sweeps":
        findings = audit_sweeps(data / "clips.csv", read_register(data / "encounters.csv"))
        publish(run / "acquisition_audit.json", findings)
        return dict(findings["discrepancies"])
    session = data / "competency.csv"
    if options.task == "audit":
        roster = read_register(data / "encounters.csv")
        findings = audit(data / "workflow.csv", roster, study.reported.risk)
        if session.is_file():
            findings["competency"] = competency(session)
        publish(run / "historical_audit.json", findings)
        return {"scored": findings["pooled"]["scored"]}
    cohort = load_cohort(data, study)
    if options.task == "inspect":
        profile = input_report(cohort, study, data)
        publish(run / "measurements.json", profile)
        return {"records": len(cohort.raw)}
    if options.task == "train":
        with distributed(options.device, study.engineering.threads) as group:
            output = train_panel(study, cohort, run, group, options.resume)
            if group.primary:
                publish(
                    run / "training.json",
                    {
                        "members": output,
                        "processes": group.size,
                        "inputs": cohort.inputs,
                        "development": cohort.development_identity(),
                        "study": study.fingerprint(),
                    },
                )
            return {"members": len(output)}
    training = load_object(run / "training.json")
    same_records = (
        training["development"] == cohort.development_identity()
        if "development" in training
        else training["inputs"] == cohort.inputs
    )
    if training["study"] != study.fingerprint() or not same_records:
        raise ValueError("Inputs or training protocol differ")
    if not cohort.raw.available.all():
        observed = observed_analysis(cohort, study, run, training["processes"])
        publish(run / "available_zones.json", observed)
        publish(
            run / "evaluation_index.json",
            {"paired": "BLOCKED", "active": "available_zones.json", "input_digests": cohort.inputs},
        )
        return {
            "paired_full_sweep_comparison": "BLOCKED",
            "evaluated": {key: item["status"] for key, item in observed["groups"].items()},
        }
    panel = evaluate_models(cohort, study, run, training["processes"])
    results = tables(study, cohort, panel)
    results["input_digests"] = cohort.inputs
    workflow = data / "workflow.csv"
    if workflow.is_file() and cohort.register.screening_known:
        results["workflow"] = audit(workflow, cohort.register, study.reported.risk)
        results["historical_concordance"] = agreement(workflow, cohort, panel, study)
    elif workflow.is_file():
        results["historical_audit_status"] = "BLOCKED"
    if session.is_file():
        results["competency"] = competency(session)
    accounting = reconcile_tables(results)
    publish(run / "accounting.json", accounting)
    if accounting["status"] != "PASS":
        raise ValueError("Aggregate tables do not reconcile")
    publish(run / "tables.json", results)
    publish(
        run / "evaluation_index.json",
        {"paired": "PASS", "active": "tables.json", "input_digests": cohort.inputs},
    )
    if options.figures:
        render(results, study, run / "figures")
    return {"evaluated": list(results["performance"])}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    options = parser().parse_args()
    try:
        study = load_study(tuple(getattr(options, "overrides", [])))
        summary = execute(options, study)
        check_aggregate(summary)
    except FileNotFoundError:
        raise SystemExit("Required input or command missing. Check the analysis guide.") from None
    except FileExistsError:
        raise SystemExit(
            "Use a fresh output directory or resume an existing training run."
        ) from None
    except PermissionError:
        raise SystemExit("Check read and write permissions for the chosen directories.") from None
    except subprocess.CalledProcessError:
        raise SystemExit("Unable to read the manuscript with Poppler.") from None
    except (OSError, UnicodeError, csv.Error):
        raise SystemExit(
            "Unable to read or write study files. Check format and encoding."
        ) from None
    except OmegaConfBaseException:
        raise SystemExit("Invalid protocol. Check settings and override types.") from None
    except ValueError as exc:
        text = str(exc)
        if sensitive_strings(text) or "\n" in text or len(text) > 180:
            text = "Invalid input. Check the measurement definitions."
        raise SystemExit(text) from None
    except (KeyError, IndexError, TypeError):
        raise SystemExit("Check the structure and types of the protocol and input files.") from None
    except (RuntimeError, FloatingPointError):
        raise SystemExit(
            "Numerical processing failed. Check the device and measurement range."
        ) from None
    logging.info("%s %s", options.task, summary)


if __name__ == "__main__":
    main()
