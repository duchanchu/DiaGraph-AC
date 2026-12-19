from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from .partition import Cohort
from .protocol import Study
from .records import replacement


@dataclass
class History:
    epoch: int = 0
    steps: int = 0
    best_epoch: int = 0
    best_auc: float = -1
    epochs: list[dict[str, float]] = field(default_factory=list)
    best: dict[str, Tensor] = field(default_factory=dict)

    def record(self, model: nn.Module, loss: float, auc: float) -> None:
        self.epoch += 1
        self.epochs.append({"train_loss": loss, "validation_auroc": auc})
        if auc > self.best_auc:
            self.best_epoch = self.epoch
            self.best_auc = auc
            self.best = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }

    def stopped(self, study: Study) -> bool:
        return (
            self.epoch >= study.reported.epochs
            or self.epoch - self.best_epoch >= study.reported.patience
        )

    def summary(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "updates": self.steps,
            "best_epoch": self.best_epoch,
            "best_validation_auroc": self.best_auc,
            "trajectory": self.epochs,
        }


@dataclass(frozen=True)
class Identity:
    seed: int
    anatomical: bool
    protocol: str
    inputs: dict[str, str]
    processes: int

    @classmethod
    def bind(
        cls, study: Study, cohort: Cohort, seed: int, anatomical: bool, size: int
    ) -> "Identity":
        return cls(seed, anatomical, study.fingerprint(), cohort.development_identity(), size)

    def path(self, folder: Path) -> Path:
        kind = "anatomical" if self.anatomical else "complete"
        return folder / kind / f"state-{self.seed}.pt"


def save_training(
    file: Path,
    identity: Identity,
    state: History,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cohort: Cohort,
) -> None:
    bundle = {
        "identity": asdict(identity),
        "history": asdict(state),
        "current": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "center": cohort.transform.center,
        "scale": cohort.transform.scale,
    }
    with replacement(file) as stream:
        torch.save(bundle, stream)


def read_training(file: Path, identity: Identity, cohort: Cohort) -> dict[str, Any]:
    bundle: dict[str, Any] = torch.load(file, map_location="cpu", weights_only=True)
    expected = asdict(identity)
    legacy = {**expected, "inputs": cohort.inputs}
    if bundle["identity"] not in (expected, legacy):
        raise ValueError("Training identity differs from study inputs")
    if not torch.equal(bundle["center"], cohort.transform.center) or not torch.equal(
        bundle["scale"], cohort.transform.scale
    ):
        raise ValueError("Training normalization differs")
    return bundle


def resume_training(
    file: Path,
    identity: Identity,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cohort: Cohort,
) -> History:
    contents = read_training(file, identity, cohort)
    model.load_state_dict(contents["current"])
    optimizer.load_state_dict(contents["optimizer"])
    return History(**contents["history"])
