import json
import math
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


@dataclass(frozen=True)
class Reported:
    fraction: float
    learning_rate: float
    weight_decay: float
    batch_size: int
    dropout: float
    patience: int
    epochs: int
    seeds: int
    ablation_seeds: int
    adjacent: float
    distant: float
    bilateral: float
    entropy: float
    risk: float
    roc_draws: int
    point_draws: int


@dataclass(frozen=True)
class Engineering:
    split_seed: int
    model_seeds: tuple[int, ...]
    resampling_seed: int
    width: int
    clinical_width: int
    head_width: int
    bins: int
    short_loss_weight: float
    trees: int
    leaves: int
    tree_rate: float
    logistic_c: float
    precision: str
    threads: int
    lag_scale_ms: float
    evaluation_batch: int
    duration_cut_days: float
    curve_step: float


@dataclass(frozen=True)
class Study:
    reported: Reported
    engineering: Engineering

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, allow_nan=False)
        return sha256(payload.encode()).hexdigest()

    def seeds_for(self, anatomical: bool) -> tuple[int, ...]:
        count = self.reported.seeds if anatomical else self.reported.ablation_seeds
        return self.engineering.model_seeds[:count]

    def validate(self) -> None:
        p, e = self.reported, self.engineering
        for group in (p, e):
            for item in fields(group):
                raw = getattr(group, item.name)
                if item.type is int and type(raw) is not int:
                    raise ValueError(f"Expected an integer for {item.name}")
                if item.type is float and (type(raw) not in (int, float) or not math.isfinite(raw)):
                    raise ValueError(f"Expected a finite number for {item.name}")
        for name, value in asdict(p).items():
            if value <= 0 and not (name == "dropout" and value == 0):
                raise ValueError(f"Nonpositive reported parameter {name}")
        if p.fraction >= 1 or p.risk >= 1 or p.entropy > 0.693148 or p.dropout >= 1:
            raise ValueError("Invalid probability, entropy or dropout")
        if max(p.seeds, p.ablation_seeds) > len(set(e.model_seeds)) or len(
            set(e.model_seeds)
        ) != len(e.model_seeds):
            raise ValueError("Provide enough distinct seeds")
        for seed in (*e.model_seeds, e.split_seed, e.resampling_seed):
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError("Expected unsigned 32-bit seeds")
        if (
            e.width % 2
            or e.width < 2
            or min(e.clinical_width, e.head_width, e.threads, e.bins, e.evaluation_batch) < 1
        ):
            raise ValueError("Invalid model or execution dimensions")
        if not 0 < e.short_loss_weight < 1 or not 0 < e.curve_step < 0.1:
            raise ValueError("Check loss and curve settings")
        if e.precision not in ("fp32", "bf16"):
            raise ValueError("Supported precision settings are fp32 and bf16")
        if (
            min(e.tree_rate, e.logistic_c, e.lag_scale_ms, e.duration_cut_days, e.trees) <= 0
            or e.leaves < 2
        ):
            raise ValueError("Invalid reference model or measurement settings")
        self.fingerprint()


def load_study(overrides: tuple[str, ...] = ()) -> Study:
    source = Path(__file__).resolve().parents[2] / "protocol" / "sweep.yaml"
    merged = OmegaConf.load(source)
    OmegaConf.set_struct(merged, True)
    if any(not item.startswith("engineering.") or "${" in item for item in overrides):
        raise ValueError("Only explicit engineering overrides are accepted")
    settings = OmegaConf.merge(merged, OmegaConf.from_dotlist(list(overrides)))
    body: Any = OmegaConf.to_container(settings, resolve=False)
    values = body["engineering"]
    values["model_seeds"] = tuple(values["model_seeds"])
    result = Study(Reported(**body["reported"]), Engineering(**values))
    result.validate()
    return result
