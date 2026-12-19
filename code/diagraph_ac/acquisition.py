from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .protocol import Study
from .sweeps import Measurements


def entropy(probability: Tensor) -> Tensor:
    p = probability.double()
    result: Tensor = -torch.special.xlogy(p, p) - torch.special.xlogy(1 - p, 1 - p)
    return result


def escalation(uncertainty: Tensor, threshold: float) -> Tensor:
    return uncertainty >= threshold


def losses(model: nn.Module, batch: Measurements, anatomical: bool, weight: float) -> Tensor:
    logits = model(batch)
    full = F.binary_cross_entropy_with_logits(logits, batch.target, reduction="none")
    if not anatomical:
        return full
    initial_logits = model(batch.initial())
    initial = F.binary_cross_entropy_with_logits(initial_logits, batch.target, reduction="none")
    return full * (1 - weight) + initial * weight


@dataclass(frozen=True)
class Evaluation:
    probability: Tensor
    escalated: Tensor
    zones: Tensor

    def subset(self, which: Tensor) -> "Evaluation":
        return Evaluation(self.probability[which], self.escalated[which], self.zones[which])

    def burden(self) -> dict[str, float | int]:
        return {
            "escalations": int(self.escalated.sum()),
            "escalation_rate": float(self.escalated.double().mean()),
            "mean_zones": float(self.zones.double().mean()),
            "fraction_saved": 1 - float(self.zones.double().mean()) / 8,
        }


def probability_mean(models: Sequence[nn.Module], batch: Measurements) -> Tensor:
    results = [model(batch).float().sigmoid() for model in models]
    return torch.stack(results).mean(0)


@dataclass(frozen=True)
class Resolution:
    scores: Tensor
    requested: Tensor
    resolved: Tensor


def resolve_batch(models: Sequence[nn.Module], batch: Measurements, threshold: float) -> Resolution:
    initial = probability_mean(models, batch.initial())
    if not torch.isfinite(initial).all():
        raise FloatingPointError("Nonfinite initial estimate")
    requested = escalation(entropy(initial), threshold)
    available = batch.available.all(1)
    extension = requested & available
    if extension.any():
        initial[extension] = probability_mean(models, batch.select(extension))
    resolved = ~requested | available
    return Resolution(initial.masked_fill(~resolved, torch.nan), requested, resolved)


def paired_batch(models: Sequence[nn.Module], batch: Measurements, threshold: float) -> Evaluation:
    result = resolve_batch(models, batch, threshold)
    if not result.resolved.all():
        raise ValueError("Escalated encounters require complete research sweeps")
    return Evaluation(result.scores, result.requested, 4 + 4 * result.requested.long())


@torch.no_grad()
def graph_evaluation(
    models: Sequence[nn.Module], data: Measurements, study: Study, adaptive: bool
) -> Evaluation:
    if not models or not len(data):
        raise ValueError("Empty model panel or evaluation split")
    for model in models:
        model.eval()
    batches = []
    for chunk in data.chunks(study.engineering.evaluation_batch):
        if adaptive:
            result = paired_batch(models, chunk, study.reported.entropy)
        else:
            chunk.require_full()
            result = Evaluation(
                probability_mean(models, chunk),
                torch.zeros_like(chunk.target, dtype=torch.bool),
                torch.full_like(chunk.target, 8, dtype=torch.long),
            )
        batches.append(result)
    return Evaluation(
        torch.cat([b.probability for b in batches]).cpu(),
        torch.cat([b.escalated for b in batches]).cpu(),
        torch.cat([b.zones for b in batches]).cpu(),
    )
