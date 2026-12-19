import logging
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from .acquisition import graph_evaluation, losses
from .anatomy import DiaphragmGraph
from .parallel import Group, set_seed
from .partition import Cohort
from .protocol import Study
from .storage import History, Identity, read_training, resume_training, save_training
from .sweeps import Measurements

log = logging.getLogger(__name__)


def adam(model: nn.Module, study: Study) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        model.parameters(),
        lr=study.reported.learning_rate,
        weight_decay=study.reported.weight_decay,
    )


def optimize_epoch(
    network: nn.Module,
    optimizer: torch.optim.Optimizer,
    data: Measurements,
    group: Group,
    study: Study,
    identity: Identity,
    state: History,
) -> float:
    network.train()
    generator = torch.Generator().manual_seed(identity.seed + state.epoch)
    order = torch.randperm(len(data), generator=generator)
    set_seed((identity.seed + state.epoch * group.size + group.rank) % (2**32))
    total = torch.zeros((), device=group.device, dtype=torch.float64)
    for start in range(0, len(data), study.reported.batch_size):
        global_batch = order[start : start + study.reported.batch_size]
        index, weights = group.slice(global_batch)
        batch = data.select(index)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=group.device.type,
            dtype=torch.bfloat16,
            enabled=study.engineering.precision == "bf16",
        ):
            error = losses(network, batch, identity.anatomical, study.engineering.short_loss_weight)
            subtotal = (error * weights.to(group.device)).sum()
            objective = subtotal * group.size / global_batch.numel()
        if not torch.isfinite(objective):
            raise FloatingPointError("Nonfinite training objective")
        torch.autograd.backward(objective)
        optimizer.step()
        total += subtotal.detach()
        state.steps += 1
    return group.total(total) / len(data)


def fit_member(
    study: Study, cohort: Cohort, folder: Path, group: Group, identity: Identity, resume: bool
) -> History:
    set_seed(identity.seed)
    train, validation = cohort.training_pair()
    train = train.to(group.device)
    validation = validation.to(group.device)
    model = DiaphragmGraph(study, identity.anatomical).to(group.device)
    network = group.wrap(model)
    optimizer = adam(network, study)
    file = identity.path(folder)
    if file.exists() and not resume:
        raise FileExistsError("Use a fresh directory or explicitly resume")
    history = (
        resume_training(file, identity, model, optimizer, cohort) if file.exists() else History()
    )
    while not history.stopped(study):
        loss = optimize_epoch(network, optimizer, train, group, study, identity, history)
        result = graph_evaluation([model], validation, study, identity.anatomical)
        score = float(roc_auc_score(validation.target.cpu().numpy(), result.probability.numpy()))
        history.record(model, loss, score)
        if group.primary:
            log.info(
                "seed %d epoch %d loss %.6f validation AUROC %.5f",
                identity.seed,
                history.epoch,
                loss,
                score,
            )
            save_training(file, identity, history, model, optimizer, cohort)
        group.wait()
    return history


def train_panel(
    study: Study, cohort: Cohort, folder: Path, group: Group, resume: bool
) -> dict[str, Any]:
    output = {}
    for anatomical in (True, False):
        for seed in study.seeds_for(anatomical):
            identity = Identity.bind(study, cohort, seed, anatomical, group.size)
            history = fit_member(study, cohort, folder, group, identity, resume)
            name = identity.path(folder).relative_to(folder).as_posix()
            output[name] = history.summary()
    return output


def frozen_panel(
    study: Study, cohort: Cohort, folder: Path, anatomical: bool, size: int
) -> list[DiaphragmGraph]:
    models = []
    for seed in study.seeds_for(anatomical):
        identity = Identity.bind(study, cohort, seed, anatomical, size)
        bundle = read_training(identity.path(folder), identity, cohort)
        state = History(**bundle["history"])
        if not state.stopped(study):
            raise ValueError("Training unfinished")
        model = DiaphragmGraph(study, anatomical)
        model.load_state_dict(state.best)
        models.append(model.eval())
    return models
