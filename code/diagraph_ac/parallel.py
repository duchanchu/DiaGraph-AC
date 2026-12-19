import os
import random
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass(frozen=True)
class Group:
    device: torch.device
    rank: int = 0
    size: int = 1

    @property
    def primary(self) -> bool:
        return self.rank == 0

    def wrap(self, model: nn.Module) -> nn.Module:
        if self.size == 1:
            return model
        ids = [self.device.index] if self.device.type == "cuda" else None
        return DistributedDataParallel(model, device_ids=ids)

    def wait(self) -> None:
        if self.size > 1:
            dist.barrier()

    def total(self, value: Tensor) -> float:
        if self.size > 1:
            dist.all_reduce(value, op=dist.ReduceOp.SUM)
        return float(value)

    def slice(self, order: Tensor) -> tuple[Tensor, Tensor]:
        selected = order[self.rank :: self.size]
        if not selected.numel():
            return order[:1], torch.zeros_like(order[:1], dtype=torch.float32)
        return selected, torch.ones_like(selected, dtype=torch.float32)


@contextmanager
def distributed(device: str, threads: int) -> Iterator[Group]:
    torch.set_num_threads(threads)
    size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if device == "cuda":
        gpu = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(gpu)
        current = torch.device("cuda", gpu)
    else:
        current = torch.device(device)
    if size > 1:
        dist.init_process_group("nccl" if device == "cuda" else "gloo")
    try:
        yield Group(current, rank, size)
    finally:
        if size > 1:
            dist.destroy_process_group()
