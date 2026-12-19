from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch
from torch import Tensor

from .enrolment import Encounter, Register
from .records import choice, code, count, flag, number, rows

ZONES = ("anterior", "lateral", "posterior", "apposition")
SIDES = ("R", "L")
REGIONS = tuple((s, z) for s in SIDES for z in ZONES)
MECHANICS = ("tf_pct", "excursion_cm", "tee_mm", "velocity_mm_s")
CLIPS = ("encounter", "side", "zone", "clip", "valid", *MECHANICS)
INITIAL = (0, 1, 4, 5)


@dataclass(frozen=True)
class Measurements:
    clinical: Tensor
    regions: Tensor
    lag: Tensor
    available: Tensor
    target: Tensor

    def __len__(self) -> int:
        return self.target.numel()

    def validate(self) -> None:
        n = len(self)
        expected = ((n, 14), (n, 8, 4), (n,), (n, 8), (n,))
        for value, shape in zip(self.fields(), expected, strict=True):
            if value.shape != shape:
                raise ValueError("Unexpected measurement dimensions")
            if not torch.isfinite(value).all():
                raise ValueError("Nonfinite measurement")
        if self.available.dtype != torch.bool or not self.available[:, INITIAL].all():
            raise ValueError("Incomplete initial sweep")
        if ((self.target != 0) & (self.target != 1)).any():
            raise ValueError("Endpoint is not binary")

    def fields(self) -> tuple[Tensor, ...]:
        return self.clinical, self.regions, self.lag, self.available, self.target

    def select(self, indices: Tensor) -> "Measurements":
        return Measurements(*(field[indices] for field in self.fields()))

    def to(self, device: torch.device) -> "Measurements":
        return Measurements(*(field.to(device) for field in self.fields()))

    def chunks(self, size: int) -> Iterator["Measurements"]:
        for start in range(0, len(self), size):
            yield Measurements(*(field[start : start + size] for field in self.fields()))

    def require_full(self) -> None:
        if not self.available.all():
            raise ValueError("Paired all-zone analysis requires complete research sweeps")

    def initial(self) -> "Measurements":
        mask = torch.zeros_like(self.available)
        mask[:, INITIAL] = self.available[:, INITIAL]
        restricted = self.regions.masked_fill(~mask.unsqueeze(-1), 0)
        return Measurements(self.clinical, restricted, self.lag, mask, self.target)


@dataclass(frozen=True)
class Transform:
    center: Tensor
    scale: Tensor

    @classmethod
    def estimate(cls, derivation: Measurements) -> "Transform":
        derivation.require_full()
        regions = derivation.regions.flatten(0, 1)
        center = torch.cat([derivation.clinical.mean(0), regions.mean(0)])
        raw = torch.cat([derivation.clinical.std(0, correction=0), regions.std(0, correction=0)])
        return cls(center, torch.where(raw > 0, raw, torch.ones_like(raw)))

    def apply(self, data: Measurements) -> Measurements:
        clinical = (data.clinical - self.center[:14]) / self.scale[:14]
        regions = (data.regions - self.center[14:]) / self.scale[14:]
        regions = regions.masked_fill(~data.available.unsqueeze(-1), 0)
        return Measurements(clinical, regions, data.lag, data.available, data.target)


def measured_clips(
    file: Path, register: Register
) -> Iterator[tuple[str, int, int, list[float] | None]]:
    eligible = {screen.key for screen in register.eligible}
    seen: set[tuple[str, int, int]] = set()
    for row in rows(file, CLIPS):
        key = code(row, "encounter")
        if key not in eligible:
            raise ValueError("Clip without matching encounter")
        pair = choice(row, "side", SIDES), choice(row, "zone", ZONES)
        zone = REGIONS.index(pair)
        clip = count(row, "clip", 1, 3) - 1
        index = (key, zone, clip)
        if index in seen:
            raise ValueError("Duplicate clip")
        seen.add(index)
        values = None
        if flag(row, "valid"):
            values = [number(row, name) for name in MECHANICS]
            if values[2] <= 0:
                raise ValueError("Thickness must be positive")
        yield key, zone, clip, values


def reduce_clips(file: Path, register: Register) -> tuple[Tensor, Tensor]:
    lookup = {case.screen.key: i for i, case in enumerate(register.included)}
    shape = (len(lookup), 8, 3)
    valid = torch.zeros(shape, dtype=torch.bool)
    raw = torch.zeros((*shape, 4), dtype=torch.float64)
    for key, zone, clip, values in measured_clips(file, register):
        if key in lookup and values is not None:
            where = lookup[key], zone, clip
            raw[where] = torch.tensor(values, dtype=torch.float64)
            valid[where] = True
    available = valid.all(2)
    mean = raw.mean(2).masked_fill(~available.unsqueeze(-1), 0)
    return mean.float(), available


def assemble(file: Path, register: Register) -> Measurements:
    values, mask = reduce_clips(file, register)
    return pack_measurements(register, values, mask)


def pack_measurements(register: Register, values: Tensor, mask: Tensor) -> Measurements:
    cases: tuple[Encounter, ...] = register.included
    data = Measurements(
        torch.tensor([c.values for c in cases]),
        values,
        torch.tensor([c.lag_ms for c in cases]),
        mask,
        torch.tensor([c.failed for c in cases], dtype=torch.float32),
    )
    data.validate()
    return data
