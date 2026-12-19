from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch import Tensor

from .enrolment import Register, read_register
from .participants import read_participants
from .protocol import Study
from .records import digest
from .sweeps import Measurements, Transform, assemble


@dataclass(frozen=True)
class Split:
    derivation: Tensor
    internal: Tensor
    b: Tensor
    c: Tensor
    silent: Tensor
    visible: Tensor

    def groups(self) -> dict[str, Tensor]:
        prospective = torch.cat((self.silent, self.visible))
        site_a = torch.cat((self.derivation, self.internal))
        return {
            "internal": self.internal,
            "external_B": self.b,
            "external_C": self.c,
            "silent": self.silent,
            "visible": self.visible,
            "prospective": prospective,
            "development_A": site_a,
            "retrospective": torch.cat((site_a, self.b, self.c)),
        }

    def verify(self, register: Register) -> None:
        parts = (self.derivation, self.internal, self.b, self.c, self.silent, self.visible)
        indices = torch.cat(parts).sort().values
        if not torch.equal(indices, torch.arange(len(register.included))):
            raise ValueError("Cohorts overlap or fail to exhaust registry")
        for subset in (self.derivation, self.internal):
            records = [register.included[i].screen for i in subset.tolist()]
            if any(item.prospective or item.site != "A" for item in records):
                raise ValueError("Out-of-sample record in development")
            if len({register.included[j].failed for j in subset.tolist()}) < 2:
                raise ValueError("Both outcomes needed in each Site A partition")


def partition(register: Register, study: Study) -> Split:
    buckets: dict[str, list[int]] = {key: [] for key in ("A", "B", "C", "silent", "visible")}
    for i, case in enumerate(register.included):
        screen = case.screen
        buckets[screen.phase if screen.prospective else screen.site].append(i)
    site = buckets["A"]
    assignments = [register.included[i].screen.split for i in site]
    if any(assignments):
        if any(role not in ("derivation", "internal") for role in assignments):
            raise ValueError("Incomplete Site A membership")
        train = [i for i in site if register.included[i].screen.split == "derivation"]
        hold = [i for i in site if register.included[i].screen.split == "internal"]
        if len(train) != int(study.reported.fraction * len(site)):
            raise ValueError("Recorded split differs from the study fraction")
    else:
        status = [register.included[i].failed for i in site]
        train, hold = train_test_split(
            site,
            train_size=study.reported.fraction,
            stratify=status,
            random_state=study.engineering.split_seed,
        )
    groups = [train, hold, buckets["B"], buckets["C"], buckets["silent"], buckets["visible"]]
    split = Split(*(torch.tensor(indices, dtype=torch.long) for indices in groups))
    split.verify(register)
    return split


@dataclass(frozen=True)
class Cohort:
    register: Register
    raw: Measurements
    split: Split
    transform: Transform
    inputs: dict[str, str]

    def development_identity(self) -> dict[str, str]:
        h = sha256()
        for group, indices in (
            ("derivation", self.split.derivation),
            ("internal", self.split.internal),
        ):
            h.update(group.encode())
            for i in indices.tolist():
                h.update(self.register.included[i].screen.key.encode() + bytes([0]))
            for tensor in self.raw.select(indices).fields():
                h.update(tensor.contiguous().numpy().tobytes())
        return {"development_sha256": h.hexdigest()}

    def training_pair(self) -> tuple[Measurements, Measurements]:
        train = self.raw.select(self.split.derivation)
        validation = self.raw.select(self.split.internal)
        return self.transform.apply(train), self.transform.apply(validation)


def load_cohort(folder: Path, study: Study) -> Cohort:
    roster = folder / "encounters.csv"
    clips = folder / "clips.csv"
    participants = folder / "participants.csv"
    dictionary = folder / "columns.json"
    if participants.is_file():
        if roster.exists() or clips.exists():
            raise ValueError("Separate the participant table from raw registry files")
        register, raw = read_participants(participants, dictionary)
        files = [participants] + ([dictionary] if dictionary.is_file() else [])
    else:
        register = read_register(roster)
        raw = assemble(clips, register)
        files = [roster, clips]
    split = partition(register, study)
    raw.select(split.groups()["development_A"]).require_full()
    transform = Transform.estimate(raw.select(split.derivation))
    return Cohort(register, raw, split, transform, {file.name: digest(file) for file in files})
