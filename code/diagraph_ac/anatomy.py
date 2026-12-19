import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .protocol import Reported, Study
from .sweeps import REGIONS, Measurements


def layout(settings: Reported, anatomical: bool) -> tuple[Tensor, Tensor]:
    prior = torch.zeros(8, 8)
    paired = torch.zeros_like(prior, dtype=torch.bool)
    for i, (side, region) in enumerate(REGIONS):
        for j, (other, zone) in enumerate(REGIONS):
            if i == j:
                continue
            if not anatomical:
                prior[i, j] = 1
            elif side == other:
                prior[i, j] = settings.adjacent if abs(i - j) == 1 else settings.distant
            elif region == zone:
                paired[i, j] = True
                prior[i, j] = settings.bilateral
    return prior, paired


def regional_contrast(hidden: Tensor, available: Tensor, prior: Tensor) -> Tensor:
    left, right = torch.triu(prior > 0, diagonal=1).nonzero(as_tuple=True)
    differences = (hidden[:, left] - hidden[:, right]).abs()
    present = (available[:, left] & available[:, right]).unsqueeze(-1)
    total = differences.masked_fill(~present, 0).sum(1)
    return total / present.sum(1).clamp_min(1)


def summarize(hidden: Tensor, available: Tensor, prior: Tensor) -> Tensor:
    present = available.unsqueeze(-1)
    masked = hidden.masked_fill(~present, 0)
    mean = masked.sum(1) / present.sum(1).clamp_min(1)
    maximum = hidden.masked_fill(~present, -torch.inf).amax(1)
    contrast = regional_contrast(hidden, available, prior)
    return torch.cat([mean, maximum, contrast, masked.flatten(1)], dim=1)


class EdgeAttention(nn.Module):
    lag_weight: nn.Parameter | None

    def __init__(self, width: int, dropout: float, anatomical: bool) -> None:
        super().__init__()
        self.channels = width // 2
        self.project = nn.Linear(width, width, bias=False)
        self.source = nn.Parameter(torch.empty(2, self.channels))
        self.destination = nn.Parameter(torch.empty(2, self.channels))
        nn.init.xavier_uniform_(self.source)
        nn.init.xavier_uniform_(self.destination)
        self.lag_weight = nn.Parameter(torch.ones(2)) if anatomical else None
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)

    def weights(
        self, values: Tensor, present: Tensor, lag: Tensor, prior: Tensor, paired: Tensor
    ) -> Tensor:
        source = (values * self.source[:, None, :]).sum(-1)
        destination = (values * self.destination[:, None, :]).sum(-1)
        content = F.leaky_relu(source.unsqueeze(-1) + destination.unsqueeze(-2), 0.2)
        logits = content + prior.clamp_min(1e-12).log()
        if self.lag_weight is not None:
            effect = lag[:, None, None, None] * self.lag_weight[None, :, None, None]
            logits = logits + effect * paired
        active = present[:, None, :] & present[:, :, None] & (prior > 0)
        empty = ~active.any(-1, keepdim=True)
        logits = logits.masked_fill(~active[:, None], -torch.inf)
        logits = logits.masked_fill(empty[:, None], 0)
        return logits.softmax(-1).masked_fill(~active[:, None], 0)

    def forward(
        self, hidden: Tensor, present: Tensor, lag: Tensor, prior: Tensor, paired: Tensor
    ) -> Tensor:
        values = self.project(hidden).reshape(-1, 8, 2, self.channels).transpose(1, 2)
        attention = self.weights(values, present, lag, prior, paired)
        messages = torch.matmul(self.dropout(attention), values)
        merged = messages.transpose(1, 2).reshape_as(hidden)
        output: Tensor = self.norm(hidden + F.elu(merged))
        return output.masked_fill(~present.unsqueeze(-1), 0)


def perceptron(inputs: int, hidden: int, outputs: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, outputs)
    )


class DiaphragmGraph(nn.Module):
    prior: Tensor
    paired: Tensor

    def __init__(self, study: Study, anatomical: bool) -> None:
        super().__init__()
        e, p = study.engineering, study.reported
        self.lag_scale = e.lag_scale_ms
        self.anatomical = anatomical
        prior, paired = layout(p, anatomical)
        self.register_buffer("prior", prior)
        self.register_buffer("paired", paired)
        self.node = perceptron(5, e.width, e.width, p.dropout)
        self.clinical = perceptron(14, e.clinical_width, e.clinical_width, p.dropout)
        self.propagation = nn.ModuleList(
            [EdgeAttention(e.width, p.dropout, anatomical) for _ in range(2)]
        )
        self.risk = perceptron(11 * e.width + e.clinical_width, e.head_width, 1, p.dropout)

    def encode(self, batch: Measurements) -> Tensor:
        flag = batch.available.unsqueeze(-1)
        features = torch.cat([batch.regions.masked_fill(~flag, 0), flag.float()], dim=2)
        h = F.relu(self.node(features)).masked_fill(~flag, 0)
        for layer in self.propagation:
            h = layer(h, batch.available, batch.lag / self.lag_scale, self.prior, self.paired)
        return h

    def forward(self, batch: Measurements) -> Tensor:
        vectors = self.encode(batch)
        graph = summarize(vectors, batch.available, self.prior)
        bedside = F.relu(self.clinical(batch.clinical))
        logits: Tensor = self.risk(torch.cat((bedside, graph), dim=1))
        return logits.flatten()
