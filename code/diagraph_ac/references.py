from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .endpoints import Indices, Vector
from .protocol import Study
from .sweeps import Measurements


@dataclass(frozen=True)
class Design:
    name: str
    features: Vector
    model: Any

    def estimate(self, train: Indices, y: Vector) -> Vector:
        matrix = (
            csr_matrix(self.features)
            if isinstance(self.model, LogisticRegression)
            else self.features
        )
        self.model.fit(matrix[train], y[train])
        probabilities: Vector = self.model.predict_proba(matrix)[:, 1]
        return probabilities


def designs(data: Measurements, study: Study) -> tuple[Design, ...]:
    data.require_full()
    e = study.engineering
    bedside = data.clinical.double().numpy()
    regional = data.regions.double().numpy()
    global_values = np.column_stack([bedside, regional.mean(axis=1)])
    complete = np.column_stack([bedside, regional.reshape(len(data), 32)])
    logistic = {"C": e.logistic_c, "max_iter": 2000, "solver": "lbfgs"}
    histogram = HistGradientBoostingClassifier(
        learning_rate=e.tree_rate,
        max_iter=e.trees,
        max_leaf_nodes=e.leaves,
        random_state=e.split_seed,
        early_stopping=False,
    )
    return (
        Design("clinical", bedside, LogisticRegression(**logistic)),
        Design("global", global_values, LogisticRegression(**logistic)),
        Design("histogram", complete, histogram),
    )


def references(data: Measurements, train: Indices, study: Study) -> dict[str, Vector]:
    y = data.target.numpy()
    with threadpool_limits(limits=study.engineering.threads):
        return {design.name: design.estimate(train, y) for design in designs(data, study)}
