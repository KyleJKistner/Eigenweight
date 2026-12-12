"""Can a regularized linear model use the signed coordinates at this sample size?

Train only on the same examples available to the fresh branch. Remove means
within a panel, where all candidates share a prompt set, layer and edit.
"""

import numpy as np

from .signal_analysis import _panels, analyze
from .common import digest
from .weight_signal import partners, targets


def _vectors(groups, treatment, interactions):
    features = []
    for group in groups:
        rows = group["rows"]
        order = partners(group) if treatment == "swapped" else range(len(rows))
        directions = np.asarray(
            [
                [
                    np.frombuffer(role.encode("ascii"), dtype="uint8")
                    for role in rows[i]["directions"]
                ]
                for i in order
            ],
            dtype=float,
        )
        if directions.shape != (8, 3, 1024) or directions.min() < 48 or directions.max() > 56:
            raise ValueError("expected linked three-vector codes")
        directions -= 52.0
        if treatment == "masked":
            directions.fill(0)
        if interactions:
            # Aligned input and output coordinates are in the residual stream.
            g, u, d = directions.transpose(1, 0, 2)
            directions = np.stack((g, u, d, g * u, g * d, u * d, g * u * d), axis=1)
        norms = np.linalg.norm(directions, axis=-1, keepdims=True)
        normalized = directions / np.maximum(norms, 1e-12)
        block = normalized.reshape(8, -1) / np.sqrt(directions.shape[1])
        features.append(block - block.mean(0, keepdims=True))
    return np.vstack(features)


def _predict(train, held, interactions):
    x = _vectors(train, "correct", interactions)
    labels = np.stack([targets(g) for g in train])
    y = (labels - labels.mean(axis=1, keepdims=True)).reshape(-1, 2)
    # Fixed penalty of one. The dual solve avoids a 7,168 x 7,168 matrix.
    beta = x.T @ np.linalg.solve(x @ x.T + np.eye(len(x)), y)
    return {
        key: (_vectors(held, key, interactions) @ beta).reshape(len(held), 8, 2).tolist()
        for key in ("correct", "swapped", "masked")
    }


def controls(train, held):
    _panels(train, held)
    report = {}
    for label, interactions in (("linear", False), ("interactions", True)):
        predictions = _predict(train, held, interactions)
        inputs = dict(
            panel_hash=digest(held), ids=[g["request"] for g in held], predictions=predictions
        )
        stats = analyze(train, held, {"fresh": inputs})
        metrics = stats["by_condition"]
        # With all coordinates masked the centered design is identically
        # zero. Use the same uniform-choice expectation as the zero policy.
        if np.any(predictions["masked"]):
            raise ValueError("masked signed-vector control should have zero features")
        for key in ("selected_mean_delta", "selected_gain_for_correct", "selected_paired95"):
            metrics["masked"][key] = metrics["zero"][key]
        report[label] = dict(predictions=predictions, by_condition=metrics)
    return dict(
        exploratory=True, training_hash=digest(train), panel_hash=digest(held), models=report
    )
