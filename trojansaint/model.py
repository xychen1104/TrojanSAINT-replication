from __future__ import annotations

import numpy as np

from .netlist import CircuitGraph


def aggregate(x: np.ndarray, adjacency: list[np.ndarray]) -> np.ndarray:
    out = np.zeros_like(x)
    for i, neighbors in enumerate(adjacency):
        out[i] = x[neighbors].mean(axis=0) if len(neighbors) else x[i]
    return out


def graph_features(graph: CircuitGraph) -> np.ndarray:
    x0 = graph.features
    x1 = aggregate(x0, graph.adjacency)
    x2 = aggregate(x1, graph.adjacency)
    return np.concatenate([x0, x1, x2], axis=1)


def random_walk_sample(adjacency: list[np.ndarray], rng: np.random.Generator,
                       roots: int = 64, depth: int = 3) -> np.ndarray:
    n = len(adjacency)
    current = rng.integers(0, n, size=min(roots, n))
    sampled = set(map(int, current))
    for _ in range(depth):
        next_nodes = []
        for node in current:
            choices = adjacency[int(node)]
            nxt = int(rng.choice(choices)) if len(choices) else int(node)
            sampled.add(nxt)
            next_nodes.append(nxt)
        current = np.asarray(next_nodes)
    return np.fromiter(sampled, dtype=np.int32)


class SampledGraphClassifier:
    """Weighted logistic node classifier over two-hop mean GraphSAGE features."""

    def __init__(self, seed: int = 439):
        self.seed = seed
        self.mean = None
        self.scale = None
        self.weights = None
        self.bias = 0.0

    def _transform(self, graph: CircuitGraph) -> np.ndarray:
        x = graph_features(graph)
        return (x - self.mean) / self.scale

    def fit(self, graphs: list[CircuitGraph], epochs: int = 40, lr: float = 0.05,
            weight_decay: float = 1e-4, samples_per_graph: int = 5) -> "SampledGraphClassifier":
        rng = np.random.default_rng(self.seed)
        all_x = np.concatenate([graph_features(g) for g in graphs])
        self.mean = all_x.mean(axis=0)
        self.scale = all_x.std(axis=0) + 1e-6
        self.weights = rng.normal(0, 0.01, all_x.shape[1])
        positives = sum(int(g.labels.sum()) for g in graphs)
        negatives = sum(len(g.labels) - int(g.labels.sum()) for g in graphs)
        positive_weight = min(50.0, negatives / max(positives, 1))
        for epoch in range(epochs):
            order = rng.permutation(len(graphs))
            eta = lr / np.sqrt(epoch + 1)
            for gi in order:
                graph = graphs[int(gi)]
                x_all = self._transform(graph)
                for _ in range(samples_per_graph):
                    idx = random_walk_sample(graph.adjacency, rng)
                    y = graph.labels[idx].astype(np.float64)
                    x = x_all[idx]
                    logits = np.clip(x @ self.weights + self.bias, -30, 30)
                    prob = 1.0 / (1.0 + np.exp(-logits))
                    importance = np.where(y > 0, positive_weight, 1.0)
                    error = (prob - y) * importance / max(1, len(y))
                    self.weights -= eta * (x.T @ error + weight_decay * self.weights)
                    self.bias -= eta * error.sum()
        return self

    def predict_proba(self, graph: CircuitGraph) -> np.ndarray:
        logits = np.clip(self._transform(graph) @ self.weights + self.bias, -30, 30)
        return 1.0 / (1.0 + np.exp(-logits))


def rates(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    pred = probabilities >= threshold
    pos = labels == 1
    neg = ~pos
    tpr = float((pred & pos).sum() / max(1, pos.sum()))
    tnr = float((~pred & neg).sum() / max(1, neg.sum()))
    return {"tpr": tpr, "tnr": tnr, "balanced_accuracy": (tpr + tnr) / 2}


def select_threshold(graphs: list[CircuitGraph], probabilities: list[np.ndarray]) -> tuple[float, dict[str, float]]:
    labels = np.concatenate([g.labels for g in graphs])
    probs = np.concatenate(probabilities)
    candidates = np.linspace(0.001, 0.5, 500)
    scored = [(float(t), rates(labels, probs, float(t))) for t in candidates]
    return max(scored, key=lambda item: (item[1]["balanced_accuracy"], item[1]["tpr"]))
