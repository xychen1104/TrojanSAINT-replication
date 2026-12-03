from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from trojansaint.model import SampledGraphClassifier, rates, select_threshold
from trojansaint.netlist import load_directory


def family(name: str) -> str:
    return name.split("t", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run practical-validation TrojanSAINT replication")
    parser.add_argument("--data", default="data/netlists")
    parser.add_argument("--output", default="results")
    parser.add_argument("--targets", nargs="*", help="Target circuit names (default: all)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=439)
    args = parser.parse_args()

    graphs = load_directory(args.data)
    by_name = {g.name: g for g in graphs}
    targets = args.targets or sorted(by_name)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for run_index, target_name in enumerate(targets):
        target = by_name[target_name]
        eligible = [g for g in graphs if g.name != target_name and family(g.name) != family(target_name)]
        if len(eligible) < 4:
            raise RuntimeError(f"Not enough cross-family circuits for {target_name}")
        rng = np.random.default_rng(args.seed + run_index)
        val_idx = set(map(int, rng.choice(len(eligible), size=3, replace=False)))
        validation = [g for i, g in enumerate(eligible) if i in val_idx]
        training = [g for i, g in enumerate(eligible) if i not in val_idx]
        model = SampledGraphClassifier(args.seed + run_index).fit(training, epochs=args.epochs)
        threshold, val_metrics = select_threshold(validation, [model.predict_proba(g) for g in validation])
        test_prob = model.predict_proba(target)
        metrics = rates(target.labels, test_prob, threshold)
        row = {
            "target": target_name,
            "nodes": len(target.labels),
            "trojan_nodes": int(target.labels.sum()),
            "threshold": threshold,
            "validation_balanced_accuracy": val_metrics["balanced_accuracy"],
            **metrics,
        }
        rows.append(row)
        predictions = [{"node": i, "instance": inst, "label": int(target.labels[i]),
                        "probability": float(test_prob[i]), "prediction": int(test_prob[i] >= threshold)}
                       for i, inst in enumerate(target.instances)]
        (output / f"{target_name}_predictions.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
        print(json.dumps(row))

    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {key: float(np.mean([r[key] for r in rows])) for key in ("tpr", "tnr", "balanced_accuracy")}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("AVERAGE", json.dumps(summary))


if __name__ == "__main__":
    main()
