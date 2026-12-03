# TrojanSAINT Replication Report

## 1. Objective

This project replicates the core claim of TrojanSAINT: gate-level hardware Trojans can be localized as a node-classification problem by combining simple structural features, neighborhood aggregation, sampling, and validation-based threshold tuning. The target is a reproducible CPU implementation, not an unsupported claim of exact numerical reproduction.

## 2. Paper method mapped to this implementation

| Paper component | Replication |
|---|---|
| Gate-level Verilog graph | Gates become nodes; driver-consumer nets create undirected edges |
| Node features | Gate-family one-hot, structural degree features, PI/PO shortest distances |
| GraphSAGE mean aggregation | Two successive mean-neighbor aggregations, concatenated with self features |
| GraphSAINT random-walk sampler | Random roots followed for three steps to form training mini-batches |
| Imbalanced node labels | Positive-class weighting capped at 50x for numerical stability |
| Threshold tuning | 500 thresholds in [0.001, 0.5], maximizing mean(TPR,TNR) on validation |
| Practical validation | The complete test design family is excluded from both train and validation |
| Localization | Per-instance probability and predicted label are saved as JSON |

## 3. Open-source substitutions and obstacles

No proprietary PDK or EDA tool is required because the authors released already flattened netlists. The original GitHub artifact has two blockers for exact replay: its GraphSAINT dependency is an unmaterialized git submodule in source archives, and the documented `DATE21.yaml` configuration is absent. The paper also reports selecting the best of six random seeds on a four-V100 cluster. This repository replaces that unavailable training stack with a compact NumPy model and records one fixed seed by default (`439`).

These choices make the result auditable and inexpensive, but the numerical results should not be compared as a bit-for-bit rerun of Table II. The correct comparison is methodological: whether graph context plus threshold tuning can recover Trojan nodes on unseen circuit families while retaining benign-node specificity.

## 4. Experimental protocol

The supplied quick run uses three targets covering small, medium, and large graphs: `rs232t1000`, `s15850t100`, and `s35932t100`. For each target, all circuits sharing its prefix before `t` are excluded, three eligible circuits are sampled for validation, and the remainder are used for training. A threshold is chosen only from validation labels. The test circuit remains unseen until the final evaluation.

The full command is:

```bash
python run_experiment.py --targets rs232t1000 s15850t100 s35932t100 --epochs 15
```

The generated `results/metrics.csv` is the authoritative run record. TPR measures detected Trojan gates, TNR measures correctly rejected benign gates, and their mean is balanced accuracy.

### Checked quick-run results

| Target | Nodes | Trojan nodes | Selected threshold | TPR | TNR | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| rs232t1000 | 215 | 13 | 0.303 | 0.462 | 0.698 | 0.580 |
| s15850t100 | 2,182 | 26 | 0.500 | 0.923 | 0.872 | 0.898 |
| s35932t100 | 5,441 | 15 | 0.372 | 0.467 | 0.987 | 0.727 |
| **Macro average** | - | - | - | **0.617** | **0.852** | **0.735** |

These are fresh outputs from the exact command above, not values copied from the paper. The medium circuit is reproduced strongly; the two harder cross-family cases retain high specificity but lower sensitivity. That gap is consistent with the expected cost of replacing the original trainable GraphSAINT stack and six-seed best-run selection with a small fixed-seed CPU model. It is also why this report presents the result as a transparent replication rather than overstating agreement with the paper's 0.78/0.85 practical-validation average.

## 5. Reproducibility

- Python 3.10+ and NumPy are the only runtime requirements.
- The experiment and split RNGs are seeded.
- Every test instance receives a saved probability and binary decision.
- The script supports all 17 released benchmarks by omitting `--targets`.
- Unit tests exercise parsing, Trojan labeling, graph construction, and feature generation.

## 6. Limitations

1. This is a faithful compact adaptation, not the unpublished original configuration.
2. Pin-direction inference uses common standard-cell output names; a new library may require extending `OUTPUT_PINS`.
3. The lightweight classifier aggregates two-hop graph context but does not train the aggregation weights end-to-end as the original GraphSAINT/GraphSAGE stack does.
4. The paper selects the best of six seeds; this repository defaults to one seed to avoid optimistic reporting.
5. Exact Table II reproduction would require the missing configuration, exact software versions, and reported GPU environment.

## 7. Conclusion

The repository provides a complete, inspectable reproduction path from raw gate-level netlists to localized predictions and quantitative metrics. It preserves the paper's most important experimental safeguards, documents every substitution, and is designed so that the original GraphSAINT backend can later be plugged in without changing the dataset or evaluation protocol.
