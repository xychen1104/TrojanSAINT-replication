# TrojanSAINT - CPU-friendly replication

This repository reproduces the main experimental idea of **TrojanSAINT: Gate-Level Netlist Sampling-Based Inductive Learning for Hardware Trojan Detection** (ISCAS 2023): node-level hardware-Trojan detection on gate-level netlists, graph-neighborhood learning, random-walk sampling, class-imbalance handling, and validation-set threshold tuning.

## Reproduced components

- Parses flattened gate-level Verilog into one graph per circuit (gates are nodes, nets induce edges).
- Labels instances whose names contain `Trojan` as malicious, matching the released TrustHub artifacts.
- Extracts gate-family one-hot features, degree features, and shortest-path distances to primary inputs/outputs.
- Uses two-hop mean neighborhood aggregation (the GraphSAGE mean operator) and random-walk mini-batch sampling.
- Uses a class-weighted node classifier and searches thresholds from 0.001 through 0.5 on validation circuits.
- Implements the paper's practical split: no circuit from the test circuit's design family is allowed into training or validation.
- Writes per-gate predictions plus TPR, TNR, and balanced accuracy.

## Quick start

Only Python 3.10+ and NumPy are required.

```bash
python -m pip install -r requirements.txt
python run_experiment.py --targets rs232t1000 s15850t100 s35932t100 --epochs 15
```

Run all 17 released benchmarks with the default 40 epochs:

```bash
python run_experiment.py
```

Outputs are written to `results/metrics.csv`, `results/summary.json`, and one per-node JSON file per target. The repository includes a checked quick-run result for three circuit scales.

## Test

```bash
python -m unittest discover -s tests
```

## Repository structure

```text
trojansaint/
  netlist.py          Verilog parser and paper-aligned features
  model.py            random-walk sampler, graph aggregation, classifier
data/netlists/        17 netlists released by the original authors
results/              reproducible quick-run outputs
run_experiment.py     practical-validation experiment driver
REPORT.md             method, results, limitations, and source mapping
```

## Important replication note

The original repository's `GraphSAINT` directory is a git submodule and is empty in GitHub source archives. Its README also refers to `DATE21.yaml`, which is not present. This implementation therefore uses a transparent NumPy substitute rather than claiming bit-for-bit reproduction. The substitute preserves the paper's central graph aggregation, random-walk sampling, class weighting, threshold tuning, and practical-validation protocol, while running on a CPU without commercial tools or a 4x V100 cluster.

## Sources and attribution

- Paper: H. Lashen, L. Alrahis, J. Knechtel, and O. Sinanoglu, "TrojanSAINT: Gate-Level Netlist Sampling-Based Inductive Learning for Hardware Trojan Detection," ISCAS 2023, arXiv:2301.11804.
- Original code and released netlists: <https://github.com/DfX-NYUAD/TrojanSAINT>
- GraphSAINT: H. Zeng et al., ICLR 2020, <https://github.com/GraphSAINT/GraphSAINT>

The implementation in this repository is MIT-licensed. The included benchmark netlists are redistributed from the authors' public artifact for academic replication; their original provenance and terms remain applicable.
