# TrojanSAINT Replication Report

## 1. Goal

The goal of this assignment is to reproduce the main idea of TrojanSAINT. The paper treats a gate-level circuit as a graph and predicts whether every gate is normal or part of a hardware Trojan.

I focused on making a version that can run on a normal computer. It follows the same general steps, but it is not the exact model used by the authors.

## 2. Method

First, I parse each Verilog netlist. Gates are graph nodes and wires are graph edges. A gate is labeled as Trojan if its instance name contains `Trojan`, which is how the released benchmark files mark Trojan gates.

The node features are:

- one-hot encoded gate type
- graph degree information
- shortest distance to a primary input
- shortest distance to a primary output

I calculate mean neighbor features for two hops. During training, random walks sample smaller groups of nodes. A weighted classifier is used because there are much fewer Trojan gates than normal gates.

The threshold is selected on three validation circuits between 0.001 and 0.5. For practical validation, circuits from the same family as the test circuit are removed from training and validation.

## 3. Results

I ran a short experiment on three different circuit sizes using 15 epochs.

| Circuit | TPR | TNR | Balanced accuracy |
|---|---:|---:|---:|
| rs232t1000 | 0.462 | 0.698 | 0.580 |
| s15850t100 | 0.923 | 0.872 | 0.898 |
| s35932t100 | 0.467 | 0.987 | 0.727 |
| Average | 0.617 | 0.852 | 0.735 |

The medium-size circuit result was good. The other two had high TNR but lower TPR, so the model missed some Trojan gates. The result files are in `results/metrics.csv` and `results/summary.json`.

The paper reports an average TPR/TNR of 0.78/0.85 for practical validation. My result should not be directly treated as the same experiment because my training model and hardware are different.

## 4. Problems and substitutions

The original GitHub source download does not include the contents of its GraphSAINT submodule. The mentioned `DATE21.yaml` configuration file is also missing. The paper used 4 Nvidia V100 GPUs and reported the best result from six random seeds, which I could not repeat locally.

Because of this, I replaced the training backend with a small NumPy implementation. It still uses graph neighbor information, random-walk sampling, class weighting and validation threshold tuning. The included 17 TrustHub netlists are the files released by the original authors, so no commercial PDK was needed.

## 5. Limitations

- The model is a simplified CPU version, not the exact GraphSAINT model.
- The parser assumes common standard-cell output pin names.
- Only one fixed random seed is used by default.
- I ran a checked quick experiment on three targets. The script can run all 17 targets, but it takes longer.

## 6. Conclusion

This project reproduces the full basic pipeline from Verilog parsing to per-gate prediction. The results show that graph information and threshold tuning can detect many Trojan gates, but the simplified model is less stable than the result reported in the paper.

## References

1. H. Lashen et al., "TrojanSAINT: Gate-Level Netlist Sampling-Based Inductive Learning for Hardware Trojan Detection," ISCAS 2023.
2. Original code: <https://github.com/DfX-NYUAD/TrojanSAINT>
3. GraphSAINT: <https://github.com/GraphSAINT/GraphSAINT>
