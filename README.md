# TrojanSAINT replication

This is my replication of the paper **TrojanSAINT: Gate-Level Netlist Sampling-Based Inductive Learning for Hardware Trojan Detection**.

The original project uses GraphSAINT and GraphSAGE to find Trojan gates in gate-level Verilog netlists. I tried to reproduce the main pipeline with a smaller NumPy version which can run on a normal CPU.

## What is included

- parse gate-level Verilog files into graphs
- use gate type, degree and distance to input/output as features
- use neighbor mean features (similar to GraphSAGE)
- random-walk node sampling during training
- tune the classification threshold on validation circuits
- output TPR, TNR and predictions for each gate

The `data/netlists` folder contains the 17 netlists released by the paper authors.

## Run

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
python run_experiment.py --targets rs232t1000 s15850t100 s35932t100 --epochs 15
```

To run all netlists:

```bash
python run_experiment.py
```

The result files will be saved in `results/`.

## Test

```bash
python -m unittest discover -s tests
```

## Files

- `trojansaint/netlist.py`: Verilog parser and feature extraction
- `trojansaint/model.py`: graph features, sampler and classifier
- `run_experiment.py`: training and evaluation script
- `REPORT.md`: short report and results

## Note

This is not an exact reproduction of the paper results. The original GitHub repository has an empty GraphSAINT submodule in the downloaded source and the README mentions `DATE21.yaml`, but that file is missing. The paper also used 4 V100 GPUs and selected the best of six seeds. I did not have that environment, so I used a lightweight CPU implementation and one fixed seed.

Original paper/code:

- arXiv:2301.11804
- <https://github.com/DfX-NYUAD/TrojanSAINT>
