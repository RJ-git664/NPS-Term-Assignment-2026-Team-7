# Problem 03 — Federated Learning (Team 7)
TEC-323 Neural Processing and Systems, Section III Question 7.

## Run
```sh
python -m pip install -r requirements.txt
python dataset.py
python benchmark.py
```
The scripts work on CPU. Synthetic sklearn classification data: 3000 samples, 10 features, 3 classes, 2400 training and 600 test samples, five clients. Seed 42 for dataset, 42/43/44 for model runs. Client IDs -1 identify held-out test rows. Fixed scaling X/3 requires no pooled fitted statistics.

## Experiment
Two-layer MLP (10-32-3), 451 float32 parameters, SGD lr 0.05, batches at most 64, 2 local epochs by default, 30 rounds. Compare centralized and independent baselines with weighted FedAvg under balanced and skewed label partitions, 100/60/20% participation, 10 rounds and one local epoch. Independent metrics are averages of five models evaluated on the same global test set, not an ensemble. Centralized blocks are epochs rather than communication rounds. The final metrics and diagnostic curves are computed on the held-out test set; no selection or tuning using those curves. Noise test adds Gaussian noise (SD 0.15) to scaled inputs. Communication counts only model tensor payload in both directions, excluding data transfer for central baseline, protocol overhead and metadata. Simulation uses one process and shared memory, not actual network traffic or privacy guarantees.

## Results
See summary.csv for means over three runs, benchmark_results.csv for individual runs, convergence.csv for round curves and PNG plots. Central 97.50%, independent non-IID 82.86%, FedAvg non-IID 94.50%, 60% participation 94.67%, 20% participation 90.83%. These are dataset-specific observations, not general guarantees.

Reference: McMahan et al. (2017), Communication-Efficient Learning of Deep Networks from Decentralized Data, AISTATS.
