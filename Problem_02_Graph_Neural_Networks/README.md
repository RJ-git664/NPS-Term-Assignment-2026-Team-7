# Problem 2 — Graph Neural Networks for Learning from Relational Data
TEC-323 | Team 7 | Section II, Question 7

## Reproduce
```bash
python -m pip install -r requirements.txt
python dataset.py
python benchmark.py
```
CPU only; Python 3.10+ recommended. Tested with PyTorch 2.10.0 CPU.

## Dataset
Synthetic undirected social interaction graph, 600 nodes, 3 balanced communities, 8 noisy features, 4044 edges. Within-community edge probability 0.06; between-community probability 0.004. Seed 42. Stratified split: 120 training, 120 validation, 360 test nodes. Features standardized using training nodes only. Transductive: all node features and edges visible, only training labels used for gradients; validation labels select checkpoint. No external dataset.

## Experiment
Logistic regression, MLP and two-layer GCN; GCN edge removal 0, 25, 50, 75, 90 and 100 percent. Three model seeds (42,43,44); fixed dataset and fixed nested edge-removal permutation (123). Adam lr 0.02, weight decay 0.0005, 120 epochs, best validation loss checkpoint. Alternative test graph independently removes 50% of original edges (seed 999); this tests changed connectivity, not necessarily additional deletion relative to training. At 100% removal this restores some edges; the resulting improvement is not robustness to further deletion.

## Files
- dataset.py: generator and graph plot
- benchmark.py: models, training, metrics and plots
- nodes.csv, edges.csv: dataset
- benchmark_results.csv: 24 individual runs
- summary.csv: mean metrics and sample standard deviation of accuracy
- graph.png, accuracy.png, edge_ablation.png, convergence.png, confusion_matrix.png: generated figures

## Findings
Full GCN mean test accuracy 99.72%, MLP 52.13%, logistic regression 54.54%. Removing all edges makes the GCN mathematically equivalent to the MLP. Full GCN accuracy on changed graph 91.11%. These findings apply to this strongly homophilous synthetic graph only. Dense adjacency is not scalable; timings depend on machine. Repeated model seeds do not measure variability across graph realizations.

## Reference
Kipf and Welling, Semi-Supervised Classification with Graph Convolutional Networks, ICLR 2017. PyTorch provides autograd, linear layers and Adam; graph normalization and aggregation are implemented directly.
