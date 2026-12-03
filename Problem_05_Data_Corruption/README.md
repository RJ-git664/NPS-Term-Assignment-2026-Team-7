# Problem 05 — Data Corruption Detection (Team 7)

TEC-323, Section V, Question 7. Synthetic industrial sensor data: six correlated measurements, three operating classes, 3000 samples (60/20/20 train/validation/test). Train a classifier and a bottleneck autoencoder on clean data. Fit scaling and Isolation Forest on training data only; calibrate each detector at the 95th percentile of clean validation scores. Reject missing readings explicitly except in the AE-only ablation. Evaluate seven corruption settings and three seeds; each test mixture contains equal numbers of clean and corrupted rows. Drift is a ramp across test rows, not a physical time series. Severity is in standardized feature units. Missing values affect one feature per row; outliers affect one feature; noise affects all features. No corrupted test data is used to calibrate thresholds.

## Run
```sh
python -m pip install -r requirements.txt
python dataset.py
python benchmark.py
```
Dataset parameters can be changed in `generate`; preserve six features and three classes unless updating the model. All output CSVs, plots and weights are regenerated. `corrupted_test.csv` contains standardized corrupted inputs for seed 99. `models.pt` stores classifier and autoencoder weights, scaler statistics and thresholds. `summary.csv` averages three corruption seeds, not three independently trained models. Training history records last minibatch loss per epoch. Timing measures scoring two test sets, not total training or network latency. Accepted accuracy is measured only on non-rejected rows of the balanced mixture; coverage must be reported alongside it. Rejected rows receive no prediction in deployment; benchmark computes all predictions offline to compare. Synthetic correlations favor reconstruction methods; subtle drift is difficult to detect. No guarantee of real-world detection.

## Results
Clean classifier accuracy 99.83%. Mean corruption recall: AE + missing check 91.2%, AE only 87.6%, Z-score 65.1%, Isolation Forest 44.5%. See summary.csv for exact values. Strong outliers substantially reduce unguarded accuracy; mild drift is harder to identify. 

Reference: Goodfellow et al., Deep Learning (2016), chapter 14; Liu et al., Isolation Forest (2008).
