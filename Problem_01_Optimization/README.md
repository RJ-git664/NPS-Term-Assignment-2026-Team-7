# Problem 1 — Second-Order Optimization

Section I, Question 7 | TEC-323 | ID ending in 7

## Objective
Compare full-batch gradient descent, Adam and L-BFGS on small (105 parameters) and medium (1,185 parameters) neural networks.

## Dataset
Synthetic regression: y = sin(x1) + cos(x2) + Gaussian noise (standard deviation 0.1). 1,000 samples, seed 42, 80/20 train/test split.

## Reproduce
Run from this folder using Python 3:

```bash
pip install -r requirements.txt
python dataset.py
python benchmark.py
```
Close each plot window to continue if running locally. The scripts regenerate the CSV and PNG files.

## Results
Seven configurations are recorded in [benchmark_results.csv](benchmark_results.csv). Small-network L-BFGS achieved test MSE 0.01015 versus 0.08163 for GD and 0.02784 for Adam. L-BFGS needed fewer outer steps but more gradient evaluations. Reducing medium-network L-BFGS history from 10 to 1 reduced persistent optimizer tensor memory from 101.92 to 18.53 KiB.

![Dataset](dataset.png)
![Convergence by steps](convergence_0.png)
![Convergence by gradient evaluations](convergence_1.png)
![Convergence by time](convergence_2.png)

## Limitations
Single dataset and initialization seed; manually selected learning rates; directional curvature rather than full Hessian; optimizer state memory excludes peak RAM. Timing depends on hardware and software versions. Dependencies are not version-pinned.

## Implementation
Dataset generation and experiment orchestration use NumPy, Pandas, Matplotlib and scikit-learn. Neural-network differentiation and optimizer implementations are provided by PyTorch.
