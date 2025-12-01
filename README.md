Fuzzy-Tolerance KSOM (single-file)

This repository was replaced with a single-file implementation named `project.py` that contains:

- FuzzyKSOM and EuclideanKSOM implementations
- Metrics and plotting helpers
- Experiment runner and sweep utilities

Quick start

- Create and activate a venv, then run the single-file project. Example:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy scikit-learn matplotlib seaborn pandas tqdm
# run iris experiment
python project.py --action run --dataset iris --outdir out/iris_single --runs 3
```

The file `project.py` is at the repository root. It includes CLI flags for running experiments, sweeps, and generating a small markdown report.

Datasets
 - Iris and Wine are available via scikit-learn and are supported out of the box.
 - Seeds: place a CSV `data/seeds.csv` with numeric features and a final integer class label column. The runner will load this if `--dataset seeds` is used and a local file exists; otherwise a Wine-subset placeholder is used.
 - Microarray subset: place a CSV `data/microarray_subset.csv` (samples x features, optionally with a `label` column). Use `--dataset microarray` and the runner will attempt to load `data/microarray_subset.csv`.

Outputs
 - The runner generates U-Matrix, hit map, and membership entropy images, plus `summary.csv` with metrics for both models in the specified output directory.
