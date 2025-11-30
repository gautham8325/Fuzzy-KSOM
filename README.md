# Fuzzy-Tolerance KSOM (μ-Distance BMU)

This repository contains a lightweight implementation of a Fuzzy-Tolerance Kohonen SOM (KSOM) that uses per-feature tolerance-based similarities aggregated via a t-norm to compute BMUs (max μ-similarity) instead of Euclidean distance.

Quick start

- Create a virtualenv and install requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- Run the Iris smoke experiment:

```bash
python -m src.run_experiments --dataset iris --outdir out/iris
```

Files

- `src/fuzzy_ksom.py` - core FuzzyKSOM class
- `src/utils.py` - helper functions for metrics and plotting
- `src/run_experiments.py` - runner to run experiments on Iris/Wine/Seeds
- `requirements.txt`

Notes

- This is a compact implementation intended for reproducible experiments and quick validation.

Datasets
 - Iris and Wine are available via scikit-learn and are supported out of the box.
 - Seeds: place a CSV `data/seeds.csv` with numeric features and a final integer class label column. The runner will load this if `--dataset seeds` is used and a local file exists; otherwise a Wine-subset placeholder is used.
 - Microarray subset: place a CSV `data/microarray_subset.csv` (samples x features, optionally with a `label` column). Use `--dataset microarray` and the runner will attempt to load `data/microarray_subset.csv`.

Outputs
 - The runner generates U-Matrix, hit map, and membership entropy images, plus `summary.csv` with metrics for both models in the specified output directory.
