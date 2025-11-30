import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .run_experiments import load_dataset
from .fuzzy_ksom import FuzzyKSOM
from .euclidean_ksom import EuclideanKSOM
from .utils import standardize, estimate_tolerances_mad, estimate_tolerances_percentile
from .utils import compute_purity, compute_nmi, compute_ari, quantization_error, topographic_error, membership_entropy

def run_sweep(dataset, outdir, tnorms, tol_scales, mode='mad', runs=3, m=6, n=6, max_iter=200):
    os.makedirs(outdir, exist_ok=True)
    X, y = load_dataset(dataset)
    Xs, scaler = standardize(X)
    # estimate base tolerances
    if mode == 'mad':
        base_tol = estimate_tolerances_mad(X)
    else:
        base_tol = estimate_tolerances_percentile(X, pct=90)

    rows = []
    for tnorm in tnorms:
        for scale in tol_scales:
            for run_i in range(runs):
                seed = run_i
                tol = base_tol * scale
                model = FuzzyKSOM(m=m, n=n, dim=Xs.shape[1], max_iter=max_iter, lr=0.5, sigma=max(m,n)/2,
                                   feature_mode='gaussian', tolerances=tol, tnorm=tnorm, random_state=seed)
                model.fit(Xs, verbose=False)
                bmus, probs, sims = model.map_vectors(Xs)
                pur = compute_purity(y, bmus)
                nmi = compute_nmi(y, bmus)
                ari = compute_ari(y, bmus)
                qe = quantization_error(Xs, model.get_prototypes(), bmus)
                te = topographic_error(Xs, model.get_prototypes(), bmus, model)
                ent = membership_entropy(probs).mean()
                rows.append([dataset, tnorm, scale, run_i, pur, nmi, ari, qe, te, ent])

    df = pd.DataFrame(rows, columns=['dataset','tnorm','tol_scale','run','purity','nmi','ari','qe','te','mean_entropy'])
    csv = os.path.join(outdir, f'sweep_{dataset}.csv')
    df.to_csv(csv, index=False)

    # simple heatmap of purity mean over scales x tnorm
    pivot = df.groupby(['tnorm','tol_scale'])['purity'].mean().unstack(level=0)
    plt.figure(figsize=(8,4))
    plt.title(f'Purity sweep {dataset}')
    sns = __import__('seaborn')
    sns.heatmap(pivot, annot=True, fmt='.3f')
    plt.xlabel('t-norm')
    plt.ylabel('tol scale')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'sweep_purity_{dataset}.png'), dpi=150)
    plt.close()
    return csv

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='iris')
    p.add_argument('--outdir', default='out/sweep')
    p.add_argument('--runs', type=int, default=3)
    args = p.parse_args()
    tnorms = ['product','min','lukasiewicz']
    tol_scales = [0.25, 0.5, 1.0, 2.0]
    run_sweep(args.dataset, args.outdir, tnorms, tol_scales, mode='mad', runs=args.runs)
