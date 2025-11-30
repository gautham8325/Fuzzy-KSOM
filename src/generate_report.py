import os
import pandas as pd
from pathlib import Path

def aggregate_summary(outdir):
    p = Path(outdir)
    csv = p / 'summary_runs.csv'
    if not csv.exists():
        raise FileNotFoundError(csv)
    df = pd.read_csv(csv)
    # compute mean and std grouped by dataset and model
    agg = df.groupby(['dataset','model']).agg(['mean','std'])
    out = p / 'report.md'
    with out.open('w') as f:
        f.write('# Experiment summary\n\n')
        f.write('Aggregated metrics (mean ± std)\n\n')
        for (dataset, model), grp in df.groupby(['dataset','model']):
            f.write(f'## {dataset} - {model}\n\n')
            metrics = ['purity','nmi','ari','qe','te','silhouette','dbi','proto_acc','mean_entropy']
            for m in metrics:
                if m in grp.columns:
                    vals = grp[m].astype(float)
                    f.write(f'- {m}: {vals.mean():.4f} ± {vals.std():.4f}\n')
            f.write('\n')
        f.write('\n')
    print('Report written to', out)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('outdir')
    args = p.parse_args()
    aggregate_summary(args.outdir)
