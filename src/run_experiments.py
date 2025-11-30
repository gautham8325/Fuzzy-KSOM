import argparse
import os
import numpy as np
from sklearn import datasets
from .fuzzy_ksom import FuzzyKSOM
from .euclidean_ksom import EuclideanKSOM
from .utils import standardize, compute_purity, quantization_error, topographic_error
from .utils import membership_entropy, plot_u_matrix, plot_hits, plot_entropy
from .utils import compute_nmi, compute_ari, prototype_classifier_accuracy, write_csv_report
from .utils import compute_silhouette, compute_dbi


def load_dataset(name):
    if name == 'iris':
        data = datasets.load_iris()
        X, y = data.data, data.target
    elif name == 'wine':
        data = datasets.load_wine()
        X, y = data.data, data.target
    elif name == 'seeds':
        # try local data/seeds.csv first (features, last column label)
        path = os.path.join('data', 'seeds.csv')
        if os.path.exists(path):
            import pandas as pd
            df = pd.read_csv(path, header=None)
            arr = df.values
            X, y = arr[:, :-1].astype(float), arr[:, -1].astype(int)
        else:
            # fallback: small subset of wine
            data = datasets.load_wine()
            X, y = data.data[:90], data.target[:90]
    elif name == 'microarray':
        path = os.path.join('data', 'microarray_subset.csv')
        if os.path.exists(path):
            import pandas as pd
            df = pd.read_csv(path)
            if 'label' in df.columns:
                y = df['label'].values.astype(int)
                X = df.drop(columns=['label']).values.astype(float)
            else:
                # assume last column is label
                arr = df.values
                X, y = arr[:, :-1].astype(float), arr[:, -1].astype(int)
        else:
            raise FileNotFoundError('microarray dataset not found at data/microarray_subset.csv')
    else:
        raise ValueError('unknown dataset')
    return X, y


def run(dataset='iris', outdir='out', m=6, n=6, max_iter=500, runs=1):
    os.makedirs(outdir, exist_ok=True)
    X, y = load_dataset(dataset)
    Xs, scaler = standardize(X)
    results = []
    # run multiple random seeds to get averages
    all_rows = []
    for run_i in range(runs):
        seed = run_i
        # Fuzzy
        fmodel = FuzzyKSOM(m=m, n=n, dim=Xs.shape[1], max_iter=max_iter, lr=0.5, sigma=max(m,n)/2,
                           feature_mode='gaussian', tolerances=np.ones(Xs.shape[1])*1.0,
                           tnorm='product', random_state=seed)
        fmodel.fit(Xs, verbose=False)
        fbmus, fprobs, fsims = fmodel.map_vectors(Xs)
        fpur = compute_purity(y, fbmus)
        fq = quantization_error(Xs, fmodel.get_prototypes(), fbmus)
        fte = topographic_error(Xs, fmodel.get_prototypes(), fbmus, fmodel)
        fent = membership_entropy(fprobs)
        fproto = fmodel.get_prototypes()
        proto_labels = []
        for i in range(fproto.shape[0]):
            members = y[fbmus == i]
            proto_labels.append(0 if len(members) == 0 else np.bincount(members).argmax())
        f_proto_acc = prototype_classifier_accuracy(Xs, y, fproto, np.array(proto_labels))
        f_sil = compute_silhouette(Xs, fbmus)
        f_dbi = compute_dbi(Xs, fbmus)
        all_rows.append([dataset, 'fuzzy', run_i, seed, fpur, compute_nmi(y, fbmus), compute_ari(y, fbmus), fq, fte, f_sil, f_dbi, f_proto_acc, np.mean(fent)])

        # Euclid
        emodel = EuclideanKSOM(m=m, n=n, dim=Xs.shape[1], max_iter=max_iter, lr=0.5, sigma=max(m,n)/2, random_state=seed)
        emodel.fit(Xs, verbose=False)
        ebmus, eprobs, edists = emodel.map_vectors(Xs)
        epur = compute_purity(y, ebmus)
        eq = quantization_error(Xs, emodel.get_prototypes(), ebmus)
        ete = topographic_error(Xs, emodel.get_prototypes(), ebmus, emodel)
        eent = membership_entropy(eprobs)
        eproto = emodel.get_prototypes()
        proto_labels_e = []
        for i in range(eproto.shape[0]):
            members = y[ebmus == i]
            proto_labels_e.append(0 if len(members) == 0 else np.bincount(members).argmax())
        e_proto_acc = prototype_classifier_accuracy(Xs, y, eproto, np.array(proto_labels_e))
        e_sil = compute_silhouette(Xs, ebmus)
        e_dbi = compute_dbi(Xs, ebmus)
        all_rows.append([dataset, 'euclid', run_i, seed, epur, compute_nmi(y, ebmus), compute_ari(y, ebmus), eq, ete, e_sil, e_dbi, e_proto_acc, np.mean(eent)])

    header = ['dataset','model','run','seed','purity','nmi','ari','qe','te','silhouette','dbi','proto_acc','mean_entropy']
    write_csv_report(os.path.join(outdir, 'summary_runs.csv'), all_rows, header=header)
    # also save final visualizations for the last run's models
    plot_u_matrix(fmodel.u_matrix(), outpath=os.path.join(outdir, 'fuzzy_um.png'))
    plot_hits(fbmus, m, n, outpath=os.path.join(outdir, 'fuzzy_hits.png'))
    plot_entropy(fent, m, n, outpath=os.path.join(outdir, 'fuzzy_entropy.png'))
    plot_u_matrix(emodel.u_matrix(), outpath=os.path.join(outdir, 'euclid_um.png'))
    plot_hits(ebmus, m, n, outpath=os.path.join(outdir, 'euclid_hits.png'))
    plot_entropy(eent, m, n, outpath=os.path.join(outdir, 'euclid_entropy.png'))
    print('Results saved to', outdir)
    return all_rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='iris')
    p.add_argument('--outdir', default='out')
    p.add_argument('--m', type=int, default=6)
    p.add_argument('--n', type=int, default=6)
    p.add_argument('--max-iter', type=int, default=500)
    p.add_argument('--runs', type=int, default=1, help='number of independent runs/seeds to average')
    args = p.parse_args()
    run(args.dataset, args.outdir, args.m, args.n, args.max_iter, runs=args.runs)
