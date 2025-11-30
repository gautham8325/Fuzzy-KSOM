import numpy as np
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
import csv
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import silhouette_score, davies_bouldin_score


def compute_purity(labels_true, labels_pred):
    # purity = sum of max intersection per cluster / n
    from collections import defaultdict
    cluster_members = defaultdict(list)
    for t, p in zip(labels_true, labels_pred):
        cluster_members[p].append(t)
    total = 0
    for members in cluster_members.values():
        if members:
            counts = np.bincount(members)
            total += counts.max()
    return total / len(labels_true)


def compute_nmi(labels_true, labels_pred):
    return normalized_mutual_info_score(labels_true, labels_pred)


def compute_ari(labels_true, labels_pred):
    return adjusted_rand_score(labels_true, labels_pred)


def prototype_classifier_accuracy(X, y, prototypes, labels_prototype, cv=5):
    """Train a simple logistic regression on prototypes and evaluate by cross-val on original X.
    Approach: assign each sample the nearest prototype label, then train classifier on prototypes
    as a small dataset and evaluate via cross-validation on the original X using prototype features.
    This is a lightweight estimate of downstream usefulness.
    """
    # Fit logistic on prototypes
    clf = LogisticRegression(max_iter=1000)
    if len(prototypes) < 2:
        return 0.0
    clf.fit(prototypes, labels_prototype)
    scores = cross_val_score(clf, X, y, cv=cv)
    return scores.mean()


def write_csv_report(outpath, rows, header=None):
    with open(outpath, 'w', newline='') as f:
        w = csv.writer(f)
        if header:
            w.writerow(header)
        for r in rows:
            w.writerow(r)


def compute_silhouette(X, labels):
    try:
        return silhouette_score(X, labels)
    except Exception:
        return float('nan')


def compute_dbi(X, labels):
    try:
        return davies_bouldin_score(X, labels)
    except Exception:
        return float('nan')


def estimate_tolerances_mad(X, scale=1.0):
    """Estimate per-feature tolerance using MAD (median absolute deviation) on z-scores scale.
    Returns tolerances array (same length as features).
    scale multiplies the computed MAD to allow looser/tighter tolerances.
    """
    X = np.asarray(X)
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    # convert to approximate z-score units: MAD * 1.4826 ~ std
    approx_std = mad * 1.4826 + 1e-12
    return (approx_std * scale)


def estimate_tolerances_percentile(X, pct=90, scale=1.0):
    """Estimate tolerances as the pct-th percentile of absolute deviations per feature.
    pct in (0,100). Returns per-feature tolerance array.
    """
    X = np.asarray(X)
    med = np.median(X, axis=0)
    dev = np.abs(X - med)
    tol = np.percentile(dev, pct, axis=0)
    # convert to z-score-like by normalizing with std
    std = X.std(axis=0) + 1e-12
    return (tol / std) * scale


def quantization_error(X, prototypes, bmus):
    # mean squared euclidean distance
    d = np.linalg.norm(X - prototypes[bmus], axis=1)
    return d.mean()


def topographic_error(X, prototypes, bmus, model):
    # approximate: check if second best BMU is adjacent to best
    # compute similarities
    _, _, sims = model.map_vectors(X)
    second = sims.argsort(axis=1)[:,-2]
    # check adjacency
    coords = model._neurons
    bmu_coords = coords[bmus]
    second_coords = coords[second]
    d = np.abs(bmu_coords - second_coords)
    manh = d.sum(axis=1)
    return (manh > 1).mean()


def membership_entropy(probs):
    # probs shape (n_samples, n_neurons)
    # compute per-neuron entropy over membership of samples
    from scipy.stats import entropy
    # transpose to per-neuron distribution over samples
    p = probs.T
    ent = np.array([entropy(pi + 1e-12) for pi in p])
    return ent


def standardize(X):
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler


def plot_u_matrix(um, outpath=None):
    plt.figure(figsize=(6,5))
    sns.heatmap(um, cmap='viridis')
    plt.title('U-Matrix')
    if outpath:
        plt.savefig(outpath, dpi=150)
    plt.close()


def plot_hits(bmus, m, n, outpath=None):
    hits = np.bincount(bmus, minlength=m*n).reshape((m,n))
    plt.figure(figsize=(6,5))
    sns.heatmap(hits, annot=True, fmt='d', cmap='Reds')
    plt.title('Hit map')
    if outpath:
        plt.savefig(outpath, dpi=150)
    plt.close()


def plot_entropy(ent, m, n, outpath=None):
    plt.figure(figsize=(6,5))
    sns.heatmap(ent.reshape((m,n)), cmap='magma')
    plt.title('Membership entropy per neuron')
    if outpath:
        plt.savefig(outpath, dpi=150)
    plt.close()
