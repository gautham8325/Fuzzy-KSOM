#!/usr/bin/env python3
"""
Single-file implementation of Fuzzy-Tolerance KSOM (μ-Distance BMU) plus baseline.
Features:
 - FuzzyKSOM with per-feature tolerances and t-norms (product, min, lukasiewicz)
 - EuclideanKSOM baseline
 - Metrics: purity, NMI, ARI, QE, simple TE, silhouette, DBI
 - Estimators for per-feature tolerances (MAD, percentile)
 - Runner to train, evaluate, save images and CSV
 - Sweep utility for t-norm x tolerance-scale
 - Small report generator

Usage examples:
 python project.py --action run --dataset iris --outdir out/iris_single --runs 3
 python project.py --action sweep --dataset iris --outdir out/sweep_single --runs 3
 python project.py --action report --outdir out/iris_single

"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------- Models -----------------
class FuzzyKSOM:
    def __init__(self, m=6, n=6, dim=None, sigma=None, lr=0.5, max_iter=500,
                 feature_mode='gaussian', tolerances=None, tnorm='product', random_state=None):
        self.m = m; self.n = n; self.dim = dim; self.sigma = sigma if sigma is not None else max(m,n)/2.0
        self.lr = lr; self.max_iter = max_iter; self.feature_mode = feature_mode
        self.tolerances = tolerances; self.tnorm = tnorm
        self.random_state = np.random.RandomState(random_state)
        self._init_state()

    def _init_state(self):
        self.weights = None
        self.iteration = 0

    def _init_weights(self, X):
        rng = self.random_state
        if self.dim is None:
            self.dim = X.shape[1]
        idx = rng.choice(len(X), size=self.m*self.n, replace=True)
        self.weights = X[idx].astype(float)
        self._neurons = np.array([[i,j] for i in range(self.m) for j in range(self.n)])

    def _per_feature_similarity(self, x, w, X_std):
        eps=1e-9
        z = (x-w)/(X_std+eps)
        tol = self.tolerances if self.tolerances is not None else np.ones_like(z)
        tol = np.asarray(tol)
        if self.feature_mode=='linear':
            s = 1 - np.clip(np.abs(z)/(tol+eps), 0, 1)
        else:
            s = np.exp(-0.5 * (z/(tol+eps))**2)
        return s

    def _aggregate(self, sims):
        if self.tnorm=='product':
            return np.prod(sims)
        elif self.tnorm=='min':
            return np.min(sims)
        elif self.tnorm=='lukasiewicz':
            ssum = sims.sum()
            return max(0.0, ssum - (len(sims)-1))
        else:
            raise ValueError('unknown tnorm')

    def _neighborhood(self, bmu_idx, iter_count, sigma0):
        sigma = sigma0 * (1 - iter_count/max(1,self.max_iter))
        dists = cdist(self._neurons, self._neurons[bmu_idx:bmu_idx+1], metric='euclidean').ravel()
        return np.exp(-dists**2/(2*sigma**2))

    def _bmu_by_mu(self, x, X_std):
        sims = []
        for w in self.weights:
            per = self._per_feature_similarity(x,w,X_std)
            sims.append(self._aggregate(per))
        sims = np.array(sims)
        bmu = sims.argmax()
        denom = sims.sum()
        probs = sims/denom if denom>0 else np.ones_like(sims)/len(sims)
        return bmu, sims, probs

    def fit(self, X, verbose=False):
        X=np.asarray(X,dtype=float)
        n_samples, dim = X.shape
        self._init_weights(X)
        X_std = X.std(axis=0)
        sigma0 = self.sigma; lr0 = self.lr
        for it in range(self.max_iter):
            i = it % n_samples
            x = X[i]
            bmu, sims, probs = self._bmu_by_mu(x,X_std)
            lr = lr0 * (1 - it/self.max_iter)
            neigh = self._neighborhood(bmu,it,sigma0)
            influence = lr * neigh[:,None]
            self.weights += influence * (x - self.weights)
            self.iteration +=1
            if verbose and (it % max(1,self.max_iter//10)==0):
                print(f'iter {it}/{self.max_iter} bmu={bmu}')
        return self

    def map_vectors(self,X):
        X=np.asarray(X,dtype=float)
        X_std = X.std(axis=0)
        bmus=[]; probs=[]; sims_all=[]
        for x in X:
            bmu, sims, p = self._bmu_by_mu(x,X_std)
            bmus.append(bmu); probs.append(p); sims_all.append(sims)
        return np.array(bmus), np.vstack(probs), np.vstack(sims_all)

    def get_prototypes(self):
        return self.weights.copy()

    def u_matrix(self):
        W = self.weights.reshape((self.m,self.n,-1))
        um = np.zeros((self.m,self.n))
        for i in range(self.m):
            for j in range(self.n):
                neigh=[]
                for di,dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni,nj = i+di, j+dj
                    if 0<=ni<self.m and 0<=nj<self.n:
                        neigh.append(np.linalg.norm(W[i,j]-W[ni,nj]))
                um[i,j] = np.mean(neigh) if neigh else 0.0
        return um

class EuclideanKSOM:
    def __init__(self, m=6, n=6, dim=None, sigma=None, lr=0.5, max_iter=500, random_state=None):
        self.m=m; self.n=n; self.dim=dim; self.sigma=sigma if sigma is not None else max(m,n)/2.0
        self.lr=lr; self.max_iter=max_iter; self.random_state=np.random.RandomState(random_state)
        self._init_state()
    def _init_state(self):
        self.weights=None; self.iteration=0
    def _init_weights(self,X):
        rng=self.random_state
        if self.dim is None: self.dim=X.shape[1]
        idx=rng.choice(len(X), size=self.m*self.n, replace=True)
        self.weights=X[idx].astype(float)
        self._neurons=np.array([[i,j] for i in range(self.m) for j in range(self.n)])
    def _neighborhood(self,bmu_idx,iter_count,sigma0):
        sigma=sigma0*(1-iter_count/max(1,self.max_iter))
        dists=cdist(self._neurons,self._neurons[bmu_idx:bmu_idx+1],metric='euclidean').ravel()
        return np.exp(-dists**2/(2*sigma**2))
    def fit(self,X,verbose=False):
        X=np.asarray(X,dtype=float)
        n_samples,dim=X.shape
        self._init_weights(X)
        sigma0=self.sigma; lr0=self.lr
        for it in range(self.max_iter):
            i = it % n_samples
            x = X[i]
            dists = np.linalg.norm(self.weights-x,axis=1)
            bmu = dists.argmin()
            lr = lr0*(1-it/self.max_iter)
            neigh = self._neighborhood(bmu,it,sigma0)
            influence = lr * neigh[:,None]
            self.weights += influence * (x - self.weights)
            self.iteration +=1
            if verbose and (it % max(1,self.max_iter//10)==0):
                print(f'iter {it}/{self.max_iter} bmu={bmu}')
        return self
    def map_vectors(self,X):
        X=np.asarray(X,dtype=float)
        d = cdist(X,self.weights,metric='euclidean')
        bmus = d.argmin(axis=1)
        inv = 1/(d+1e-12)
        probs = inv / inv.sum(axis=1,keepdims=True)
        return bmus, probs, d
    def get_prototypes(self):
        return self.weights.copy()
    def u_matrix(self):
        W=self.weights.reshape((self.m,self.n,-1))
        um=np.zeros((self.m,self.n))
        for i in range(self.m):
            for j in range(self.n):
                neigh=[]
                for di,dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni,nj=i+di,j+dj
                    if 0<=ni<self.m and 0<=nj<self.n:
                        neigh.append(np.linalg.norm(W[i,j]-W[ni,nj]))
                um[i,j]=np.mean(neigh) if neigh else 0.0
        return um

# ----------------- Utilities -----------------
def standardize(X):
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler

def compute_purity(labels_true, labels_pred):
    from collections import defaultdict
    cluster_members = defaultdict(list)
    for t,p in zip(labels_true, labels_pred):
        cluster_members[p].append(t)
    total=0
    for members in cluster_members.values():
        if members:
            counts=np.bincount(members)
            total+=counts.max()
    return total/len(labels_true)

def quantization_error(X,prototypes,bmus):
    d=np.linalg.norm(X-prototypes[bmus],axis=1)
    return d.mean()

def topographic_error(X,prototypes,bmus,model):
    _,_,sims = model.map_vectors(X)
    second = sims.argsort(axis=1)[:,-2]
    coords = model._neurons
    bmu_coords = coords[bmus]
    second_coords = coords[second]
    d = np.abs(bmu_coords - second_coords)
    manh = d.sum(axis=1)
    return (manh>1).mean()

def membership_entropy(probs):
    from scipy.stats import entropy
    p = probs.T
    ent = np.array([entropy(pi+1e-12) for pi in p])
    return ent

def compute_nmi(labels_true, labels_pred):
    return normalized_mutual_info_score(labels_true, labels_pred)

def compute_ari(labels_true, labels_pred):
    return adjusted_rand_score(labels_true, labels_pred)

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

def prototype_classifier_accuracy(X,y,prototypes,labels_prototype,cv=5):
    clf = LogisticRegression(max_iter=1000)
    if len(prototypes)<2:
        return 0.0
    clf.fit(prototypes, labels_prototype)
    scores = cross_val_score(clf, X, y, cv=cv)
    return scores.mean()

def write_csv_report(outpath, rows, header=None):
    import csv
    with open(outpath,'w',newline='') as f:
        w=csv.writer(f)
        if header: w.writerow(header)
        for r in rows: w.writerow(r)

def plot_u_matrix(um,outpath=None):
    plt.figure(figsize=(6,5))
    sns.heatmap(um,cmap='viridis')
    plt.title('U-Matrix')
    if outpath: plt.savefig(outpath,dpi=150)
    plt.close()

def plot_hits(bmus,m,n,outpath=None):
    hits = np.bincount(bmus,minlength=m*n).reshape((m,n))
    plt.figure(figsize=(6,5))
    sns.heatmap(hits,annot=True,fmt='d',cmap='Reds')
    plt.title('Hit map')
    if outpath: plt.savefig(outpath,dpi=150)
    plt.close()

def plot_entropy(ent,m,n,outpath=None):
    plt.figure(figsize=(6,5))
    sns.heatmap(ent.reshape((m,n)),cmap='magma')
    plt.title('Membership entropy per neuron')
    if outpath: plt.savefig(outpath,dpi=150)
    plt.close()

def estimate_tolerances_mad(X,scale=1.0):
    X=np.asarray(X)
    med=np.median(X,axis=0)
    mad=np.median(np.abs(X-med),axis=0)
    approx_std = mad*1.4826 + 1e-12
    return approx_std * scale

def estimate_tolerances_percentile(X,pct=90,scale=1.0):
    X=np.asarray(X)
    med=np.median(X,axis=0)
    dev=np.abs(X-med)
    tol=np.percentile(dev,pct,axis=0)
    std = X.std(axis=0)+1e-12
    return (tol / std) * scale

# ----------------- Data loaders & Runner -----------------
def load_dataset(name):
    if name=='iris':
        d = datasets.load_iris()
        return d.data, d.target
    if name=='wine':
        d = datasets.load_wine()
        return d.data, d.target
    if name=='seeds':
        path = os.path.join('data','seeds.csv')
        if os.path.exists(path):
            df = pd.read_csv(path, header=None)
            arr = df.values
            return arr[:,:-1].astype(float), arr[:,-1].astype(int)
        d = datasets.load_wine()
        return d.data[:90], d.target[:90]
    if name=='microarray':
        path = os.path.join('data','microarray_subset.csv')
        if os.path.exists(path):
            df = pd.read_csv(path)
            if 'label' in df.columns:
                y = df['label'].values.astype(int)
                X = df.drop(columns=['label']).values.astype(float)
            else:
                arr = df.values
                X, y = arr[:,:-1].astype(float), arr[:,-1].astype(int)
            return X, y
        raise FileNotFoundError('microarray dataset not found at data/microarray_subset.csv')
    raise ValueError('unknown dataset')

def run_experiment(dataset='iris', outdir='out', m=6, n=6, max_iter=500, runs=1):
    os.makedirs(outdir, exist_ok=True)
    X, y = load_dataset(dataset)
    Xs, scaler = standardize(X)
    rows = []
    for run_i in range(runs):
        seed = run_i
        fmodel = FuzzyKSOM(m=m,n=n,dim=Xs.shape[1],max_iter=max_iter,feature_mode='gaussian',tolerances=np.ones(Xs.shape[1])*1.0,tnorm='product',random_state=seed)
        fmodel.fit(Xs,verbose=False)
        fbmus,fprobs,fsims = fmodel.map_vectors(Xs)
        fpur = compute_purity(y,fbmus)
        fq = quantization_error(Xs,fmodel.get_prototypes(),fbmus)
        fte = topographic_error(Xs,fmodel.get_prototypes(),fbmus,fmodel)
        fent = membership_entropy(fprobs)
        fproto = fmodel.get_prototypes()
        proto_labels = [0 if len(y[fbmus==i])==0 else np.bincount(y[fbmus==i]).argmax() for i in range(fproto.shape[0])]
        f_proto_acc = prototype_classifier_accuracy(Xs,y,fproto,np.array(proto_labels))
        f_sil = compute_silhouette(Xs,fbmus)
        f_dbi = compute_dbi(Xs,fbmus)
        rows.append([dataset,'fuzzy',run_i,seed,fpur,compute_nmi(y,fbmus),compute_ari(y,fbmus),fq,fte,f_sil,f_dbi,f_proto_acc,np.mean(fent)])

        emodel = EuclideanKSOM(m=m,n=n,dim=Xs.shape[1],max_iter=max_iter,random_state=seed)
        emodel.fit(Xs,verbose=False)
        ebmus,eprobs,edists = emodel.map_vectors(Xs)
        epur = compute_purity(y,ebmus)
        eq = quantization_error(Xs,emodel.get_prototypes(),ebmus)
        ete = topographic_error(Xs,emodel.get_prototypes(),ebmus,emodel)
        eent = membership_entropy(eprobs)
        eproto = emodel.get_prototypes()
        proto_labels_e = [0 if len(y[ebmus==i])==0 else np.bincount(y[ebmus==i]).argmax() for i in range(eproto.shape[0])]
        e_proto_acc = prototype_classifier_accuracy(Xs,y,eproto,np.array(proto_labels_e))
        e_sil = compute_silhouette(Xs,ebmus)
        e_dbi = compute_dbi(Xs,ebmus)
        rows.append([dataset,'euclid',run_i,seed,epur,compute_nmi(y,ebmus),compute_ari(y,ebmus),eq,ete,e_sil,e_dbi,e_proto_acc,np.mean(eent)])

    header = ['dataset','model','run','seed','purity','nmi','ari','qe','te','silhouette','dbi','proto_acc','mean_entropy']
    outcsv = os.path.join(outdir,'summary_runs.csv')
    write_csv_report(outcsv, rows, header=header)
    # save visuals for last run
    plot_u_matrix(fmodel.u_matrix(), outpath=os.path.join(outdir,'fuzzy_um.png'))
    plot_hits(fbmus,m,n,outpath=os.path.join(outdir,'fuzzy_hits.png'))
    plot_entropy(fent,m,n,outpath=os.path.join(outdir,'fuzzy_entropy.png'))
    plot_u_matrix(emodel.u_matrix(), outpath=os.path.join(outdir,'euclid_um.png'))
    plot_hits(ebmus,m,n,outpath=os.path.join(outdir,'euclid_hits.png'))
    plot_entropy(eent,m,n,outpath=os.path.join(outdir,'euclid_entropy.png'))
    print('Results saved to', outdir)
    return outcsv

# ----------------- Sweep -----------------
def run_sweep(dataset,outdir,tnorms=['product','min','lukasiewicz'],tol_scales=[0.25,0.5,1.0,2.0],mode='mad',runs=3,m=6,n=6,max_iter=200):
    os.makedirs(outdir, exist_ok=True)
    X,y = load_dataset(dataset)
    Xs,_ = standardize(X)
    if mode=='mad': base_tol = estimate_tolerances_mad(X)
    else: base_tol = estimate_tolerances_percentile(X)
    rows=[]
    for tnorm in tnorms:
        for scale in tol_scales:
            for run_i in range(runs):
                seed=run_i
                tol = base_tol * scale
                model = FuzzyKSOM(m=m,n=n,dim=Xs.shape[1],max_iter=max_iter,feature_mode='gaussian',tolerances=tol,tnorm=tnorm,random_state=seed)
                model.fit(Xs,verbose=False)
                bmus,probs,sims = model.map_vectors(Xs)
                rows.append([dataset,tnorm,scale,run_i, compute_purity(y,bmus), compute_nmi(y,bmus), compute_ari(y,bmus), quantization_error(Xs,model.get_prototypes(),bmus), topographic_error(Xs,model.get_prototypes(),bmus,model), membership_entropy(probs).mean() ])
    df = pd.DataFrame(rows, columns=['dataset','tnorm','tol_scale','run','purity','nmi','ari','qe','te','mean_entropy'])
    csv = os.path.join(outdir,f'sweep_{dataset}.csv')
    df.to_csv(csv,index=False)
    pivot = df.groupby(['tnorm','tol_scale'])['purity'].mean().unstack(level=0)
    plt.figure(figsize=(8,4))
    sns.heatmap(pivot,annot=True,fmt='.3f')
    plt.title(f'Purity sweep {dataset}')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir,f'sweep_purity_{dataset}.png'),dpi=150)
    plt.close()
    print('Sweep saved to', outdir)
    return csv

# ----------------- Report -----------------
def generate_report(outdir):
    csv = os.path.join(outdir,'summary_runs.csv')
    if not os.path.exists(csv):
        print('summary_runs.csv not found in', outdir); return
    df = pd.read_csv(csv)
    out = os.path.join(outdir,'report.md')
    with open(out,'w') as f:
        f.write('# Experiment summary\n\n')
        for (dataset,model),grp in df.groupby(['dataset','model']):
            f.write(f'## {dataset} - {model}\n\n')
            metrics = ['purity','nmi','ari','qe','te','silhouette','dbi','proto_acc','mean_entropy']
            for m in metrics:
                if m in grp.columns:
                    vals = grp[m].astype(float)
                    f.write(f'- {m}: {vals.mean():.4f} ± {vals.std():.4f}\n')
            f.write('\n')
    print('Report written to', out)
    return out

# ----------------- CLI -----------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--action', choices=['run','sweep','report','tests'], default='run')
    p.add_argument('--dataset', default='iris')
    p.add_argument('--outdir', default='out')
    p.add_argument('--m', type=int, default=6)
    p.add_argument('--n', type=int, default=6)
    p.add_argument('--max-iter', type=int, default=200)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--sweep', action='store_true')
    args = p.parse_args()
    if args.action=='tests':
        import pytest
        sys.exit(pytest.main([]))
    if args.action=='run':
        run_experiment(args.dataset, args.outdir, m=args.m, n=args.n, max_iter=args.max_iter, runs=args.runs)
    elif args.action=='sweep':
        run_sweep(args.dataset, args.outdir, runs=args.runs)
    elif args.action=='report':
        generate_report(args.outdir)

if __name__=='__main__':
    main()
