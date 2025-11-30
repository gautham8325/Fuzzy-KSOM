import numpy as np
from scipy.spatial.distance import cdist

class EuclideanKSOM:
    """Standard Kohonen SOM using Euclidean BMU."""

    def __init__(self, m=10, n=10, dim=None, sigma=None, lr=0.5, max_iter=1000, random_state=None):
        self.m = m
        self.n = n
        self.dim = dim
        self.sigma = sigma if sigma is not None else max(m, n) / 2.0
        self.lr = lr
        self.max_iter = max_iter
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
        self._neurons = np.array([[i, j] for i in range(self.m) for j in range(self.n)])

    def _neighborhood(self, bmu_idx, iter_count, sigma0):
        sigma = sigma0 * (1 - iter_count / max(1, self.max_iter))
        dists = cdist(self._neurons, self._neurons[bmu_idx:bmu_idx+1], metric='euclidean').ravel()
        return np.exp(-dists**2 / (2 * sigma**2))

    def fit(self, X, verbose=False):
        X = np.asarray(X, dtype=float)
        n_samples, dim = X.shape
        self._init_weights(X)
        sigma0 = self.sigma
        lr0 = self.lr
        for it in range(self.max_iter):
            i = it % n_samples
            x = X[i]
            # find BMU
            dists = np.linalg.norm(self.weights - x, axis=1)
            bmu = dists.argmin()
            lr = lr0 * (1 - it / self.max_iter)
            neigh = self._neighborhood(bmu, it, sigma0)
            influence = lr * neigh[:, None]
            self.weights += influence * (x - self.weights)
            self.iteration += 1
            if verbose and (it % max(1, self.max_iter//10) == 0):
                print(f'iter {it}/{self.max_iter} bmu={bmu}')
        return self

    def map_vectors(self, X):
        X = np.asarray(X, dtype=float)
        d = cdist(X, self.weights, metric='euclidean')
        bmus = d.argmin(axis=1)
        # membership soft-probs via inverse distance
        inv = 1 / (d + 1e-12)
        probs = inv / inv.sum(axis=1, keepdims=True)
        return bmus, probs, d

    def get_prototypes(self):
        return self.weights.copy()

    def u_matrix(self):
        W = self.weights.reshape((self.m, self.n, -1))
        um = np.zeros((self.m, self.n))
        for i in range(self.m):
            for j in range(self.n):
                neigh = []
                for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < self.m and 0 <= nj < self.n:
                        neigh.append(np.linalg.norm(W[i,j]-W[ni,nj]))
                um[i,j] = np.mean(neigh) if neigh else 0.0
        return um
