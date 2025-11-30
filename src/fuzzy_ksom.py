import numpy as np
from scipy.spatial.distance import cdist

class FuzzyKSOM:
    """Fuzzy-tolerance Kohonen SOM.

    Key ideas:
    - Per-feature similarity s_j(x_j, w_j) computed from z-score difference and a tolerance.
      Two modes: 'linear' (clipped linear) and 'gaussian' (exp on squared z).
    - Aggregate per-feature similarities with a t-norm (product or min). Default: product.
    - BMU is neuron with maximum aggregated similarity (mu), not minimum Euclidean distance.

    API:
    - fit(X): train the map (rectangular grid) using standard SOM learning schedule
    - map_vectors(X): return for each x the BMU index and the membership distribution
    """

    def __init__(self, m=10, n=10, dim=None, sigma=None, lr=0.5, 
                 max_iter=1000, feature_mode='gaussian', tolerances=None,
                 tnorm='product', random_state=None):
        self.m = m
        self.n = n
        self.dim = dim
        self.sigma = sigma if sigma is not None else max(m, n) / 2.0
        self.lr = lr
        self.max_iter = max_iter
        self.feature_mode = feature_mode
        self.tolerances = tolerances  # per-feature tolerances in z-score units
        self.tnorm = tnorm
        self.random_state = np.random.RandomState(random_state)
        self._init_state()

    def _init_state(self):
        self.weights = None
        self.iteration = 0

    def _init_weights(self, X):
        rng = self.random_state
        if self.dim is None:
            self.dim = X.shape[1]
        # init weights from data randomly
        idx = rng.choice(len(X), size=self.m*self.n, replace=True)
        self.weights = X[idx].astype(float)
        # precompute neuron grid locations
        self._neurons = np.array([[i, j] for i in range(self.m) for j in range(self.n)])

    def _per_feature_similarity(self, x, w, X_std):
        """Return array shape (dim,) of similarities in [0,1] per feature.

        x, w: 1D arrays
        X_std: standard deviation per feature (for z-scoring)
        tolerances interpret as allowed z-score diff where similarity=1.
        """
        eps = 1e-9
        z = (x - w) / (X_std + eps)
        tol = self.tolerances if self.tolerances is not None else np.ones_like(z)
        tol = np.asarray(tol)
        if self.feature_mode == 'linear':
            s = 1 - np.clip(np.abs(z) / (tol + eps), 0, 1)
        else:  # gaussian
            s = np.exp(-0.5 * (z / (tol + eps))**2)
        return s

    def _aggregate(self, sims):
        if self.tnorm == 'product':
            return np.prod(sims)
        elif self.tnorm == 'min':
            return np.min(sims)
        elif self.tnorm == 'lukasiewicz':
            # Lukasiewicz t-norm: max(0, sum(s)- (n-1)) for n arguments, here for normalized sims in [0,1]
            ssum = sims.sum()
            return max(0.0, ssum - (len(sims) - 1))
        else:
            raise ValueError('unknown tnorm')

    def _neighborhood(self, bmu_idx, iter_count, sigma0):
        # gaussian neighborhood over grid distance
        sigma = sigma0 * (1 - iter_count / max(1, self.max_iter))
        dists = cdist(self._neurons, self._neurons[bmu_idx:bmu_idx+1], metric='euclidean').ravel()
        return np.exp(-dists**2 / (2 * sigma**2))

    def _bmu_by_mu(self, x, X_std):
        # compute per-neuron aggregated similarity
        sims = []
        for w in self.weights:
            per = self._per_feature_similarity(x, w, X_std)
            sims.append(self._aggregate(per))
        sims = np.array(sims)
        bmu = sims.argmax()
        # membership distribution normalized
        denom = sims.sum()
        if denom <= 0:
            probs = np.ones_like(sims) / len(sims)
        else:
            probs = sims / denom
        return bmu, sims, probs

    def fit(self, X, verbose=False):
        X = np.asarray(X, dtype=float)
        n_samples, dim = X.shape
        self._init_weights(X)
        X_std = X.std(axis=0)
        sigma0 = self.sigma
        lr0 = self.lr
        for it in range(self.max_iter):
            i = it % n_samples
            x = X[i]
            bmu, sims, probs = self._bmu_by_mu(x, X_std)
            # learning rate schedule
            lr = lr0 * (1 - it / self.max_iter)
            # neighborhood influence
            neigh = self._neighborhood(bmu, it, sigma0)
            # update weights
            # compute influence per neuron
            influence = lr * neigh[:, None]
            self.weights += influence * (x - self.weights)
            self.iteration += 1
            if verbose and (it % max(1, self.max_iter//10) == 0):
                print(f'iter {it}/{self.max_iter} bmu={bmu}')
        return self

    def map_vectors(self, X):
        X = np.asarray(X, dtype=float)
        X_std = X.std(axis=0)
        bmus = []
        probs = []
        sims_all = []
        for x in X:
            bmu, sims, p = self._bmu_by_mu(x, X_std)
            bmus.append(bmu)
            probs.append(p)
            sims_all.append(sims)
        return np.array(bmus), np.vstack(probs), np.vstack(sims_all)

    def get_prototypes(self):
        return self.weights.copy()

    def u_matrix(self):
        # simple U-matrix: average distance of a neuron to its 4-neighbors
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
