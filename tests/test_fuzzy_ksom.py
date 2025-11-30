import sys
import os
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.fuzzy_ksom import FuzzyKSOM


def test_per_feature_similarity_linear():
    model = FuzzyKSOM(m=2, n=2, dim=2, feature_mode='linear', tolerances=np.array([1.0, 2.0]))
    model._init_weights(np.array([[0.0, 0.0]]))
    X_std = np.array([1.0, 1.0])
    s = model._per_feature_similarity(np.array([0.5, 1.0]), np.array([0.0, 0.0]), X_std)
    assert s.shape == (2,)
    assert 0 <= s[0] <= 1


def test_aggregation_product_and_min():
    model = FuzzyKSOM(m=2, n=2, dim=2, tnorm='product')
    prod = model._aggregate(np.array([0.5, 0.5]))
    assert abs(prod - 0.25) < 1e-6
    model2 = FuzzyKSOM(m=2, n=2, dim=2, tnorm='min')
    assert model2._aggregate(np.array([0.2, 0.7])) == 0.2


def test_bmu_selection_prefers_high_mu():
    X = np.array([[0.0, 0.0], [5.0, 5.0]])
    model = FuzzyKSOM(m=1, n=2, dim=2, feature_mode='gaussian', tolerances=np.array([1.0,1.0]))
    model._init_weights(X)
    X_std = np.array([1.0,1.0])
    # query near first prototype
    bmu, sims, probs = model._bmu_by_mu(np.array([0.1,0.1]), X_std)
    assert bmu == 0
