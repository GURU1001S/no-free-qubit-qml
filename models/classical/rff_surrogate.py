from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

@dataclass
class RFFLog:
    n_features: int = 0
    n_rff_features: int = 0
    bandwidth: float = 0.0
    train_mse: float = float('inf')
    elapsed_seconds: float = 0.0

class RFFSurrogate:

    def __init__(self, n_rff_features: int=512, bandwidth: float | str='auto', alpha: float=0.001, seed: Optional[int]=None):
        self.n_rff_features = n_rff_features
        self.bandwidth = bandwidth
        self.alpha = alpha
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._scaler = StandardScaler()
        self._ridge = Ridge(alpha=alpha, fit_intercept=True)
        self._fitted = False
        self._omega: Optional[np.ndarray] = None
        self._bias: Optional[np.ndarray] = None
        self._sigma: float = 1.0
        self.log: Optional[RFFLog] = None

    def _fit_omega(self, X: np.ndarray) -> None:
        n_dim = X.shape[1]
        if self.bandwidth == 'auto':
            n_samp = min(500, len(X))
            idx = self._rng.choice(len(X), size=n_samp, replace=False)
            X_sub = X[idx]
            dists = np.sqrt(np.sum((X_sub[:, None] - X_sub[None, :]) ** 2, axis=-1))
            sigma = float(np.median(dists[dists > 0]))
            self._sigma = sigma if sigma > 0 else 1.0
        else:
            self._sigma = float(self.bandwidth)
        self._omega = self._rng.normal(0.0, 1.0 / self._sigma, size=(self.n_rff_features, n_dim))
        self._bias = self._rng.uniform(0.0, 2.0 * np.pi, size=self.n_rff_features)

    def _rff_features(self, X: np.ndarray) -> np.ndarray:
        proj = X @ self._omega.T + self._bias[None, :]
        phi = np.sqrt(2.0 / self.n_rff_features) * np.cos(proj)
        return phi

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, verbose: bool=False) -> RFFLog:
        log = RFFLog()
        t0 = time.time()
        X_s = self._scaler.fit_transform(X_train)
        y_arr = np.asarray(y_train, dtype=np.float64)
        self._fit_omega(X_s)
        phi = self._rff_features(X_s)
        self._ridge.fit(phi, y_arr)
        y_pred_train = self._ridge.predict(phi)
        log.n_features = X_train.shape[1]
        log.n_rff_features = self.n_rff_features
        log.bandwidth = self._sigma
        log.train_mse = float(np.mean((y_pred_train - y_arr) ** 2))
        log.elapsed_seconds = time.time() - t0
        self._fitted = True
        self.log = log
        if verbose:
            print(f'  [RFF] σ={self._sigma:.4f} | D={self.n_rff_features} | train_mse={log.train_mse:.4e} | t={log.elapsed_seconds:.2f}s')
        return log

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError('Call .fit() before .predict()')
        X_s = self._scaler.transform(X)
        phi = self._rff_features(X_s)
        return self._ridge.predict(phi).astype(np.float32)

    def kernel_matrix_approx(self, X1: np.ndarray, X2: Optional[np.ndarray]=None, preprocess: bool=True) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError('Call .fit() first to sample random features.')
        if preprocess:
            X1_s = self._scaler.transform(X1)
            X2_s = self._scaler.transform(X2) if X2 is not None else X1_s
        else:
            X1_s = X1
            X2_s = X2 if X2 is not None else X1
        phi1 = self._rff_features(X1_s)
        phi2 = self._rff_features(X2_s)
        return (phi1 @ phi2.T).astype(np.float32)

    def model_card(self) -> Dict:
        return {'model': 'RFFSurrogate', 'kernel': 'RBF (Gaussian) via Random Fourier Features', 'n_rff_features': self.n_rff_features, 'bandwidth': self._sigma if self._fitted else 'auto', 'regressor': 'Ridge Regression', 'alpha': self.alpha, 'reference': 'Rahimi & Recht, NeurIPS 2007'}