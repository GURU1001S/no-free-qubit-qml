from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
import pennylane as qml
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from .ansatz import MAX_QUBITS, IQP_N_REPS, iqp_feature_map, make_device, clamp_qubits

@dataclass
class QuantumKernelLog:
    n_train: int = 0
    n_qubits: int = 0
    kernel_evals: int = 0
    build_time_sec: float = 0.0
    train_time_sec: float = 0.0
    train_mse: float = float('inf')
_process_dev = None
_process_qnode = None

def _eval_kernel_worker(task):
    idx_i, idx_j, x1, x2, n_qubits = task
    global _process_dev, _process_qnode
    if _process_dev is None:
        _process_dev = make_device(n_qubits)

        @qml.qnode(_process_dev, interface='numpy')
        def circuit(v1, v2):
            iqp_feature_map(v2, n_qubits)
            qml.adjoint(iqp_feature_map)(v1, n_qubits)
            return qml.probs(wires=list(range(n_qubits)))
        _process_qnode = circuit
    probs = _process_qnode(x1, x2)
    return (idx_i, idx_j, float(probs[0]))

class QuantumKernelRegressor:

    def __init__(self, n_features: int, n_qubits: Optional[int]=None, alpha: float=0.001, seed: Optional[int]=None):
        self.n_features = n_features
        self.n_qubits = n_qubits if n_qubits is not None else clamp_qubits(n_features)
        self.alpha = alpha
        self.seed = seed
        self._scaler = StandardScaler()
        self._fitted = False
        self._krr = KernelRidge(alpha=alpha, kernel='precomputed')
        self._pca = None
        if n_features > MAX_QUBITS:
            from sklearn.decomposition import PCA
            self._pca = PCA(n_components=MAX_QUBITS, random_state=seed)
        self._dev = make_device(self.n_qubits)
        self._qnode = self._build_kernel_circuit()
        self._X_train_norm: Optional[np.ndarray] = None
        self.log: Optional[QuantumKernelLog] = None

    def _build_kernel_circuit(self) -> qml.QNode:
        n_qubits = self.n_qubits

        @qml.qnode(self._dev, interface='numpy')
        def kernel_circuit(x1, x2):
            iqp_feature_map(x2, n_qubits)
            qml.adjoint(iqp_feature_map)(x1, n_qubits)
            return qml.probs(wires=list(range(n_qubits)))
        return kernel_circuit

    def _kernel_single(self, x1: np.ndarray, x2: np.ndarray) -> float:
        probs = self._qnode(x1, x2)
        return float(probs[0])

    def _kernel_matrix(self, X1: np.ndarray, X2: np.ndarray, desc: str='Kernel Matrix') -> np.ndarray:
        n_qubits = self.n_qubits

        @qml.qnode(self._dev, interface='numpy')
        def state_circuit(x):
            iqp_feature_map(x, n_qubits)
            return qml.state()
        states1 = np.array([state_circuit(x) for x in X1])
        if np.array_equal(X1, X2):
            states2 = states1
        else:
            states2 = np.array([state_circuit(x) for x in X2])
        M = states1 @ states2.conj().T
        K = np.abs(M) ** 2
        return K

    def _preprocess(self, X: np.ndarray, fit: bool=False) -> np.ndarray:
        if fit:
            X_s = self._scaler.fit_transform(X)
        else:
            X_s = self._scaler.transform(X)
        if self._pca is not None:
            if fit:
                X_s = self._pca.fit_transform(X_s)
            else:
                X_s = self._pca.transform(X_s)
        return np.clip(X_s / (np.abs(X_s).max(axis=0, keepdims=True) + 1e-08), -1, 1)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, verbose: bool=False) -> QuantumKernelLog:
        log = QuantumKernelLog(n_train=len(X_train), n_qubits=self.n_qubits)
        t0 = time.time()
        X_norm = self._preprocess(X_train, fit=True)
        y_arr = np.asarray(y_train, dtype=np.float64)
        self._X_train_norm = X_norm
        if verbose:
            print(f'  [QKernel] Building {len(X_norm)}×{len(X_norm)} kernel matrix ...')
        K_train = self._kernel_matrix(X_norm, X_norm, desc='QKernel (Train)')
        log.kernel_evals = len(X_norm) ** 2
        log.build_time_sec = time.time() - t0
        K_train = 0.5 * (K_train + K_train.T)
        np.fill_diagonal(K_train, 1.0)
        t1 = time.time()
        self._krr.fit(K_train, y_arr)
        log.train_time_sec = time.time() - t1
        y_pred_train = self._krr.predict(K_train)
        log.train_mse = float(np.mean((y_pred_train - y_arr) ** 2))
        self._fitted = True
        self.log = log
        if verbose:
            print(f'  [QKernel] Train MSE={log.train_mse:.4e}  kernel_build={log.build_time_sec:.1f}s')
        return log

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError('Call .fit() before .predict()')
        X_norm = self._preprocess(X, fit=False)
        K_test = self._kernel_matrix(X_norm, self._X_train_norm, desc='QKernel (Test)')
        return self._krr.predict(K_test).astype(np.float32)

    def kernel_matrix(self, X1: np.ndarray, X2: Optional[np.ndarray]=None, preprocess: bool=True) -> np.ndarray:
        if preprocess:
            X1_n = self._preprocess(X1, fit=False) if self._fitted else self._preprocess(X1, fit=True)
            X2_n = self._preprocess(X2, fit=False) if X2 is not None else X1_n
        else:
            X1_n = X1
            X2_n = X2 if X2 is not None else X1
        return self._kernel_matrix(X1_n, X2_n)

    def model_card(self) -> Dict:
        return {'model': 'QuantumKernelRegressor', 'feature_map': f'IQP (d={IQP_N_REPS} reps)', 'n_qubits': self.n_qubits, 'kernel': "K(x,x') = |<0|U†(x)U(x')|0>|²", 'regressor': 'Kernel Ridge Regression', 'alpha_krr': self.alpha}