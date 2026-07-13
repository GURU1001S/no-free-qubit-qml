from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pennylane as qml
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from ..quantum.ansatz import iqp_feature_map, make_device, clamp_qubits, MAX_QUBITS

def _pauli_shadow_trace(basis1: np.ndarray, meas1: np.ndarray, basis2: np.ndarray, meas2: np.ndarray) -> float:
    n = len(basis1)
    trace = 1.0
    for i in range(n):
        if basis1[i] != basis2[i]:
            return 0.0
        else:
            local_trace = 9.0 if meas1[i] == meas2[i] else -4.0 + 9.0 * 0.0
            local_trace = 5.0 if meas1[i] == meas2[i] else -4.0
            trace *= local_trace
    return float(trace)

def _pauli_shadow_kernel(shadows1: Tuple[np.ndarray, np.ndarray], shadows2: Tuple[np.ndarray, np.ndarray]) -> float:
    bases1, meas1 = shadows1
    bases2, meas2 = shadows2
    T = len(bases1)
    total = 0.0
    for t in range(T):
        total += _pauli_shadow_trace(bases1[t], meas1[t], bases2[t], meas2[t])
    return total / T

@dataclass
class ShadowKernelLog:
    n_qubits: int = 0
    n_snapshots: int = 0
    n_train: int = 0
    exact_kernel_corr: float = 0.0
    mean_abs_error: float = 0.0
    train_mse: float = float('inf')
    build_time_sec: float = 0.0
    train_time_sec: float = 0.0
_shadow_process_dev = None
_shadow_process_qnode = None

def _eval_exact_shadow_worker(task):
    idx_i, idx_j, x1, x2, n_qubits = task
    global _shadow_process_dev, _shadow_process_qnode
    if _shadow_process_dev is None:
        _shadow_process_dev = make_device(n_qubits)

        @qml.qnode(_shadow_process_dev, interface='numpy')
        def circuit(v1, v2):
            iqp_feature_map(v2, n_qubits)
            qml.adjoint(iqp_feature_map)(v1, n_qubits)
            return qml.probs(wires=list(range(n_qubits)))
        _shadow_process_qnode = circuit
    probs = _shadow_process_qnode(x1, x2)
    return (idx_i, idx_j, float(probs[0]))

class ClassicalShadowKernel:

    def __init__(self, n_features: int, n_qubits: Optional[int]=None, n_snapshots: int=100, alpha: float=0.001, compute_exact: bool=True, seed: Optional[int]=None):
        self.n_features = n_features
        self.n_qubits = n_qubits if n_qubits is not None else clamp_qubits(n_features)
        self.n_snapshots = n_snapshots
        self.alpha = alpha
        self.compute_exact = compute_exact
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._scaler = StandardScaler()
        self._krr = KernelRidge(alpha=alpha, kernel='precomputed')
        self._fitted = False
        self._pca = None
        if n_features > MAX_QUBITS:
            from sklearn.decomposition import PCA
            self._pca = PCA(n_components=MAX_QUBITS, random_state=seed)
        self._dev = make_device(self.n_qubits)
        self._shadow_qnode = self._build_shadow_circuit()
        if compute_exact:
            self._exact_qnode = self._build_exact_kernel()
        self._X_train_norm: Optional[np.ndarray] = None
        self._train_shadows: Optional[List] = None
        self.log: Optional[ShadowKernelLog] = None

    def _build_shadow_circuit(self) -> qml.QNode:
        n_qubits = self.n_qubits

        @qml.qnode(self._dev, interface='numpy')
        def circuit(x):
            iqp_feature_map(x, n_qubits)
            return qml.state()
        return circuit

    def _build_exact_kernel(self) -> qml.QNode:
        n_qubits = self.n_qubits
        dev2 = make_device(n_qubits)

        @qml.qnode(dev2, interface='numpy')
        def circuit(x1, x2):
            iqp_feature_map(x2, n_qubits)
            qml.adjoint(iqp_feature_map)(x1, n_qubits)
            return qml.probs(wires=list(range(n_qubits)))
        return circuit

    def _generate_shadows(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = self.n_qubits
        T = self.n_snapshots
        state = np.array(self._shadow_qnode(x))
        bases = self._rng.integers(0, 3, size=(T, n))
        measurements = np.zeros((T, n), dtype=int)
        for t in range(T):
            for q in range(n):
                b = bases[t, q]
                rho_q = _reduced_density_matrix(state, n, q)
                if b == 2:
                    p0 = float(np.real(rho_q[0, 0]))
                elif b == 0:
                    p0 = float(np.real(0.5 + np.real(rho_q[0, 1])))
                else:
                    p0 = float(0.5 + np.imag(rho_q[0, 1]))
                p0 = np.clip(p0, 0.0, 1.0)
                measurements[t, q] = int(self._rng.random() > p0)
        return (bases, measurements)

    def _shadow_kernel_matrix(self, shadows1: List[Tuple[np.ndarray, np.ndarray]], shadows2: List[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        n1, n2 = (len(shadows1), len(shadows2))
        K = np.zeros((n1, n2), dtype=np.float64)
        tasks = []
        for i in range(n1):
            for j in range(n2):
                tasks.append((i, j, shadows1[i], shadows2[j]))

        def worker(task):
            idx_i, idx_j, s1, s2 = task
            return (idx_i, idx_j, _pauli_shadow_kernel(s1, s2))
        from concurrent.futures import ThreadPoolExecutor
        import os
        max_workers = min(32, os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for idx_i, idx_j, val in executor.map(worker, tasks):
                K[idx_i, idx_j] = val
        return K

    def _exact_kernel_matrix(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        n1, n2 = (len(X1), len(X2))
        K = np.zeros((n1, n2), dtype=np.float64)
        tasks = []
        for i, x1 in enumerate(X1):
            for j, x2 in enumerate(X2):
                tasks.append((i, j, x1, x2, self.n_qubits))
        from concurrent.futures import ProcessPoolExecutor
        import os
        max_workers = min(4, os.cpu_count() or 4)
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for idx_i, idx_j, val in executor.map(_eval_exact_shadow_worker, tasks):
                K[idx_i, idx_j] = val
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

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, verbose: bool=False) -> ShadowKernelLog:
        log = ShadowKernelLog(n_qubits=self.n_qubits, n_snapshots=self.n_snapshots)
        t0 = time.time()
        X_norm = self._preprocess(X_train, fit=True)
        y_arr = np.asarray(y_train, dtype=np.float64)
        n_train = len(X_norm)
        log.n_train = n_train
        if verbose:
            print(f'  [Shadow] Generating shadows for {n_train} train points (T={self.n_snapshots} snapshots each) ...')
        from concurrent.futures import ThreadPoolExecutor
        import os
        max_workers = min(32, os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            self._train_shadows = list(executor.map(self._generate_shadows, X_norm))
        self._X_train_norm = X_norm
        K_shadow = self._shadow_kernel_matrix(self._train_shadows, self._train_shadows)
        log.build_time_sec = time.time() - t0
        if self.compute_exact:
            K_exact = self._exact_kernel_matrix(X_norm, X_norm)
            triu_idx = np.triu_indices(n_train, k=1)
            k_sh = K_shadow[triu_idx]
            k_ex = K_exact[triu_idx]
            log.exact_kernel_corr = float(np.corrcoef(k_sh, k_ex)[0, 1]) if len(k_sh) > 1 else 0.0
            log.mean_abs_error = float(np.mean(np.abs(k_sh - k_ex)))
            if verbose:
                print(f'  [Shadow] Kernel reconstruction: corr={log.exact_kernel_corr:.4f} | MAE={log.mean_abs_error:.4e}')
        K_shadow = 0.5 * (K_shadow + K_shadow.T)
        np.fill_diagonal(K_shadow, max(1.0, K_shadow.diagonal().mean()))
        t1 = time.time()
        self._krr.fit(K_shadow, y_arr)
        log.train_time_sec = time.time() - t1
        y_pred_train = self._krr.predict(K_shadow)
        log.train_mse = float(np.mean((y_pred_train - y_arr) ** 2))
        self._fitted = True
        self.log = log
        return log

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError('Call .fit() before .predict()')
        X_norm = self._preprocess(X, fit=False)
        from concurrent.futures import ThreadPoolExecutor
        import os
        max_workers = min(32, os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            test_shadows = list(executor.map(self._generate_shadows, X_norm))
        K_test = self._shadow_kernel_matrix(test_shadows, self._train_shadows)
        return self._krr.predict(K_test).astype(np.float32)

    def model_card(self) -> Dict:
        return {'model': 'ClassicalShadowKernel', 'shadow_protocol': 'Pauli shadows (Huang et al. 2020)', 'n_snapshots': self.n_snapshots, 'n_qubits': self.n_qubits, 'feature_map': 'IQP (same as QuantumKernelRegressor)', 'regressor': 'Kernel Ridge Regression', 'alpha_krr': self.alpha}

def _reduced_density_matrix(state: np.ndarray, n_qubits: int, qubit_idx: int) -> np.ndarray:
    psi = state.reshape([2] * n_qubits)
    axes = [qubit_idx] + [i for i in range(n_qubits) if i != qubit_idx]
    psi = np.transpose(psi, axes)
    psi = psi.reshape(2, -1)
    rho_q = psi @ psi.conj().T
    return rho_q