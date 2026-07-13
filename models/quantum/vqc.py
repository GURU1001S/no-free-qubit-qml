from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pennylane as qml
from sklearn.preprocessing import StandardScaler
from .ansatz import HEA_N_LAYERS, MAX_QUBITS, angle_encoding, hardware_efficient_ansatz, hea_param_shape, init_hea_params, make_device, clamp_qubits

@dataclass
class VQCTrainingLog:
    losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    n_epochs: int = 0
    converged: bool = False
    elapsed_seconds: float = 0.0
    final_train_mse: float = float('inf')
    final_val_mse: float = float('inf')
    n_params: int = 0
    n_qubits: int = 0

class VQCRegressor:

    def __init__(self, n_features: int, n_qubits: Optional[int]=None, lr: float=0.01, max_epochs: int=200, batch_size: Optional[int]=32, tol: float=1e-05, patience: int=20, init_strategy: str='uniform', seed: Optional[int]=None):
        self.n_features = n_features
        self.n_qubits = n_qubits if n_qubits is not None else clamp_qubits(n_features)
        self.lr = lr
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.tol = tol
        self.patience = patience
        self.init_strategy = init_strategy
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._scaler = StandardScaler()
        self._fitted = False
        self._pca = None
        if n_features > MAX_QUBITS:
            from sklearn.decomposition import PCA
            self._pca = PCA(n_components=MAX_QUBITS, random_state=seed)
        self.params: np.ndarray = init_hea_params(self.n_qubits, seed=seed, strategy=init_strategy)
        self.alpha: float = 1.0
        self.beta: float = 0.0
        self._dev = make_device(self.n_qubits)
        self._qnode = self._build_qnode()
        self.training_log: Optional[VQCTrainingLog] = None

    def _build_qnode(self) -> qml.QNode:
        n_qubits = self.n_qubits

        @qml.qnode(self._dev, interface='numpy')
        def circuit(params, x):
            angle_encoding(x, n_qubits)
            hardware_efficient_ansatz(params, n_qubits)
            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]
        return circuit

    def _forward(self, x_norm: np.ndarray) -> float:
        expvals = np.array(self._qnode(self.params, x_norm))
        raw = float(expvals.mean())
        return self.alpha * raw + self.beta

    def _forward_batch(self, X_norm: np.ndarray) -> np.ndarray:
        return np.array([self._forward(x) for x in X_norm])

    def _preprocess(self, X: np.ndarray, fit: bool=False) -> np.ndarray:
        if fit:
            X_scaled = self._scaler.fit_transform(X)
        else:
            X_scaled = self._scaler.transform(X)
        if self._pca is not None:
            if fit:
                X_scaled = self._pca.fit_transform(X_scaled)
            else:
                X_scaled = self._pca.transform(X_scaled)
        return np.clip(X_scaled / (np.abs(X_scaled).max(axis=0, keepdims=True) + 1e-08), -1, 1)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: Optional[np.ndarray]=None, y_val: Optional[np.ndarray]=None, verbose: bool=False) -> VQCTrainingLog:
        log = VQCTrainingLog(n_params=self.params.size, n_qubits=self.n_qubits)
        t0 = time.time()
        X_norm = self._preprocess(X_train, fit=True)
        y_arr = np.asarray(y_train, dtype=np.float64)
        X_val_norm = None
        if X_val is not None and y_val is not None:
            X_val_norm = self._preprocess(X_val, fit=False)
            y_val_arr = np.asarray(y_val, dtype=np.float64)
        n = len(X_norm)
        opt = qml.AdamOptimizer(stepsize=self.lr)
        best_loss = float('inf')
        plateau_count = 0
        for epoch in range(self.max_epochs):
            if self.batch_size is not None and self.batch_size < n:
                idx = self._rng.choice(n, size=self.batch_size, replace=False)
                X_b = X_norm[idx]
                y_b = y_arr[idx]
            else:
                X_b, y_b = (X_norm, y_arr)
            y_pred_b = self._forward_batch(X_b)
            if np.std(y_pred_b) > 1e-08:
                A = np.column_stack([y_pred_b, np.ones_like(y_pred_b)])
                ab, _, _, _ = np.linalg.lstsq(A, y_b, rcond=None)
                self.alpha, self.beta = (float(ab[0]), float(ab[1]))

            def cost(params):
                preds = np.array([self.alpha * float(np.mean(self._qnode(params, x))) + self.beta for x in X_b])
                return float(np.mean((preds - y_b) ** 2))
            self.params, loss_val = opt.step_and_cost(cost, self.params)
            log.losses.append(float(loss_val))
            if X_val_norm is not None:
                y_val_pred = self._forward_batch(X_val_norm)
                y_val_pred = self.alpha * y_val_pred + self.beta
                val_mse = float(np.mean((y_val_pred - y_val_arr) ** 2))
                log.val_losses.append(val_mse)
            if verbose and epoch % 20 == 0:
                print(f'  VQC epoch {epoch:4d} | train_mse={loss_val:.4e}', end='')
                if log.val_losses:
                    print(f' | val_mse={log.val_losses[-1]:.4e}', end='')
                print()
            if abs(loss_val - best_loss) < self.tol:
                plateau_count += 1
                if plateau_count >= self.patience:
                    log.converged = True
                    break
            else:
                plateau_count = 0
                best_loss = min(best_loss, loss_val)
        log.n_epochs = len(log.losses)
        log.elapsed_seconds = time.time() - t0
        log.final_train_mse = log.losses[-1] if log.losses else float('inf')
        log.final_val_mse = log.val_losses[-1] if log.val_losses else float('inf')
        self._fitted = True
        self.training_log = log
        return log

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError('Call .fit() before .predict()')
        X_norm = self._preprocess(X, fit=False)
        raw = self._forward_batch(X_norm)
        return (self.alpha * raw + self.beta).astype(np.float32)

    @property
    def n_params(self) -> int:
        return int(self.params.size)

    def model_card(self) -> Dict:
        return {'model': 'VQCRegressor', 'n_qubits': self.n_qubits, 'n_layers': HEA_N_LAYERS, 'n_params': self.n_params, 'ansatz': 'Hardware-Efficient (Ry,Rz + linear CNOT)', 'encoding': 'Angle encoding (RY, cyclic)', 'output': 'Weighted mean of Z expectations', 'optimizer': 'Adam (PennyLane)', 'lr': self.lr, 'max_epochs': self.max_epochs, 'init_strategy': self.init_strategy}