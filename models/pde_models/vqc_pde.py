from __future__ import annotations
import sys
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import pennylane as qml
import pennylane.numpy as pnp
from ..quantum.ansatz import HEA_N_LAYERS, angle_encoding, hardware_efficient_ansatz, init_hea_params, make_device
_FD_EPS = 1.5e-08

@dataclass
class VQCPDELog:
    losses_total: List[float] = field(default_factory=list)
    losses_pde: List[float] = field(default_factory=list)
    losses_ic: List[float] = field(default_factory=list)
    losses_bc: List[float] = field(default_factory=list)
    n_epochs: int = 0
    converged: bool = False
    elapsed_sec: float = 0.0
    final_pde_res: float = float('inf')
    n_qubits: int = 0
    n_params: int = 0

class VQCPDESolver:

    def __init__(self, nu: float=0.01, n_qubits: int=4, lr: float=0.01, max_epochs: int=150, n_colloc: int=100, n_ic: int=30, n_bc: int=30, w_pde: float=1.0, w_ic: float=50.0, w_bc: float=10.0, domain_x: Tuple[float, float]=(-1.0, 1.0), domain_t: Tuple[float, float]=(0.0, 1.0), seed: Optional[int]=None):
        self.nu = nu
        self.n_qubits = n_qubits
        self.lr = lr
        self.max_epochs = max_epochs
        self.n_colloc = n_colloc
        self.n_ic = n_ic
        self.n_bc = n_bc
        self.w_pde = w_pde
        self.w_ic = w_ic
        self.w_bc = w_bc
        self.domain_x = domain_x
        self.domain_t = domain_t
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._fitted = False
        self._dev = make_device(n_qubits)
        self.params = init_hea_params(n_qubits, seed=seed, strategy='small')
        self.alpha = 1.0
        self.beta = 0.0
        self._qnode = self._build_qnode()
        self.log: Optional[VQCPDELog] = None

    def _build_qnode(self) -> qml.QNode:
        n_qubits = self.n_qubits

        @qml.qnode(self._dev, interface='numpy')
        def circuit(params, xt):
            angle_encoding(xt, n_qubits)
            hardware_efficient_ansatz(params, n_qubits)
            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]
        return circuit

    def _predict_raw(self, xt: np.ndarray) -> float:
        expvals = np.array(self._qnode(self.params, xt))
        return float(expvals.mean())

    def _u(self, x: float, t: float) -> float:
        xt_norm = self._normalize_xt(x, t)
        raw = self._predict_raw(xt_norm)
        return self.alpha * raw + self.beta

    def _normalize_xt(self, x: float, t: float) -> np.ndarray:
        x_lo, x_hi = self.domain_x
        t_lo, t_hi = self.domain_t
        xn = 2.0 * (x - x_lo) / (x_hi - x_lo + 1e-12) - 1.0
        tn = 2.0 * (t - t_lo) / (t_hi - t_lo + 1e-12) - 1.0
        return np.array([xn, tn])

    def _predict_batch(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._u(float(r[0]), float(r[1])) for r in X])

    def _du_dx(self, x: float, t: float) -> float:
        return (self._u(x + _FD_EPS, t) - self._u(x - _FD_EPS, t)) / (2 * _FD_EPS)

    def _du_dt(self, x: float, t: float) -> float:
        return (self._u(x, t + _FD_EPS) - self._u(x, t - _FD_EPS)) / (2 * _FD_EPS)

    def _d2u_dx2(self, x: float, t: float) -> float:
        return (self._u(x + _FD_EPS, t) - 2.0 * self._u(x, t) + self._u(x - _FD_EPS, t)) / _FD_EPS ** 2

    def _pde_residual(self, x: float, t: float) -> float:
        u = self._u(x, t)
        u_t = self._du_dt(x, t)
        u_x = self._du_dx(x, t)
        u_xx = self._d2u_dx2(x, t)
        return u_t + u * u_x - self.nu * u_xx

    def _loss_pde(self, xs: np.ndarray, ts: np.ndarray) -> float:
        residuals = [self._pde_residual(float(x), float(t)) for x, t in zip(xs, ts)]
        return float(np.mean(np.array(residuals) ** 2))

    def _loss_ic(self, xs_ic: np.ndarray) -> float:
        t0 = self.domain_t[0]
        errs = [self._u(float(x), t0) - -np.sin(np.pi * float(x)) for x in xs_ic]
        return float(np.mean(np.array(errs) ** 2))

    def _loss_bc(self, ts_bc: np.ndarray) -> float:
        x_lo, x_hi = self.domain_x
        errs = [self._u(x_lo, float(t)) ** 2 + self._u(x_hi, float(t)) ** 2 for t in ts_bc]
        return float(np.mean(np.array(errs)))

    def _total_loss(self, xs: np.ndarray, ts: np.ndarray, xs_ic: np.ndarray, ts_bc: np.ndarray) -> Tuple[float, float, float, float]:
        l_pde = self._loss_pde(xs, ts)
        l_ic = self._loss_ic(xs_ic)
        l_bc = self._loss_bc(ts_bc)
        total = self.w_pde * l_pde + self.w_ic * l_ic + self.w_bc * l_bc
        return (total, l_pde, l_ic, l_bc)

    def _predict_raw_diff(self, params, xt):
        expvals = self._qnode(params, xt)
        return pnp.mean(expvals)

    def _u_diff(self, params, x, t):
        x_lo, x_hi = self.domain_x
        t_lo, t_hi = self.domain_t
        xn = 2.0 * (x - x_lo) / (x_hi - x_lo + 1e-12) - 1.0
        tn = 2.0 * (t - t_lo) / (t_hi - t_lo + 1e-12) - 1.0
        xt_norm = pnp.array([xn, tn])
        raw = self._predict_raw_diff(params, xt_norm)
        return self.alpha * raw + self.beta

    def _du_dx_diff(self, params, x, t):
        return (self._u_diff(params, x + _FD_EPS, t) - self._u_diff(params, x - _FD_EPS, t)) / (2 * _FD_EPS)

    def _du_dt_diff(self, params, x, t):
        return (self._u_diff(params, x, t + _FD_EPS) - self._u_diff(params, x, t - _FD_EPS)) / (2 * _FD_EPS)

    def _d2u_dx2_diff(self, params, x, t):
        return (self._u_diff(params, x + _FD_EPS, t) - 2.0 * self._u_diff(params, x, t) + self._u_diff(params, x - _FD_EPS, t)) / _FD_EPS ** 2

    def _pde_residual_diff(self, params, x, t):
        u = self._u_diff(params, x, t)
        u_t = self._du_dt_diff(params, x, t)
        u_x = self._du_dx_diff(params, x, t)
        u_xx = self._d2u_dx2_diff(params, x, t)
        return u_t + u * u_x - self.nu * u_xx

    def _loss_pde_diff(self, params, xs, ts):
        residuals = [self._pde_residual_diff(params, x, t) for x, t in zip(xs, ts)]
        return pnp.mean(pnp.stack(residuals) ** 2)

    def _loss_ic_diff(self, params, xs_ic):
        t0 = self.domain_t[0]
        errs = [self._u_diff(params, x, t0) - -pnp.sin(np.pi * x) for x in xs_ic]
        return pnp.mean(pnp.stack(errs) ** 2)

    def _loss_bc_diff(self, params, ts_bc):
        x_lo, x_hi = self.domain_x
        errs = [self._u_diff(params, x_lo, t) ** 2 + self._u_diff(params, x_hi, t) ** 2 for t in ts_bc]
        return pnp.mean(pnp.stack(errs))

    def _total_loss_diff(self, params, xs, ts, xs_ic, ts_bc):
        l_pde = self._loss_pde_diff(params, xs, ts)
        l_ic = self._loss_ic_diff(params, xs_ic)
        l_bc = self._loss_bc_diff(params, ts_bc)
        total = self.w_pde * l_pde + self.w_ic * l_ic + self.w_bc * l_bc
        return (total, l_pde, l_ic, l_bc)

    def fit(self, verbose: bool=False) -> VQCPDELog:
        log = VQCPDELog(n_qubits=self.n_qubits, n_params=self.params.size)
        t0 = time.time()
        x_lo, x_hi = self.domain_x
        t_lo, t_hi = self.domain_t
        opt = qml.AdamOptimizer(stepsize=self.lr)
        best_loss = float('inf')
        plateau_count = 0
        for epoch in range(self.max_epochs):
            xs = self._rng.uniform(x_lo, x_hi, self.n_colloc)
            ts = self._rng.uniform(t_lo, t_hi, self.n_colloc)
            xs_ic = self._rng.uniform(x_lo, x_hi, self.n_ic)
            ts_bc = self._rng.uniform(t_lo, t_hi, self.n_bc)
            u_at_ic = np.array([self._predict_raw(self._normalize_xt(float(x), t_lo)) for x in xs_ic])
            y_ic = -np.sin(np.pi * xs_ic)
            if np.std(u_at_ic) > 1e-08:
                A = np.column_stack([u_at_ic, np.ones_like(u_at_ic)])
                ab, _, _, _ = np.linalg.lstsq(A, y_ic, rcond=None)
                self.alpha, self.beta = (float(ab[0]), float(ab[1]))

            def cost_fn(params):
                total, *_ = self._total_loss_diff(params, xs, ts, xs_ic, ts_bc)
                return total
            self.params, loss_val = opt.step_and_cost(cost_fn, self.params)
            total, l_pde, l_ic, l_bc = self._total_loss(xs, ts, xs_ic, ts_bc)
            log.losses_total.append(float(loss_val))
            log.losses_pde.append(l_pde)
            log.losses_ic.append(l_ic)
            log.losses_bc.append(l_bc)
            if verbose and epoch % 20 == 0:
                print(f'  [VQC-PDE] epoch {epoch:4d} | total={loss_val:.3e} pde={l_pde:.3e} ic={l_ic:.3e} bc={l_bc:.3e}')
            if abs(loss_val - best_loss) < 1e-07:
                plateau_count += 1
                if plateau_count >= 15:
                    log.converged = True
                    break
            else:
                plateau_count = 0
                best_loss = min(best_loss, float(loss_val))
        log.n_epochs = len(log.losses_total)
        log.elapsed_sec = time.time() - t0
        log.final_pde_res = log.losses_pde[-1] if log.losses_pde else float('inf')
        self._fitted = True
        self.log = log
        return log

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._predict_batch(X).astype(np.float32)

    def model_card(self) -> Dict:
        return {'model': 'VQCPDESolver', 'pde': 'Viscous Burgers (∂u/∂t + u∂u/∂x = ν∂²u/∂x²)', 'nu': self.nu, 'n_qubits': self.n_qubits, 'n_layers': HEA_N_LAYERS, 'ansatz': 'Hardware-Efficient (HEA, same as tabular VQC)', 'derivatives': 'Finite differences (ε=√machine_eps)', 'optimizer': 'Adam (PennyLane)'}