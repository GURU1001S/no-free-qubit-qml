from __future__ import annotations
import sys
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.integrate import solve_ivp

@dataclass
class PDEGeneratorOutput:
    X: np.ndarray
    y: np.ndarray
    viscosity: float
    requested_sparsity: float
    actual_sparsity: float
    x_grid: np.ndarray
    t_grid: np.ndarray
    U_grid: np.ndarray
    patch_coupling_matrix: np.ndarray
    feature_names: List[str]
    metadata: Dict = field(default_factory=dict)

    def to_array(self) -> np.ndarray:
        return np.column_stack([self.X, self.y])

    def sparsity_summary(self) -> str:
        return f'PDE[Burgers] | s_req={self.requested_sparsity:.2f} | ν={self.viscosity:.4f} | s_actual={self.actual_sparsity:.3f} | shape=X{self.X.shape}'

class PDEGenerator:

    def __init__(self, nu_min: float=0.001, nu_max: float=0.1, domain_x: Tuple[float, float]=(-1.0, 1.0), domain_t: Tuple[float, float]=(0.0, 1.0), Nx: int=256, Nt: int=200, nx_patches: int=5, nt_patches: int=4, seed: Optional[int]=None):
        if nu_min <= 0 or nu_max <= 0:
            raise ValueError('Viscosities must be positive.')
        if nu_min >= nu_max:
            raise ValueError('nu_min must be < nu_max.')
        self.nu_min = nu_min
        self.nu_max = nu_max
        self.domain_x = domain_x
        self.domain_t = domain_t
        self.Nx = Nx
        self.Nt = Nt
        self.nx_patches = nx_patches
        self.nt_patches = nt_patches
        self.rng = np.random.default_rng(seed)
        self._base_seed = seed

    def s_to_nu(self, s: float) -> float:
        log_nu = np.log(self.nu_min) + s * (np.log(self.nu_max) - np.log(self.nu_min))
        return float(np.exp(log_nu))

    def nu_to_s(self, nu: float) -> float:
        return float((np.log(nu) - np.log(self.nu_min)) / (np.log(self.nu_max) - np.log(self.nu_min)))

    def _solve_burgers(self, nu: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_lo, x_hi = self.domain_x
        t_lo, t_hi = self.domain_t
        x = np.linspace(x_lo, x_hi, self.Nx)
        dx = x[1] - x[0]
        u0 = -np.sin(np.pi * x)
        u0[0] = 0.0
        u0[-1] = 0.0

        def rhs(t_val: float, u: np.ndarray) -> np.ndarray:
            dudt = np.zeros_like(u)
            n = len(u)
            diff = np.zeros(n)
            diff[1:-1] = nu * (u[2:] - 2 * u[1:-1] + u[:-2]) / dx ** 2
            diff[0] = nu * (u[1] - 2 * u[0]) / dx ** 2
            diff[-1] = nu * (-2 * u[-1] + u[-2]) / dx ** 2
            conv = np.zeros(n)
            pos = np.maximum(u, 0)
            neg = np.minimum(u, 0)
            du_fwd = np.zeros(n)
            du_bwd = np.zeros(n)
            du_fwd[:-1] = (u[1:] - u[:-1]) / dx
            du_bwd[1:] = (u[1:] - u[:-1]) / dx
            du_fwd[-1] = 0.0
            du_bwd[0] = 0.0
            conv = -(pos * du_bwd + neg * du_fwd)
            dudt = diff + conv
            dudt[0] = 0.0
            dudt[-1] = 0.0
            return dudt
        t_eval = np.linspace(t_lo, t_hi, self.Nt)
        sol = solve_ivp(rhs, (t_lo, t_hi), u0, method='RK45', t_eval=t_eval, rtol=1e-05, atol=1e-07, max_step=0.01)
        if not sol.success:
            import warnings
            warnings.warn(f'PDE solver did not fully converge (ν={nu:.4f}): {sol.message}. Using partial solution.', RuntimeWarning)
        U = sol.y.T
        t = sol.t
        if U.shape[0] < self.Nt:
            pad = np.tile(U[-1:, :], (self.Nt - U.shape[0], 1))
            U = np.vstack([U, pad])
            t = t_eval
        return (x, t_eval, U)

    def _compute_patch_coupling(self, x_grid: np.ndarray, t_grid: np.ndarray, U_grid: np.ndarray) -> Tuple[np.ndarray, float]:
        Nx_p = self.nx_patches
        Nt_p = self.nt_patches
        n_p = Nx_p * Nt_p
        x_lo, x_hi = self.domain_x
        t_lo, t_hi = self.domain_t
        dx_patch = (x_hi - x_lo) / Nx_p
        dt_patch = (t_hi - t_lo) / Nt_p
        u_norm = np.linalg.norm(U_grid) + 1e-10
        coupling = np.zeros((n_p, n_p), dtype=np.float64)
        dU_dx = np.gradient(U_grid, x_grid, axis=1)
        dU_dt = np.gradient(U_grid, t_grid, axis=0)
        grad_mag = np.sqrt(dU_dx ** 2 + dU_dt ** 2)

        def patch_id(xi, ti):
            return ti * Nx_p + xi

        def boundary_coupling(xi_a, ti_a, xi_b, ti_b) -> float:
            x_a_lo = x_lo + xi_a * dx_patch
            x_a_hi = x_lo + (xi_a + 1) * dx_patch
            t_a_lo = t_lo + ti_a * dt_patch
            t_a_hi = t_lo + (ti_a + 1) * dt_patch
            x_b_lo = x_lo + xi_b * dx_patch
            x_b_hi = x_lo + (xi_b + 1) * dx_patch
            t_b_lo = t_lo + ti_b * dt_patch
            t_b_hi = t_lo + (ti_b + 1) * dt_patch
            ov_x_lo = max(x_a_lo, x_b_lo)
            ov_x_hi = min(x_a_hi, x_b_hi)
            ov_t_lo = max(t_a_lo, t_b_lo)
            ov_t_hi = min(t_a_hi, t_b_hi)
            if ov_x_lo >= ov_x_hi and ov_t_lo >= ov_t_hi:
                return 0.0
            x_mask = (x_grid >= ov_x_lo) & (x_grid <= ov_x_hi)
            t_mask = (t_grid >= ov_t_lo) & (t_grid <= ov_t_hi)
            if ov_x_lo >= ov_x_hi:
                x_bnd = 0.5 * (ov_x_hi + ov_x_lo)
                x_idx = np.argmin(np.abs(x_grid - x_bnd))
                x_mask = np.zeros(len(x_grid), dtype=bool)
                x_mask[max(0, x_idx - 2):x_idx + 3] = True
            if ov_t_lo >= ov_t_hi:
                t_bnd = 0.5 * (ov_t_hi + ov_t_lo)
                t_idx = np.argmin(np.abs(t_grid - t_bnd))
                t_mask = np.zeros(len(t_grid), dtype=bool)
                t_mask[max(0, t_idx - 2):t_idx + 3] = True
            boundary_grad = grad_mag[np.ix_(t_mask, x_mask)]
            if boundary_grad.size == 0:
                return 0.0
            return float(boundary_grad.mean()) / u_norm
        for ti in range(Nt_p):
            for xi in range(Nx_p):
                pid_a = patch_id(xi, ti)
                if xi + 1 < Nx_p:
                    pid_b = patch_id(xi + 1, ti)
                    c = boundary_coupling(xi, ti, xi + 1, ti)
                    coupling[pid_a, pid_b] = c
                    coupling[pid_b, pid_a] = c
                if ti + 1 < Nt_p:
                    pid_b = patch_id(xi, ti + 1)
                    c = boundary_coupling(xi, ti, xi, ti + 1)
                    coupling[pid_a, pid_b] = c
                    coupling[pid_b, pid_a] = c
        nonzero_mask = coupling > 0
        if nonzero_mask.sum() > 0:
            threshold = np.median(coupling[nonzero_mask])
            sparse_pairs = (coupling < threshold) & (coupling > 0)
            total_pairs = nonzero_mask.sum()
            actual_s = float(sparse_pairs.sum() / total_pairs) if total_pairs > 0 else 1.0
        else:
            actual_s = 1.0
        return (coupling, actual_s)

    def generate(self, n_samples: int, s: float, seed: Optional[int]=None) -> PDEGeneratorOutput:
        if not 0.0 <= s <= 1.0:
            raise ValueError(f's must be in [0, 1], got {s}')
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        nu = self.s_to_nu(s)
        x_grid, t_grid, U_grid = self._solve_burgers(nu)
        coupling_matrix, actual_s = self._compute_patch_coupling(x_grid, t_grid, U_grid)
        x_lo, x_hi = self.domain_x
        t_lo, t_hi = self.domain_t
        x_samp = rng.uniform(x_lo, x_hi, size=n_samples)
        t_samp = rng.uniform(t_lo, t_hi, size=n_samples)
        u_samp = self._interpolate(x_grid, t_grid, U_grid, x_samp, t_samp)
        X = np.column_stack([x_samp, t_samp]).astype(np.float32)
        y = u_samp.astype(np.float32)
        return PDEGeneratorOutput(X=X, y=y, viscosity=nu, requested_sparsity=float(s), actual_sparsity=float(actual_s), x_grid=x_grid, t_grid=t_grid, U_grid=U_grid.astype(np.float32), patch_coupling_matrix=coupling_matrix.astype(np.float32), feature_names=['x_coord', 't_coord'], metadata={'generator': 'PDE_Burgers', 'arm': 'pde', 'pde': 'viscous_Burgers', 'n_samples': n_samples, 'n_features': 2, 'viscosity': nu, 'nu_min': self.nu_min, 'nu_max': self.nu_max, 'requested_sparsity': float(s), 'actual_sparsity': float(actual_s), 'Nx': self.Nx, 'Nt': self.Nt, 'nx_patches': self.nx_patches, 'nt_patches': self.nt_patches, 'domain_x': list(self.domain_x), 'domain_t': list(self.domain_t), 'seed': seed})

    @staticmethod
    def _interpolate(x_grid: np.ndarray, t_grid: np.ndarray, U_grid: np.ndarray, x_q: np.ndarray, t_q: np.ndarray) -> np.ndarray:
        x_q = np.clip(x_q, x_grid[0], x_grid[-1])
        t_q = np.clip(t_q, t_grid[0], t_grid[-1])
        xi = np.searchsorted(x_grid, x_q, side='right') - 1
        ti = np.searchsorted(t_grid, t_q, side='right') - 1
        xi = np.clip(xi, 0, len(x_grid) - 2)
        ti = np.clip(ti, 0, len(t_grid) - 2)
        tx = (x_q - x_grid[xi]) / (x_grid[xi + 1] - x_grid[xi] + 1e-15)
        tt = (t_q - t_grid[ti]) / (t_grid[ti + 1] - t_grid[ti] + 1e-15)
        u00 = U_grid[ti, xi]
        u10 = U_grid[ti + 1, xi]
        u01 = U_grid[ti, xi + 1]
        u11 = U_grid[ti + 1, xi + 1]
        return u00 * (1 - tt) * (1 - tx) + u10 * tt * (1 - tx) + u01 * (1 - tt) * tx + u11 * tt * tx

    def sweep(self, n_samples: int, s_values: List[float], seed: Optional[int]=None) -> List[PDEGeneratorOutput]:
        return [self.generate(n_samples=n_samples, s=s, seed=seed + i if seed is not None else None) for i, s in enumerate(s_values)]