from __future__ import annotations
import sys
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
_PHASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'Provable_PINN_Architecture')
_PHASE_DIR = os.path.normpath(_PHASE_DIR)
if os.path.isdir(_PHASE_DIR) and _PHASE_DIR not in sys.path:
    sys.path.insert(0, _PHASE_DIR)

@dataclass
class PHASELog:
    n_patches_solved: int = 0
    n_patches_total: int = 0
    mean_residual: float = float('inf')
    elapsed_sec: float = 0.0
    converged: bool = False

class PHASEBaseline:

    def __init__(self, nu: float=0.01, domain_x: Tuple[float, float]=(-1.0, 1.0), domain_t: Tuple[float, float]=(0.0, 1.0), nx_patches: int=5, nt_patches: int=4, tau: float=0.005, device: str='cpu', seed: int=42, cont_weight: float=1.0, max_split_depth: int=2, max_iters_per_patch: int=150):
        self.nu = nu
        self.domain_x = domain_x
        self.domain_t = domain_t
        self.nx_patches = nx_patches
        self.nt_patches = nt_patches
        self.tau = tau
        self.device = device
        self.seed = seed
        self.cont_weight = cont_weight
        self.max_split_depth = max_split_depth
        self.max_iters_per_patch = max_iters_per_patch
        self._fitted = False
        self._solver = None
        self._patches = None
        self._assembler = None
        self.log: Optional[PHASELog] = None

    def _build_pde_spec(self):
        import torch
        from PHASE_CPY import PDESpec
        nu = self.nu

        def residual_fn(u, x, t, params):
            u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
            u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
            u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
            return u_t + u * u_x - nu * u_xx

        def anchor_fn(x, t):
            return torch.zeros_like(x)

        def ic_fn(x):
            import math
            return -torch.sin(math.pi * x)

        def bc_fn(x, t):
            return (x, torch.zeros_like(x))
        return PDESpec(residual_fn=residual_fn, anchor_fn=anchor_fn, bc_fn=bc_fn, ic_fn=ic_fn, has_outflow_bc=False, domain={'x_lo': self.domain_x[0], 'x_hi': self.domain_x[1], 't_lo': self.domain_t[0], 't_hi': self.domain_t[1]}, pde_params={'nu': nu}, name=f'Burgers_nu{nu:.4f}')

    def fit(self, verbose: bool=False) -> PHASELog:
        try:
            from PHASE_CPY import PDESpec, PHASEConfig, PHASESolver, PoUAssembler, DomainDecomposer
        except ImportError as e:
            raise ImportError(f'Could not import PHASE_CPY.py from {_PHASE_DIR}. Ensure Provable_PINN_Architecture is on the path. Error: {e}')
        log = PHASELog()
        t0 = time.time()
        spec = self._build_pde_spec()
        config = PHASEConfig(nx_patches=self.nx_patches, nt_patches=self.nt_patches, tau=self.tau, max_iters_per_patch=self.max_iters_per_patch, n_colloc=150, device=self.device, verbose=verbose, seed=self.seed, cont_weight=self.cont_weight, max_split_depth=self.max_split_depth)
        solver = PHASESolver(spec, config)
        result = solver.solve()
        self._solver = solver
        self._patches = result.get('patches', solver.patches if hasattr(solver, 'patches') else [])
        self._assembler = PoUAssembler(spec, self.device)
        log.n_patches_solved = sum((1 for p in self._patches if p.converged))
        log.n_patches_total = len(self._patches)
        log.mean_residual = float(np.mean([p.current_residual for p in self._patches]))
        log.converged = log.n_patches_solved == log.n_patches_total
        log.elapsed_sec = time.time() - t0
        self._fitted = True
        self.log = log
        if verbose:
            print(f'  [PHASE] {log.n_patches_solved}/{log.n_patches_total} patches | mean_residual={log.mean_residual:.4e} | t={log.elapsed_sec:.1f}s')
        return log

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError('Call .fit() before .predict()')
        import torch
        xt_tensor = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            u = self._assembler.evaluate(self._patches, xt_tensor)
        return u.cpu().numpy().squeeze().astype(np.float32)

    def model_card(self) -> Dict:
        return {'model': 'PHASEBaseline', 'pde': 'Viscous Burgers (∂u/∂t + u∂u/∂x = ν∂²u/∂x²)', 'nu': self.nu, 'nx_patches': self.nx_patches, 'nt_patches': self.nt_patches, 'tau': self.tau, 'solver': 'PHASE (Physics-Hierarchical Adaptive Structured Evolution)', 'reference': 'PHASE_CPY.py from Provable_PINN_Architecture/'}