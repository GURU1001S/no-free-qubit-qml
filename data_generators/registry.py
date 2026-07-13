from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import json
import numpy as np
from .scm_generator import SCMGenerator, SCMGeneratorOutput
from .dense_generator import DenseGenerator, DenseGeneratorOutput, DenseMode
from .pde_generator import PDEGenerator, PDEGeneratorOutput

class DataRegime(str, Enum):
    SCM = 'scm'
    DENSE = 'dense'
    PDE = 'pde'
AnyOutput = Union[SCMGeneratorOutput, DenseGeneratorOutput, PDEGeneratorOutput]

def generate_dataset(arm: str | DataRegime, n_samples: int, n_features: int=8, s: float=0.5, seed: Optional[int]=None, **kwargs) -> AnyOutput:
    arm = DataRegime(arm)
    if arm == DataRegime.SCM:
        gen = SCMGenerator(n_features=n_features, seed=seed, **kwargs)
        return gen.generate(n_samples=n_samples, s=s, seed=seed)
    elif arm == DataRegime.DENSE:
        gen = DenseGenerator(n_features=n_features, seed=seed, **kwargs)
        return gen.generate(n_samples=n_samples, s=s, seed=seed)
    elif arm == DataRegime.PDE:
        gen = PDEGenerator(seed=seed, **kwargs)
        return gen.generate(n_samples=n_samples, s=s, seed=seed)
    else:
        raise ValueError(f'Unknown arm: {arm}')

class GeneratorRegistry:

    def __init__(self, n_features: int=8, noise_std: float=0.1, dense_mode: str='copula', correlation_strength: float=0.6, nu_min: float=0.001, nu_max: float=0.1, seed: Optional[int]=None):
        self.n_features = n_features
        self.seed = seed
        rng = np.random.default_rng(seed)
        seeds = rng.integers(0, 2 ** 31, size=3).tolist()
        self.scm_gen = SCMGenerator(n_features=n_features, noise_std=noise_std, seed=seeds[0])
        self.dense_gen = DenseGenerator(n_features=n_features, mode=dense_mode, correlation_strength=correlation_strength, seed=seeds[1])
        self.pde_gen = PDEGenerator(nu_min=nu_min, nu_max=nu_max, seed=seeds[2])

    def generate_scm(self, n_samples: int, s: float, seed: Optional[int]=None) -> SCMGeneratorOutput:
        return self.scm_gen.generate(n_samples=n_samples, s=s, seed=seed)

    def generate_dense(self, n_samples: int, s: float, seed: Optional[int]=None) -> DenseGeneratorOutput:
        return self.dense_gen.generate(n_samples=n_samples, s=s, seed=seed)

    def generate_pde(self, n_samples: int, s: float, seed: Optional[int]=None) -> PDEGeneratorOutput:
        return self.pde_gen.generate(n_samples=n_samples, s=s, seed=seed)

    def run_sweep(self, n_samples: int, s_values: List[float], arms: Optional[List[str]]=None, verbose: bool=True) -> Dict[float, Dict[str, AnyOutput]]:
        if arms is None:
            arms = ['scm', 'dense', 'pde']
        results: Dict[float, Dict[str, AnyOutput]] = {}
        for idx_s, s in enumerate(s_values):
            results[s] = {}
            if 'scm' in arms:
                if verbose:
                    print(f'  [Sweep] s={s:.2f}  arm=SCM   ...', end=' ', flush=True)
                results[s]['scm'] = self.scm_gen.generate(n_samples=n_samples, s=s, seed=self.seed + idx_s if self.seed is not None else None)
                if verbose:
                    print(results[s]['scm'].sparsity_summary())
            if 'dense' in arms:
                if verbose:
                    print(f'  [Sweep] s={s:.2f}  arm=Dense ...', end=' ', flush=True)
                results[s]['dense'] = self.dense_gen.generate(n_samples=n_samples, s=s, seed=self.seed + 100 + idx_s if self.seed is not None else None)
                if verbose:
                    print(results[s]['dense'].sparsity_summary())
            if 'pde' in arms:
                if verbose:
                    print(f'  [Sweep] s={s:.2f}  arm=PDE   ...', end=' ', flush=True)
                results[s]['pde'] = self.pde_gen.generate(n_samples=n_samples, s=s, seed=self.seed + 200 + idx_s if self.seed is not None else None)
                if verbose:
                    print(results[s]['pde'].sparsity_summary())
        return results

    @staticmethod
    def summarize_sweep(sweep: Dict[float, Dict[str, AnyOutput]]) -> str:
        lines = [f'{'s_req':>6} | {'SCM s_actual':>13} | {'Dense mode':>12} | {'PDE s_actual':>13} | {'PDE ν':>9}', '-' * 70]
        for s, arm_dict in sorted(sweep.items()):
            scm_s = f'{arm_dict['scm'].actual_sparsity:.3f}' if 'scm' in arm_dict else '—'
            dn_mode = arm_dict['dense'].mode.value if 'dense' in arm_dict else '—'
            pde_s = f'{arm_dict['pde'].actual_sparsity:.3f}' if 'pde' in arm_dict else '—'
            pde_nu = f'{arm_dict['pde'].viscosity:.5f}' if 'pde' in arm_dict else '—'
            lines.append(f'{s:>6.2f} | {scm_s:>13} | {dn_mode:>12} | {pde_s:>13} | {pde_nu:>9}')
        return '\n'.join(lines)

    @staticmethod
    def save_metadata(sweep: Dict[float, Dict[str, AnyOutput]], out_path: Path | str) -> None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {}
        for s, arm_dict in sweep.items():
            meta[str(s)] = {}
            for arm_name, out in arm_dict.items():
                meta[str(s)][arm_name] = out.metadata
        with open(out_path, 'w') as f:
            json.dump(meta, f, indent=2, default=str)
        print(f'[Registry] Metadata saved → {out_path}')

    @staticmethod
    def save_arrays(sweep: Dict[float, Dict[str, AnyOutput]], out_dir: Path | str) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for s, arm_dict in sweep.items():
            for arm_name, out in arm_dict.items():
                prefix = out_dir / f'{arm_name}_s{s:.2f}'
                np.save(f'{prefix}_X.npy', out.X)
                np.save(f'{prefix}_y.npy', out.y)
        print(f'[Registry] Arrays saved → {out_dir}/ ({len(sweep)} s-levels × {len(next(iter(sweep.values())))} arms)')