from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Literal, Optional, Tuple
import numpy as np
from scipy.stats import norm as sp_norm

class DenseMode(str, Enum):
    COPULA = 'copula'
    SHUFFLED_EDGE = 'shuffled_edge'

@dataclass
class DenseGeneratorOutput:
    X: np.ndarray
    y: np.ndarray
    covariance_matrix: np.ndarray
    correlation_matrix: np.ndarray
    matched_sparsity: float
    mode: DenseMode
    feature_names: List[str]
    metadata: Dict = field(default_factory=dict)

    def to_array(self) -> np.ndarray:
        return np.column_stack([self.X, self.y])

    def sparsity_summary(self) -> str:
        return f'Dense[{self.mode.value}] | s_matched={self.matched_sparsity:.2f} | shape=X{self.X.shape}'

class DenseGenerator:

    def __init__(self, n_features: int=8, mode: DenseMode | str=DenseMode.COPULA, correlation_strength: float=0.6, seed: Optional[int]=None):
        if n_features < 2:
            raise ValueError('n_features must be ≥ 2.')
        if not 0.0 <= correlation_strength <= 1.0:
            raise ValueError('correlation_strength must be in [0, 1].')
        self.n_features = n_features
        self.mode = DenseMode(mode)
        self.correlation_strength = correlation_strength
        self.rng = np.random.default_rng(seed)
        self._base_seed = seed

    def _build_dense_covariance(self, n: int, rng: np.random.Generator) -> np.ndarray:
        A = rng.standard_normal((n, n))
        Cov = A.T @ A
        D_inv = np.diag(1.0 / np.sqrt(np.diag(Cov)))
        Corr = D_inv @ Cov @ D_inv
        Cov_scaled = (1.0 - self.correlation_strength) * np.eye(n) + self.correlation_strength * Corr
        Cov_scaled += 1e-06 * np.eye(n)
        return Cov_scaled.astype(np.float64)

    def _sample_copula(self, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        n = self.n_features
        Cov = self._build_dense_covariance(n, rng)
        samples = rng.multivariate_normal(mean=np.zeros(n), cov=Cov, size=n_samples)
        return (samples, Cov)

    def _shuffled_edge_sample(self, n_samples: int, s: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        n = self.n_features
        max_edges = n * (n - 1) // 2
        n_edges = int(round(s * max_edges))
        W = np.zeros((n, n), dtype=np.float64)
        if n_edges > 0:
            all_pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
            chosen = rng.choice(len(all_pairs), size=min(n_edges, len(all_pairs)), replace=False)
            for idx in chosen:
                i, j = all_pairs[idx]
                w = rng.uniform(0.3, 1.0)
                if rng.random() < 0.5:
                    w = -w
                W[i, j] = w
        I = np.eye(n)
        Gram = I + np.abs(W) + np.abs(W @ W)
        Gram += 0.0001 * I
        Gram = 0.5 * (Gram + Gram.T)
        try:
            L = np.linalg.cholesky(Gram)
            samples = rng.standard_normal((n_samples, n)) @ L.T
        except np.linalg.LinAlgError:
            for _ in range(10):
                Gram += 0.1 * I
                try:
                    L = np.linalg.cholesky(Gram)
                    samples = rng.standard_normal((n_samples, n)) @ L.T
                    break
                except np.linalg.LinAlgError:
                    continue
            else:
                samples = rng.standard_normal((n_samples, n))
                Gram = I
        return (samples, Gram)

    def generate(self, n_samples: int, s: float, seed: Optional[int]=None) -> DenseGeneratorOutput:
        if not 0.0 <= s <= 1.0:
            raise ValueError(f's must be in [0, 1], got {s}')
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        n = self.n_features
        if self.mode == DenseMode.COPULA:
            samples, Cov = self._sample_copula(n_samples, rng)
        else:
            samples, Cov = self._shuffled_edge_sample(n_samples, s, rng)
        eps = 1e-08
        stds = samples.std(axis=0, keepdims=True).clip(min=eps)
        Corr = np.corrcoef(samples.T)
        feature_names = [f'X{i}' for i in range(n - 1)] + ['y']
        return DenseGeneratorOutput(X=samples[:, :-1].astype(np.float32), y=samples[:, -1].astype(np.float32), covariance_matrix=Cov.astype(np.float32), correlation_matrix=Corr.astype(np.float32), matched_sparsity=float(s), mode=self.mode, feature_names=feature_names, metadata={'generator': 'Dense_' + self.mode.value, 'arm': 'dense', 'mode': self.mode.value, 'n_samples': n_samples, 'n_features': n, 'matched_sparsity': float(s), 'correlation_strength': self.correlation_strength, 'seed': seed})

    def generate_matched(self, n_samples: int, s: float, target_marginal_std: Optional[np.ndarray]=None, seed: Optional[int]=None) -> DenseGeneratorOutput:
        out = self.generate(n_samples=n_samples, s=s, seed=seed)
        if target_marginal_std is not None:
            all_data = out.to_array()
            cur_std = all_data.std(axis=0).clip(min=1e-08)
            scale = target_marginal_std / cur_std
            all_data = all_data * scale
            out.X = all_data[:, :-1].astype(np.float32)
            out.y = all_data[:, -1].astype(np.float32)
            out.metadata['marginal_matched'] = True
        return out

    def sweep(self, n_samples: int, s_values: List[float], seed: Optional[int]=None) -> List[DenseGeneratorOutput]:
        return [self.generate(n_samples=n_samples, s=s, seed=seed + i if seed is not None else None) for i, s in enumerate(s_values)]