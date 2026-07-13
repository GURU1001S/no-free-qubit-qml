from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import networkx as nx
import numpy as np

@dataclass
class SCMGeneratorOutput:
    X: np.ndarray
    y: np.ndarray
    dag: nx.DiGraph
    adjacency_matrix: np.ndarray
    edge_weights: Dict[Tuple, float]
    requested_sparsity: float
    actual_sparsity: float
    n_edges: int
    max_edges: int
    feature_names: List[str]
    metadata: Dict = field(default_factory=dict)

    def to_array(self) -> np.ndarray:
        return np.column_stack([self.X, self.y])

    def sparsity_summary(self) -> str:
        return f'SCM | s_req={self.requested_sparsity:.2f} | s_actual={self.actual_sparsity:.3f} | edges={self.n_edges}/{self.max_edges} | shape=X{self.X.shape}'

class SCMGenerator:

    def __init__(self, n_features: int=8, noise_std: float=0.1, coeff_range: Tuple[float, float]=(0.3, 1.0), seed: Optional[int]=None):
        if n_features < 2:
            raise ValueError('n_features must be ≥ 2 (at least one feature + one target).')
        self.n_features = n_features
        self.noise_std = noise_std
        self.coeff_range = coeff_range
        self._base_seed = seed
        self.rng = np.random.default_rng(seed)

    def _build_dag(self, s: float, rng: np.random.Generator) -> nx.DiGraph:
        n = self.n_features
        max_edges = n * (n - 1) // 2
        n_edges = int(round(s * max_edges))
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        if n_edges == 0:
            return G
        possible_edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
        n_possible = len(possible_edges)
        n_chosen = min(n_edges, n_possible)
        chosen_indices = rng.choice(n_possible, size=n_chosen, replace=False)
        for idx in chosen_indices:
            i, j = possible_edges[idx]
            magnitude = rng.uniform(self.coeff_range[0], self.coeff_range[1])
            sign = 1.0 if rng.random() < 0.5 else -1.0
            weight = sign * magnitude
            G.add_edge(i, j, weight=weight)
        return G

    def _sample_from_dag(self, dag: nx.DiGraph, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        n = self.n_features
        data = np.zeros((n_samples, n), dtype=np.float64)
        for node in nx.topological_sort(dag):
            noise = rng.normal(0.0, self.noise_std, size=n_samples)
            parents = list(dag.predecessors(node))
            if parents:
                parent_contrib = np.zeros(n_samples)
                for p in parents:
                    w = dag[p][node]['weight']
                    parent_contrib += w * data[:, p]
                data[:, node] = parent_contrib + noise
            else:
                data[:, node] = noise
        return data

    def generate(self, n_samples: int, s: float, seed: Optional[int]=None) -> SCMGeneratorOutput:
        if not 0.0 <= s <= 1.0:
            raise ValueError(f'Sparsity s must be in [0, 1], got s={s}')
        if n_samples < 1:
            raise ValueError(f'n_samples must be ≥ 1, got {n_samples}')
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        dag = self._build_dag(s, rng)
        data = self._sample_from_dag(dag, n_samples, rng)
        n = self.n_features
        max_edges = n * (n - 1) // 2
        n_edges = dag.number_of_edges()
        actual_s = n_edges / max_edges if max_edges > 0 else 0.0
        adj = nx.to_numpy_array(dag, nodelist=list(range(n)), weight='weight')
        edge_weights = {(u, v): d['weight'] for u, v, d in dag.edges(data=True)}
        feature_names = [f'X{i}' for i in range(n - 1)] + ['y']
        return SCMGeneratorOutput(X=data[:, :-1].astype(np.float32), y=data[:, -1].astype(np.float32), dag=dag, adjacency_matrix=adj.astype(np.float32), edge_weights=edge_weights, requested_sparsity=float(s), actual_sparsity=float(actual_s), n_edges=int(n_edges), max_edges=int(max_edges), feature_names=feature_names, metadata={'generator': 'SCM_linear_gaussian', 'arm': 'scm', 'n_samples': n_samples, 'n_features': n, 'noise_std': self.noise_std, 'coeff_range': self.coeff_range, 'requested_sparsity': float(s), 'actual_sparsity': float(actual_s), 'n_edges': int(n_edges), 'max_edges': int(max_edges), 'seed': seed})

    def sweep(self, n_samples: int, s_values: List[float], seed: Optional[int]=None) -> List[SCMGeneratorOutput]:
        results = []
        for i, s in enumerate(s_values):
            call_seed = seed + i if seed is not None else None
            results.append(self.generate(n_samples=n_samples, s=s, seed=call_seed))
        return results