from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
import pennylane as qml
HEA_N_LAYERS: int = 3
HEA_ENTANGLE: str = 'linear'
IQP_N_REPS: int = 2
MAX_QUBITS: int = 12
DEFAULT_BACKEND: str = 'lightning.qubit'

def clamp_qubits(n_features: int) -> int:
    return min(n_features, MAX_QUBITS)

def hea_param_shape(n_qubits: int) -> Tuple[int, int, int]:
    return (HEA_N_LAYERS, n_qubits, 2)

def init_hea_params(n_qubits: int, seed: Optional[int]=None, strategy: str='uniform') -> np.ndarray:
    rng = np.random.default_rng(seed)
    shape = hea_param_shape(n_qubits)
    if strategy == 'uniform':
        return rng.uniform(0.0, 2.0 * np.pi, size=shape).astype(np.float64)
    elif strategy == 'zeros':
        return np.zeros(shape, dtype=np.float64)
    elif strategy == 'small':
        return rng.normal(0.0, 0.01, size=shape).astype(np.float64)
    else:
        raise ValueError(f'Unknown init strategy: {strategy!r}')

def angle_encoding(x: np.ndarray, n_qubits: int) -> None:
    n_feats = len(x)
    for q in range(n_qubits):
        idx = q % n_feats
        qml.RY(np.pi * x[idx], wires=q)

def hardware_efficient_ansatz(params: np.ndarray, n_qubits: int) -> None:
    for layer in range(HEA_N_LAYERS):
        for q in range(n_qubits):
            qml.RY(params[layer, q, 0], wires=q)
            qml.RZ(params[layer, q, 1], wires=q)
        for q in range(n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])

def iqp_feature_map(x: np.ndarray, n_qubits: int) -> None:
    n_feats = len(x)
    for _ in range(IQP_N_REPS):
        for q in range(n_qubits):
            qml.Hadamard(wires=q)
        for q in range(n_qubits):
            angle = np.pi * x[q % n_feats]
            qml.RZ(angle, wires=q)
        for q in range(n_qubits - 1):
            xi = x[q % n_feats]
            xj = x[(q + 1) % n_feats]
            angle = np.pi * xi * xj
            qml.CNOT(wires=[q, q + 1])
            qml.RZ(angle, wires=q + 1)
            qml.CNOT(wires=[q, q + 1])

def make_device(n_qubits: int, backend: str=DEFAULT_BACKEND) -> qml.Device:
    try:
        return qml.device(backend, wires=n_qubits)
    except Exception:
        return qml.device('default.qubit', wires=n_qubits)

def _self_check(n_qubits: int=4) -> None:
    dev = make_device(n_qubits)
    params = init_hea_params(n_qubits, seed=0)
    x = np.random.default_rng(0).uniform(-1, 1, n_qubits)

    @qml.qnode(dev)
    def test_vqc():
        angle_encoding(x, n_qubits)
        hardware_efficient_ansatz(params, n_qubits)
        return qml.expval(qml.PauliZ(0))

    @qml.qnode(dev)
    def test_kernel():
        iqp_feature_map(x, n_qubits)
        return qml.expval(qml.PauliZ(0))
    out_vqc = float(test_vqc())
    out_kernel = float(test_kernel())
    assert -1.0 <= out_vqc <= 1.0, f'VQC output out of range: {out_vqc}'
    assert -1.0 <= out_kernel <= 1.0, f'Kernel output out of range: {out_kernel}'
    print(f'[ansatz] Self-check OK | n_qubits={n_qubits} | vqc_out={out_vqc:.4f} | kernel_out={out_kernel:.4f}')
if __name__ == '__main__':
    _self_check(n_qubits=4)
    _self_check(n_qubits=7)