import sys
import os
import time
import json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
from data_generators import SCMGenerator
from models.classical.rff_surrogate import RFFSurrogate
import pennylane as qml
OUTPUT_DIR = Path(__file__).parent.parent / 'outputs' / 'experiment_7'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
IQP_N_REPS = 2

def iqp_feature_map_noisy(x, n_qubits, p_noise):
    n_feats = len(x)
    for _ in range(IQP_N_REPS):
        for q in range(n_qubits):
            qml.Hadamard(wires=q)
            if p_noise > 0:
                qml.DepolarizingChannel(p_noise, wires=q)
        for q in range(n_qubits):
            qml.RZ(np.pi * x[q % n_feats], wires=q)
            if p_noise > 0:
                qml.DepolarizingChannel(p_noise, wires=q)
        for q in range(n_qubits - 1):
            xi = x[q % n_feats]
            xj = x[(q + 1) % n_feats]
            angle = np.pi * xi * xj
            qml.CNOT(wires=[q, q + 1])
            if p_noise > 0:
                qml.DepolarizingChannel(p_noise, wires=q)
                qml.DepolarizingChannel(p_noise, wires=q + 1)
            qml.RZ(angle, wires=q + 1)
            if p_noise > 0:
                qml.DepolarizingChannel(p_noise, wires=q + 1)
            qml.CNOT(wires=[q, q + 1])
            if p_noise > 0:
                qml.DepolarizingChannel(p_noise, wires=q)
                qml.DepolarizingChannel(p_noise, wires=q + 1)

def adjoint_iqp_feature_map_noisy(x, n_qubits, p_noise):
    n_feats = len(x)
    for _ in range(IQP_N_REPS):
        for q in reversed(range(n_qubits - 1)):
            xi = x[q % n_feats]
            xj = x[(q + 1) % n_feats]
            angle = np.pi * xi * xj
            qml.CNOT(wires=[q, q + 1])
            if p_noise > 0:
                qml.DepolarizingChannel(p_noise, wires=q)
                qml.DepolarizingChannel(p_noise, wires=q + 1)
            qml.RZ(-angle, wires=q + 1)
            if p_noise > 0:
                qml.DepolarizingChannel(p_noise, wires=q + 1)
            qml.CNOT(wires=[q, q + 1])
            if p_noise > 0:
                qml.DepolarizingChannel(p_noise, wires=q)
                qml.DepolarizingChannel(p_noise, wires=q + 1)
        for q in reversed(range(n_qubits)):
            angle = np.pi * x[q % n_feats]
            qml.RZ(-angle, wires=q)
            if p_noise > 0:
                qml.DepolarizingChannel(p_noise, wires=q)
        for q in reversed(range(n_qubits)):
            qml.Hadamard(wires=q)
            if p_noise > 0:
                qml.DepolarizingChannel(p_noise, wires=q)

def _eval_noisy_kernel_worker(args):
    x1, x2, n_qubits, p_noise = args
    dev = qml.device('default.mixed', wires=n_qubits)

    @qml.qnode(dev, interface='numpy')
    def circuit():
        iqp_feature_map_noisy(x2, n_qubits, p_noise)
        adjoint_iqp_feature_map_noisy(x1, n_qubits, p_noise)
        return qml.probs(wires=list(range(n_qubits)))
    probs = circuit()
    return float(probs[0])

def _kernel_matrix_ideal_symmetric(X, n_qubits):
    n = X.shape[0]
    K = np.zeros((n, n))
    dev = qml.device('default.qubit', wires=n_qubits)

    @qml.qnode(dev, interface='numpy')
    def circuit(x1, x2):
        iqp_feature_map_noisy(x2, n_qubits, 0.0)
        adjoint_iqp_feature_map_noisy(x1, n_qubits, 0.0)
        return qml.probs(wires=list(range(n_qubits)))
    for i in range(n):
        for j in range(i, n):
            val = float(circuit(X[i], X[j])[0])
            K[i, j] = val
            K[j, i] = val
    return K

def _kernel_matrix_ideal_general(X1, X2, n_qubits):
    n1, n2 = (X1.shape[0], X2.shape[0])
    K = np.zeros((n1, n2))
    dev = qml.device('default.qubit', wires=n_qubits)

    @qml.qnode(dev, interface='numpy')
    def circuit(x1, x2):
        iqp_feature_map_noisy(x2, n_qubits, 0.0)
        adjoint_iqp_feature_map_noisy(x1, n_qubits, 0.0)
        return qml.probs(wires=list(range(n_qubits)))
    for i in range(n1):
        for j in range(n2):
            K[i, j] = float(circuit(X1[i], X2[j])[0])
    return K

def _kernel_matrix_noisy_symmetric(X, n_qubits, p_noise):
    if p_noise == 0.0:
        return _kernel_matrix_ideal_symmetric(X, n_qubits)
    n = X.shape[0]
    jobs = []
    indices = []
    for i in range(n):
        for j in range(i, n):
            jobs.append((X[i], X[j], n_qubits, p_noise))
            indices.append((i, j))
    from concurrent.futures import ProcessPoolExecutor
    from tqdm import tqdm
    results = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(_eval_noisy_kernel_worker, job) for job in jobs]
        desc = f'Noisy Kernel Symm (p={p_noise:.2f})'
        for f in tqdm(futures, desc=desc, leave=False):
            results.append(f.result())
    K = np.zeros((n, n))
    for (i, j), val in zip(indices, results):
        K[i, j] = val
        K[j, i] = val
    return K

def _kernel_matrix_noisy_general(X1, X2, n_qubits, p_noise):
    if p_noise == 0.0:
        return _kernel_matrix_ideal_general(X1, X2, n_qubits)
    n1, n2 = (X1.shape[0], X2.shape[0])
    jobs = []
    for i in range(n1):
        for j in range(n2):
            jobs.append((X1[i], X2[j], n_qubits, p_noise))
    from concurrent.futures import ProcessPoolExecutor
    from tqdm import tqdm
    results = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(_eval_noisy_kernel_worker, job) for job in jobs]
        desc = f'Noisy Kernel Gen (p={p_noise:.2f})'
        for f in tqdm(futures, desc=desc, leave=False):
            results.append(f.result())
    K = np.zeros((n1, n2))
    idx = 0
    for i in range(n1):
        for j in range(n2):
            K[i, j] = results[idx]
            idx += 1
    return K

class NoisyQuantumKernelRegressor:

    def __init__(self, n_features, n_qubits, p_noise, alpha=0.001):
        self.n_features = n_features
        self.n_qubits = n_qubits
        self.p_noise = p_noise
        self.alpha = alpha
        self.X_train = None
        self.y_train = None
        self.K_train = None
        self.weights = None

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        self.K_train = _kernel_matrix_noisy_symmetric(X, self.n_qubits, self.p_noise)
        self.weights = np.linalg.solve(self.K_train + self.alpha * np.eye(X.shape[0]), y)
        return self

    def predict(self, X):
        K_trans = _kernel_matrix_noisy_general(X, self.X_train, self.n_qubits, self.p_noise)
        return K_trans @ self.weights

def main():
    print('=' * 70)
    print('RUNNING EXPERIMENT 7: Noise Robustness Check')
    print('=' * 70)
    n_features = 8
    noise_std = 0.1
    n_samples_train = 50
    n_samples_test = 30
    s_levels = [0.1, 0.3, 0.5, 0.7, 0.9]
    noise_probs = [0.0, 0.01, 0.05]
    master_seed = 701
    scm_gen = SCMGenerator(n_features=n_features, noise_std=noise_std, seed=master_seed)
    checkpoint_path = OUTPUT_DIR / 'checkpoint.json'
    results = {}
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, 'r') as f:
                checkpoint_data = json.load(f)
            for key_str, val in checkpoint_data.items():
                p, s = map(float, key_str.split(','))
                results[p, s] = val
            print(f'[Checkpoint] Loaded existing results for {list(results.keys())}')
        except Exception as e:
            print(f'[Checkpoint] Warning: failed to load checkpoint: {e}. Starting fresh.')
            results = {}
    active_noise_probs = list(noise_probs)
    try:
        from tqdm import tqdm
        sweep_iterator = tqdm(s_levels, desc='Sparsity Levels')
    except ImportError:
        sweep_iterator = s_levels
    for idx, s in enumerate(sweep_iterator):
        print(f'\n[Sparsity s = {s:.1f}] Generating SCM data...')
        s_seed = master_seed + idx * 100
        train_out = scm_gen.generate(n_samples=n_samples_train, s=s, seed=s_seed)
        test_out = scm_gen.generate(n_samples=n_samples_test, s=s, seed=s_seed + 50)
        X_train, y_train = (train_out.X, train_out.y)
        X_test, y_test = (test_out.X, test_out.y)
        n_feats_in = X_train.shape[1]
        model_rff = RFFSurrogate(n_rff_features=512, bandwidth='auto', alpha=0.001, seed=s_seed)
        model_rff.fit(X_train, y_train)
        pred_rff = model_rff.predict(X_test)
        mse_rff = float(np.mean((pred_rff - y_test) ** 2))
        for p in active_noise_probs:
            if (p, s) in results:
                print(f'  [Noise p = {p:.2f}] Already processed. Skipping...')
                continue
            print(f'  [Noise p = {p:.2f}] Training Noisy Quantum Kernel Regressor...')
            t_start = time.time()
            model_q = NoisyQuantumKernelRegressor(n_features=n_feats_in, n_qubits=n_feats_in, p_noise=p, alpha=0.001)
            model_q.fit(X_train, y_train)
            pred_q = model_q.predict(X_test)
            mse_q = float(np.mean((pred_q - y_test) ** 2))
            elapsed = time.time() - t_start
            print(f'    Test MSE = {mse_q:.4f} | RFF MSE = {mse_rff:.4f} | Time = {elapsed:.1f}s')
            results[p, s] = {'mse_quantum': mse_q, 'mse_rff': mse_rff, 'elapsed_sec': elapsed, 'actual_sparsity': float(train_out.actual_sparsity)}
            try:
                with open(checkpoint_path, 'w') as f:
                    json_str_keys = {f'{p},{s}': v for (p, s), v in results.items()}
                    json.dump(json_str_keys, f, indent=2)
            except Exception as e:
                print(f'[Checkpoint] Warning: failed to save checkpoint: {e}')
    sweep_results = {}
    for s in s_levels:
        sweep_results[str(s)] = {'mse_rff': results[0.0, s]['mse_rff'], 'mse_quantum_ideal': results[0.0, s]['mse_quantum'], 'mse_quantum_noise_1pct': results[0.01, s]['mse_quantum'], 'mse_quantum_noise_5pct': results[0.05, s]['mse_quantum']}
    meta_results = {'metadata': {'n_features': n_features, 'n_samples_train': n_samples_train, 'n_samples_test': n_samples_test, 'master_seed': master_seed, 'noise_probabilities': noise_probs}, 'sweep': sweep_results}
    json_path = OUTPUT_DIR / 'metrics.json'
    with open(json_path, 'w') as f:
        json.dump(meta_results, f, indent=2)
    print(f'\n[OK] Metrics saved to {json_path}')
    if checkpoint_path.exists():
        try:
            checkpoint_path.unlink()
        except Exception:
            pass
    try:
        import matplotlib.pyplot as plt
        print('Generating plots...')
        fig, ax = plt.subplots(figsize=(8, 6))
        y_rff = [sweep_results[str(s)]['mse_rff'] for s in s_levels]
        y_ideal = [sweep_results[str(s)]['mse_quantum_ideal'] for s in s_levels]
        y_n1 = [sweep_results[str(s)]['mse_quantum_noise_1pct'] for s in s_levels]
        y_n5 = [sweep_results[str(s)]['mse_quantum_noise_5pct'] for s in s_levels]
        ax.plot(s_levels, y_rff, 'k--', label='RFF Surrogate Baseline', linewidth=2)
        ax.plot(s_levels, y_ideal, 'o-', label='Quantum Kernel (Ideal)', color='darkgreen', linewidth=2)
        ax.plot(s_levels, y_n1, 's-', label='Quantum Kernel (1% Depolarizing Noise)', color='orange', linewidth=2)
        ax.plot(s_levels, y_n5, 'x-', label='Quantum Kernel (5% Depolarizing Noise)', color='red', linewidth=2)
        ax.set_xlabel('Sparsity s')
        ax.set_ylabel('Test MSE')
        ax.set_title('Quantum Kernel Noise Robustness vs. Sparsity s')
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend()
        plot_path = OUTPUT_DIR / 'noise_robustness.png'
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f'[OK] Plots saved to {plot_path}')
    except ImportError:
        print('[Warning] matplotlib not installed. Skipping plot generation.')
if __name__ == '__main__':
    main()