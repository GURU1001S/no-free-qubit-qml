import sys
import os
import time
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from pennylane import numpy as pnp
import pennylane as qml
import networkx as nx
sys.path.insert(0, str(Path(__file__).parent.parent))
from data_generators import SCMGenerator
from models.quantum.ansatz import angle_encoding, hardware_efficient_ansatz, init_hea_params
OUTPUT_DIR = Path(__file__).parent.parent / 'outputs' / 'barren_plateau_fine'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def flatten_gradient(g) -> np.ndarray:
    if isinstance(g, (list, tuple)):
        flat_list = []
        for item in g:
            flat_list.extend(flatten_gradient(item).tolist())
        return np.array(flat_list)
    elif isinstance(g, (np.ndarray, pnp.ndarray)):
        try:
            return np.array(g).flatten()
        except ValueError:
            flat_list = []
            for item in g:
                flat_list.extend(flatten_gradient(item).tolist())
            return np.array(flat_list)
    else:
        return np.array([float(g)])

def _eval_edges_cell_worker(args):
    n_qubits, n_edges, n_seeds, master_seed = args
    t0 = time.time()
    n_features = n_qubits + 1
    max_edges = n_features * (n_features - 1) // 2
    s = n_edges / max_edges
    dev = qml.device('default.qubit', wires=n_qubits)

    @qml.qnode(dev, interface='autograd', diff_method='backprop')
    def circuit(params, x):
        angle_encoding(x, n_qubits)
        hardware_efficient_ansatz(params, n_qubits)
        return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

    def loss_fn(params, X_batch, y_batch):
        total_loss = 0.0
        for x, y in zip(X_batch, y_batch):
            expvals = pnp.array(circuit(params, x))
            pred = pnp.mean(expvals)
            total_loss += (pred - y) ** 2
        return total_loss / len(X_batch)
    grad_loss = qml.grad(loss_fn)
    scm_gen = SCMGenerator(n_features=n_features, noise_std=0.1, seed=master_seed)
    data_out = scm_gen.generate(n_samples=20, s=s, seed=master_seed)
    X = data_out.X
    X_max = np.abs(X).max(axis=0, keepdims=True) + 1e-08
    X_norm = np.clip(X / X_max, -1.0, 1.0)
    X_batch = pnp.array(X_norm)
    y_batch = pnp.array(data_out.y)
    seed_grad_sq_means = []
    all_gradients = []
    for idx in range(n_seeds):
        s_seed = master_seed + idx * 10
        params = pnp.array(init_hea_params(n_qubits, seed=s_seed, strategy='uniform'), requires_grad=True)
        g = grad_loss(params, X_batch, y_batch)
        g_flat = flatten_gradient(g)
        mean_sq = float(np.mean(g_flat ** 2))
        seed_grad_sq_means.append(mean_sq)
        all_gradients.append(g_flat)
    all_gradients = np.array(all_gradients)
    vars_per_coord = np.var(all_gradients, axis=0)
    mean_coordinate_var = float(np.mean(vars_per_coord))
    elapsed = time.time() - t0
    return (n_qubits, n_edges, seed_grad_sq_means, mean_coordinate_var, elapsed)

def main():
    print('=' * 80)
    print('RUNNING PREDICTIVE VALIDATION OF ISOLATED CAUSAL RESONANCE')
    print('=' * 80)
    master_seed = 301
    n_seeds = 100
    jobs = []
    for e in range(6, 15):
        jobs.append((5, e, n_seeds, master_seed))
    for e in range(13, 23):
        jobs.append((8, e, n_seeds, master_seed))
    print(f'Total cells to evaluate: {len(jobs)}')
    from concurrent.futures import ProcessPoolExecutor
    from tqdm import tqdm
    results = {5: {}, 8: {}}
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(_eval_edges_cell_worker, job) for job in jobs]
        desc = 'Predictive Sweep'
        for f in tqdm(futures, desc=desc):
            try:
                n_q, n_edges, seed_means, coord_var, elapsed = f.result()
                results[n_q][int(n_edges)] = {'seed_grad_sq_means': seed_means, 'mean_coordinate_var': coord_var, 'elapsed_sec': elapsed}
            except Exception as e:
                print(f'\n[Error] Worker failed: {e}')
    print('\n' + '=' * 60)
    print('OUT-OF-SAMPLE PREDICTIVE VERDICT')
    print('=' * 60)
    verdict_data = {}
    for n_q in [5, 8]:
        n_features = n_q + 1
        max_edges = n_features * (n_features - 1) // 2
        print(f'\nQubits: {n_q} | Features: {n_features}')
        print('-' * 50)
        print('Edges | Predicted Spike? | Measured Var (Log10) | Status')
        print('-' * 50)
        q_res = results[n_q]
        edges_sorted = sorted(list(q_res.keys()))
        predictions = {5: [12], 8: [15, 20]}
        measured_vars = []
        for e in edges_sorted:
            val = q_res[e]['mean_coordinate_var']
            log_val = np.log10(val + 1e-36)
            measured_vars.append(log_val)
            is_predicted = e in predictions[n_q]
            pred_str = 'YES' if is_predicted else 'no'
            print(f'  {e:2d}  |       {pred_str}       |       {log_val:.4f}       |  ')
        for pred in predictions[n_q]:
            val_pred = q_res[pred]['mean_coordinate_var']
            neighbors = [pred - 1, pred + 1]
            neighbor_vals = [q_res[nb]['mean_coordinate_var'] for nb in neighbors if nb in q_res]
            mean_neighbor = np.mean(neighbor_vals) if neighbor_vals else val_pred
            ratio = val_pred / (mean_neighbor + 1e-36)
            is_peak = ratio > 1.25
            print(f'\n  Checking prediction E={pred}:')
            print(f'    Target Var: {val_pred:.4e} | Mean Neighbor Var: {mean_neighbor:.4e}')
            print(f'    Ratio: {ratio:.2f}x')
            print(f'    Does E={pred} form a distinct peak? : {is_peak}')
            verdict_data[f'n{n_q}_edges{pred}_peak'] = bool(is_peak)
    meta_results = {'metadata': {'master_seed': master_seed, 'n_seeds': n_seeds, 'verdict': verdict_data}, 'results': {str(k): {str(ek): ev for ek, ev in evs.items()} for k, evs in results.items()}}
    json_path = OUTPUT_DIR / 'predictive_metrics.json'
    with open(json_path, 'w') as f:
        json.dump(meta_results, f, indent=2)
    print(f'\n[OK] Predictive metrics saved to {json_path}')
    try:
        import matplotlib.pyplot as plt
        print('Generating validation plots...')
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        res_5 = results[5]
        sorted_e5 = sorted(list(res_5.keys()))
        vars_5 = [np.log10(res_5[e]['mean_coordinate_var'] + 1e-36) for e in sorted_e5]
        ax1.plot(sorted_e5, vars_5, 'o-', color='purple', label='Measured Var')
        ax1.axvline(x=12, color='red', linestyle='--', label='Predicted Peak (Edges=12)')
        ax1.set_xlabel('Causal Edges (n_qubits=5)')
        ax1.set_ylabel('Log10(Mean Gradient Variance)')
        ax1.set_title('Width n = 5 Qubits Validation')
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.legend()
        res_8 = results[8]
        sorted_e8 = sorted(list(res_8.keys()))
        vars_8 = [np.log10(res_8[e]['mean_coordinate_var'] + 1e-36) for e in sorted_e8]
        ax2.plot(sorted_e8, vars_8, 'o-', color='teal', label='Measured Var')
        ax2.axvline(x=15, color='red', linestyle='--', label='Predicted Peak (Edges=15)')
        ax2.axvline(x=20, color='orange', linestyle='--', label='Predicted Peak (Edges=20)')
        ax2.set_xlabel('Causal Edges (n_qubits=8)')
        ax2.set_ylabel('Log10(Mean Gradient Variance)')
        ax2.set_title('Width n = 8 Qubits Validation')
        ax2.grid(True, linestyle='--', alpha=0.6)
        ax2.legend()
        plt.tight_layout()
        plot_path = OUTPUT_DIR / 'predictive_validation.png'
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f'[OK] Validation plot saved to {plot_path}')
    except ImportError:
        print('[Warning] matplotlib not installed. Skipping plot generation.')
if __name__ == '__main__':
    main()