import sys
import os
import time
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from pennylane import numpy as pnp
import pennylane as qml
sys.path.insert(0, str(Path(__file__).parent.parent))
from data_generators import SCMGenerator
from models.quantum.ansatz import angle_encoding, hardware_efficient_ansatz, init_hea_params, make_device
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

def _eval_sparsity_cell_worker(args):
    n_qubits, s, n_seeds, master_seed = args
    t0 = time.time()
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
    scm_gen = SCMGenerator(n_features=n_qubits + 1, noise_std=0.1, seed=master_seed)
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
    return (n_qubits, s, seed_grad_sq_means, mean_coordinate_var, elapsed)

def main():
    print('=' * 70)
    print('Running Experiment 2: Barren Plateau Fine-Grid Sweep')
    print('=' * 70)
    s_levels = np.linspace(0.05, 0.95, 12).tolist()
    qubit_configs = [4, 6, 7]
    master_seed = 301
    jobs = []
    for n_q in qubit_configs:
        n_seeds = 100 if n_q == 7 else 50
        for s in s_levels:
            jobs.append((n_q, s, n_seeds, master_seed))
    print(f'Total cells to evaluate: {len(jobs)}')
    from concurrent.futures import ProcessPoolExecutor
    from tqdm import tqdm
    results_dict = {n_q: {} for n_q in qubit_configs}
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(_eval_sparsity_cell_worker, job) for job in jobs]
        desc = 'Variance Sweep'
        for f in tqdm(futures, desc=desc):
            try:
                n_q, s, seed_means, coord_var, elapsed = f.result()
                results_dict[n_q][str(s)] = {'seed_grad_sq_means': seed_means, 'mean_coordinate_var': coord_var, 'elapsed_sec': elapsed}
            except Exception as e:
                print(f'\n[Error] Worker failed: {e}')
    print('\n' + '=' * 50)
    print('STATISTICAL CORRELATION AND PERMUTATION TEST (n_qubits = 7)')
    print('=' * 50)
    n7_results = results_dict[7]
    s_sorted = sorted([float(s) for s in n7_results.keys()])
    log_vars = [np.log10(n7_results[str(s)]['mean_coordinate_var']) for s in s_sorted]
    r_obs, p_val_asymp = spearmanr(s_sorted, log_vars)
    print(f'Observed Spearman r: {r_obs:.4f} (Asymptotic p-value: {p_val_asymp:.6f})')
    rng = np.random.default_rng(master_seed)
    shuffled_corrs = []
    for _ in range(10000):
        shuffled_s = rng.permutation(s_sorted)
        r_shuf, _ = spearmanr(shuffled_s, log_vars)
        shuffled_corrs.append(r_shuf)
    p_perm = float(np.mean(np.abs(shuffled_corrs) >= np.abs(r_obs)))
    print(f'Permutation test p-value (10,000 shuffles): {p_perm:.6f}')
    bootstrap_results = {}
    for s in s_sorted:
        seed_means = np.array(n7_results[str(s)]['seed_grad_sq_means'])
        boot_means = []
        for _ in range(1000):
            sample = rng.choice(seed_means, size=len(seed_means), replace=True)
            boot_means.append(np.log10(np.mean(sample) + 1e-36))
        bootstrap_results[str(s)] = {'mean': float(np.mean(boot_means)), 'std': float(np.std(boot_means)), 'ci_lower': float(np.percentile(boot_means, 2.5)), 'ci_upper': float(np.percentile(boot_means, 97.5))}
    meta_results = {'metadata': {'master_seed': master_seed, 'spearman_r': float(r_obs), 'spearman_p_asymptotic': float(p_val_asymp), 'spearman_p_permutation': p_perm, 'qubit_configs': qubit_configs}, 'sweeps': results_dict, 'bootstrap': bootstrap_results}
    json_path = OUTPUT_DIR / 'metrics.json'
    with open(json_path, 'w') as f:
        json.dump(meta_results, f, indent=2)
    print(f'\n[OK] Barren Plateau Fine sweep metrics saved to {json_path}')
    try:
        import matplotlib.pyplot as plt
        print('Generating plots...')
        fig1, ax1 = plt.subplots(figsize=(8, 6))
        for n_q in qubit_configs:
            q_res = results_dict[n_q]
            s_q = sorted([float(s) for s in q_res.keys()])
            y_q = [np.log10(q_res[str(s)]['mean_coordinate_var'] + 1e-36) for s in s_q]
            ax1.plot(s_q, y_q, 'o-', label=f'n_qubits = {n_q}')
        ax1.set_xlabel('Sparsity s')
        ax1.set_ylabel('Log10(Mean Gradient Variance)')
        ax1.set_title('VQC Gradient Variance vs. Sparsity across Qubit Counts')
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.legend()
        plt.tight_layout()
        plot1_path = OUTPUT_DIR / 'variance_scaling.png'
        plt.savefig(plot1_path, dpi=300)
        plt.close()
        print(f'[OK] Variance scaling plot saved to {plot1_path}')
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        violin_data = []
        violin_labels = []
        for s in s_sorted:
            seed_means = np.array(n7_results[str(s)]['seed_grad_sq_means'])
            log_seed_means = np.log10(seed_means + 1e-36)
            violin_data.append(log_seed_means)
            violin_labels.append(f'{s:.2f}')
        parts = ax2.violinplot(violin_data, showmeans=True, showmedians=True)
        for pc in parts['bodies']:
            pc.set_facecolor('#008080')
            pc.set_edgecolor('black')
            pc.set_alpha(0.6)
        for idx, y_vals in enumerate(violin_data):
            x_vals = np.random.normal(idx + 1, 0.04, size=len(y_vals))
            ax2.scatter(x_vals, y_vals, color='red', alpha=0.3, s=5)
        ax2.set_xticks(np.arange(1, len(violin_labels) + 1))
        ax2.set_xticklabels(violin_labels)
        ax2.set_xlabel('Sparsity s')
        ax2.set_ylabel('Log10(Mean Square Gradient)')
        ax2.set_title('Raw Gradient Distribution across Seeds (n_qubits = 7)')
        ax2.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plot2_path = OUTPUT_DIR / 'violin_plots.png'
        plt.savefig(plot2_path, dpi=300)
        plt.close()
        print(f'[OK] Distribution violin plot saved to {plot2_path}')
    except ImportError:
        print('[Warning] matplotlib not installed. Skipping plot generation.')
if __name__ == '__main__':
    main()