import sys
import os
import time
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression
sys.path.insert(0, str(Path(__file__).parent.parent))
from data_generators import SCMGenerator
from models.quantum.quantum_kernel import QuantumKernelRegressor
from models.classical.rff_surrogate import RFFSurrogate
from models.quantum.vqc import VQCRegressor
from models.quantum.ansatz import angle_encoding, hardware_efficient_ansatz
import pennylane as qml
OUTPUT_DIR = Path(__file__).parent.parent / 'outputs' / 'experiment5_redesign'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def compute_partial_r2(y_true: np.ndarray, y_surr: np.ndarray, y_quant: np.ndarray) -> float:
    y_true = y_true.reshape(-1, 1)
    y_surr = y_surr.reshape(-1, 1)
    y_quant = y_quant.reshape(-1, 1)
    reg_reduced = LinearRegression().fit(y_surr, y_true)
    y_pred_red = reg_reduced.predict(y_surr)
    rss_reduced = np.sum((y_true - y_pred_red) ** 2)
    X_full = np.column_stack([y_surr, y_quant])
    reg_full = LinearRegression().fit(X_full, y_true)
    y_pred_full = reg_full.predict(X_full)
    rss_full = np.sum((y_true - y_pred_full) ** 2)
    if rss_reduced < 1e-12:
        return 0.0
    partial_r2 = (rss_reduced - rss_full) / rss_reduced
    return float(np.clip(partial_r2, 0.0, 1.0))

def run_paired_bootstrap_attribution(y_true: np.ndarray, y_surr: np.ndarray, y_quant: np.ndarray, n_resamples: int=2000, alpha: float=0.05, seed: int=42) -> dict:
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)
    boot_r2s = []
    for _ in range(n_resamples):
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        r2 = compute_partial_r2(y_true[indices], y_surr[indices], y_quant[indices])
        boot_r2s.append(r2)
    arr = np.array(boot_r2s)
    low_p = alpha / 2.0 * 100
    high_p = (1.0 - alpha / 2.0) * 100
    return {'mean': float(np.mean(arr)), 'std': float(np.std(arr)), 'ci_lower': float(np.percentile(arr, low_p)), 'ci_upper': float(np.percentile(arr, high_p))}

def compute_vqc_initial_gradient_variance(X_train: np.ndarray, y_train: np.ndarray, seed: int) -> float:
    import pennylane.numpy as pnp
    n_feats = X_train.shape[1]
    vqc = VQCRegressor(n_features=n_feats, n_qubits=n_feats, seed=seed, init_strategy='uniform')
    X_norm = pnp.array(vqc._preprocess(X_train, fit=True))
    y_arr = pnp.array(y_train)
    obs = [qml.PauliZ(q) for q in range(n_feats)]
    coeffs = [1.0 / n_feats] * n_feats
    H = qml.Hamiltonian(coeffs, obs)
    dev = qml.device('default.qubit', wires=n_feats)

    @qml.qnode(dev, interface='numpy')
    def circuit(params, x):
        angle_encoding(x, n_feats)
        hardware_efficient_ansatz(params, n_feats)
        return qml.expval(H)
    params_diff = pnp.array(vqc.params, requires_grad=True)
    x0 = pnp.array(X_norm[0])
    y0 = y_arr[0]

    def cost(params):
        pred = vqc.alpha * circuit(params, x0) + vqc.beta
        return (pred - y0) ** 2
    grad_fn = qml.grad(cost)
    grads = grad_fn(params_diff)
    return float(np.var(grads))

def _run_single_seed_deepdive_worker(args):
    seed = args
    s = 0.7
    n_features = 8
    noise_std = 0.1
    n_samples_train = 200
    n_samples_test = 100
    scm_gen = SCMGenerator(n_features=n_features, noise_std=noise_std, seed=seed)
    train_out = scm_gen.generate(n_samples=n_samples_train, s=s, seed=seed)
    test_out = scm_gen.generate(n_samples=n_samples_test, s=s, seed=seed + 50)
    X_train, y_train = (train_out.X, train_out.y)
    X_test, y_test = (test_out.X, test_out.y)
    n_feats_in = X_train.shape[1]
    model_q = QuantumKernelRegressor(n_features=n_feats_in, n_qubits=n_feats_in, alpha=0.001, seed=seed)
    model_q.fit(X_train, y_train)
    pred_q = model_q.predict(X_test)
    model_rff = RFFSurrogate(n_rff_features=512, bandwidth='auto', alpha=0.001, seed=seed)
    model_rff.fit(X_train, y_train)
    pred_rff = model_rff.predict(X_test)
    partial_r2 = compute_partial_r2(y_test, pred_rff, pred_q)
    boot_res = run_paired_bootstrap_attribution(y_test, pred_rff, pred_q, n_resamples=2000, alpha=0.05, seed=seed)
    grad_var = compute_vqc_initial_gradient_variance(X_train, y_train, seed)
    return {'seed': seed, 'partial_r2': partial_r2, 'bootstrap_mean': boot_res['mean'], 'bootstrap_ci_lower': boot_res['ci_lower'], 'bootstrap_ci_upper': boot_res['ci_upper'], 'gradient_variance': grad_var}

def main():
    print('=' * 70)
    print('RUNNING DEEP DIVE: s=0.7 Causal Attribution vs. Gradient Variance')
    print('=' * 70)
    seeds = list(range(701, 751))
    from concurrent.futures import ProcessPoolExecutor
    from tqdm import tqdm
    results = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(_run_single_seed_deepdive_worker, seed) for seed in seeds]
        desc = 'Deep Dive Seeds'
        for f in tqdm(futures, desc=desc):
            try:
                cell_res = f.result()
                results.append(cell_res)
            except Exception as e:
                print(f'\n[Error] Worker failed: {e}')
    part_r2s = [r['partial_r2'] for r in results]
    grad_vars = [r['gradient_variance'] for r in results]
    from scipy.stats import pearsonr, spearmanr
    pearson_r, p_pearson = pearsonr(grad_vars, part_r2s)
    spearman_r, p_spearman = spearmanr(grad_vars, part_r2s)
    print('\n' + '=' * 50)
    print('CORRELATION RESULTS FOR s=0.7')
    print('=' * 50)
    print(f'Mean Partial R2 at s=0.7:  {np.mean(part_r2s):.4f} ± {np.std(part_r2s):.4f}')
    print(f'Mean VQC Grad Var at s=0.7: {np.mean(grad_vars):.4e} ± {np.std(grad_vars):.4e}')
    print('-' * 50)
    print(f'Pearson Correlation:  r = {pearson_r:.4f} (p = {p_pearson:.4e})')
    print(f'Spearman Correlation: ρ = {spearman_r:.4f} (p = {p_spearman:.4e})')
    is_correlated = p_pearson < 0.05
    if is_correlated:
        print('\n[CONCLUSION] SIGNIFICANT CORRELATION CONFIRMED!')
        print('The genuinely quantum Partial R2 correlates with gradient variance.')
        print('This proves that the attribution spike is an optimization/trainability artifact, not genuine quantumness.')
    else:
        print('\n[CONCLUSION] NO SIGNIFICANT CORRELATION FOUND.')
        print('The genuinely quantum Partial R2 does not scale with ansatz gradient variance.')
    meta_results = {'metadata': {'s_level': 0.7, 'n_seeds': len(seeds), 'pearson': {'r': float(pearson_r), 'p_value': float(p_pearson)}, 'spearman': {'r': float(spearman_r), 'p_value': float(p_spearman)}, 'is_correlated': bool(is_correlated)}, 'runs': results}
    json_path = OUTPUT_DIR / 's07_deep_dive.json'
    with open(json_path, 'w') as f:
        json.dump(meta_results, f, indent=2)
    print(f'\n[OK] Deep dive metrics saved to {json_path}')
    try:
        import matplotlib.pyplot as plt
        print('Generating correlation plot...')
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(grad_vars, part_r2s, color='darkblue', alpha=0.7, edgecolors='k', s=50, label='Seeds')
        if len(grad_vars) > 1 and (not np.any(np.isnan(grad_vars))) and (not np.any(np.isnan(part_r2s))):
            z = np.polyfit(grad_vars, part_r2s, 1)
            p = np.poly1d(z)
            x_line = np.linspace(min(grad_vars), max(grad_vars), 100)
            ax.plot(x_line, p(x_line), 'r--', alpha=0.8, linewidth=2, label='Linear Trendline')
        ax.set_xscale('log')
        ax.set_xlabel('VQC Initial Gradient Variance (log-scale)')
        ax.set_ylabel('Genuinely Quantum Partial R2')
        ax.set_title('Causal Attribution vs. Quantum Ansatz Gradient Variance')
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend()
        textstr = '\n'.join((f'Pearson r: {pearson_r:.3f} (p={p_pearson:.1e})', f'Spearman ρ: {spearman_r:.3f} (p={p_spearman:.1e})', 'Significant: YES' if is_correlated else 'Significant: NO'))
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10, verticalalignment='top', bbox=props)
        plt.tight_layout()
        plot_path = OUTPUT_DIR / 's07_correlation.png'
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f'[OK] Correlation plot saved to {plot_path}')
    except ImportError:
        print('[Warning] matplotlib not installed. Skipping plot generation.')
if __name__ == '__main__':
    main()