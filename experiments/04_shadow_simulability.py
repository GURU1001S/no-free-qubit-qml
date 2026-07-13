import sys
import os
import time
import json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
from data_generators import SCMGenerator
from models.quantum.quantum_kernel import QuantumKernelRegressor
from models.classical.classical_shadow import ClassicalShadowKernel
OUTPUT_DIR = Path(__file__).parent.parent / 'outputs' / 'experiment_4'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_paired_bootstrap(y_true: np.ndarray, y_quantum: np.ndarray, y_shadow: np.ndarray, n_resamples: int=1000, alpha: float=0.01, seed: int=42) -> dict:
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)
    boot_mses = {'quantum': [], 'shadow': [], 'gap': []}
    use_tqdm = True
    try:
        from tqdm import tqdm
        iterator = tqdm(range(n_resamples), desc='Bootstrapping', leave=False)
    except ImportError:
        use_tqdm = False
        iterator = range(n_resamples)
    for _ in iterator:
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        yt_boot = y_true[indices]
        mse_q = float(np.mean((y_quantum[indices] - yt_boot) ** 2))
        mse_s = float(np.mean((y_shadow[indices] - yt_boot) ** 2))
        boot_mses['quantum'].append(mse_q)
        boot_mses['shadow'].append(mse_s)
        boot_mses['gap'].append(mse_s - mse_q)
    low_p = alpha / 2.0 * 100
    high_p = (1.0 - alpha / 2.0) * 100
    ci_results = {}
    for key, values in boot_mses.items():
        arr = np.array(values)
        ci_results[key] = {'mean': float(np.mean(arr)), 'std': float(np.std(arr)), 'ci_lower': float(np.percentile(arr, low_p)), 'ci_upper': float(np.percentile(arr, high_p))}
    return ci_results

def main():
    print('=' * 70)
    print('Running Experiment 4: Classical Shadow Simulability Probe')
    print('=' * 70)
    n_features = 8
    noise_std = 0.1
    n_samples_train = 150
    n_samples_test = 100
    s_levels = [0.1, 0.3, 0.5, 0.7, 0.9]
    n_snapshots = 100
    master_seed = 401
    scm_gen = SCMGenerator(n_features=n_features, noise_std=noise_std, seed=master_seed)
    checkpoint_path = OUTPUT_DIR / 'checkpoint.json'
    results = {}
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, 'r') as f:
                checkpoint_data = json.load(f)
            results = {float(k): v for k, v in checkpoint_data.items()}
            print(f'[Checkpoint] Loaded existing results for s = {list(results.keys())}')
        except Exception as e:
            print(f'[Checkpoint] Warning: failed to load checkpoint: {e}. Starting fresh.')
            results = {}
    try:
        from tqdm import tqdm
        s_iterator = tqdm(s_levels, desc='Sparsity Sweep')
    except ImportError:
        s_iterator = s_levels
    for idx, s in enumerate(s_iterator):
        if s in results:
            print(f'\n[Sparsity s = {s:.1f}] Already processed. Skipping...')
            continue
        print(f'\n[Sparsity s = {s:.1f}] Generating SCM data...')
        s_seed = master_seed + idx * 100
        train_out = scm_gen.generate(n_samples=n_samples_train, s=s, seed=s_seed)
        test_out = scm_gen.generate(n_samples=n_samples_test, s=s, seed=s_seed + 50)
        X_train, y_train = (train_out.X, train_out.y)
        X_test, y_test = (test_out.X, test_out.y)
        n_feats_in = X_train.shape[1]
        print(f'  Training exact Quantum Kernel & Classical Shadow Kernel...')
        print('    Training Exact Quantum Kernel...')
        model_q = QuantumKernelRegressor(n_features=n_feats_in, n_qubits=n_feats_in, alpha=0.001, seed=s_seed)
        model_q.fit(X_train, y_train)
        pred_q = model_q.predict(X_test)
        print(f'    Training Classical Shadow Kernel (T={n_snapshots})...')
        model_sh = ClassicalShadowKernel(n_features=n_feats_in, n_qubits=n_feats_in, n_snapshots=n_snapshots, alpha=0.001, compute_exact=True, seed=s_seed)
        model_sh.fit(X_train, y_train)
        pred_sh = model_sh.predict(X_test)
        mse_q = float(np.mean((pred_q - y_test) ** 2))
        mse_sh = float(np.mean((pred_sh - y_test) ** 2))
        exact_corr = float(model_sh.log.exact_kernel_corr)
        mean_abs_err = float(model_sh.log.mean_abs_error)
        print(f'    Reconstruction Pearson r = {exact_corr:.4f} | MAE = {mean_abs_err:.4e}')
        print(f'    Test MSEs: Exact Quantum = {mse_q:.4f} | Shadow Estimated = {mse_sh:.4f}')
        print('    Running bootstrap analysis on test MSE gap...')
        ci_res = run_paired_bootstrap(y_test, pred_q, pred_sh, n_resamples=1000, alpha=0.01, seed=s_seed)
        results[s] = {'reconstruction_correlation': exact_corr, 'reconstruction_mae': mean_abs_err, 'mse': {'quantum': mse_q, 'shadow': mse_sh}, 'bootstrap': ci_res, 'actual_sparsity': float(train_out.actual_sparsity), 'n_edges': int(train_out.n_edges), 'max_edges': int(train_out.max_edges)}
        try:
            with open(checkpoint_path, 'w') as f:
                json.dump({str(k): v for k, v in results.items()}, f, indent=2)
        except Exception as e:
            print(f'[Checkpoint] Warning: failed to save checkpoint: {e}')
    print('\n' + '=' * 50)
    print('HYPOTHESIS TESTING SUMMARY (SIMULABILITY PROBE)')
    print('=' * 50)
    dequantization_boundary_shifted = False
    for s in s_levels:
        gap_ci = results[s]['bootstrap']['gap']
        exact_corr = results[s]['reconstruction_correlation']
        if gap_ci['ci_lower'] > 0:
            dequantization_boundary_shifted = True
            print(f'  s={s:.1f}: Shadow surrogate fails to simulate! Gap CI: [{gap_ci['ci_lower']:.4f}, {gap_ci['ci_upper']:.4f}] | Recon r = {exact_corr:.4f}')
        else:
            print(f'  s={s:.1f}: Shadow surrogate successfully simulates (no significant gap). Gap CI: [{gap_ci['ci_lower']:.4f}, {gap_ci['ci_upper']:.4f}] | Recon r = {exact_corr:.4f}')
    print(f'\nDequantization Boundary Shift: {('DETECTED (Shadow failed to simulate in structured regimes)' if dequantization_boundary_shifted else 'NOT DETECTED (Shadow simulate uniformly well)')}')
    meta_results = {'metadata': {'n_features': n_features, 'n_samples_train': n_samples_train, 'n_samples_test': n_samples_test, 'n_snapshots': n_snapshots, 'master_seed': master_seed, 'dequantization_boundary_shifted': bool(dequantization_boundary_shifted)}, 'sweep': {str(s): v for s, v in results.items()}}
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
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        ax1.plot(s_levels, [results[s]['reconstruction_correlation'] for s in s_levels], 'o-', label='Pearson r (K_shadow, K_exact)', color='darkgreen', linewidth=2)
        ax1.set_xlabel('Sparsity s')
        ax1.set_ylabel('Pearson Correlation r')
        ax1.set_title('Shadow Reconstruction Correlation vs. Sparsity s')
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.legend()
        gaps_mean = np.array([results[s]['bootstrap']['gap']['mean'] for s in s_levels])
        gaps_lower = np.array([results[s]['bootstrap']['gap']['ci_lower'] for s in s_levels])
        gaps_upper = np.array([results[s]['bootstrap']['gap']['ci_upper'] for s in s_levels])
        yerr = [gaps_mean - gaps_lower, gaps_upper - gaps_mean]
        ax2.errorbar(s_levels, gaps_mean, yerr=yerr, fmt='o-', capsize=5, color='darkred', label='ΔMSE (Shadow - Exact)')
        ax2.axhline(0, color='black', linestyle='--', alpha=0.7)
        ax2.set_xlabel('Sparsity s')
        ax2.set_ylabel('ΔMSE (Positive = Exact Outperforms Shadow)')
        ax2.set_title('Surrogate Simulation Gap (99% Bootstrap CI)')
        ax2.grid(True, linestyle='--', alpha=0.6)
        ax2.legend()
        plt.tight_layout()
        plot_path = OUTPUT_DIR / 'simulability_probe.png'
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f'[OK] Plots saved to {plot_path}')
    except ImportError:
        print('[Warning] matplotlib not installed. Skipping plot generation.')
if __name__ == '__main__':
    main()