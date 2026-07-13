import sys
import os
import time
import json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
from data_generators import SCMGenerator
from models.quantum.quantum_kernel import QuantumKernelRegressor
from models.classical.rff_surrogate import RFFSurrogate
OUTPUT_DIR = Path(__file__).parent.parent / 'outputs' / 'experiment8_redesign'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_paired_bootstrap_gap(y_true: np.ndarray, y_surr: np.ndarray, y_quant: np.ndarray, n_resamples: int=1000, alpha: float=0.05, seed: int=42) -> dict:
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)
    boot_gaps = []
    for _ in range(n_resamples):
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        yt_boot = y_true[indices]
        mse_q = float(np.mean((y_quant[indices] - yt_boot) ** 2))
        mse_s = float(np.mean((y_surr[indices] - yt_boot) ** 2))
        boot_gaps.append(mse_s - mse_q)
    arr = np.array(boot_gaps)
    low_p = alpha / 2.0 * 100
    high_p = (1.0 - alpha / 2.0) * 100
    return {'mean': float(np.mean(arr)), 'std': float(np.std(arr)), 'ci_lower': float(np.percentile(arr, low_p)), 'ci_upper': float(np.percentile(arr, high_p))}

def _run_single_complexity_cell_worker(args):
    s, N, seed, D, gamma = args
    t0 = time.time()
    n_features = 8
    noise_std = 0.1
    n_samples_test = 200
    scm_gen = SCMGenerator(n_features=n_features, noise_std=noise_std, seed=seed)
    train_out = scm_gen.generate(n_samples=N, s=s, seed=seed)
    test_out = scm_gen.generate(n_samples=n_samples_test, s=s, seed=seed + 50)
    X_train, y_train = (train_out.X, train_out.y)
    X_test, y_test = (test_out.X, test_out.y)
    n_feats_in = X_train.shape[1]
    model_q = QuantumKernelRegressor(n_features=n_feats_in, n_qubits=n_feats_in, alpha=0.001, seed=seed)
    model_q.fit(X_train, y_train)
    pred_q = model_q.predict(X_test)
    mse_q = float(np.mean((pred_q - y_test) ** 2))
    model_rff = RFFSurrogate(n_rff_features=D, bandwidth=gamma, alpha=0.001, seed=seed)
    model_rff.fit(X_train, y_train)
    pred_rff = model_rff.predict(X_test)
    mse_rff = float(np.mean((pred_rff - y_test) ** 2))
    gap_res = run_paired_bootstrap_gap(y_test, pred_rff, pred_q, n_resamples=1000, alpha=0.05, seed=seed)
    elapsed = time.time() - t0
    return (s, N, {'mse_quantum': mse_q, 'mse_rff': mse_rff, 'gap': mse_rff - mse_q, 'bootstrap': gap_res, 'elapsed_sec': elapsed})

def main():
    print('=' * 70)
    print('RUNNING EXPERIMENT REDESIGN: Sample Complexity Sweep')
    print('=' * 70)
    D_opt = 100
    gamma_opt = 0.5
    s_levels = [0.1, 0.3, 0.5, 0.7, 0.9]
    n_samples_sweep = [50, 100, 200, 300, 400, 600, 800, 1000]
    master_seed = 801
    jobs = []
    for s_idx, s in enumerate(s_levels):
        for n_idx, N in enumerate(n_samples_sweep):
            seed = master_seed + s_idx * 100 + n_idx * 10
            jobs.append((s, N, seed, D_opt, gamma_opt))
    print(f'Total cells to evaluate: {len(jobs)}')
    from concurrent.futures import ProcessPoolExecutor
    from tqdm import tqdm
    results = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(_run_single_complexity_cell_worker, job) for job in jobs]
        desc = 'Complexity Sweep'
        for f in tqdm(futures, desc=desc):
            try:
                s, N, cell_res = f.result()
                results.append({'sparsity': s, 'N': N, **cell_res})
            except Exception as e:
                print(f'\n[Error] Worker failed: {e}')
    meta_results = {'metadata': {'s_levels': s_levels, 'n_samples_sweep': n_samples_sweep, 'best_rff_features': D_opt, 'best_rff_bandwidth': gamma_opt, 'master_seed': master_seed}, 'runs': results}
    json_path = OUTPUT_DIR / 'metrics.json'
    with open(json_path, 'w') as f:
        json.dump(meta_results, f, indent=2)
    print(f'\n[OK] Sample complexity sweep metrics saved to {json_path}')
    try:
        import matplotlib.pyplot as plt
        print('Generating plots...')
        fig, ax = plt.subplots(figsize=(10, 7))
        colors = {0.1: 'blue', 0.3: 'cyan', 0.5: 'green', 0.7: 'orange', 0.9: 'red'}
        for s in s_levels:
            sub_res = sorted([r for r in results if r['sparsity'] == s], key=lambda x: x['N'])
            x_vals = [r['N'] for r in sub_res]
            gap_means = np.array([r['gap'] for r in sub_res])
            gap_lower = np.array([r['bootstrap']['ci_lower'] for r in sub_res])
            gap_upper = np.array([r['bootstrap']['ci_upper'] for r in sub_res])
            ax.plot(x_vals, gap_means, 'o-', color=colors[s], label=f'Sparsity s = {s}', linewidth=2)
            ax.fill_between(x_vals, gap_lower, gap_upper, color=colors[s], alpha=0.15)
        ax.axhline(0, color='black', linestyle='--', alpha=0.7)
        ax.set_xlabel('Training Set Size N')
        ax.set_ylabel('Advantage Gap (MSE_RFF - MSE_Quantum)')
        ax.set_title('Quantum Advantage Gap Scaling with N (95% CI)')
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend()
        plt.tight_layout()
        plot_path = OUTPUT_DIR / 'sample_complexity_extended.png'
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f'[OK] Plots saved to {plot_path}')
    except ImportError:
        print('[Warning] matplotlib not installed. Skipping plot generation.')
if __name__ == '__main__':
    main()