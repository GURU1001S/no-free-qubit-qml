import sys
import os
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent.parent))

def _run_single_cell_worker(args):
    structure_type, s, seed, D, gamma = args
    t_start = time.time()
    from data_generators import SCMGenerator, DenseGenerator
    from models.quantum.quantum_kernel import QuantumKernelRegressor
    from models.classical.rff_surrogate import RFFSurrogate
    from sklearn.neural_network import MLPRegressor
    from sklearn.ensemble import GradientBoostingRegressor
    n_features = 8
    noise_std = 0.1
    n_samples_train = 200
    n_samples_test = 100
    scm_gen = SCMGenerator(n_features=n_features, noise_std=noise_std, seed=seed)
    dense_gen = DenseGenerator(n_features=n_features, mode='copula', correlation_strength=0.6, seed=seed)
    if structure_type == 'SCM':
        train_out = scm_gen.generate(n_samples=n_samples_train, s=s, seed=seed)
        test_out = scm_gen.generate(n_samples=n_samples_test, s=s, seed=seed + 50)
    else:
        train_scm = scm_gen.generate(n_samples=n_samples_train, s=s, seed=seed)
        test_scm = scm_gen.generate(n_samples=n_samples_test, s=s, seed=seed + 50)
        train_std = train_scm.to_array().std(axis=0)
        test_std = test_scm.to_array().std(axis=0)
        train_out = dense_gen.generate_matched(n_samples=n_samples_train, s=s, target_marginal_std=train_std, seed=seed)
        test_out = dense_gen.generate_matched(n_samples=n_samples_test, s=s, target_marginal_std=test_std, seed=seed + 50)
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
    model_mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed, early_stopping=True)
    model_mlp.fit(X_train, y_train)
    pred_mlp = model_mlp.predict(X_test)
    mse_mlp = float(np.mean((pred_mlp - y_test) ** 2))
    model_gbt = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=seed)
    model_gbt.fit(X_train, y_train)
    pred_gbt = model_gbt.predict(X_test)
    mse_gbt = float(np.mean((pred_gbt - y_test) ** 2))
    elapsed = time.time() - t_start
    return (structure_type, s, seed, mse_q, mse_rff, mse_mlp, mse_gbt, elapsed)

def main():
    print('=' * 70)
    print('Running Experiment 1: Core Factorial Ablation Sweep')
    print('=' * 70)
    OUTPUT_DIR = Path(__file__).parent.parent / 'outputs' / 'core_ablation'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rff_sens_path = OUTPUT_DIR / 'rff_sensitivity.json'
    D_opt = 500
    gamma_opt = 1.0
    if rff_sens_path.exists():
        try:
            with open(rff_sens_path, 'r') as f:
                sens_data = json.load(f)
            meta = sens_data.get('metadata', {})
            D_opt = int(meta.get('best_features', 500))
            gamma_opt = float(meta.get('best_bandwidth', 1.0))
            print(f'[RFF Config] Loaded optimal fixed parameters: D={D_opt} | γ={gamma_opt}')
        except Exception as e:
            print(f'[RFF Config] Warning: failed to parse sensitivity file: {e}. Using defaults (D=500, γ=1.0).')
    else:
        print('[RFF Config] Sensitivity results not found. Run rff_sensitivity_check.py first. Using defaults (D=500, γ=1.0).')
    s_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    structure_types = ['SCM', 'Dense']
    seeds = list(range(1, 31))
    checkpoint_path = OUTPUT_DIR / 'checkpoint.json'
    results = []
    processed_cells = set()
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, 'r') as f:
                checkpoint_data = json.load(f)
            for row in checkpoint_data:
                results.append(row)
                processed_cells.add((row['structure_type'], row['sparsity'], row['seed']))
            print(f'[Checkpoint] Loaded {len(results)} completed runs.')
        except Exception as e:
            print(f'[Checkpoint] Warning: failed to load checkpoint: {e}. Starting fresh.')
            results = []
    jobs = []
    for struct in structure_types:
        for s in s_levels:
            for seed in seeds:
                if (struct, s, seed) not in processed_cells:
                    jobs.append((struct, s, seed, D_opt, gamma_opt))
    total_runs = len(processed_cells) + len(jobs)
    print(f'Total experiment matrix size: {total_runs} (Completed: {len(processed_cells)} | Pending: {len(jobs)})')
    if len(jobs) > 0:
        from concurrent.futures import ProcessPoolExecutor
        from tqdm import tqdm
        with ProcessPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(_run_single_cell_worker, job) for job in jobs]
            desc = 'Factorial Sweep Runs'
            for f in tqdm(futures, desc=desc):
                try:
                    struct, s, seed, mse_q, mse_rff, mse_mlp, mse_gbt, elapsed = f.result()
                    row = {'structure_type': struct, 'sparsity': s, 'seed': seed, 'mse_quantum': mse_q, 'mse_rff': mse_rff, 'mse_mlp': mse_mlp, 'mse_gbt': mse_gbt, 'gap': mse_rff - mse_q, 'elapsed_sec': elapsed}
                    results.append(row)
                    try:
                        with open(checkpoint_path, 'w') as checkpoint_file:
                            json.dump(results, checkpoint_file, indent=2)
                    except Exception:
                        pass
                except Exception as e:
                    print(f'\n[Error] Worker execution failed: {e}')
    df = pd.DataFrame(results)
    print('\n' + '=' * 50)
    print('STATISTICAL TWO-WAY ANOVA ANALYSIS')
    print('=' * 50)
    anova_summary = {}
    try:
        import statsmodels.api as sm
        from statsmodels.formula.api import ols
        model = ols('gap ~ C(structure_type) * C(sparsity)', data=df).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)
        print(anova_table)
        anova_summary = {'p_structure': float(anova_table.loc['C(structure_type)', 'PR(>F)']), 'p_sparsity': float(anova_table.loc['C(sparsity)', 'PR(>F)']), 'p_interaction': float(anova_table.loc['C(structure_type):C(sparsity)', 'PR(>F)'])}
    except Exception as e:
        print(f'[Warning] Failed to run statsmodels ANOVA: {e}. Running manual F-test or logging statistics.')
        anova_summary = {'error': str(e)}
    scm_sparse_df = df[(df['structure_type'] == 'SCM') & (df['sparsity'] <= 0.3)]
    ideal_vs_noisy_t = float(np.mean(scm_sparse_df['gap']) / (np.std(scm_sparse_df['gap']) / np.sqrt(len(scm_sparse_df)) + 1e-08))
    h1_rejected = ideal_vs_noisy_t < 2.58
    interaction_significant = anova_summary.get('p_interaction', 1.0) < 0.05
    h2_rejected = not interaction_significant
    print('-' * 50)
    print(f'H1 (Advantage exists in structured SCM): {('SUPPORTED' if not h1_rejected else 'REJECTED')}')
    print(f'H2 (Sparsity Interaction Significant): {('SUPPORTED' if interaction_significant else 'REJECTED')}')
    meta_results = {'metadata': {'n_samples_train': 200, 'n_samples_test': 100, 'best_rff_features': D_opt, 'best_rff_bandwidth': gamma_opt, 'h1_rejected': bool(h1_rejected), 'h2_rejected': bool(h2_rejected), 'anova': anova_summary}, 'runs': results}
    json_path = OUTPUT_DIR / 'metrics.json'
    with open(json_path, 'w') as f:
        json.dump(meta_results, f, indent=2)
    print(f'\n[OK] Core Ablation metrics saved to {json_path}')
    if checkpoint_path.exists():
        try:
            checkpoint_path.unlink()
        except Exception:
            pass
    try:
        import matplotlib.pyplot as plt
        print('Generating plots...')
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        for name, struct in [('Causal-Sparse SCM', 'SCM'), ('Dense Matched Null', 'Dense')]:
            sub_df = df[df['structure_type'] == struct]
            grouped = sub_df.groupby('sparsity')
            s_vals = list(grouped.groups.keys())
            q_mean = grouped['mse_quantum'].mean()
            q_se = grouped['mse_quantum'].sem() * 1.96
            rff_mean = grouped['mse_rff'].mean()
            rff_se = grouped['mse_rff'].sem() * 1.96
            style = '-' if struct == 'SCM' else '--'
            marker_q = 'o' if struct == 'SCM' else 'x'
            marker_r = 's' if struct == 'SCM' else 'v'
            ax1.errorbar(s_vals, q_mean, yerr=q_se, fmt=marker_q + style, capsize=3, label=f'Quantum ({name})')
            ax1.errorbar(s_vals, rff_mean, yerr=rff_se, fmt=marker_r + style, capsize=3, label=f'RFF ({name})')
        ax1.set_xlabel('Sparsity s')
        ax1.set_ylabel('Test MSE')
        ax1.set_title('Model Accuracy Comparison (95% CI)')
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.legend()
        for name, struct in [('Causal-Sparse SCM', 'SCM'), ('Dense Matched Null', 'Dense')]:
            sub_df = df[df['structure_type'] == struct]
            grouped = sub_df.groupby('sparsity')
            s_vals = list(grouped.groups.keys())
            gap_mean = grouped['gap'].mean()
            gap_se = grouped['gap'].sem() * 1.96
            style = '-' if struct == 'SCM' else '--'
            marker = 'o' if struct == 'SCM' else 'x'
            color = 'blue' if struct == 'SCM' else 'red'
            ax2.errorbar(s_vals, gap_mean, yerr=gap_se, fmt=marker + style, capsize=3, color=color, label=f'{name}')
        ax2.axhline(0, color='black', linestyle=':', alpha=0.8)
        ax2.set_xlabel('Sparsity s')
        ax2.set_ylabel('Advantage Gap (MSE_RFF - MSE_Quantum)')
        ax2.set_title('Quantum Advantage Gap (95% CI)')
        ax2.grid(True, linestyle='--', alpha=0.6)
        ax2.legend()
        plt.tight_layout()
        plot_path = OUTPUT_DIR / 'core_ablation.png'
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f'[OK] Plots saved to {plot_path}')
    except ImportError:
        print('[Warning] matplotlib not installed. Skipping plot generation.')
if __name__ == '__main__':
    main()