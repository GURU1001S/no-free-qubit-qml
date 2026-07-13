import sys
import os
import time
import json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
from data_generators import PDEGenerator
from models.pde_models.vqc_pde import VQCPDESolver
from models.pde_models.phase_baseline import PHASEBaseline
OUTPUT_DIR = Path(__file__).parent.parent / 'outputs' / 'experiment6_redesign'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def _run_single_pde_seed_worker(args):
    s, seed, nu = args
    t_start = time.time()
    pde_gen = PDEGenerator(seed=seed)
    pde_out = pde_gen.generate(n_samples=300, s=s, seed=seed)
    X_test = pde_out.X
    y_test = pde_out.y
    nu = float(pde_out.viscosity)
    results = []
    for epochs in [50, 150]:
        vqc = VQCPDESolver(nu=nu, n_qubits=4, max_epochs=epochs, n_colloc=20, n_ic=10, n_bc=10, seed=seed)
        vqc_log = vqc.fit(verbose=False)
        pred = vqc.predict(X_test)
        mse = float(np.mean((pred - y_test) ** 2))
        results.append({'model_type': 'VQC', 'budget': epochs, 'solve_time': float(vqc_log.elapsed_sec), 'residual': float(vqc_log.final_pde_res), 'mse': mse})
    for max_iters in [50, 150]:
        phase_ablat = PHASEBaseline(nu=nu, nx_patches=5, nt_patches=4, cont_weight=0.0, max_split_depth=1, max_iters_per_patch=max_iters, seed=seed)
        try:
            log = phase_ablat.fit(verbose=False)
            pred = phase_ablat.predict(X_test)
            mse = float(np.mean((pred - y_test) ** 2))
            res = float(log.mean_residual)
            t_solve = float(log.elapsed_sec)
        except Exception as e:
            mse, res, t_solve = (float('nan'), float('inf'), 0.0)
        results.append({'model_type': 'PHASE-Ablated', 'budget': max_iters, 'solve_time': t_solve, 'residual': res, 'mse': mse})
    for max_iters in [50, 150]:
        phase_def = PHASEBaseline(nu=nu, nx_patches=5, nt_patches=4, cont_weight=1.0, max_split_depth=1, max_iters_per_patch=max_iters, seed=seed)
        try:
            log = phase_def.fit(verbose=False)
            pred = phase_def.predict(X_test)
            mse = float(np.mean((pred - y_test) ** 2))
            res = float(log.mean_residual)
            t_solve = float(log.elapsed_sec)
        except Exception as e:
            mse, res, t_solve = (float('nan'), float('inf'), 0.0)
        results.append({'model_type': 'PHASE-Default', 'budget': max_iters, 'solve_time': t_solve, 'residual': res, 'mse': mse})
    return (s, seed, results)

def main():
    print('=' * 70)
    print('RUNNING EXPERIMENT REDESIGN: PDE/PHASE Pareto Front Sweep')
    print('=' * 70)
    s_levels = [0.1, 0.3, 0.5, 0.7, 0.9]
    viscosities = {0.1: 0.0016, 0.3: 0.004, 0.5: 0.01, 0.7: 0.0251, 0.9: 0.0631}
    seeds = list(range(601, 611))
    checkpoint_path = OUTPUT_DIR / 'checkpoint.json'
    results = []
    processed_cells = set()
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, 'r') as f:
                checkpoint_data = json.load(f)
            for row in checkpoint_data:
                results.append(row)
                processed_cells.add((row['sparsity'], row['seed']))
            print(f'[Checkpoint] Loaded {len(processed_cells)} completed runs.')
        except Exception as e:
            print(f'[Checkpoint] Warning: failed to load checkpoint: {e}. Starting fresh.')
            results = []
    jobs = []
    for s in s_levels:
        nu = viscosities[s]
        for seed in seeds:
            if (s, seed) not in processed_cells:
                jobs.append((s, seed, nu))
    total_runs = len(processed_cells) + len(jobs)
    print(f'Total cells to evaluate: {total_runs} (Completed: {len(processed_cells)} | Pending: {len(jobs)})')
    if len(jobs) > 0:
        from concurrent.futures import ProcessPoolExecutor
        from tqdm import tqdm
        with ProcessPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(_run_single_pde_seed_worker, job) for job in jobs]
            desc = 'PDE Sweep'
            for f in tqdm(futures, desc=desc):
                try:
                    s, seed, cell_res = f.result()
                    for row in cell_res:
                        row_full = {'sparsity': s, 'seed': seed, **row}
                        results.append(row_full)
                    try:
                        with open(checkpoint_path, 'w') as checkpoint_file:
                            json.dump(results, checkpoint_file, indent=2)
                    except Exception:
                        pass
                except Exception as e:
                    print(f'\n[Error] Worker failed: {e}')
    if checkpoint_path.exists():
        try:
            checkpoint_path.unlink()
        except Exception:
            pass
    import pandas as pd
    df = pd.DataFrame(results)
    grouped = df.groupby(['sparsity', 'model_type', 'budget'])
    agg_df = grouped.agg({'solve_time': ['mean', 'sem'], 'residual': ['mean', 'sem'], 'mse': ['mean', 'sem']}).reset_index()
    agg_df.columns = ['_'.join(col).strip('_') for col in agg_df.columns.values]
    meta_results = {'metadata': {'s_levels': s_levels, 'viscosities': viscosities, 'n_seeds': len(seeds)}, 'runs': results, 'aggregated': agg_df.to_dict(orient='records')}
    json_path = OUTPUT_DIR / 'metrics.json'
    with open(json_path, 'w') as f:
        json.dump(meta_results, f, indent=2)
    print(f'\n[OK] PDE/PHASE metrics saved to {json_path}')
    try:
        import matplotlib.pyplot as plt
        print('Generating Pareto Front plots...')
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        colors = {'VQC': 'blue', 'PHASE-Ablated': 'green', 'PHASE-Default': 'red'}
        markers = {'VQC': 'o-', 'PHASE-Ablated': 's--', 'PHASE-Default': 'x-.'}
        for idx, s in enumerate(s_levels):
            ax = axes[idx]
            sub_df = agg_df[agg_df['sparsity'] == s]
            for m_type in ['VQC', 'PHASE-Ablated', 'PHASE-Default']:
                m_df = sub_df[sub_df['model_type'] == m_type].sort_values('budget')
                if m_df.empty:
                    continue
                t_mean = m_df['solve_time_mean'].values
                t_err = m_df['solve_time_sem'].values
                res_mean = m_df['residual_mean'].values
                res_err = m_df['residual_sem'].values
                ax.errorbar(t_mean, res_mean, xerr=t_err, yerr=res_err, fmt=markers[m_type], color=colors[m_type], capsize=3, label=m_type, markersize=6)
                for _, row in m_df.iterrows():
                    ax.annotate(f'{int(row['budget'])}', (row['solve_time_mean'], row['residual_mean']), textcoords='offset points', xytext=(0, 5), ha='center', fontsize=8)
            ax.set_yscale('log')
            ax.set_xlabel('Solve Time (seconds)')
            ax.set_ylabel('PDE Residual')
            ax.set_title(f'Sparsity s = {s} (ν = {viscosities[s]})')
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.legend()
        axes[-1].axis('off')
        plt.tight_layout()
        plot_path = OUTPUT_DIR / 'pareto_front.png'
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f'[OK] Pareto front plot saved to {plot_path}')
    except ImportError:
        print('[Warning] matplotlib not installed. Skipping plot generation.')
if __name__ == '__main__':
    main()