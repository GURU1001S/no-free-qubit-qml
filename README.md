# No Free Qubit: A Falsification-Driven Investigation of Quantum Kernel Advantage Under Causal Data Structure

Code, data generators, and models for a pre-registered, falsification-first study of whether **causal sparsity**
in a data-generating process modulates quantum kernel advantage or VQC trainability. Full paper: `paper/main.pdf`.

---

## Core Results

| #   | Finding                                                                                                                  | Status                                 |
| --- | ------------------------------------------------------------------------------------------------------------------------ | -------------------------------------- |
| 1   | Quantum-kernel advantage vanishes and reverses sign by $N_{\text{train}} \approx 300$, uniformly across sparsity         | Robust                                 |
| 2   | No structure × sparsity interaction ($p = 0.194$)                                                                        | H2 rejected                            |
| 3   | No genuine quantum causal contribution above noise floor at any sparsity                                                 | H rejected                             |
| 4   | Shadow kernel-matrix reconstruction fails ($r \approx 0$) but task-level dequantization succeeds                         | Dissociation confirmed                 |
| 5   | PHASE continuity constraint causes divergence; ablation fixes it, 2× faster                                              | Robust, actionable                     |
| 6   | Isolated gradient-variance resonances at specific integer edge counts; candidate mechanism falsified out-of-sample (1/3) | Phenomenon robust; mechanism falsified |

---

## Key Formulas

**SCM edge count** (causal sparsity $s \to$ integer graph structure):
$$n_{\text{edges}} = \text{round}\left(s \cdot \frac{n_{\text{features}}(n_{\text{features}}-1)}{2}\right)$$

**Advantage gap** (primary dependent variable, Experiments 1, 7, 8):
$$\text{Gap} = \text{MSE}_{\text{classical}} - \text{MSE}_{\text{quantum}}$$

**Genuinely-quantum partial $R^2$** (causal attribution, Experiment 4):
$$\text{Partial } R^2_{\text{quantum}} = R^2_{\text{RFF+quantum}} - R^2_{\text{RFF}}$$
tested against a permutation-null baseline (5,000 shuffles), not zero directly.

**Feature encoding** (VQC arm): angle encoding
$$RY(\pi \cdot x_i) \quad \text{per feature } i$$

**Ansatz**: hardware-efficient, 3 layers, linear entangling structure
$$\text{CNOT}(q, q+1) \quad \forall q \in \{0, \ldots, n_{\text{qubits}}-2\}$$

**Barren plateau diagnostic**: gradient variance over random initializations
$$\text{Var}\left[\frac{\partial \mathcal{L}}{\partial \theta}\right]$$

**Falsified resonance mechanism** (co-occurrence criteria, tested and rejected):

1. Ancestor-path saturation: $\text{ancestors}(y) = n_{\text{features}} - 1$
2. Target in-degree: $\deg^-(y) \geq 3$
3. Covariance eigenvalue surge: $\lambda_{\max}(\Sigma_X)$ spike

**PDE arm**: viscous Burgers' equation, $\nu \in \{0.0016, 0.0040, 0.0100, 0.0251, 0.0631\}$ mapped to $s \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$.

---

## Project Structure

```
├── data_generators/
│   ├── scm_generator.py     # SCM causal-sparse generator (Eq. above)
│   ├── dense_generator.py   # Moment-matched dense-null control
│   └── pde_generator.py     # Viscous Burgers' grid generator
├── models/
│   ├── quantum/              # HEA VQC & IQP quantum kernel
│   ├── classical/             # RFF surrogate & classical shadow estimator
│   └── pde_models/           # VQC collocation & PHASE solvers
├── experiments/
│   ├── 01_factorial_ablation.py      # Exp 1: 2×9×30 factorial (H2)
│   ├── 02_barren_plateau_sweep.py    # Exp 2: gradient variance vs. edge count (H3)
│   ├── 03_predictive_validation.py   # Out-of-sample resonance mechanism test
│   ├── 04_shadow_simulability.py     # Exp 3: matrix vs. task dequantization
│   ├── 05_causal_attribution.py      # Exp 4: partial R²
│   ├── 06_pde_solver.py              # Exp 5: VQC vs. PHASE
│   ├── 07_noise_robustness.py        # Exp 6: depolarizing noise
│   └── 08_sample_complexity.py       # Exp 7: advantage gap vs. N
└── requirements.txt
```

---

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Fixed config throughout: RFF ($D=100$, $\gamma=0.5$), HEA ansatz (3 layers), IQP kernel embedding, seeds documented per-script in `outputs/<experiment>/`.

Run any experiment directly, e.g.:

```bash
python experiments/01_factorial_ablation.py
```

## Citation

```bibtex
@article{prasaath2026nofreequbit,
  author  = {Guru Prasaath S},
  title   = {No Free Qubit: A Falsification-Driven Investigation of Quantum Kernel Advantage Under Causal Data Structure},
  year    = {2026},
  institution = {PSG Institute of Technology and Applied Research},
  note    = {Preprint}
}
```

**Scope:** noiseless/lightly-noised simulation, $n \leq 8$ qubits, fixed ansatz/embedding, synthetic SCM data. See `paper/sections/discussion.tex` §4.8–4.9 for limitations and future work.
