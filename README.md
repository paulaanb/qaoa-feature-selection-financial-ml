# Hybrid Classical-Quantum Feature Selection for Financial ML
### QAOA + QUBO · Master's Thesis in Big Data

---

## Overview

This project proposes a **hybrid classical-quantum approach** to feature selection for binary classification on tabular financial data. The goal is to identify the most relevant subset of variables from a high-dimensional dataset while minimising redundancy — formulated as a combinatorial optimisation problem solved with quantum computing.

The methodology combines:
- A **classical pre-filtering phase** (Mutual Information + Random Forest importance) to reduce the search space
- A **quantum optimisation phase** using the **QAOA** (Quantum Approximate Optimization Algorithm) to solve the resulting QUBO problem

---

## Results

Evaluated on the **Santander Customer Transaction Prediction** dataset (200,000 observations, 200 anonymous numeric features). Experiments run on a stratified sample of 50,000 observations.

| Method | AUC |
|--------|-----|
| LASSO | 0.554 |
| SelectKBest | 0.624 |
| QAOA (base config, p=1, μ=1.0) | 0.612 |
| **QAOA (optimal config, μ=0.2)** | **0.637 ✅** |

**QAOA with optimal penalty calibration outperforms all classical baselines.**

Key finding: the cardinality penalty parameter (μ) has a critical impact on solution quality, consistent with the barren plateaus phenomenon in variational quantum circuits.

---

## Problem Formulation

The feature selection problem is formulated as an **Unconstrained Binary Quadratic Optimisation (QUBO)** model:

```
min  -λ · Σ relevance(xᵢ) · xᵢ
     + μ · (Σxᵢ - M)²
     + Σᵢ<ⱼ redundancy(xᵢ,xⱼ) · xᵢ · xⱼ
```

Where:
- `xᵢ ∈ {0,1}` — binary variable indicating whether feature i is selected
- `relevance` — measured via Mutual Information and Random Forest importance
- `redundancy` — measured via pairwise correlation
- `M` — target number of features (cardinality constraint)
- `λ, μ` — penalty hyperparameters

---

## Pipeline

```
Raw data (200k rows, 200 features)
        │
        ▼
Stratified sample (50k rows)
        │
        ▼
EDA + Cleaning
        │
        ▼
Classical pre-filtering
  ├── Mutual Information → top-k candidates
  └── Random Forest importance → top-k candidates
        │
        ▼
QUBO formulation
  (relevance + redundancy + cardinality)
        │
        ▼
QAOA optimisation (Qiskit)
  └── Sensitivity analysis: μ, λ, p
        │
        ▼
Selected feature subset
        │
        ▼
Evaluation vs classical baselines
  (LASSO, SelectKBest, MI, RF, RFE)
```

---

## Tech Stack

| Category | Tools |
|----------|-------|
| Quantum computing | Qiskit · `qiskit-optimization` · `qiskit-algorithms` |
| Classical ML | Scikit-learn · Random Forest · LASSO · SelectKBest |
| Data processing | Python · Pandas · NumPy |
| Visualisation | Matplotlib · Seaborn |
| Environment | Google Colab · Google Drive (checkpoints) |

---

## Repository Structure

```
├── TFM_QAOA.ipynb          # Main notebook (full pipeline)
└── README.md
```

The notebook is organised into sections:
1. Dataset loading and validation
2. Preprocessing and cleaning
3. Exploratory Data Analysis (EDA)
4. Classical pre-filtering (MI + Random Forest)
5. QUBO formulation
6. QAOA implementation
7. Sensitivity analysis (μ, λ, p)
8. Results and comparison vs baselines

A checkpoint system (Google Drive) allows resuming sessions without rerunning expensive quantum simulations.

---

## Key Concepts

**QAOA (Quantum Approximate Optimization Algorithm)** — a variational hybrid quantum-classical algorithm for combinatorial optimisation. Operates on a parameterised quantum circuit optimised classically (COBYLA).

**QUBO (Unconstrained Binary Quadratic Optimisation)** — a standard formulation for combinatorial problems on quantum hardware, directly mappable to the Ising Hamiltonian.

**Barren plateaus** — vanishing gradient phenomenon in variational quantum circuits, which explains sensitivity to the μ parameter observed in experiments.

**NISQ era** — current quantum hardware limitations (noise, limited qubits) that constrain scalability. Results are obtained via classical simulation of quantum circuits.

---

## Limitations and Future Work

- Experiments use classical simulation of quantum circuits (NISQ constraints)
- Scalability limited by the exponential cost of classical simulation beyond ~20 qubits
- Future directions: execution on real quantum hardware (IBM Quantum), exploration of QAOA depth (p > 1), alternative QUBO encodings

---

## Author

**Paula Naranjo Borrallo**
Double Degree in Mathematical Engineering and Computer Engineering + Master's in Big Data
[linkedin.com/in/paulaanb](https://linkedin.com/in/paulaanb)
