# A Machine Learning-Based Approach for Adaptive Selection of Compiler Optimization Passes

## Research Question

> **Can static program characteristics extracted from LLVM IR be used to predict compiler optimization strategies that achieve competitive performance compared with conventional fixed optimization levels?**

## Overview

This project implements a lightweight ML-based framework that:

1. **Extracts** 25+ static features from LLVM Intermediate Representation (IR)
2. **Trains** tree-based ML models (Decision Tree, Random Forest, XGBoost) to predict the best optimization level
3. **Evaluates** whether ML-selected optimization achieves competitive or improved performance compared to fixed `-O0`/`-O1`/`-O2`/`-O3` levels

### Architecture

```
                    ┌─────────────────┐
                    │  C/C++ Source    │
                    └────────┬────────┘
                             ↓
                    ┌─────────────────┐
                    │ Clang Frontend   │
                    └────────┬────────┘
                             ↓
                    ┌─────────────────┐
                    │   LLVM IR (.ll)  │
                    └────────┬────────┘
                             ↓
                ┌─────────────────────────┐
                │ Static Feature           │
                │ Extraction (Python)      │
                │ • 26 features            │
                │ • 4 categories           │
                └────────────┬────────────┘
                             ↓
                ┌─────────────────────────┐
                │ ML Classification Model  │
                │ • Decision Tree          │
                │ • Random Forest          │
                │ • XGBoost                │
                └────────────┬────────────┘
                             ↓
                  ┌────────────────────┐
                  │ Predicted: -O{n}   │
                  └─────────┬──────────┘
                            ↓
                 ┌──────────────────────┐
                 │ Compile with         │
                 │ Predicted Level      │
                 └──────────┬───────────┘
                            ↓
                  ┌───────────────────┐
                  │ Performance       │
                  │ Evaluation        │
                  └───────────────────┘
```

## Technology Stack

| Component       | Technology              |
|----------------|-------------------------|
| Compiler        | LLVM/Clang              |
| IR              | LLVM IR                 |
| Programming     | Python 3.10+ / Bash     |
| ML              | scikit-learn, XGBoost   |
| Data            | Pandas, NumPy           |
| Visualization   | Matplotlib, Seaborn     |
| Benchmarks      | PolyBench/C 4.2.1       |
| OS              | Linux / WSL             |

## Project Structure

```
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── setup_wsl.sh                   # WSL/LLVM environment setup
│
├── benchmarks/
│   └── polybench/                 # PolyBench/C 4.2.1 (30 benchmarks)
│
├── feature_extraction/            # LLVM IR feature extraction module
│   ├── feature_definitions.py     # 26 feature definitions
│   ├── ir_parser.py               # LLVM IR text parser
│   └── feature_extractor.py       # Feature extraction orchestrator
│
├── models/                        # ML model wrappers
│   ├── baseline_model.py          # Majority-class baseline
│   ├── decision_tree.py           # Decision Tree
│   ├── random_forest.py           # Random Forest
│   ├── xgboost_model.py           # XGBoost
│   └── model_utils.py             # LOOCV, metrics, serialization
│
├── evaluation/                    # Evaluation utilities
│   ├── metrics.py                 # Compiler performance metrics
│   ├── statistical_tests.py       # Wilcoxon, bootstrap CI, Cohen's d
│   └── ablation.py                # Feature ablation study
│
├── scripts/                       # Pipeline scripts (run in order)
│   ├── 01_compile_baselines.sh    # Compile at O0/O1/O2/O3
│   ├── 02_generate_ir.sh          # Generate LLVM IR
│   ├── 03_extract_features.py     # Extract static features
│   ├── 04_run_benchmarks.sh       # Run & measure performance
│   ├── 05_build_dataset.py        # Combine features + measurements
│   ├── 06_train_models.py         # Train & evaluate ML models
│   ├── 07_predict_and_compile.py  # End-to-end prediction
│   ├── 08_evaluate.py             # Full evaluation + statistics
│   └── 09_generate_plots.py       # Generate paper figures
│
├── datasets/                      # Generated data
│   ├── raw/                       # Raw benchmark outputs
│   ├── features.csv               # Extracted features
│   ├── measurements.csv           # Runtime measurements
│   └── dataset.csv                # Final labeled dataset
│
├── results/                       # Evaluation results
├── plots/                         # Generated figures
├── docs/                          # Research documentation
│   ├── abstract_and_introduction.md
│   ├── literature_survey.md
│   ├── research_gap.md
│   ├── methodology.md
│   ├── supervisor_qa.md
│   └── references.md
└── paper/                         # LaTeX paper
```

## Quick Start

### 1. Environment Setup (WSL)

```bash
# Start WSL
wsl

# Navigate to project
cd /mnt/c/Users/s/Desktop/"A Machine Learning-Based Approach for Adaptive Selection of Compiler Optimization Passes"

# Run setup
chmod +x setup_wsl.sh
./setup_wsl.sh
```

### 2. Download PolyBench/C

```bash
cd benchmarks
wget https://web.cs.ucla.edu/~pouchet/software/polybench/download/polybench-c-4.2.1-beta.tar.gz
tar xzf polybench-c-4.2.1-beta.tar.gz
mv polybench-c-4.2.1-beta polybench
cd ..
```

### 3. Run the Pipeline

```bash
# Step 1: Compile baselines (O0/O1/O2/O3)
bash scripts/01_compile_baselines.sh

# Step 2: Generate LLVM IR
bash scripts/02_generate_ir.sh

# Step 3: Extract features from IR
python3 scripts/03_extract_features.py

# Step 4: Run benchmarks (10 runs each)
bash scripts/04_run_benchmarks.sh

# Step 5: Build combined dataset
python3 scripts/05_build_dataset.py

# Step 6: Train ML models (LOOCV)
python3 scripts/06_train_models.py

# Step 7: Run prediction pipeline
python3 scripts/07_predict_and_compile.py

# Step 8: Full evaluation
python3 scripts/08_evaluate.py

# Step 9: Generate plots
python3 scripts/09_generate_plots.py
```

## Features Extracted (26)

| Category | Features |
|----------|----------|
| **Structural** (6) | num_functions, num_basic_blocks, num_instructions, avg_bb_size, max_bb_size, num_globals |
| **Control Flow** (5) | num_branches, num_cond_branches, num_uncond_branches, num_phi_nodes, num_switch_insts |
| **Instruction Mix** (10) | num_load, num_store, num_alloca, num_call, num_int_arith, num_float_arith, num_icmp, num_fcmp, num_gep, num_bitcast |
| **Derived** (5) | branch_density, memory_density, arith_density, avg_args_per_func, inst_per_func |

## ML Models

| Model | Type | Purpose |
|-------|------|---------|
| Majority Baseline | Always predicts most common class | Lower bound |
| Decision Tree | sklearn DecisionTreeClassifier | Interpretable baseline |
| Random Forest | sklearn RandomForestClassifier | Ensemble with feature importance |
| XGBoost | XGBClassifier | Gradient boosting baseline |

Evaluation uses **Leave-One-Out Cross-Validation** (appropriate for n=30 samples).

## Benchmarks: PolyBench/C 4.2.1

30 benchmarks across 6 categories:

| Category | Count | Benchmarks |
|----------|-------|------------|
| Linear Algebra BLAS | 7 | gemm, gemver, gesummv, symm, syr2k, syrk, trmm |
| Linear Algebra Kernels | 6 | 2mm, 3mm, atax, bicg, doitgen, mvt |
| Linear Algebra Solvers | 6 | cholesky, durbin, gramschmidt, lu, ludcmp, trisolv |
| Stencils | 6 | adi, fdtd-2d, heat-3d, jacobi-1d, jacobi-2d, seidel-2d |
| Medley | 3 | deriche, floyd-warshall, nussinov |
| Datamining | 2 | correlation, covariance |

## Reproducibility

- **Random seed**: 42 (configurable via `--seed`)
- **LLVM version**: Ubuntu apt package (14+)
- **Python**: 3.10+
- **Measurements**: 10 runs per benchmark per optimization level
- All scripts are deterministic and idempotent

## License

MIT
