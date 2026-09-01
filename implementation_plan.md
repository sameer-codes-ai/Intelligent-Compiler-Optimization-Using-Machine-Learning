# ML-Based Adaptive Selection of Compiler Optimization Passes

## Implementation Plan

---

## Goal

Build a reproducible undergraduate research project that uses ML to predict the best LLVM optimization configuration (-O0/-O1/-O2/-O3) for a given C/C++ program based on static features extracted from LLVM IR, and evaluate whether this approach achieves competitive or improved performance compared to fixed optimization levels.

---

## User Review Required

> [!IMPORTANT]
> **Development Environment**: Your system has Python 3.14.2, Git 2.52.0, and WSL with Ubuntu (currently stopped). LLVM/Clang are **not installed** yet. The plan uses WSL/Ubuntu for all LLVM work since compiling benchmarks and extracting LLVM IR features requires a Linux environment. **Is this acceptable, or do you prefer a different setup?**

> [!IMPORTANT]
> **Scope Decision: Optimization Levels vs. Individual Passes**. The plan starts with predicting the best optimization *level* (-O0/-O1/-O2/-O3) as a 4-class classification problem. Individual pass selection is deferred to "Version 2" / Future Work. This follows your PRD's "scope-saving trick." **Confirm this is the right starting scope.**

> [!WARNING]
> **Benchmark Selection**: The plan uses **PolyBench/C (30 benchmarks)** as the primary dataset rather than the full LLVM Test Suite. PolyBench is more tractable for an undergraduate project (30 self-contained programs, trivial compilation, built-in timing), while the LLVM Test Suite's 1,000+ programs introduce significant setup complexity. PolyBench programs are also well-studied in compiler research, which strengthens academic credibility. **We can add select LLVM Test Suite SingleSource benchmarks later to expand coverage.** Do you agree?

---

## Open Questions

> [!IMPORTANT]
> 1. **Timeline pressure**: Your PRD mentions 8 weeks. Where are you currently? Have you had Review 1 already, or is that upcoming?
> 2. **WSL Ubuntu version**: Is your WSL Ubuntu fresh or does it already have development tools installed?
> 3. **Hardware for benchmarking**: What CPU/RAM does your machine have? Consistent benchmarking requires disabling frequency scaling and isolating CPU cores — possible in WSL but with caveats.
> 4. **Paper format**: Does your university require a specific template (IEEE, ACM, custom)?

---

## Proposed Changes

The project will be built incrementally across 10 milestones. Here's the complete file structure and what each component does.

### Project Repository Structure

```
project-root/
├── README.md                          # Project overview, setup instructions
├── requirements.txt                   # Python dependencies
├── setup_wsl.sh                       # WSL/LLVM environment setup script
│
├── benchmarks/
│   ├── polybench/                     # PolyBench/C 4.2.1 source (30 programs)
│   └── additional/                    # Optional extra benchmarks
│
├── scripts/
│   ├── 01_compile_baselines.sh        # Compile all benchmarks at O0/O1/O2/O3
│   ├── 02_generate_ir.sh             # Generate LLVM IR (.ll files) for all benchmarks
│   ├── 03_extract_features.py        # Extract static features from LLVM IR
│   ├── 04_run_benchmarks.sh          # Run compiled benchmarks, collect metrics
│   ├── 05_build_dataset.py           # Combine features + metrics into dataset
│   ├── 06_train_models.py            # Train DT/RF/XGBoost, cross-validate
│   ├── 07_predict_and_compile.py     # Use trained model to predict + compile
│   ├── 08_evaluate.py                # Compare ML-selected vs baselines
│   └── 09_generate_plots.py          # Generate all figures for the paper
│
├── feature_extraction/
│   ├── __init__.py
│   ├── ir_parser.py                  # Parse LLVM IR text files
│   ├── feature_extractor.py          # Extract all static features
│   └── feature_definitions.py        # Feature names, categories, descriptions
│
├── models/
│   ├── __init__.py
│   ├── baseline_model.py             # Majority-class baseline
│   ├── decision_tree.py              # Decision Tree wrapper
│   ├── random_forest.py              # Random Forest wrapper
│   ├── xgboost_model.py              # XGBoost wrapper
│   └── model_utils.py                # Train/eval utilities, cross-validation
│
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py                    # Classification + compiler metrics
│   ├── statistical_tests.py          # Paired t-test, Wilcoxon, bootstrap CI
│   └── ablation.py                   # Feature ablation experiments
│
├── datasets/
│   ├── raw/                          # Raw benchmark outputs
│   ├── features.csv                  # Extracted static features
│   ├── measurements.csv              # Runtime/codesize/compiletime data
│   └── dataset.csv                   # Final combined dataset with labels
│
├── results/
│   ├── model_comparison.csv          # Model accuracy/F1 comparison
│   ├── performance_comparison.csv    # Runtime/codesize vs baselines
│   └── ablation_results.csv          # Ablation study outputs
│
├── plots/
│   ├── feature_importance.png
│   ├── confusion_matrix.png
│   ├── performance_comparison.png
│   ├── runtime_boxplot.png
│   └── ablation_bar.png
│
├── paper/
│   ├── paper.tex                     # Main LaTeX paper
│   ├── references.bib                # BibTeX references
│   └── figures/                      # Paper-ready figures (copies from plots/)
│
└── docs/
    ├── literature_matrix.md          # 20-30 paper survey table
    ├── research_gap.md               # Gap analysis
    └── supervisor_qa.md              # Anticipated supervisor questions + answers
```

---

### Milestone 1: Environment Setup

#### [NEW] [README.md](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/README.md)
Project overview, research question, architecture diagram, setup instructions, and usage guide.

#### [NEW] [setup_wsl.sh](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/setup_wsl.sh)
Automated WSL setup script that:
- Installs LLVM/Clang (apt: `clang`, `llvm`, `opt`)
- Installs build tools (`cmake`, `ninja-build`, `python3-pip`)
- Installs Python ML packages (`scikit-learn`, `xgboost`, `pandas`, `numpy`, `matplotlib`)
- Verifies installation with version checks

#### [NEW] [requirements.txt](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/requirements.txt)
Pinned Python dependencies.

**Success criteria**: `clang --version`, `opt --version`, and `python3 -c "import sklearn"` all succeed in WSL.

---

### Milestone 2: Benchmark Acquisition

#### [NEW] benchmarks/polybench/ (directory)
Download and set up PolyBench/C 4.2.1 with all 30 benchmarks across 6 categories:
- **Linear Algebra BLAS** (7): gemm, gemver, gesummv, symm, syr2k, syrk, trmm
- **Linear Algebra Kernels** (6): 2mm, 3mm, atax, bicg, doitgen, mvt
- **Linear Algebra Solvers** (6): cholesky, durbin, gramschmidt, lu, ludcmp, trisolv
- **Stencils** (6): adi, fdtd-2d, heat-3d, jacobi-1d, jacobi-2d, seidel-2d
- **Medley** (3): deriche, floyd-warshall, nussinov
- **Datamining** (2): correlation, covariance

**Success criteria**: All 30 benchmarks compile with `clang -O0` and produce correct output.

---

### Milestone 3: Baseline Experiments

#### [NEW] [scripts/01_compile_baselines.sh](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/scripts/01_compile_baselines.sh)
For each of 30 PolyBench programs × 4 optimization levels (O0, O1, O2, O3):
1. Compile with `clang -O{level} -DPOLYBENCH_TIME -DSTANDARD_DATASET`
2. Record compilation time (`time` command)
3. Record executable size (`size` or `stat`)

#### [NEW] [scripts/04_run_benchmarks.sh](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/scripts/04_run_benchmarks.sh)
For each compiled binary:
1. Run 10 times (warm-up + measurement runs)
2. Capture execution time from PolyBench's built-in timer (`-DPOLYBENCH_TIME`)
3. Record mean, median, standard deviation

This produces **120 data points** (30 programs × 4 levels) with repeated measurements.

**Success criteria**: `measurements.csv` with columns: `program, opt_level, run_1, ..., run_10, mean_time, median_time, std_time, compile_time, code_size`

---

### Milestone 4: LLVM IR Feature Extraction

#### [NEW] [scripts/02_generate_ir.sh](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/scripts/02_generate_ir.sh)
Generate unoptimized LLVM IR (`.ll` files) for all 30 benchmarks:
```bash
clang -S -emit-llvm -O0 -o program.ll program.c
```
Features are extracted from **unoptimized IR** (before any optimization), so they represent the inherent program characteristics.

#### [NEW] [feature_extraction/feature_definitions.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/feature_extraction/feature_definitions.py)
Defines 25+ static features across 4 categories:

**Structural Features (6):**
- `num_functions` — total function definitions
- `num_basic_blocks` — total basic blocks
- `num_instructions` — total instructions
- `avg_bb_size` — mean instructions per basic block
- `max_bb_size` — maximum basic block size
- `num_globals` — global variable count

**Control Flow Features (5):**
- `num_branches` — total branch instructions
- `num_cond_branches` — conditional branches
- `num_uncond_branches` — unconditional branches
- `num_phi_nodes` — PHI node count (SSA merge points)
- `num_switch_insts` — switch instruction count

**Instruction Mix Features (10):**
- `num_load` — load instructions
- `num_store` — store instructions
- `num_alloca` — stack allocation instructions
- `num_call` — call instructions
- `num_int_arith` — integer arithmetic (add, sub, mul, sdiv, udiv, srem, urem)
- `num_float_arith` — floating-point arithmetic (fadd, fsub, fmul, fdiv, frem)
- `num_icmp` — integer comparison instructions
- `num_fcmp` — float comparison instructions
- `num_gep` — getelementptr (pointer arithmetic)
- `num_bitcast` — type cast instructions

**Derived/Complexity Features (5+):**
- `branch_density` — branches / instructions
- `memory_density` — (loads + stores) / instructions
- `arith_density` — (int_arith + float_arith) / instructions
- `avg_args_per_func` — mean function argument count
- `inst_per_func` — instructions / functions

#### [NEW] [feature_extraction/ir_parser.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/feature_extraction/ir_parser.py)
Python parser for LLVM IR text format (`.ll` files). Uses regex-based parsing of LLVM IR syntax:
- `define` keyword → function definitions
- Labels ending with `:` → basic blocks
- Instruction opcodes → instruction classification
- `br` / `br i1` → branch classification
- `load` / `store` / `alloca` → memory operations

> [!NOTE]
> We parse `.ll` text directly rather than using `llvmlite` or custom LLVM passes. This is simpler, portable, and sufficient for the feature set. The regex approach works because LLVM IR has a stable, well-defined text format. This avoids C++ LLVM pass compilation complexity.

#### [NEW] [feature_extraction/feature_extractor.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/feature_extraction/feature_extractor.py)
Orchestrates IR parsing across all benchmarks and outputs `features.csv`.

#### [NEW] [scripts/03_extract_features.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/scripts/03_extract_features.py)
CLI wrapper that processes all `.ll` files in a directory and writes `features.csv`.

**Success criteria**: `features.csv` with 30 rows × 25+ feature columns, all values non-negative integers or floats.

---

### Milestone 5: Dataset Generation

#### [NEW] [scripts/05_build_dataset.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/scripts/05_build_dataset.py)
Combines `features.csv` and `measurements.csv` to produce the final `dataset.csv`:

1. For each program, determine the **best optimization level** = the level with minimum median execution time
2. Attach that label to the program's feature vector
3. Output format:

| program | num_functions | num_basic_blocks | ... | best_opt | O0_time | O1_time | O2_time | O3_time |
|---------|--------------|-----------------|-----|----------|---------|---------|---------|---------|

**Label generation strategy**: `best_opt = argmin(median_runtime)` across O0/O1/O2/O3.

> [!NOTE]
> We also keep all four runtimes in the dataset for later analysis of "how bad is a wrong prediction" — a key error analysis requirement.

**Success criteria**: `dataset.csv` with 30 rows, each labeled with one of {O0, O1, O2, O3}.

---

### Milestone 6: ML Model Training

#### [NEW] [models/baseline_model.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/models/baseline_model.py)
Majority-class baseline: always predicts the most common best optimization level.

#### [NEW] [models/decision_tree.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/models/decision_tree.py)
scikit-learn `DecisionTreeClassifier` with hyperparameter tuning (max_depth, min_samples_split).

#### [NEW] [models/random_forest.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/models/random_forest.py)
scikit-learn `RandomForestClassifier` with n_estimators tuning.

#### [NEW] [models/xgboost_model.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/models/xgboost_model.py)
XGBoost `XGBClassifier` with learning rate, max_depth, n_estimators tuning.

#### [NEW] [models/model_utils.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/models/model_utils.py)
Shared utilities:
- **Leave-One-Out Cross-Validation (LOOCV)**: With only 30 programs, standard k-fold is unreliable. LOOCV gives us 30 train/test splits, each testing on 1 unseen program.
- Feature scaling (StandardScaler)
- Classification report generation
- Confusion matrix generation
- Feature importance extraction

#### [NEW] [scripts/06_train_models.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/scripts/06_train_models.py)
End-to-end training pipeline:
1. Load `dataset.csv`
2. Train all 4 models (majority, DT, RF, XGBoost)
3. Evaluate with LOOCV
4. Report accuracy, precision, recall, F1 (macro and per-class)
5. Save models as pickle files
6. Output `model_comparison.csv`

> [!IMPORTANT]
> **Data leakage prevention**: With 30 programs, there's no risk of same-program appearing in train and test under LOOCV. But if we later add LLVM Test Suite programs from the same family (e.g., multiple Shootout programs), we'll need grouped splits.

**Success criteria**: `model_comparison.csv` with accuracy/F1 for each model; confusion matrices generated.

---

### Milestone 7: Prediction Pipeline

#### [NEW] [scripts/07_predict_and_compile.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/scripts/07_predict_and_compile.py)
End-to-end prediction:
1. Load trained model (best from Milestone 6)
2. For each benchmark program:
   a. Extract features from LLVM IR
   b. Predict best optimization level
   c. Compile with predicted level
   d. Run and measure performance
3. Record ML inference time (compilation overhead)

**Success criteria**: `ml_predictions.csv` with: `program, predicted_opt, actual_best_opt, ml_runtime, ml_compile_time, ml_code_size, inference_time_ms`

---

### Milestone 8: Evaluation & Comparison

#### [NEW] [scripts/08_evaluate.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/scripts/08_evaluate.py)
Comprehensive evaluation:

1. **Classification Metrics**: accuracy, precision, recall, F1-score, confusion matrix
2. **Compiler Performance Comparison Table**:

| Approach | Avg Runtime | Geomean Speedup | Code Size | Compile Time |
|----------|------------|----------------|-----------|-------------|
| O0       | X          | 1.0 (ref)      | X         | X           |
| O1       | X          | X              | X         | X           |
| O2       | X          | X              | X         | X           |
| O3       | X          | X              | X         | X           |
| ML       | X          | X              | X         | X + overhead|

3. **Runtime improvement**: $\frac{T_{\text{baseline}} - T_{\text{ML}}}{T_{\text{baseline}}} \times 100$
4. **Per-program analysis**: Which programs benefit, which don't

#### [NEW] [evaluation/statistical_tests.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/evaluation/statistical_tests.py)
- Wilcoxon signed-rank test (paired, non-parametric — appropriate for 30 programs)
- Bootstrap confidence intervals for mean speedup
- Effect size (Cohen's d)

#### [NEW] [evaluation/ablation.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/evaluation/ablation.py)
Feature ablation experiments:
- A: All features
- B: Structural features only
- C: Control flow features only
- D: Instruction mix features only
- E: Top-k features by importance

**Success criteria**: `performance_comparison.csv` and `ablation_results.csv` populated with real measurements.

---

### Milestone 9: Visualization

#### [NEW] [scripts/09_generate_plots.py](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/scripts/09_generate_plots.py)
Generate publication-quality figures:
1. **Feature importance bar chart** (Random Forest / XGBoost feature importances)
2. **Confusion matrix heatmap** (predicted vs actual optimization level)
3. **Performance comparison bar chart** (O0/O1/O2/O3/ML runtime comparison)
4. **Per-program runtime plot** (grouped bar or heatmap showing runtime at each opt level + ML choice)
5. **Ablation study bar chart** (accuracy vs feature subset)
6. **Box plot** of runtime measurements (showing variance)

---

### Milestone 10: Documentation & Paper Preparation

#### [NEW] [docs/literature_matrix.md](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/docs/literature_matrix.md)
20-30 paper survey with columns: Paper, Year, Venue, Problem, Method, Compiler, Dataset, ML Model, Metrics, Main Result, Limitation, Relevance.

**Key papers to include (verified):**
- MLGO — Trofin et al., IEEE Micro / arXiv 2021
- CompilerGym — Cummins et al., CGO 2022 (Distinguished Paper)
- AutoPhase — Huang et al., MLSys 2021
- ProGraML — Cummins et al., ICML 2021
- IR2Vec — VenkataKeerthy et al., ACM TACO 2020
- BOCA — Chen et al., ICSE 2021
- RL4ReAl — VenkataKeerthy et al., CC 2023
- POSET-RL — Jain et al., CC/arXiv 2022-2023
- GroupTuner — Gao et al., ACM SIGPLAN LCTES 2025
- Meta LLM Compiler — Cummins et al., arXiv 2024
- CompilerDream — arXiv 2025
- MileStone — arXiv 2026
- Protean Compiler — arXiv 2026

#### [NEW] [docs/research_gap.md](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/docs/research_gap.md)
Positioned as:
> Existing work demonstrates ML effectiveness for compiler optimization but primarily focuses on (a) micro-level intra-pass heuristic replacement (MLGO), (b) complex RL-based sequential phase ordering (AutoPhase, POSET-RL), or (c) large-scale autotuning frameworks (CompilerGym, GroupTuner). These approaches require substantial infrastructure, training compute, or compiler integration effort. This project investigates whether a **lightweight, interpretable ML pipeline** using easily extractable static LLVM IR features and standard classification models can achieve competitive optimization-level selection, providing a **reproducible baseline** accessible to the compiler research community.

#### [NEW] [docs/supervisor_qa.md](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/docs/supervisor_qa.md)
Anticipated supervisor questions with prepared answers.

#### [NEW] [paper/](file:///c:/Users/s/Desktop/A%20Machine%20Learning-Based%20Approach%20for%20Adaptive%20Selection%20of%20Compiler%20Optimization%20Passes/paper/) (directory)
LaTeX paper template with all 26 sections from the PRD, using `[RESULT TO BE FILLED AFTER EXPERIMENT]` placeholders.

---

## Verification Plan

### Automated Tests

Each milestone has built-in validation:

```bash
# Milestone 1: Environment
clang --version && opt --version && python3 -c "import sklearn; import xgboost"

# Milestone 2: Benchmarks
ls benchmarks/polybench/*/  # 30 benchmark directories

# Milestone 3: Baselines
wc -l datasets/raw/measurements.csv  # Should be 120+ lines (30 × 4)

# Milestone 4: Features
python3 -c "import pandas; df = pandas.read_csv('datasets/features.csv'); assert len(df) == 30"

# Milestone 5: Dataset
python3 -c "import pandas; df = pandas.read_csv('datasets/dataset.csv'); assert 'best_opt' in df.columns"

# Milestone 6: Models
python3 scripts/06_train_models.py --validate  # Should print accuracy > majority baseline

# Milestone 7-8: Evaluation
python3 scripts/08_evaluate.py  # Should produce performance_comparison.csv
```

### Manual Verification

- Spot-check 3-5 LLVM IR files to verify feature extraction correctness
- Manually verify 2-3 benchmark runtimes match expected order (O3 ≤ O2 ≤ O1 ≤ O0 for compute-heavy programs)
- Review confusion matrix for sensible patterns
- Verify reproducibility by running the full pipeline twice with the same random seed

---

## Risk Assessment & Mitigation

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Most benchmarks have O3 as best → class imbalance | High | Medium | Report per-class metrics; use stratified CV; discuss in limitations |
| 30 programs too few for reliable ML | Medium | High | Use LOOCV; add LLVM Test Suite SingleSource programs; focus on interpretability over accuracy |
| WSL benchmarking noise | Medium | Medium | Multiple runs (10+); report median + IQR; disable frequency scaling if possible |
| Feature extraction misses important patterns | Low | Medium | Cross-reference with AutoPhase 56-dim feature set; ablation study reveals feature value |
| ML predictions always match O3 | Medium | Medium | This is a valid finding — document it; analyze which programs deviate |

---

## Execution Order

```
Milestone 1: Environment Setup          ← Start here
    ↓
Milestone 2: Benchmark Acquisition      
    ↓
Milestone 3: Baseline Experiments       ← This is your baseline (needed before ML)
    ↓
Milestone 4: Feature Extraction         
    ↓
Milestone 5: Dataset Generation         
    ↓
Milestone 6: ML Training               ← The "fun part"
    ↓
Milestone 7: Prediction Pipeline        
    ↓
Milestone 8: Evaluation                 
    ↓
Milestone 9: Visualization             
    ↓
Milestone 10: Documentation + Paper    
```

> [!TIP]
> Milestones 1-5 can be executed in a single focused session. The scripts are designed to be fully automated — once the environment is set up, running the baseline experiments and feature extraction is a matter of executing shell scripts.
