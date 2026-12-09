# A Machine Learning-Based Approach for Adaptive Selection of Compiler Optimization Passes

Version 1 is a reproducible research baseline for choosing stock Clang optimization levels. On 24 verified standard-input programs, Random Forest reached 25.0% held-out accuracy versus 41.7% for the majority baseline. Its geometric mean speedup over fixed `-O3` was 1.006×, with a 95% interval of 0.961× to 1.056×. [Read the paper](findings.pdf) or inspect the [standard-input results](results/standard_input_paired_comparisons.csv).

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
| Benchmarks      | PolyBench/C 3.2         |
| OS              | Linux / WSL             |

## Project Structure

```
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── setup_wsl.sh                   # WSL/LLVM environment setup
│
├── benchmarks/
│   └── polybench/                 # Upstream PolyBench/C 3.2, installed separately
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
│   ├── 07_predict_and_compile.py  # Held-out export or source-to-binary prediction
│   ├── 08_evaluate.py             # Full evaluation + statistics
│   └── 09_generate_plots.py       # Generate paper figures
│
├── datasets/                      # Generated data
│   ├── raw/                       # Raw benchmark outputs
│   ├── features.csv               # Extracted features
│   ├── raw/runtime_results.csv    # Runtime measurements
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

### 1. Set up Linux or WSL

On Windows, start WSL and open the checkout from its Linux shell. Run these commands from the repository root.

```bash
bash setup_wsl.sh
source .venv/bin/activate
python3 -m unittest discover -s tests -v
```

### 2. Run the pipeline

Run stages 06 through 09 directly on the checked-in data to reproduce the archived-data analysis.

```bash
python3 scripts/06_train_models.py
python3 scripts/07_predict_and_compile.py
python3 scripts/08_evaluate.py
python3 scripts/09_generate_plots.py
```

For a fresh measurement run, install the upstream benchmark sources first. The installer checks the source archive against the SHA-256 used for the experiments.

```bash
python3 scripts/setup_polybench.py
export BENCHMARK_OUTPUT_DIR="$PWD/build/baselines"
export BENCHMARK_VERIFY_OUTPUT=1
export BENCHMARK_SKIP_INVALID=1
bash scripts/01_compile_baselines.sh
bash scripts/02_generate_ir.sh
python3 scripts/03_extract_features.py --ir-dir "$BENCHMARK_OUTPUT_DIR/ir" --output build/features.csv
bash scripts/04_run_benchmarks.sh
python3 scripts/05_build_dataset.py --features build/features.csv \
  --runtime "$BENCHMARK_OUTPUT_DIR/runtime_results.csv" \
  --compile "$BENCHMARK_OUTPUT_DIR/compile_results.csv" --output build/dataset.csv
python3 scripts/06_train_models.py --dataset build/dataset.csv \
  --output-dir build/results --model-dir build/models --plots-dir build/plots
python3 scripts/07_predict_and_compile.py --dataset build/dataset.csv \
  --fold-predictions build/results/held_out_predictions.csv --output build/results/ml_predictions.csv
python3 scripts/08_evaluate.py --dataset build/dataset.csv \
  --fold-predictions build/results/held_out_predictions.csv \
  --predictions build/results/ml_predictions.csv --output-dir build/results
python3 scripts/09_generate_plots.py --dataset build/dataset.csv \
  --predictions build/results/ml_predictions.csv --importance build/results/randomforest_feature_importance.csv \
  --ablation build/results/ablation_results.csv --outdir build/plots
```

### 3. Compile a new program

```bash
python3 scripts/07_predict_and_compile.py --source path/to/program.c \
  --model build/models/randomforest_model.pkl --binary build/program
```

The command generates unoptimized IR, predicts a level, compiles, runs one warm-up and ten measured runs, then writes `build/program.csv`. The CSV records runtime, executable size, compile time, IR generation time, feature extraction time, model loading time, and inference time. C++ sources use `clang++`. Repeat `--compile-arg=FLAG` or `--link-arg=FLAG` to pass flags and `--extra-source` to add support files. Use `--polybench-time` to record PolyBench kernel timing. Use a locally trained checkpoint and fresh binary and report paths for each run.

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

Evaluation uses **leave-one-program-out cross-validation**. The archived dataset covers 30 programs. Each fresh dataset covers the 24 programs that passed output checks.

## Benchmarks

The archived evaluation uses the 30 programs in [PolyBench/C 3.2](https://www.cs.colostate.edu/~pouchet/software/polybench/). The [dataset](datasets/dataset.csv) lists the exact programs. If you already have the upstream archive, pass it to `python3 scripts/setup_polybench.py --archive /path/to/polybench-c-3.2.tar.gz` to install it offline.

## Version 2 pass-selection preview

The pilot uses matching `clang`, `opt`, and `llc` versions under Linux or WSL.

```bash
source .venv/bin/activate
python3 scripts/setup_polybench.py
python3 scripts/run_pass_pilot.py --outdir build/v2/new-run
python3 scripts/run_pass_pilot.py --outdir build/v2/new-repeat --seed 43
```

The default run covers GEMM, Jacobi 2D, and Floyd–Warshall on the small preset. Pass a PolyBench/C 3.2 source path as a positional argument to run one program. Use `--pipelines scripts/v2_vectorization_pipelines.json` to try the [vectorization and unrolling candidates](scripts/v2_vectorization_pipelines.json) around `default<O1>`. Choose a fresh output directory for each run.

The custom candidates share one front-end IR input and the same backend and linker settings. The `opt-O2` control runs LLVM's `default<O2>` pipeline through this route. The `clang-O2` and `clang-O3` baselines compile the benchmark source directly, with the same prebuilt PolyBench support object used for all candidates. The pilot verifies LLVM IR and checks the executable's printed arrays against a direct `-O0` reference before timing.

Each run writes `experiment.json`, `features.csv`, `summary.csv`, and `runtime_results.csv`. In the summary, `timed_as` names the candidate whose timings were used. Custom candidates that produce byte-identical object files share one set of timings. Compile time covers the relevant kernel compilation stages and linking. The runner builds the shared support object once per program and verifies IR in a separate invocation.

The two [default-pipeline runs](results/v2/pilot-02/summary.csv) produced one unique custom object per benchmark. Adding loop vectorization to `default<O1>` reduced Jacobi 2D's median runtime in both [small-input](results/v2/vector-02/summary.csv) runs and the [standard-input check](results/v2/jacobi-standard/summary.csv). On standard inputs the vectorized candidate was within 1% of the matched `default<O2>` control, with a gap smaller than the within-run timing spread. The pilot uses these comparisons to screen candidates for the larger experiment.

## Reproducibility

- The ML and bootstrap seed defaults to 42. Pass the same `--seed` to stages 06 and 08 to change it.
- The benchmark runner rotates optimization-level order over ten measured runs per level after one warm-up. A failed execution or invalid timer output aborts the run. Compiler, CPU, OS, dataset preset, and run count are recorded in `environment.txt`.
- With output verification enabled, the compile stage compares the printed result arrays from each level with those from `-O0`.
- The archived dataset contains all 30 programs. The verified workflow above checks every level and times only programs with four matching, finite outputs. It records every failed check in `output_checks.csv`. The upstream Cholesky kernel, for example, has a singular input and produces non-finite values even at `-O0`. Omit `BENCHMARK_SKIP_INVALID` to make any failed output check stop the experiment.
- Runtime tables use held-out predictions. Compile time and executable size in the evaluation are baseline lookups. Source mode measures the cost of the prediction workflow directly.
- See the [paper](paper/paper.tex), [literature matrix](paper/literature_matrix.md), [paired runtime comparisons](results/paired_comparisons.csv), and [sensitivity analysis](results/sensitivity_analysis.csv) for findings and limitations. The small-input run has its own [output checks](results/small_input_output_checks.csv), [environment record](results/small_input_environment.txt), [model metrics](results/small_input_model_comparison.csv), and [paired runtime comparisons](results/small_input_paired_comparisons.csv).
- To repeat the sensitivity analysis, filter a copy of the archived dataset by removing `cholesky` or the six programs marked non-finite in the small-input output checks. Run stages 06 through 08 on the filtered copy to generate its held-out predictions and comparisons.
- The [standard-input output checks](results/standard_input_output_checks.csv) identify the same six programs. See the [standard-input environment](results/standard_input_environment.txt), [model metrics](results/standard_input_model_comparison.csv), and [paired runtime comparisons](results/standard_input_paired_comparisons.csv). The [small-input dataset](datasets/reproduction/small/dataset.csv) and [standard-input dataset](datasets/reproduction/standard/dataset.csv) each have 960 raw timings alongside them.

To rebuild the paper after regenerating the checked-in plots, run `cd paper && tectonic paper.tex` or use your LaTeX distribution with BibTeX.

## License

The project code is available under the [MIT License](LICENSE). PolyBench/C 3.2 is obtained separately from [upstream](https://www.cs.colostate.edu/~pouchet/software/polybench/) under its own terms.
