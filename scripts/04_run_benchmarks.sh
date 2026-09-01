#!/bin/bash
set -euo pipefail

# Run all compiled benchmarks and measure execution time
# Each benchmark is run multiple times for statistical reliability

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DATASET_DIR="$PROJECT_DIR/datasets/raw"
BIN_DIR="$DATASET_DIR/binaries"
RESULTS_FILE="$DATASET_DIR/runtime_results.csv"

NUM_WARMUP=1
NUM_RUNS=10

if [ ! -d "$BIN_DIR" ]; then
    echo "ERROR: Binary directory $BIN_DIR not found."
    echo "Run 01_compile_baselines.sh first."
    exit 1
fi

echo "program,opt_level,run,runtime_s" > "$RESULTS_FILE"

mapfile -t BINARIES < <(find "$BIN_DIR" -type f -executable | sort)
TOTAL=${#BINARIES[@]}
if [ "$TOTAL" -eq 0 ]; then
    echo "ERROR: No executable binaries found in $BIN_DIR"
    exit 1
fi

COUNT=0

echo "Running $TOTAL binaries ($NUM_WARMUP warmup + $NUM_RUNS measured runs each)..."
echo ""

for binary in "${BINARIES[@]}"; do
    bin_name=$(basename "$binary")
    # Parse program name and opt level from filename (e.g., gemm_O3 -> program=gemm, opt_level=O3)
    program_name=$(echo "$bin_name" | sed -E 's/_O[0-3]$//')
    opt_level=$(echo "$bin_name" | grep -oE 'O[0-3]$' || echo "unknown")
    COUNT=$((COUNT + 1))
    
    echo "[$COUNT/$TOTAL] $program_name (-$opt_level)..."
    
    # Warmup runs (discard output)
    for ((w=1; w<=NUM_WARMUP; w++)); do
        timeout 60 "$binary" > /dev/null 2>&1 || true
    done
    
    # Measured runs
    # PolyBench with -DPOLYBENCH_TIME prints execution time to stderr
    for ((r=1; r<=NUM_RUNS; r++)); do
        # PolyBench prints timing to stdout/stderr in format: X.XXXXXX
        runtime=$(timeout 60 "$binary" 2>&1 | grep -oE '^[0-9]+\.[0-9]+' | head -1 || echo "")
        
        if [ -z "$runtime" ]; then
            # Fallback: use /usr/bin/time
            time_file=$(mktemp)
            /usr/bin/time -f "%e" -o "$time_file" timeout 60 "$binary" > /dev/null 2>&1 || true
            runtime=$(cat "$time_file" | tr -d '[:space:]' || echo "FAILED")
            rm -f "$time_file"
        fi
        
        if [ -z "$runtime" ] || [ "$runtime" = "FAILED" ]; then
            runtime="0.0"
        fi
        
        echo "$program_name,$opt_level,$r,$runtime" >> "$RESULTS_FILE"
    done
    
    echo "  Done"
done

echo ""
echo "============================================"
echo "Benchmark execution completed!"
echo "Results: $RESULTS_FILE"
echo "Warmup runs: $NUM_WARMUP"
echo "Measured runs: $NUM_RUNS"
echo "Total binaries: $TOTAL"
echo "============================================"
