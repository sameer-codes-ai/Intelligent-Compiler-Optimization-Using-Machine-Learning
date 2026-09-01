#!/bin/bash
set -euo pipefail

# Compile all PolyBench benchmarks at O0/O1/O2/O3
# Records compilation time and executable size

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BENCHMARK_DIR="$PROJECT_DIR/benchmarks/polybench"
UTILS_DIR="$BENCHMARK_DIR/utilities"
DATASET_DIR="$PROJECT_DIR/datasets/raw"
BIN_DIR="$DATASET_DIR/binaries"
RESULTS_FILE="$DATASET_DIR/compile_results.csv"

mkdir -p "$DATASET_DIR" "$BIN_DIR"

if [ ! -d "$BENCHMARK_DIR" ]; then
    echo "ERROR: Benchmark directory $BENCHMARK_DIR not found."
    echo "Please download PolyBench/C first (see README.md)."
    exit 1
fi

if [ ! -f "$UTILS_DIR/polybench.c" ]; then
    echo "ERROR: polybench.c not found in $UTILS_DIR"
    exit 1
fi

echo "program,opt_level,compile_time_s,code_size_bytes" > "$RESULTS_FILE"

# Find all benchmark source files (exclude utilities)
BENCHMARKS=$(find "$BENCHMARK_DIR" -name "*.c" \
    -not -path "*/utilities/*" \
    -not -name "polybench.c" | sort)

TOTAL=$(echo "$BENCHMARKS" | wc -l)
COUNT=0

for src_file in $BENCHMARKS; do
    program_name=$(basename "$src_file" .c)
    src_dir=$(dirname "$src_file")
    COUNT=$((COUNT + 1))
    
    echo "[$COUNT/$TOTAL] Processing $program_name..."
    
    for opt_level in O0 O1 O2 O3; do
        out_bin="$BIN_DIR/${program_name}_${opt_level}"
        time_file=$(mktemp)
        
        # Compile with timing
        # Use /usr/bin/time to capture wall-clock seconds to a temp file
        if /usr/bin/time -f "%e" -o "$time_file" \
            clang "-${opt_level}" \
            -I"$UTILS_DIR" -I"$src_dir" \
            -DPOLYBENCH_TIME -DSTANDARD_DATASET \
            "$src_file" "$UTILS_DIR/polybench.c" \
            -o "$out_bin" -lm 2>/dev/null; then
            
            compile_time=$(cat "$time_file")
            code_size=$(stat -c%s "$out_bin" 2>/dev/null || stat -f%z "$out_bin" 2>/dev/null)
            
            echo "$program_name,-${opt_level},$compile_time,$code_size" >> "$RESULTS_FILE"
            echo "  -${opt_level}: ${compile_time}s, ${code_size} bytes"
        else
            echo "  WARNING: Failed to compile $program_name with -${opt_level}"
            echo "$program_name,-${opt_level},FAILED,FAILED" >> "$RESULTS_FILE"
        fi
        
        rm -f "$time_file"
    done
done

echo ""
echo "============================================"
echo "Baseline compilation completed!"
echo "Results: $RESULTS_FILE"
echo "Binaries: $BIN_DIR/"
echo "Total benchmarks: $TOTAL"
echo "============================================"
