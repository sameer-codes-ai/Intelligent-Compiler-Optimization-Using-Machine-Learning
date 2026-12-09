#!/bin/bash
set -euo pipefail

# Generate LLVM IR (.ll) for all PolyBench benchmarks
# IR is generated at -O0 (unoptimized) to capture inherent program characteristics

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BENCHMARK_DIR="$PROJECT_DIR/benchmarks/polybench"

if [ ! -d "$BENCHMARK_DIR" ]; then
    # Look for any polybench directory under benchmarks/
    ALT_DIR=$(find "$PROJECT_DIR/benchmarks" -maxdepth 1 -type d -name "polybench*" 2>/dev/null | head -n 1 || true)
    if [ -n "$ALT_DIR" ] && [ -d "$ALT_DIR" ]; then
        BENCHMARK_DIR="$ALT_DIR"
    fi
fi

UTILS_DIR="$BENCHMARK_DIR/utilities"
IR_DIR="${BENCHMARK_OUTPUT_DIR:-$PROJECT_DIR/datasets/raw}/ir"
DATASET_SIZE="${BENCHMARK_DATASET_SIZE:-STANDARD_DATASET}"
EXCLUDED="${BENCHMARK_EXCLUDE:-}"

mkdir -p "$IR_DIR"

if [ ! -d "$BENCHMARK_DIR" ]; then
    echo "ERROR: Benchmark directory not found at $BENCHMARK_DIR."
    echo "Run python3 scripts/setup_polybench.py to install the benchmark sources."
    exit 1
fi

mapfile -t BENCHMARK_FILES < <(find "$BENCHMARK_DIR" -name "*.c" \
    -not -path "*/utilities/*" \
    -not -name "polybench.c" | sort)

TOTAL=${#BENCHMARK_FILES[@]}
if [ "$TOTAL" -eq 0 ]; then
    echo "ERROR: No benchmark .c files found in $BENCHMARK_DIR"
    exit 1
fi

COUNT=0
SUCCESS=0
FAILED=0

echo "Generating LLVM IR for $TOTAL benchmarks..."
echo ""

for src_file in "${BENCHMARK_FILES[@]}"; do
    program_name=$(basename "$src_file" .c)
    if [[ ",$EXCLUDED," == *",$program_name,"* ]]; then
        continue
    fi
    src_dir=$(dirname "$src_file")
    COUNT=$((COUNT + 1))
    
    out_ll="$IR_DIR/${program_name}.ll"
    
    # Generate unoptimized LLVM IR for the benchmark kernel
    # We compile the single benchmark source file with header includes
    if clang -S -emit-llvm -O0 \
        -I"$UTILS_DIR" -I"$src_dir" \
        "-D$DATASET_SIZE=" \
        "$src_file" \
        -o "$out_ll" 2>/dev/null; then
        
        ir_lines=$(wc -l < "$out_ll")
        echo "[$COUNT/$TOTAL] $program_name -> $ir_lines lines"
        SUCCESS=$((SUCCESS + 1))
    else
        # If there's an error, print clang output for debugging
        echo "[$COUNT/$TOTAL] FAILED: $program_name"
        clang -S -emit-llvm -O0 -I"$UTILS_DIR" -I"$src_dir" "-D$DATASET_SIZE=" "$src_file" -o "$out_ll" || true
        FAILED=$((FAILED + 1))
    fi
done

echo ""
echo "============================================"
echo "LLVM IR generation completed!"
echo "Output directory: $IR_DIR/"
echo "Success: $SUCCESS / $COUNT"
if [ "$FAILED" -gt 0 ]; then
    echo "Failed: $FAILED"
    exit 1
fi
echo "============================================"
