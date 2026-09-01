#!/bin/bash
set -euo pipefail

# Generate LLVM IR (.ll) for all PolyBench benchmarks
# IR is generated at -O0 (unoptimized) to capture inherent program characteristics

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BENCHMARK_DIR="$PROJECT_DIR/benchmarks/polybench"
UTILS_DIR="$BENCHMARK_DIR/utilities"
IR_DIR="$PROJECT_DIR/datasets/raw/ir"

mkdir -p "$IR_DIR"

if [ ! -d "$BENCHMARK_DIR" ]; then
    echo "ERROR: Benchmark directory $BENCHMARK_DIR not found."
    exit 1
fi

BENCHMARKS=$(find "$BENCHMARK_DIR" -name "*.c" \
    -not -path "*/utilities/*" \
    -not -name "polybench.c" | sort)

TOTAL=$(echo "$BENCHMARKS" | wc -l)
COUNT=0
SUCCESS=0
FAILED=0

echo "Generating LLVM IR for $TOTAL benchmarks..."
echo ""

for src_file in $BENCHMARKS; do
    program_name=$(basename "$src_file" .c)
    src_dir=$(dirname "$src_file")
    COUNT=$((COUNT + 1))
    
    out_ll="$IR_DIR/${program_name}.ll"
    
    # Generate unoptimized LLVM IR
    # We use -O0 to capture the inherent program structure before any optimization
    if clang -S -emit-llvm -O0 \
        -I"$UTILS_DIR" -I"$src_dir" \
        -DSTANDARD_DATASET \
        "$src_file" "$UTILS_DIR/polybench.c" \
        -o "$out_ll" 2>/dev/null; then
        
        ir_lines=$(wc -l < "$out_ll")
        echo "[$COUNT/$TOTAL] $program_name -> $ir_lines lines"
        SUCCESS=$((SUCCESS + 1))
    else
        echo "[$COUNT/$TOTAL] FAILED: $program_name"
        FAILED=$((FAILED + 1))
    fi
done

echo ""
echo "============================================"
echo "LLVM IR generation completed!"
echo "Output directory: $IR_DIR/"
echo "Success: $SUCCESS / $TOTAL"
if [ "$FAILED" -gt 0 ]; then
    echo "Failed: $FAILED"
fi
echo "============================================"
