#!/bin/bash
set -euo pipefail

# Compile all PolyBench benchmarks at O0/O1/O2/O3
# Records compilation time and executable size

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
DATASET_DIR="${BENCHMARK_OUTPUT_DIR:-$PROJECT_DIR/datasets/raw}"
BIN_DIR="$DATASET_DIR/binaries"
RESULTS_FILE="$DATASET_DIR/compile_results.csv"
DATASET_SIZE="${BENCHMARK_DATASET_SIZE:-STANDARD_DATASET}"
VERIFY_OUTPUT="${BENCHMARK_VERIFY_OUTPUT:-0}"
EXCLUDED="${BENCHMARK_EXCLUDE:-}"
SKIP_INVALID="${BENCHMARK_SKIP_INVALID:-0}"

mkdir -p "$DATASET_DIR" "$BIN_DIR"

if [ ! -d "$BENCHMARK_DIR" ]; then
    echo "ERROR: Benchmark directory not found at $BENCHMARK_DIR or under $PROJECT_DIR/benchmarks."
    echo "Run python3 scripts/setup_polybench.py to install the benchmark sources."
    exit 1
fi

if [ ! -f "$UTILS_DIR/polybench.c" ]; then
    echo "ERROR: polybench.c not found in $UTILS_DIR"
    exit 1
fi

{
    printf 'benchmark_suite=PolyBench/C 3.2\ndataset_preset=%s\n' "$DATASET_SIZE"
    printf 'excluded_programs=%s\n' "$EXCLUDED"
    printf 'verify_output=%s\nskip_invalid_output=%s\n' "$VERIFY_OUTPUT" "$SKIP_INVALID"
    printf 'compile_flags=-DPOLYBENCH_TIME -D%s= -lm\n' "$DATASET_SIZE"
    date -u +started_utc=%FT%TZ
    clang --version
    uname -sr
    lscpu | awk -F: '/^Model name:/ {print; exit}'
} > "$DATASET_DIR/environment.txt"
echo "program,opt_level,compile_time_s,code_size_bytes" > "$RESULTS_FILE"
if [ "$VERIFY_OUTPUT" = "1" ]; then
    echo "program,opt_level,status,output_sha256" > "$DATASET_DIR/output_checks.csv"
    # PolyBench/C 3.2 enables its result dump when argc > 42 and argv[0] is empty.
    # Trigger it on the same binary used for timing and capture only the result stream.
    dump_args=()
    for ((argument=0; argument<43; argument++)); do
        dump_args+=(dump)
    done
fi

# Find all benchmark source files (exclude utilities) safely handling spaces in path
mapfile -t BENCHMARK_FILES < <(find "$BENCHMARK_DIR" -name "*.c" \
    -not -path "*/utilities/*" \
    -not -name "polybench.c" | sort)

TOTAL=${#BENCHMARK_FILES[@]}
if [ "$TOTAL" -eq 0 ]; then
    echo "ERROR: No benchmark .c files found in $BENCHMARK_DIR"
    exit 1
fi

COUNT=0
FAILED_CHECKS=0

for src_file in "${BENCHMARK_FILES[@]}"; do
    program_name=$(basename "$src_file" .c)
    if [[ ",$EXCLUDED," == *",$program_name,"* ]]; then
        continue
    fi
    src_dir=$(dirname "$src_file")
    COUNT=$((COUNT + 1))
    
    echo "[$COUNT/$TOTAL] Processing $program_name..."
    reference_hash=""
    for opt_level in O0 O1 O2 O3; do
        out_bin="$BIN_DIR/${program_name}_${opt_level}"
        time_file=$(mktemp)
        
        # Compile with timing
        # Use /usr/bin/time to capture wall-clock seconds to a temp file
        if /usr/bin/time -f "%e" -o "$time_file" \
            clang "-${opt_level}" \
            -I"$UTILS_DIR" -I"$src_dir" \
            -DPOLYBENCH_TIME "-D$DATASET_SIZE=" \
            "$src_file" "$UTILS_DIR/polybench.c" \
            -o "$out_bin" -lm; then
            
            compile_time=$(cat "$time_file" | tr -d '[:space:]')
            code_size=$(stat -c%s "$out_bin" 2>/dev/null || stat -f%z "$out_bin" 2>/dev/null)
            
            echo "$program_name,$opt_level,$compile_time,$code_size" >> "$RESULTS_FILE"
            echo "  -$opt_level: ${compile_time}s, ${code_size} bytes"
        else
            rm -f "$time_file"
            echo "ERROR: Failed to compile $program_name with -$opt_level" >&2
            exit 1
        fi
        rm -f "$time_file"

        if [ "$VERIFY_OUTPUT" = "1" ]; then
            check_file=$(mktemp)
            status=pass
            digest=""
            if ! timeout 120 bash -c 'binary=$1; shift; exec -a "" "$binary" "$@"' \
                _ "$out_bin" "${dump_args[@]}" >/dev/null 2>"$check_file" || [ ! -s "$check_file" ]; then
                status=execution_failed
            elif LC_ALL=C grep -Eiq '(^|[[:space:]])[-+]?(nan|inf(inity)?)([[:space:]]|$)' "$check_file"; then
                status=non_finite_output
            else
                digest=$(sha256sum "$check_file")
                digest=${digest%% *}
                if [ "$opt_level" = "O0" ]; then
                    reference_hash=$digest
                elif [ -z "$reference_hash" ]; then
                    status=invalid_reference
                elif [ "$digest" != "$reference_hash" ]; then
                    status=output_mismatch
                fi
            fi
            rm -f "$check_file"
            if [ "$status" != "pass" ]; then
                echo "Output check for $program_name -$opt_level: $status" >&2
                FAILED_CHECKS=$((FAILED_CHECKS + 1))
            fi
            echo "$program_name,$opt_level,$status,$digest" >> "$DATASET_DIR/output_checks.csv"
        fi
    done
done

if [ "$COUNT" -eq 0 ]; then
    echo "ERROR: No programs selected for compilation." >&2
    exit 1
fi
if [ "$FAILED_CHECKS" -gt 0 ] && [ "$SKIP_INVALID" != "1" ]; then
    echo "ERROR: $FAILED_CHECKS output checks failed. See $DATASET_DIR/output_checks.csv." >&2
    exit 1
fi
printf 'compile_complete=1\noutput_check_failures=%s\n' "$FAILED_CHECKS" >> "$DATASET_DIR/environment.txt"

echo ""
echo "============================================"
echo "Baseline compilation completed!"
echo "Results: $RESULTS_FILE"
echo "Binaries: $BIN_DIR/"
echo "Compiled benchmarks: $COUNT"
echo "============================================"
