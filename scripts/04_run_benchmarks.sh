#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DATASET_DIR="${BENCHMARK_OUTPUT_DIR:-$PROJECT_DIR/datasets/raw}"
BIN_DIR="$DATASET_DIR/binaries"
COMPILE_RESULTS="$DATASET_DIR/compile_results.csv"
RESULTS_FILE="$DATASET_DIR/runtime_results.csv"
NUM_RUNS=${BENCHMARK_RUNS:-10}
RUN_TIMEOUT=${BENCHMARK_TIMEOUT:-60}
LEVELS=(O0 O1 O2 O3)

if [[ ! "$NUM_RUNS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: BENCHMARK_RUNS must be a positive integer." >&2
    exit 1
fi
if [ ! -s "$COMPILE_RESULTS" ]; then
    echo "ERROR: No compilation records. Run 01_compile_baselines.sh first." >&2
    exit 1
fi
if [ -f "$DATASET_DIR/environment.txt" ] && ! grep -qx 'compile_complete=1' "$DATASET_DIR/environment.txt"; then
    echo "ERROR: The compilation stage did not complete successfully." >&2
    exit 1
fi

if [ -f "$DATASET_DIR/environment.txt" ] && grep -qx 'verify_output=1' "$DATASET_DIR/environment.txt"; then
    checks="$DATASET_DIR/output_checks.csv"
    if [ ! -s "$checks" ]; then
        echo "ERROR: No output verification results. Run 01_compile_baselines.sh first." >&2
        exit 1
    fi
    if ! grep -qx 'skip_invalid_output=1' "$DATASET_DIR/environment.txt" &&
       awk -F, 'NR > 1 && $3 != "pass" {failed=1} END {exit !failed}' "$checks"; then
        echo "ERROR: Output verification failed. See $checks." >&2
        exit 1
    fi
    mapfile -t programs < <(awk -F, 'NR > 1 {count[$1]++; if ($3 == "pass") pass[$1]++}
        END {for (name in count) if (count[name] == 4 && pass[name] == 4) print name}' "$checks" | sort)
else
    mapfile -t programs < <(awk -F, 'NR > 1 {count[$1]++}
        END {for (name in count) if (count[name] == 4) print name}' "$COMPILE_RESULTS" | sort)
fi
if [ "${#programs[@]}" -eq 0 ]; then
    echo "ERROR: No programs with four eligible optimization levels." >&2
    exit 1
fi

temporary_results=$(mktemp "$DATASET_DIR/runtime_results.XXXXXX")
trap 'rm -f "$temporary_results"' EXIT
echo "program,opt_level,run,runtime_s" > "$temporary_results"
echo "Timing ${#programs[@]} programs at four levels with $NUM_RUNS measured runs each."

for program in "${programs[@]}"; do
    echo "  $program"
    for level in "${LEVELS[@]}"; do
        if ! timeout "$RUN_TIMEOUT" "$BIN_DIR/${program}_${level}" >/dev/null; then
            echo "ERROR: Warm-up failed for $program -$level." >&2
            exit 1
        fi
    done
    for ((run=1; run<=NUM_RUNS; run++)); do
        # Rotate execution order between rounds to balance run-position effects.
        for ((position=0; position<4; position++)); do
            level=${LEVELS[$(((run - 1 + position) % 4))]}
            if ! runtime=$(timeout "$RUN_TIMEOUT" "$BIN_DIR/${program}_${level}"); then
                echo "ERROR: $program -$level failed or timed out on run $run." >&2
                exit 1
            fi
            if [[ ! "$runtime" =~ ^[0-9]+\.[0-9]+$ || ! "$runtime" =~ [1-9] ]]; then
                echo "ERROR: Invalid PolyBench kernel timing for $program -$level on run $run." >&2
                exit 1
            fi
            echo "$program,$level,$run,$runtime" >> "$temporary_results"
        done
    done
done

mv "$temporary_results" "$RESULTS_FILE"
printf 'warmups_per_binary=1\nmeasured_runs_per_binary=%s\ntiming_method=polybench_kernel\n' \
    "$NUM_RUNS" >> "$DATASET_DIR/environment.txt"
echo "Runtime measurements saved to $RESULTS_FILE"
