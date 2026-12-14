#!/usr/bin/env bash
# Usage: ./run_all.sh [--output results.csv] [--reps 50] [--workers 4] [noise/mean options]
set -euo pipefail

output=results.csv
if [[ ${1:-} == --output ]]; then
    output=$2
    shift 2
fi

script="$(dirname "$0")/intrinsic_sdid_sim_vector.py"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: $0 [--output results.csv] [--reps 50] [--workers 4] [noise/mean options]"
    echo "Runs all 48 settings. Use python3 $script --help for noise and mean options."
    exit 0
fi

config="${output%.csv}_config.txt"
temp=$(mktemp -d "${output}.XXXXXX")
trap 'rm -f "$temp/results.csv" "$temp/results_config.txt"; rmdir "$temp"' EXIT

for psi in 1 0; do
    for units in 50 200 1000; do
        for periods in 5 10; do
            for post in 1 2; do
                for share in 0.1 0.5; do
                    python3 -B "$script" "$@" --psi "$psi" --units "$units" \
                        --periods "$periods" --post-periods "$post" \
                        --treated-share "$share" --append-to "$temp/results.csv"
                done
            done
        done
    done
done

mv "$temp/results.csv" "$output"
mv "$temp/results_config.txt" "$config"
echo "Wrote $output and $config"
