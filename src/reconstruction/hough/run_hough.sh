#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <traccc run folder>... [-- extra traccc_hough_reco options]" >&2
    exit 1
fi

folders=()
extra=()
while [ $# -gt 0 ]; do
    if [ "$1" = "--" ]; then
        shift
        extra=("$@")
        break
    fi
    folders+=("$1")
    shift
done

threads_dir="threads_1"
for arg in "${extra[@]+"${extra[@]}"}"; do
    case "$arg" in
        --threads=*) threads_dir="threads_${arg#--threads=}" ;;
    esac
done

app=${PROJECT_BUILD_DIR:-build}/bin/traccc_hough_reco
config=${HOUGH_CONFIG:-src/reconstruction/hough/hough.conf}
results=${HOUGH_RESULTS:-results/reco_hough}/$threads_dir

if [ ! -x "$app" ]; then
    echo "Application not found: $app (run this script from the project folder)" >&2
    exit 1
fi
if [ ! -f "$config" ]; then
    echo "Configuration file not found: $config" >&2
    exit 1
fi
mkdir -p "$results"

failed=()
for folder in "${folders[@]}"; do
    if [ ! -d "$folder" ]; then
        echo "Data folder not found: $folder (skipped)" >&2
        continue
    fi
    data=$(realpath "$folder")
    if [ -d "$data/spacepoints" ]; then
        sp_dir="$data/spacepoints"
        dataset=$(basename "$data")
    elif [ "$(basename "$data")" = "spacepoints" ]; then
        sp_dir="$data"
        dataset=$(basename "$(dirname "$data")")
    else
        echo "No spacepoints/ in $folder (run run_reco.sh with --write-spacepoints; skipped)" >&2
        continue
    fi

    defaults=(
        "--input-directory=$sp_dir"
        "--config=$config"
    )

    options=()
    for default in "${defaults[@]}"; do
        key=${default%%=*}
        overridden=false
        for arg in "${extra[@]+"${extra[@]}"}"; do
            if [ "${arg%%=*}" = "$key" ]; then
                overridden=true
            fi
        done
        if [ "$overridden" = false ]; then
            options+=("$default")
        fi
    done

    run_dir="$results/$dataset"
    logs_dir="$run_dir/logs"
    tracks_dir="$run_dir/hough"
    log="$logs_dir/hough_reco.log"
    mkdir -p "$logs_dir"
    echo "==> hough on $dataset ($threads_dir)"
    rm -rf "$tracks_dir"

    status=0
    "$app" "${options[@]}" "--output=$tracks_dir" "${extra[@]+"${extra[@]}"}" 2>&1 | tee "$log" || status=$?

    if [ "$status" -ne 0 ]; then
        echo "FAILED: hough on $dataset, see $log" >&2
        failed+=("$dataset")
        continue
    fi 

    if [ -f "$tracks_dir/performance.csv" ]; then
        mv "$tracks_dir/performance.csv" "$logs_dir/hough_performance.csv"
    else
        echo "WARNING: no performance.csv in $tracks_dir" >&2
    fi

    echo "Saved in $run_dir"
done

if [ ${#failed[@]} -gt 0 ]; then
    echo "Failed datasets: ${failed[*]} (see the logs in $results)" >&2
    exit 1
fi
