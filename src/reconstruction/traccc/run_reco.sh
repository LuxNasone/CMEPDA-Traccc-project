#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "Usage: $0 gpu <data folder>... [-- extra traccc options]" >&2
    exit 1
fi

backend=$1
shift
case "$backend" in
    gpu) ;;
    *) echo "Backend must be gpu, not '$backend'" >&2; exit 1 ;;
esac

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

n_threads=1
n_gpus=1
for arg in "${extra[@]+"${extra[@]}"}"; do
    case "$arg" in
        --threads=*) n_threads=${arg#--threads=} ;;
        --gpus=*) n_gpus=${arg#--gpus=} ;;
    esac
done
threads_dir="threads_${n_threads}"
if [ "$n_gpus" != 1 ]; then
    threads_dir="${threads_dir}_gpus_${n_gpus}"
fi

app=${PROJECT_BUILD_DIR:-build}/bin/traccc_reco_${backend}
config=${RECO_CONFIG:-src/reconstruction/traccc/reco.conf}
reco_out=${RECO_OUT:-results}/reco_${backend}
results=results/reco/$threads_dir

if [ ! -x "$app" ]; then
    echo "Application not found: $app (run this script from the project folder)" >&2
    exit 1
fi
if [ ! -f "$config" ]; then
    echo "Configuration file not found: $config" >&2
    exit 1
fi
mkdir -p "$results"

conf_options=()
while IFS= read -r line || [ -n "$line" ]; do
    line=${line%%#*}
    line=$(echo "$line" | xargs)
    if [ -n "$line" ]; then
        conf_options+=("$line")
    fi
done < "$config"

failed=()
for folder in "${folders[@]}"; do
    if [ ! -d "$folder" ]; then
        echo "Data folder not found: $folder (skipped)" >&2
        continue
    fi
    data=$(realpath "$folder")
    dataset=$(basename "$data")

    defaults=(
        "--detector-file=$data/toy_detector_geometry.json"
        "--material-file=$data/toy_detector_homogeneous_material.json"
        "--grid-file=$data/toy_detector_surface_grids.json"
        "--digitization-file=$data/toy_digitization.json"
        "--conditions-file=$data/toy_digitization.json"
        "--input-directory=$data/"
        "${conf_options[@]+"${conf_options[@]}"}"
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
    tracks_dir="$run_dir/tracks"
    sp_dir="$run_dir/spacepoints"
    log="$logs_dir/${backend}_reco.log"
    perf="$logs_dir/${backend}_performance.csv"
    mkdir -p "$logs_dir"
    echo "==> $backend on $dataset ($threads_dir)"
    rm -f "$reco_out/performance.csv" "$reco_out"/event*.csv

    status=0
    "$app" "${options[@]}" "${extra[@]+"${extra[@]}"}" 2>&1 | tee "$log" || status=$?

    if [ "$status" -ne 0 ]; then
        echo "FAILED: $backend on $dataset, see $log" >&2
        failed+=("$dataset")
        continue
    fi

    if [ -f "$reco_out/performance.csv" ]; then
        mv "$reco_out/performance.csv" "$perf"
    else
        echo "WARNING: no performance.csv in $reco_out" >&2
    fi

    rm -rf "$tracks_dir" "$sp_dir"
    shopt -s nullglob
    track_files=("$reco_out"/event*-track*.csv)
    sp_files=("$reco_out"/event*-spacepoints.csv)
    shopt -u nullglob
    if [ ${#track_files[@]} -gt 0 ]; then
        mkdir -p "$tracks_dir"
        mv "${track_files[@]}" "$tracks_dir/"
    fi
    if [ ${#sp_files[@]} -gt 0 ]; then
        mkdir -p "$sp_dir"
        mv "${sp_files[@]}" "$sp_dir/"
    fi

    echo "Saved in $run_dir"
done

rmdir "$reco_out" 2> /dev/null || true

if [ ${#failed[@]} -gt 0 ]; then
    echo "Failed datasets: ${failed[*]} (see the logs in $results)" >&2
    exit 1
fi