#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/../../common/run_lib.sh"

if [ $# -lt 1 ]; then
    echo "Usage: $0 <simulated run>... [-- extra traccc options]" >&2
    echo "  <simulated run>: data/<campaign>/simulation/layers_<L>/run_<P>" >&2
    exit 1
fi

parse_arguments "$@"

n_threads=$(extra_value threads 1)
n_gpus=$(extra_value gpus 1)
threads_dir="threads_${n_threads}"
if [ "$n_gpus" != 1 ]; then
    threads_dir="${threads_dir}_gpus_${n_gpus}"
fi

app=${PROJECT_BUILD_DIR:-build}/bin/traccc_reco
config=${RECO_CONFIG:-reconstruction/traccc/traccc.conf}

check_files "$app" "$config"

conf_options=()
while IFS= read -r line || [ -n "$line" ]; do
    line=${line%%#*}
    line=$(echo "$line" | xargs)
    if [ -n "$line" ]; then
        # "key = value" -> "--key=value", the form of the command line
        if [[ "$line" =~ ^([^=]*[^=\ ])\ *=\ *(.*)$ ]]; then
            line="${BASH_REMATCH[1]}=${BASH_REMATCH[2]}"
        fi
        conf_options+=("--${line#--}")
    fi
done < "$config"

failed=()
for folder in "${folders[@]}"; do
    if [ ! -d "$folder" ]; then
        echo "Data folder not found: $folder (skipped)" >&2
        continue
    fi
    data=$(realpath "$folder")
    if [[ ! "$data" =~ ^(.+)/simulation/(layers_[0-9]+)/(run_[0-9]+)$ ]]; then
        echo "Not a <campaign>/simulation/layers_<L>/run_<P> folder: $folder (skipped)" >&2
        failed+=("$folder")
        continue
    fi
    campaign=${BASH_REMATCH[1]}
    layers=${BASH_REMATCH[2]}
    run=${BASH_REMATCH[3]}
    dataset=$(basename "$campaign")/$layers/$run

    defaults=(
        "--detector-file=$data/toy_detector_geometry.json"
        "--material-file=$data/toy_detector_homogeneous_material.json"
        "--grid-file=$data/toy_detector_surface_grids.json"
        "--digitization-file=$data/toy_digitization.json"
        "--conditions-file=$data/toy_digitization.json"
        "--input-directory=$data/"
        "${conf_options[@]+"${conf_options[@]}"}"
    )

    select_options "${defaults[@]}"

    run_dir="$campaign/gpu/$layers/reco_traccc/$threads_dir/$run"
    logs_dir="$run_dir/logs"
    tracks_dir="$run_dir/tracks"
    sp_dir="$run_dir/spacepoints"
    tmp_dir="$run_dir/tmp"
    log="$logs_dir/gpu_reco.log"
    perf="$logs_dir/gpu_performance.csv"
    mkdir -p "$logs_dir"
    echo "==> traccc on $dataset ($threads_dir)"
    rm -rf "$tmp_dir"

    status=0
    "$app" "${options[@]}" "--output=$tmp_dir" "${extra[@]+"${extra[@]}"}" 2>&1 | tee "$log" || status=$?

    if [ "$status" -ne 0 ]; then
        echo "FAILED: traccc on $dataset, see $log" >&2
        rm -rf "$tmp_dir"
        failed+=("$dataset")
        continue
    fi

    if [ -f "$tmp_dir/performance.csv" ]; then
        mv "$tmp_dir/performance.csv" "$perf"
    else
        echo "WARNING: no performance.csv in $tmp_dir" >&2
    fi

    rm -rf "$tracks_dir" "$sp_dir"
    shopt -s nullglob
    track_files=("$tmp_dir"/event*-track*.csv)
    sp_files=("$tmp_dir"/event*-spacepoints.csv)
    shopt -u nullglob
    if [ ${#track_files[@]} -gt 0 ]; then
        mkdir -p "$tracks_dir"
        mv "${track_files[@]}" "$tracks_dir/"
    fi
    if [ ${#sp_files[@]} -gt 0 ]; then
        mkdir -p "$sp_dir"
        mv "${sp_files[@]}" "$sp_dir/"
    fi
    rm -rf "$tmp_dir"

    echo "Saved in $run_dir"
done

report_failed "${failed[@]+"${failed[@]}"}"
