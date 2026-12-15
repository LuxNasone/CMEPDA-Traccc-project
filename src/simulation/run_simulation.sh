#!/usr/bin/env bash
set -euo pipefail

config=src/simulation/simulation.conf
if [ $# -gt 0 ] && [[ "$1" != *=* ]]; then
    config=$1
    shift
fi
overrides=("$@")

toy_mc=$PWD/${PROJECT_BUILD_DIR:-build}/bin/traccc_toy_mc
digitizer=$PWD/src/digitization/toy_digitize.py

if [ ! -f "$config" ]; then
    echo "Configuration file not found: $config" >&2
    exit 1
fi
if [ ! -x "$toy_mc" ]; then
    echo "Application not found: $toy_mc (run this script from the project folder)" >&2
    exit 1
fi

entries=$(awk '
    { sub(/#.*/, ""); gsub(/^[ \t]+|[ \t\r]+$/, "") }
    $0 == "" { next }
    /^\[.*\]$/ { section = substr($0, 2, length($0) - 2); next }
    {
        eq = index($0, "=")
        if (eq == 0 || section == "") {
            printf "Invalid line (outside a section or without =): %s\n", $0 > "/dev/stderr"
            exit 1
        }
        key = substr($0, 1, eq - 1); value = substr($0, eq + 1)
        gsub(/[ \t]+$/, "", key); gsub(/^[ \t]+/, "", value)
        print section "\t" key "\t" value
    }' "$config")

for override in "${overrides[@]+"${overrides[@]}"}"; do
    if [[ "$override" != *=* ]]; then
        echo "Invalid option (expected key=value): $override" >&2
        exit 1
    fi
    key=${override%%=*}
    value=${override#*=}
    if ! printf '%s\n' "$entries" | cut -f2 | grep -qxF "$key"; then
        echo "Unknown key: $key (it is not in $config)" >&2
        exit 1
    fi
    entries=$(printf '%s\n' "$entries" |
        awk -F'\t' -v OFS='\t' -v k="$key" -v v="$value" '$2 == k { $3 = v } { print }')
done

common() {
    printf '%s\n' "$entries" | awk -F'\t' -v k="$1" '$1 == "common" && $2 == k { print $3 }'
}
seed=$(common seed)
out_dir=$(common output-directory)
if [ -z "$seed" ] || [ -z "$out_dir" ]; then
    echo "The [common] section must contain seed and output-directory" >&2
    exit 1
fi

data_root=$PWD/data
out=$data_root/$out_dir
mkdir -p "$out"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
toy_conf=$tmp/toy_mc.conf
digi_conf=$tmp/toy_digitization.conf
{
    echo "# Written by run_simulation.sh from $config"
    printf '%s\n' "$entries" | awk -F'\t' '$1 == "toy_mc" { print $2 " = " $3 }'
    echo "seed = $seed"
    echo "output-directory = $out_dir"
} > "$toy_conf"
{
    echo "# Written by run_simulation.sh from $config"
    printf '%s\n' "$entries" | awk -F'\t' '$1 == "digitization" { print $2 " = " $3 }'
    echo "seed = $seed"
} > "$digi_conf"

echo "==> Simulation: $out"
(cd "$out" && TRACCC_TEST_DATA_DIR=$data_root "$toy_mc" "$toy_conf")

echo "==> Digitization: $out"
mkdir -p logs
python3 "$digitizer" "$out" --config "$digi_conf" \
    --log-file "logs/toy_digitize_$(basename "$out").log"

echo "Done: events, detector files and cells in $out"

