#!/usr/bin/env bash
set -euo pipefail

config=simulation/simulation.conf
if [ $# -gt 0 ] && [[ "$1" != *=* ]]; then
    config=$1
    shift
fi
overrides=("$@")

toy_mc=$PWD/${PROJECT_BUILD_DIR:-build}/bin/toy_mc
digitizer=$PWD/simulation/digitization/toy_digitize.py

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
toy_mc_value() {
    printf '%s\n' "$entries" | awk -F'\t' -v k="$1" '$1 == "toy_mc" && $2 == k { print $3 }'
}
seed=$(common seed)
campaign=$(common output-directory)
thickness=$(common thickness-um)
if [ -z "$seed" ] || [ -z "$campaign" ] || [ -z "$thickness" ]; then
    echo "The [common] section must contain seed, output-directory and thickness-um" >&2
    exit 1
fi
layers=$(toy_mc_value barrel)
particles=$(toy_mc_value gen-nparticles)
if ! [[ "$layers" =~ ^[0-9]+$ && "$particles" =~ ^[0-9]+$ ]]; then
    echo "The [toy_mc] section must contain barrel and gen-nparticles, as integers" >&2
    exit 1
fi

# data/<campaign>/simulation/layers_<L>/run_<P>, the structure read by the report
out_dir=${campaign%/}/simulation/layers_$layers/run_$particles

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
    echo "thickness-um = $thickness"
    echo "output-directory = $out_dir"
} > "$toy_conf"
{
    echo "# Written by run_simulation.sh from $config"
    printf '%s\n' "$entries" | awk -F'\t' '$1 == "digitization" { print $2 " = " $3 }'
    echo "seed = $seed"
    echo "thickness-um = $thickness"
} > "$digi_conf"

echo "==> Simulation: $out"
(cd "$out" && TRACCC_TEST_DATA_DIR=$data_root "$toy_mc" "$toy_conf")

echo "==> Digitization: $out"
mkdir -p logs
python3 "$digitizer" "$out" --config "$digi_conf" \
    --log-file "logs/toy_digitize_${out_dir//\//_}.log"

echo "Done: events, detector files and cells in $out"

