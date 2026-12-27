# Functions shared by the reconstruction scripts (run_traccc.sh, run_hough.sh).
# To be loaded with source, not executed.

# Splits "<folder>... [-- option...]" into the arrays folders and extra
parse_arguments() {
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
}

# extra_value <name> <default>: value of --<name>=<value> in extra (the last one), or the default
extra_value() {
    local value=$2 arg
    for arg in "${extra[@]+"${extra[@]}"}"; do
        case "$arg" in
            "--$1="*) value=${arg#*=} ;;
        esac
    done
    echo "$value"
}

# check_files <program> <configuration>: stops the script if one is missing
check_files() {
    if [ ! -x "$1" ]; then
        echo "Application not found: $1 (run this script from the project folder)" >&2
        exit 1
    fi
    if [ ! -f "$2" ]; then
        echo "Configuration file not found: $2" >&2
        exit 1
    fi
}

# select_options <default option>...: fills the array options with the defaults that extra does not replace
select_options() {
    local default arg overridden
    options=()
    for default in "$@"; do
        overridden=false
        for arg in "${extra[@]+"${extra[@]}"}"; do
            if [ "${arg%%=*}" = "${default%%=*}" ]; then
                overridden=true
            fi
        done
        if [ "$overridden" = false ]; then
            options+=("$default")
        fi
    done
}

# report_failed <dataset>...: stops the script with an error if there is any
report_failed() {
    if [ $# -gt 0 ]; then
        echo "Failed datasets: $*" >&2
        exit 1
    fi
}
