#!/usr/bin/env bash
set -euo pipefail

ACTS_URL=https://github.com/acts-project/acts.git
ACTS_COMMIT=b4053980d9107a0b507e72f0f3e5720bc6d4b823

cd "$(dirname "$0")/.."
project=$(pwd)

CUDA_ROOT=${CUDA_ROOT:-/usr/local/cuda-13.0}
BOOST_ROOT=${BOOST_ROOT:-$HOME/local}
BUILD_DIR=${BUILD_DIR:-traccc-build}
INSTALL_DIR=${INSTALL_DIR:-$project/traccc-install}
PROJECT_BUILD_DIR=${PROJECT_BUILD_DIR:-build}
JOBS=${JOBS:-$(nproc)}
RECONFIGURE=${RECONFIGURE:-0}

step() { echo; echo "==> $*"; }
fail() { echo "ERROR: $*" >&2; exit 1; }

if [ ! -d acts/.git ]; then
    [ -e acts ] && fail "acts/ exists but is not a git clone: remove it and run again"
    step "Downloading ACTS at commit ${ACTS_COMMIT:0:12}".
    git init -q acts
    git -C acts remote add origin "$ACTS_URL"
    git -C acts fetch --depth 1 origin "$ACTS_COMMIT"
    git -C acts checkout -q FETCH_HEAD
else
    current=$(git -C acts rev-parse HEAD)
    if [ "$current" != "$ACTS_COMMIT" ]; then
        echo "WARNING: acts/ is at commit ${current:0:12}, the project was" \
             "developed with ${ACTS_COMMIT:0:12}" >&2
    fi
fi

if [ -n "$(git -C acts status --porcelain --untracked-files=no)" ]; then
    echo "WARNING: acts/ has local changes, the project expects it unmodified" \
         "(see them with: git -C acts diff --stat)" >&2
fi

nvcc=$CUDA_ROOT/bin/nvcc
[ -x "$nvcc" ] || fail "no nvcc in $CUDA_ROOT (set CUDA_ROOT to the CUDA installation)"
preset=cuda-fp32
cuda_options=(
    "-DCMAKE_CUDA_COMPILER=$nvcc"
    "-DCUDAToolkit_ROOT=$CUDA_ROOT"
    "-DCMAKE_CUDA_ARCHITECTURES=native"
)
prefix_path="$BOOST_ROOT;$CUDA_ROOT"

if [ ! -f "$BUILD_DIR/CMakeCache.txt" ] || [ "$RECONFIGURE" = 1 ]; then
    step "Configuring traccc in $BUILD_DIR (preset $preset)"
    cmake --preset "$preset" -S acts/Traccc -B "$BUILD_DIR" \
        "${cuda_options[@]}" \
        "-DBoost_ROOT=$BOOST_ROOT" "-DCMAKE_PREFIX_PATH=$prefix_path" \
        -DACTS_USE_SYSTEM_EIGEN3=OFF \
        "-DACTS_CODEGEN_PREBUILT_DIR=$project/prebuilt-codegen" \
        "-DCMAKE_INSTALL_PREFIX=$INSTALL_DIR"
else
    step "Configuration found in $BUILD_DIR (RECONFIGURE=1 to redo it)"
    # The installation folder must be fixed in the configuration: ACTS writes
    # some files to CMAKE_INSTALL_PREFIX and ignores "cmake --install --prefix"
    if ! grep -qx "CMAKE_INSTALL_PREFIX:PATH=$INSTALL_DIR" "$BUILD_DIR/CMakeCache.txt"; then
        step "Setting the installation folder of traccc to $INSTALL_DIR"
        cmake -S acts/Traccc -B "$BUILD_DIR" "-DCMAKE_INSTALL_PREFIX=$INSTALL_DIR"
    fi
fi

step "Compiling traccc in $BUILD_DIR with $JOBS jobs"
cmake --build "$BUILD_DIR" -j "$JOBS"
step "Installing traccc in $INSTALL_DIR"
cmake --install "$BUILD_DIR" > /dev/null

step "Configuring and compiling src/ in $PROJECT_BUILD_DIR"
cmake -S src -B "$PROJECT_BUILD_DIR" \
    "-DCMAKE_PREFIX_PATH=$INSTALL_DIR;$prefix_path"
cmake --build "$PROJECT_BUILD_DIR" -j "$JOBS"

step "Done. Programs in $PROJECT_BUILD_DIR/bin:"
programs=(traccc_toy_mc traccc_reco_gpu traccc_hough_reco)
for program in "${programs[@]}"; do
    ls -l "$PROJECT_BUILD_DIR/bin/$program" 2>/dev/null || echo "  (missing: $program)"
done