#!/bin/bash
# Build PySuperTuxKart2 0.7.4 with the camera patch and install it into the project's .venv, for collections that
# write the mask labels.
# usage: bash tools/setup/build_pystk2_camera.sh [build folder, default runs/pystk2_camera]
#
# The official wheel that uv.lock installs never fills players[i].camera, so kartbridge.env.seg_labels cannot
# unproject the depth buffer and a collection that writes masks stops at its first frame. Training on the released
# collection v2, which holds the masks, and every evaluation work on the official wheel. This script:
#   1. downloads the source archive of 0.7.4 from PyPI and checks its SHA-256;
#   2. patches pystk_cpp/state.cpp with tools/setup/patch_pystk2.py;
#   3. builds a wheel, 15 to 25 minutes on 8 cores, and installs it into .venv without touching any other package.
# It needs the packages pystk2 builds with on Ubuntu:
#   sudo apt-get install build-essential cmake git pkg-config zlib1g-dev clang libbluetooth-dev libcurl4-gnutls-dev \
#     libfreetype6-dev libharfbuzz-dev libjpeg-dev libogg-dev libopenal-dev libpng-dev libsdl2-dev libvorbis-dev \
#     libegl-dev libgl-dev
# `uv sync` and a plain `uv run` put the official wheel back: run collections with `uv run --no-sync`, and run this
# script again after a sync.
set -euo pipefail
cd "$(dirname "$0")/../.."
build=${1:-runs/pystk2_camera}
url=https://files.pythonhosted.org/packages/2f/29/1c1055e68dcf27f54429d6be928bfd9732e22087d65c108a012cf94d2626/pysupertuxkart2-0.7.4.tar.gz
sha256=4b806f9ed12400d3ee08f914abd2bc8114828aa8cd79ddd1bf2a015676c03819
for tool in cmake pkg-config c++; do
  command -v $tool >/dev/null || { echo "$tool is missing: install the packages listed at the top of $0"; exit 1; }
done
[ -d .venv ] || { echo "no .venv here: run uv sync --locked first"; exit 1; }

mkdir -p $build/wheels
archive=$build/pysupertuxkart2-0.7.4.tar.gz
[ -f $archive ] || curl -sSL -o $archive $url
echo "$sha256  $archive" | sha256sum -c --quiet || { echo "$archive is not the release's source archive"; exit 1; }
src=$build/pysupertuxkart2-0.7.4
[ -d $src ] || tar xzf $archive -C $build
python3 tools/setup/patch_pystk2.py $src/pystk_cpp/state.cpp

wheel=$(ls $build/wheels/pysupertuxkart2-0.7.4-*.whl 2>/dev/null | head -1 || true)
if [ -z "$wheel" ] || [ $src/pystk_cpp/state.cpp -nt "$wheel" ]; then
  rm -f $build/wheels/*.whl
  # NO_SHADERC: shaderc is only for the Vulkan renderer, and pystk2 renders with OpenGL. The other options are
  # pystk2's own (its pyproject.toml), repeated because CMAKE_ARGS replaces them.
  CMAKE_ARGS="-DNO_SHADERC=on -DBUILD_RECORDER=0 -DCHECK_ASSETS=off -DUSE_WIIUSE=off -DUSE_CRYPTO_OPENSSL=off -DUSE_SQLITE3=off" \
    CMAKE_BUILD_PARALLEL_LEVEL=$(nproc) uv build --wheel --out-dir $build/wheels $src
  wheel=$(ls $build/wheels/pysupertuxkart2-0.7.4-*.whl | head -1)
fi
uv pip install --no-deps --reinstall "$wheel"
echo "installed $wheel; run collections that write masks with: uv run --no-sync python -m kartbridge.data.collect ..."
