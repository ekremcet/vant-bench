#!/bin/sh
# Builds the Stage 1 tools on the harness machine (Ubuntu 24.04, x86_64, root).
# All outputs are below /opt/vant-bench. The relays in /opt/moq are used as they are.
#
#   third_party/opus/build/libopus.so   libopus 1.6.1 with DRED and Deep PLC
#   venv/                               Python environment (numpy, scipy, soundfile, pytest)
#   build/target/release/voicebench     the measurement endpoints
#
# Needs: cmake, a C compiler, curl, and a Rust toolchain (1.94) in /root/.cargo.
set -eu
ROOT=/opt/vant-bench
REPO=$ROOT/repo
OPUS_VERSION=1.6.1
OPUS_SHA256=6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1
mkdir -p "$ROOT/third_party" "$ROOT/build" "$ROOT/tools" "$ROOT/payloads" "$ROOT/packs" "$ROOT/runs"

cd "$ROOT/third_party"
if [ ! -f "opus-$OPUS_VERSION.tar.gz" ]; then
    curl -sSL -o "opus-$OPUS_VERSION.tar.gz" "https://downloads.xiph.org/releases/opus/opus-$OPUS_VERSION.tar.gz"
fi
echo "$OPUS_SHA256  opus-$OPUS_VERSION.tar.gz" | sha256sum -c -
mkdir -p opus
tar xzf "opus-$OPUS_VERSION.tar.gz" -C opus --strip-components=1
cmake -S opus -B opus/build -DOPUS_DRED=ON -DOPUS_DEEP_PLC=ON -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_BUILD_TYPE=Release -DOPUS_BUILD_PROGRAMS=ON > "$ROOT/build/opus-cmake.log" 2>&1
cmake --build opus/build -j "$(nproc)" > "$ROOT/build/opus-build.log" 2>&1
ls -l opus/build/libopus.so

if [ ! -x "$ROOT/tools/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$ROOT/tools" UV_NO_MODIFY_PATH=1 sh
fi
export UV_CACHE_DIR="$ROOT/tools/uv-cache"
"$ROOT/tools/uv" venv "$ROOT/venv" --python /usr/bin/python3 -q
"$ROOT/tools/uv" pip install -q --python "$ROOT/venv/bin/python" numpy scipy soundfile pytest

export PATH="/root/.cargo/bin:$PATH"
cd "$REPO/harness/voicebench"
CARGO_TARGET_DIR="$ROOT/build/target" cargo build --release --locked
"$ROOT/build/target/release/voicebench" version

# Run the native libopus codec tests on this build.
cd "$REPO"
VANT_BENCH_DATA="$ROOT/payloads/audio_data" VANT_BENCH_OPUS_LIB="$ROOT/third_party/opus/build/libopus.so" \
    "$ROOT/venv/bin/python" -m pytest tests/test_opus.py -v
