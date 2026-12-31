#!/bin/sh
# Build libopus 1.6.1 with DRED and Deep PLC as a shared library.
# Output: third_party/opus/build/libopus.dylib (git-ignored).
set -eu

VERSION=1.6.1
SHA256=6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DIR="$ROOT/third_party"
ARCHIVE="$DIR/opus-$VERSION.tar.gz"

mkdir -p "$DIR/opus"
if [ ! -f "$ARCHIVE" ]; then
    # The release archive includes the DNN model data of DRED and Deep PLC.
    curl -sSL -o "$ARCHIVE" "https://downloads.xiph.org/releases/opus/opus-$VERSION.tar.gz"
fi
if command -v shasum >/dev/null 2>&1; then
    echo "$SHA256  $ARCHIVE" | shasum -a 256 -c -
else
    echo "$SHA256  $ARCHIVE" | sha256sum -c -
fi
if [ ! -f "$DIR/opus/CMakeLists.txt" ]; then
    tar xzf "$ARCHIVE" -C "$DIR/opus" --strip-components=1
fi

cmake -S "$DIR/opus" -B "$DIR/opus/build" \
    -DOPUS_DRED=ON -DOPUS_DEEP_PLC=ON -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_BUILD_TYPE=Release -DOPUS_BUILD_PROGRAMS=ON
NPROC=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
cmake --build "$DIR/opus/build" -j "$NPROC"
ls -l "$DIR/opus/build"/libopus.*
