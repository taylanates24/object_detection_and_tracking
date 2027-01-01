#!/usr/bin/env bash
# Build FFmpeg, OpenCV and GoogleTest, which the C++ version needs, into one folder.
#
#   cpp/libraries.sh folder
#
# Name the folder in SORT_LIBRARIES to build the program. FFmpeg and OpenCV are those
# of the Python package opencv-python-headless, so both versions read, draw and write
# the same frames. FFmpeg is built with its LGPL parts only, and with NVENC, the video
# encoder of NVIDIA, which that package lacks. Building it needs no NVIDIA software:
# FFmpeg gets the headers of nv-codec-headers (MIT) and loads the driver when it runs.
#
# Needs curl, cmake, ninja, a C++ compiler, make, nasm and pkg-config. The sources are
# downloaded and checked against their recorded SHA-256, and are removed at the end.
# JOBS compilers run at once, as many as there are cores if it is not set.

set -euo pipefail

[ $# -eq 1 ] || {
    echo "usage: cpp/libraries.sh folder" >&2
    exit 2
}
mkdir -p "$1"
prefix=$(cd "$1" && pwd)
jobs=${JOBS:-$(nproc)}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Download an archive, check it and unpack it into a folder of the given name.
source_of() {
    local name=$1 url=$2 sha256=$3
    curl --fail --silent --show-error --location -o "$work/$name.archive" "$url"
    echo "$sha256  $work/$name.archive" | sha256sum --check --quiet
    mkdir "$work/$name"
    tar -xf "$work/$name.archive" -C "$work/$name" --strip-components=1
}

# The headers of the codec interfaces of NVIDIA; only FFmpeg is compiled with them.
install_nv_codec_headers() {
    source_of nv-codec-headers \
        https://github.com/FFmpeg/nv-codec-headers/releases/download/n13.1.15.0/nv-codec-headers-13.1.15.0.tar.gz \
        52532ceade3d5c1af62624986f13cf01b63c910576b08c0c278756c5e4b41ad0
    make -C "$work/nv-codec-headers" PREFIX="$work/ffnvcodec" install
}

build_ffmpeg() {
    source_of ffmpeg https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz \
        8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e
    mkdir "$work/ffmpeg-build"
    (
        cd "$work/ffmpeg-build"
        PKG_CONFIG_PATH=$work/ffnvcodec/lib/pkgconfig "$work/ffmpeg/configure" \
            --prefix="$prefix/ffmpeg" --enable-shared --disable-static --enable-pic \
            --enable-rpath --disable-autodetect --disable-programs --disable-doc \
            --disable-avdevice --disable-avfilter --enable-ffnvcodec --enable-nvenc
        make -j"$jobs"
        make install
    )
}

build_opencv() {
    source_of opencv https://github.com/opencv/opencv/archive/refs/tags/5.1.0.tar.gz \
        638c1dae7e37e45afea21aa217dc667ad7cf57acc66cdf652c074f1e0e5ad6d2
    PKG_CONFIG_PATH=$prefix/ffmpeg/lib/pkgconfig cmake -G Ninja \
        -S "$work/opencv" -B "$work/opencv-build" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix/opencv" \
        -DCMAKE_INSTALL_RPATH="$prefix/ffmpeg/lib;$prefix/opencv/lib" \
        -DBUILD_LIST=core,imgproc,imgcodecs,videoio -DBUILD_SHARED_LIBS=ON \
        -DOPENCV_FFMPEG_ENABLE_LIBAVDEVICE=OFF -DWITH_FFMPEG=ON -DWITH_GSTREAMER=OFF \
        -DWITH_V4L=OFF -DWITH_OPENEXR=OFF -DWITH_QT=OFF -DWITH_GTK=OFF \
        -DWITH_LAPACK=OFF -DWITH_OPENCL=OFF -DWITH_AVIF=OFF -DWITH_OPENJPEG=OFF \
        -DWITH_JASPER=OFF -DBUILD_JPEG=ON -DBUILD_PNG=ON -DBUILD_ZLIB=ON \
        -DBUILD_TIFF=ON -DBUILD_WEBP=ON -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF \
        -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF -DBUILD_opencv_apps=OFF \
        -DBUILD_opencv_python3=OFF -DBUILD_JAVA=OFF
    cmake --build "$work/opencv-build" --parallel "$jobs"
    cmake --install "$work/opencv-build"
    # OpenCV builds without FFmpeg, and without a word, if it does not find it.
    linked=$(ldd "$prefix/opencv/lib/libopencv_videoio.so")
    grep -q "$prefix/ffmpeg/lib/libavcodec" <<<"$linked" || {
        echo "libraries.sh: OpenCV was built without the FFmpeg of $prefix" >&2
        exit 1
    }
}

build_googletest() {
    source_of googletest \
        https://github.com/google/googletest/releases/download/v1.18.0/googletest-1.18.0.tar.gz \
        6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
    cmake -G Ninja -S "$work/googletest" -B "$work/googletest-build" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix/googletest"
    cmake --build "$work/googletest-build" --parallel "$jobs"
    cmake --install "$work/googletest-build"
}

install_nv_codec_headers
build_ffmpeg
build_opencv
build_googletest
echo "libraries.sh: done; set SORT_LIBRARIES=$prefix"
