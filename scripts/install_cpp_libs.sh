#!/bin/bash
# install_cpp_libs.sh — Libraries for the C++ AI nodes (Ubuntu 22.04).
#
# Only needed for cpp:=true. The Python nodes do not use them.
# Everything goes into your home folder, without sudo:
#   ~/onnxruntime   YOLO and ONNX nodes   (small download)
#   ~/libtorch      PyTorch node          (about 160 MB)
#   ~/tflite_build  TF Lite node          (built from source: large and slow)
#
# Usage:
#   bash scripts/install_cpp_libs.sh onnx torch     # the quick ones
#   bash scripts/install_cpp_libs.sh tflite
#   bash scripts/install_cpp_libs.sh all
set -euo pipefail

ONNX_VERSION=1.16.3
TORCH_VERSION=2.5.1
TF_VERSION=2.15.1

install_onnx() {
  if [ -f ~/onnxruntime/include/onnxruntime_cxx_api.h ]; then
    echo "ONNX Runtime: already in ~/onnxruntime"; return
  fi
  local arch=x64
  [ "$(uname -m)" = aarch64 ] && arch=aarch64
  local name="onnxruntime-linux-$arch-$ONNX_VERSION"
  curl -fL "https://github.com/microsoft/onnxruntime/releases/download/v$ONNX_VERSION/$name.tgz" \
    -o "$TMP/onnx.tgz"
  tar xzf "$TMP/onnx.tgz" -C "$TMP"
  mv "$TMP/$name" ~/onnxruntime
  echo "ONNX Runtime: installed in ~/onnxruntime"
}

install_torch() {
  if [ -f ~/libtorch/share/cmake/Torch/TorchConfig.cmake ]; then
    echo "LibTorch: already in ~/libtorch"; return
  fi
  if [ "$(uname -m)" != x86_64 ]; then
    echo "LibTorch: no ready-made download for $(uname -m), skipped"; return
  fi
  # ROS 2 needs the "cxx11-abi" version
  curl -fL "https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-$TORCH_VERSION%2Bcpu.zip" \
    -o "$TMP/torch.zip"
  python3 -m zipfile -e "$TMP/torch.zip" "$TMP"
  mv "$TMP/libtorch" ~/libtorch
  echo "LibTorch: installed in ~/libtorch"
}

install_tflite() {
  if [ -f ~/tflite_build/libtensorflowlite_c.so ]; then
    echo "TF Lite: already in ~/tflite_build"; return
  fi
  [ -d ~/tensorflow_src ] || git clone --depth 1 --branch "v$TF_VERSION" \
    https://github.com/tensorflow/tensorflow.git ~/tensorflow_src
  cmake -S ~/tensorflow_src/tensorflow/lite/c -B ~/tflite_build -DCMAKE_BUILD_TYPE=Release
  cmake --build ~/tflite_build -j2      # -j2: more needs a lot of memory
  echo "TF Lite: installed in ~/tflite_build. Keep ~/tensorflow_src too."
}

if [ $# -eq 0 ]; then
  sed -n '2,/^set/p' "$0" | sed '$d; s/^# \{0,1\}//'
  exit 1
fi
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
for lib in "$@"; do
  case $lib in
    onnx)   install_onnx ;;
    torch)  install_torch ;;
    tflite) install_tflite ;;
    all)    install_onnx; install_torch; install_tflite ;;
    *)      echo "Unknown: $lib (use onnx, torch, tflite or all)"; exit 1 ;;
  esac
done
echo "Now rebuild: colcon build --packages-select phase3_robot --cmake-clean-cache"
