#!/bin/bash

export SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd $SCRIPT_DIR


#wget "https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-1.11.0%2Bcpu.zip"
#unzip "libtorch-cxx11-abi-shared-with-deps-1.11.0+cpu.zip"

LIBTORCH_VERSION="2.11.0"
wget -q --show-progress "https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-${LIBTORCH_VERSION}%2Bcpu.zip" -O libtorch.zip
unzip -q libtorch.zip
rm libtorch.zip


ONNXRUNTIME_VERSION="1.24.4"
wget -q --show-progress "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}.tgz" -O onnxruntime.tgz
tar -zxzf onnxruntime.tgz
mv onnxruntime-linux-x64-${ONNXRUNTIME_VERSION} onnxruntime
rm onnxruntime.tgz

