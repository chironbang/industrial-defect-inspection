#!/bin/bash

experiment=$1
onnx_path="outputs/deployment/yolo/onnx/${experiment}.onnx"
output_dir="outputs/deployment/yolo/workstation"
engine_path="${output_dir}/${experiment}.engine"

mkdir -p "$output_dir"

trtexec --onnx="$onnx_path" --saveEngine="$engine_path" --device=0 \
        --noTF32 --skipInference