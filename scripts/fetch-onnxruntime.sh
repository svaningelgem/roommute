#!/usr/bin/env bash
# Puts onnxruntime.dll (win-x64) into each directory given.
# Pinned: ort 2.0.0-rc.10 speaks ONNX Runtime API version 22 = 1.22.x.
# NuGet, because the GitHub release download now answers 404; the DLL inside
# is byte-identical to the one the release zip shipped.
set -euo pipefail

curl -sSfL -o ort.nupkg https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/1.22.0
unzip -q -o -j ort.nupkg runtimes/win-x64/native/onnxruntime.dll
for dir in "$@"; do
  mkdir -p "$dir"
  cp onnxruntime.dll "$dir/"
done
