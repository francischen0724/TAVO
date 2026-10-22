#!/usr/bin/env bash
set -euo pipefail
python -m pip install timm einops torchprofile matplotlib huggingface-hub onnx onnxsim opencv-python pycocotools
python -m pip install --no-deps 'git+https://github.com/facebookresearch/segment-anything.git@6fdee8f2727f4506cfbbe553e23b895e27956588'
python -m pip install --no-deps 'git+https://github.com/mit-han-lab/efficientvit.git@bd2f02695c7c6da942a1a3177bdc89a417286fcf'
