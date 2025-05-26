#!/bin/bash

wait_for_gpu() {
  GPU_ID=$1
  echo "Waiting for GPU $GPU_ID to be free..."
  while true; do
    USED_MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sed -n "$((GPU_ID+1))p")
    if [ "$USED_MEM" -lt 1000 ]; then
      echo "GPU $GPU_ID is available with $USED_MEM MiB used. Starting training..."
      break
    else
      echo "GPU $GPU_ID busy ($USED_MEM MiB used). Retrying in 30s..."
      sleep 30
    fi
  done
}

wait_for_gpu 0


CUDA_VISIBLE_DEVICES=0 python main.py --config config/Diffconv_sum_concat_8.yaml
CUDA_VISIBLE_DEVICES=1 python main.py --config config/conv1x1_8.yaml
CUDA_VISIBLE_DEVICES=2 python main.py --config config/Diffconv_sum_concat_16.yaml

CUDA_VISIBLE_DEVICES=0 1python main.py --config config/conv1x1_16.yaml
CUDA_VISIBLE_DEVICES=1 1python main.py --config config/Diffconv_sum_concat_4.yaml
CUDA_VISIBLE_DEVICES=2 1python main.py --config config/conv1x1_4.yaml

CUDA_VISIBLE_DEVICES=0 1python main.py --config config/Diffconv_sum_add_8.yaml
CUDA_VISIBLE_DEVICES=1 1python main.py --config config/Diffconv_max_concat_8.yaml
CUDA_VISIBLE_DEVICES=2 1python main.py --config config/Diffconv_sum_add_16.yaml

CUDA_VISIBLE_DEVICES=0 1python main.py --config config/Diffconv_max_concat_16.yaml
CUDA_VISIBLE_DEVICES=1 1python main.py --config config/Diffconv_sum_add_4.yaml
CUDA_VISIBLE_DEVICES=2 1python main.py --config config/Diffconv_max_concat_4.yaml

CUDA_VISIBLE_DEVICES=0 1python main.py --config config/Diffconv_max_add_8.yaml
CUDA_VISIBLE_DEVICES=1 1python main.py --config config/conv3x3_8.yaml
CUDA_VISIBLE_DEVICES=2 1python main.py --config config/Diffconv_max_add_16.yaml

CUDA_VISIBLE_DEVICES=0 1python main.py --config config/conv3x3_16.yaml
CUDA_VISIBLE_DEVICES=1 1python main.py --config config/Diffconv_max_add_4.yaml
CUDA_VISIBLE_DEVICES=2 1python main.py --config config/conv3x3_4.yaml

CUDA_VISIBLE_DEVICES=0 python main.py --config config/Neighconv_max_add_4.yaml
CUDA_VISIBLE_DEVICES=1 python main.py --config config/Neighconv_max_add_8.yaml
CUDA_VISIBLE_DEVICES=2 python main.py --config config/Neighconv_max_add_16.yaml

CUDA_VISIBLE_DEVICES=0 python main.py --config config/Neighconv_max_concat_4.yaml
CUDA_VISIBLE_DEVICES=1 python main.py --config config/Neighconv_max_concat_8.yaml
CUDA_VISIBLE_DEVICES=2 python main.py --config config/Neighconv_max_concat_16.yaml

CUDA_VISIBLE_DEVICES=0 python main.py --config config/Neighconv_sum_add_4.yaml
CUDA_VISIBLE_DEVICES=1 python main.py --config config/Neighconv_sum_add_8.yaml
CUDA_VISIBLE_DEVICES=2 python main.py --config config/Neighconv_sum_add_16.yaml

CUDA_VISIBLE_DEVICES=0 python main.py --config config/Neighconv_sum_concat_4.yaml
CUDA_VISIBLE_DEVICES=1 python main.py --config config/Neighconv_sum_concat_8.yaml
CUDA_VISIBLE_DEVICES=2 python main.py --config config/Neighconv_sum_concat_16.yaml

CUDA_VISIBLE_DEVICES=0 python main.py --config config/Plusconv_max_add_4.yaml
CUDA_VISIBLE_DEVICES=1 python main.py --config config/Plusconv_max_add_8.yaml
CUDA_VISIBLE_DEVICES=2 python main.py --config config/Plusconv_max_add_16.yaml

CUDA_VISIBLE_DEVICES=0 python main.py --config config/Plusconv_max_concat_4.yaml
CUDA_VISIBLE_DEVICES=1 python main.py --config config/Plusconv_max_concat_8.yaml
CUDA_VISIBLE_DEVICES=2 python main.py --config config/Plusconv_max_concat_16.yaml

CUDA_VISIBLE_DEVICES=0 python main.py --config config/Plusconv_sum_add_4.yaml
CUDA_VISIBLE_DEVICES=1 python main.py --config config/Plusconv_sum_add_8.yaml
CUDA_VISIBLE_DEVICES=2 python main.py --config config/Plusconv_sum_add_16.yaml

CUDA_VISIBLE_DEVICES=0 python main.py --config config/Plusconv_sum_concat_4.yaml
CUDA_VISIBLE_DEVICES=1 python main.py --config config/Plusconv_sum_concat_8.yaml
CUDA_VISIBLE_DEVICES=2 python main.py --config config/Plusconv_sum_concat_16.yaml


