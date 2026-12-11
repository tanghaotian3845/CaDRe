#!/bin/bash
cd "$(dirname "$0")"
python=/root/paddlejob/workspace/tanghaotian/lab/IRRA-main/.venv-vllm/bin/python
root_dir=/root/paddlejob/workspace/tanghaotian/lab/data
model_path=/root/paddlejob/workspace/tanghaotian/lab/model/Qwen3-VL-Embedding-2B
lib_ratio=0.5        # rho
num_instance=4       # K, P = BATCH_SIZE / K = 16
text_length=112
tre_text_tokens=88
BATCH_SIZE=64
BASE_LR=3e-5         # RSTPReid: 1e-5
TRE_LR_FACTOR=3
NUM_EPOCH=16         # ICFG-PEDES: 32
DATASET_NAME=CUHK-PEDES
# CUHK-PEDES ICFG-PEDES RSTPReid

CUDA_VISIBLE_DEVICES=0 \
    $python train.py \
    --name CaDRe \
    --model_path $model_path \
    --img_aug \
    --img_size 768 256 \
    --text_length $text_length \
    --tre_text_tokens $tre_text_tokens \
    --sampler lib \
    --lib_ratio $lib_ratio \
    --num_instance $num_instance \
    --batch_size $BATCH_SIZE \
    --lr $BASE_LR \
    --tre_lr_factor $TRE_LR_FACTOR \
    --root_dir $root_dir \
    --output_dir run_logs \
    --dataset_name $DATASET_NAME \
    --num_epoch $NUM_EPOCH
