#!/bin/bash

# Directory for outputs
output_dir="outputs/wlasl_finetuning"
mkdir -p $output_dir

# Choose checkpoint type
checkpoint_type=${1:-"rgb"}  # Options: rgb or pose
use_classifier=${2:-"false"}  # Options: true or false
use_classifier=${2:-"false"}  # Options: true or false

if [ "$checkpoint_type" = "rgb" ]; then
    echo "Using RGB-Pose checkpoint"
    ckpt_path="outputs/wlasl_finetuning/best_checkpoint.pth"
    ckpt_path="outputs/wlasl_finetuning/best_checkpoint.pth"
    rgb_flag="--rgb_support"
else
    echo "Using Pose-only checkpoint"
    ckpt_path="wlasl_pose_only_islr.pth"
    rgb_flag=""
fi

# Classification head flag - for full model training
if [ "$use_classifier" = "true" ]; then
    echo "Using classification head with frozen backbone"
    classifier_flags="--use_classifier_head --num_classes 2000"
    # Higher learning rate when training only classifier head
    lr="1e-3"
else
    classifier_flags=""
fi

# Training command - optimized for continued training from advanced checkpoint
deepspeed --include localhost:0 --master_port 29511 fine_tuning.py \
    --batch-size 64 \
    --gradient-accumulation-steps 1 \
    --epochs 10 \
    --lr 4.56e-4 \
    --warmup-epochs 0 \
    --output_dir $output_dir \
    --finetune $ckpt_path \
    --dataset WLASL \
    --task ISLR \
    $rgb_flag \
    $classifier_flags \
    --freeze_backbone