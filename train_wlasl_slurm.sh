#!/bin/bash -l
#SBATCH --gres=gpu:a100:2
#SBATCH --partition=a100
#SBATCH --time=20:00:00
#SBATCH --account=iwi5
#SBATCH --qos=normal
#SBATCH --export=NONE
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --job-name=wlasl_train
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err

unset SLURM_EXPORT_ENV
output_dir="outputs/wlasl_finetuning"

# Load required modules
module purge
module load cuda
module load cudnn
module load python

# Set CUDA environment variables
export CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $6}' | cut -c2-)
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL

# Force PyTorch to use CUDA
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Activate conda environment
conda activate unisign

# Print debug information
nvidia-smi
echo "Python Path: $(which python)"
echo "CUDA Path: $(which nvcc)"
echo "CUDA Version: $(nvcc --version)"
echo "CUDA_HOME: $CUDA_HOME"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"

# Set environment variables for distributed training
export CUDA_VISIBLE_DEVICES=0,1
export SLURM_CPU_BIND="cores"

export MASTER_PORT=$(expr 10000 + $(echo -n $SLURM_JOBID | tail -c 4))
master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR=$master_addr
echo "MASTER_ADDR="$MASTER_ADDR

# Choose checkpoint type
checkpoint_type=${1:-"rgb"}  # Options: rgb or pose
use_classifier=${2:-"false"}  # Options: true or false

if [ "$checkpoint_type" = "rgb" ]; then
    echo "Using RGB-Pose checkpoint"
    ckpt_path="wlasl_rgb_pose_islr.pth"
    rgb_flag="--rgb_support"
else
    echo "Using Pose-only checkpoint"
    ckpt_path="wlasl_pose_only_islr.pth"
    rgb_flag=""
fi



# Classification head flag and learning rate adjustment
if [ "$use_classifier" = "true" ]; then
    echo "Using classification head with frozen backbone"
    classifier_flags="--use_classifier_head --num_classes 2000"
    # Higher learning rate when training only classifier head
    lr="1e-3"
else
    classifier_flags=""
    # Default learning rate for full model training
    lr="5e-5"
fi

# Create output directory
mkdir -p $output_dir

# Launch with DeepSpeed - Removed explicit --master_port
srun deepspeed \
    --include=localhost:0,1 \
    fine_tuning.py \
    --batch-size 32 \
    --gradient-accumulation-steps 1 \
    --epochs 20 \
    --opt AdamW \
    --lr $lr \
    --warmup-epochs 2 \
    --output_dir $output_dir \
    --finetune $ckpt_path \
    --dataset WLASL \
    --task ISLR \
    --max_length 64 \
    --clip-grad 1.0 \
    $rgb_flag \
    $classifier_flags

# Usage:
# sbatch train_wlasl_slurm.sh [rgb|pose] [true|false] [true|false]
# Example:
# sbatch train_wlasl_slurm.sh rgb false false  # RGB-pose, no future mask, full model finetuning
# sbatch train_wlasl_slurm.sh pose true false   # Pose-only, future mask, full model finetuning
# sbatch train_wlasl_slurm.sh rgb false true   # RGB-pose, no future mask, classifier head only