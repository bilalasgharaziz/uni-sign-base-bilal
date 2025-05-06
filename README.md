# Uni-Sign-Base: Sign Language Recognition and Translation Framework

This repository provides a framework for Sign Language Recognition (SLR) and Sign Language Translation (SLT), focusing on pre-training and fine-tuning models on datasets like WLASL and CSL-Daily.

## Project Structure

```
uni-sign-base/
├── config.py                   # Main configuration file for hyperparameters and paths
├── create_label_files.py       # Script to generate label files (e.g., nslt_*.json)
├── datasets.py                 # Defines PyTorch Dataset classes for loading data
├── deformable_attention_2d.py  # Implementation of 2D Deformable Attention
├── examine_labels.py           # Utility script to inspect label files
├── fine_tuning.py              # Main script for fine-tuning the model
├── models.py                   # Defines the main model architecture (UniSign)
├── nslt_*.json                 # Label files for different subsets of WLASL
├── pre_training.py             # Main script for pre-training the model
├── prepare_wlasl.py            # Script to prepare WLASL data (pose extraction, etc.)
├── prepare_wlasl.sh            # Shell script wrapper for prepare_wlasl.py
├── README.md                   # This file
├── requirements.txt            # Python package dependencies
├── Research.md                 # Research notes or details
├── SLRT_metrics.py             # Script for calculating SLR/SLT metrics (e.g., BLEU, ROUGE)
├── train_wlasl_slurm.sh        # Script to run fine-tuning on a SLURM cluster
├── train_wlasl.sh              # Script to run fine-tuning locally
├── utils.py                    # Utility functions (logging, setup, etc.)
├── wlasl_class_list.txt        # List of classes for WLASL dataset
├── wlasl_pose_format.zip       # Example pose data format (likely)
├── wlasl_pose_only_islr.pth    # Pre-trained weights (pose-only)
├── wlasl_rgb_pose_islr.pth     # Pre-trained weights (RGB + pose)
├── WLASL_v0.3.json             # Original WLASL dataset annotation file
├── WLASL2000.zip               # WLASL video data archive (likely)
├── __pycache__/                # Python bytecode cache
├── data/                       # Directory for storing datasets
│   ├── CSL_Daily/              # CSL-Daily dataset files
│   ├── CSL_News/               # CSL-News dataset files (if used)
│   └── WLASL/                  # WLASL dataset files (videos, poses)
├── docs/                       # Documentation files
│   ├── DATASET.md              # Details about dataset preparation
│   └── framework.png           # Diagram of the model framework
├── download_scripts/           # Scripts for downloading datasets
│   └── download_CSL_News.py
├── external_metrics/           # External code for calculating metrics (BLEU, ROUGE)
├── outputs/                    # Directory for saving model outputs (checkpoints, logs)
│   ├── wlasl_eval/             # Evaluation results
│   └── wlasl_finetuning*/      # Fine-tuning outputs for different settings
├── pretrained_weight/          # Directory for storing pre-trained backbone weights
│   ├── best_checkpoint.pth*    # Saved checkpoints from training runs
│   ├── efficientnet_b0_*       # EfficientNet weights
│   ├── bart-base/              # BART model files
│   ├── mt5-base/               # mT5 model files
│   └── t5-base/                # T5 model files
├── script/                     # Shell scripts for running different stages
│   ├── eval_stage3.sh          # Script for evaluation (Stage 3)
│   ├── train_stage1.sh         # Script for pre-training (Stage 1)
│   ├── train_stage2.sh         # Script for fine-tuning (Stage 2)
│   └── train_stage3.sh         # Script for fine-tuning/evaluation (Stage 3)
├── stgcn_layers/               # Implementation of Spatio-Temporal Graph Convolutional Network layers
└── WLASL2000/                  # Extracted WLASL video files (example)
```

## File Descriptions

*   **`config.py`**: Modify this file to set paths to datasets,labels and pre-trained weights.
*   **`models.py`**: Contains the core `UniSign` model definition, integrating visual backbones (like EfficientNet, ST-GCN), text backbones (like BART, T5, mT5), and potentially fusion mechanisms with deformable attention.
*   **`datasets.py`**: Defines PyTorch `Dataset` and `DataLoader` logic for loading and preprocessing video frames, pose data, and corresponding gloss/text labels from datasets like WLASL and CSL-Daily.
*   **`pre_training.py`**: Script to execute the pre-training phase (Stage 1). It loads data using `datasets.py`, initializes the model from `models.py`, and trains using configurations from `config.py`. Likely focuses on learning representations from large amounts of sign language data without fine-grained labels.
*   **`fine_tuning.py`**: Script for the fine-tuning phase (Stage 2/3). It loads a pre-trained model (often from Stage 1 or external sources) and fine-tunes it on a specific downstream task (e.g., isolated sign recognition on WLASL) using task-specific data and labels.
*   **`SLRT_metrics.py`**: Calculates evaluation metrics relevant to Sign Language Recognition (accuracy) and Translation (BLEU, ROUGE scores) by comparing model predictions against ground truth labels. Uses code from `external_metrics/`.
*   **`prepare_wlasl.py` / `prepare_wlasl.sh`**: Scripts used to process the raw WLASL dataset. Organize videos based on the labels (train,dev,test).
*   **`create_label_files.py`**: Generates label files for different subsets and store in data/WLASL in pickle format.
*   **`utils.py`**: Contains helper functions used across different scripts, such as setting up logging, argument parsing, distributed training helpers, and random seed initialization.
*   **`stgcn_layers/`**: Contains modules implementing the Spatio-Temporal Graph Convolutional Network, used for processing skeletal pose data.
*   **`deformable_attention_2d.py`**: Implements the 2D Deformable Attention mechanism, potentially used for feature fusion or within the visual/text backbones.
*   **`script/*.sh`**: Shell scripts providing convenient command-line interfaces to run the different stages (pre-training, fine-tuning, evaluation) with specific configurations.
*   **`train_wlasl.sh` / `train_wlasl_slurm.sh`**: Specific scripts tailored for fine-tuning on the WLASL dataset, either locally or on a SLURM cluster.

## How to Run

### 1. Setup Environment

*   **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd uni-sign-base
    ```
*   **Install dependencies:** Create a virtual environment (recommended) and install the required packages.
    ```bash
    python -m venv venv
    source venv/bin/activate
    pip install deepspeed
    pip install -r requirements.txt
    ```
*   **Download Datasets:**
    *   Follow instructions in `docs/DATASET.md` or use scripts in `download_scripts/` (if available) to download WLASL, CSL-Daily, etc.
    *   Place the datasets in the `data/` directory or update paths in `config.py`.
*   **Prepare Data:**
    *   Get the WLASL2000 and process based on label (train,dev,test).
      ```bash
      # Example for WLASL (adjust based on actual script usage)
      bash prepare_wlasl.sh
      ```
    *   Generate label files:
      ```bash
      python create_label_files.py
      ```
*   **Download Pre-trained Weights:**
    *   Download mt5-base and place them in `pretrained_weight/` or update paths in `config.py`.


### 2. Configure

*   Modify `config.py` to set paths, select models, define hyperparameters (learning rate, batch size, epochs), and specify which GPUs to use. Pay close attention to:
    *   `data_path`, `label_path`, `output_path`, `pretrained_ckpt_path`
    *   `visual_backbone`, `text_backbone`
    *   Training parameters like `lr`, `batch_size`, `epochs`, `num_workers`
    *   Dataset specific settings

### 3. Run Stages

The framework provides convenient shell scripts for training and evaluation. These scripts use DeepSpeed for efficient training and are designed to work on SLURM-managed clusters as well as locally.

#### Fine-tuning on WLASL

Use the `train_wlasl_slurm.sh` script to fine-tune the model on WLASL dataset:

```bash
# For SLURM clusters:
sbatch train_wlasl_slurm.sh [checkpoint_type] [use_classifier]

# For local execution:
bash train_wlasl_slurm.sh [checkpoint_type] [use_classifier]
```

Parameters:
* `checkpoint_type`: Choose the type of model checkpoint to use
  * `rgb` (default): Uses RGB+Pose checkpoint (requires `--rgb_support` flag)
  * `pose`: Uses Pose-only checkpoint
* `use_classifier`: Whether to use a classification head for training
  * `true`: Use classification head (requires `--use_classifier_head --num_classes` flags)
  * `false` (default): Train the full mt5-base model without a dedicated classifier head

Important configurations to modify in the script:
* `output_dir`: Where to save outputs (e.g., "outputs/wlasl_finetuning_100")
* `ckpt_path`: Path to the pre-trained model checkpoint
* `--num_classes`: Number of classes for recognition (100, 300, 1000, or 2000 for WLASL)
* `--batch-size`: Training batch size
* `--epochs`: Number of training epochs
* `--lr`: Learning rate (typically higher when using classification head)

Examples:
```bash
# Fine-tune a RGB+Pose model on WLASL-100 with a classifier head
sbatch train_wlasl_slurm.sh rgb true

# Fine-tune a Pose-only model on WLASL-2000 with full-model training
sbatch train_wlasl_slurm.sh pose false
```

#### Evaluation

Use the `eval_stage3.sh` script to evaluate a trained model:

```bash
# For SLURM clusters:
sbatch script/eval_stage3.sh [checkpoint_type] [use_classifier]

# For local execution:
bash script/eval_stage3.sh [checkpoint_type] [use_classifier]
```

The parameters are the same as for training. Make sure to modify:
* `output_dir`: Directory to save evaluation results
* `ckpt_path`: Path to your fine-tuned checkpoint to evaluate
* `--num_classes`: Should match the number of classes used during training

Example:
```bash
# Evaluate a RGB+Pose model on WLASL-100 that was trained with a classifier head
sbatch script/eval_stage3.sh rgb true
```

#### Customizing Training and Evaluation

For more control over the training and evaluation process, you can directly use the `fine_tuning.py` script:

```bash
# Training
python fine_tuning.py \
    --batch-size 32 \
    --epochs 20 \
    --opt adamw \
    --lr 5e-5 \
    --output_dir [output_directory] \
    --finetune [checkpoint_path] \
    --dataset WLASL \
    --task ISLR \
    [--rgb_support] \
    [--use_classifier_head --num_classes 100]

# Evaluation
python fine_tuning.py \
    --batch-size 8 \
    --output_dir [output_directory] \
    --finetune [checkpoint_path] \
    --dataset WLASL \
    --task ISLR \
    --eval \
    [--rgb_support] \
    [--use_classifier_head --num_classes 100]
```

**Note:** Training and evaluation outputs, including model checkpoints, logs, and metric plots, will be saved in the specified `output_dir`.
