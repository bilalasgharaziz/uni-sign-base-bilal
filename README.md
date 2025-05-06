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

*   **`config.py`**: Central configuration hub. Modify this file to set hyperparameters, learning rates, batch sizes, paths to datasets, pre-trained weights, and output directories.
*   **`models.py`**: Contains the core `UniSign` model definition, integrating visual backbones (like EfficientNet, ST-GCN), text backbones (like BART, T5, mT5), and potentially fusion mechanisms with deformable attention.
*   **`datasets.py`**: Defines PyTorch `Dataset` and `DataLoader` logic for loading and preprocessing video frames, pose data, and corresponding gloss/text labels from datasets like WLASL and CSL-Daily.
*   **`pre_training.py`**: Script to execute the pre-training phase (Stage 1). It loads data using `datasets.py`, initializes the model from `models.py`, and trains using configurations from `config.py`. Likely focuses on learning representations from large amounts of sign language data without fine-grained labels.
*   **`fine_tuning.py`**: Script for the fine-tuning phase (Stage 2/3). It loads a pre-trained model (often from Stage 1 or external sources) and fine-tunes it on a specific downstream task (e.g., isolated sign recognition on WLASL) using task-specific data and labels.
*   **`SLRT_metrics.py`**: Calculates evaluation metrics relevant to Sign Language Recognition (accuracy) and Translation (BLEU, ROUGE scores) by comparing model predictions against ground truth labels. Uses code from `external_metrics/`.
*   **`prepare_wlasl.py` / `prepare_wlasl.sh`**: Scripts used to process the raw WLASL dataset. This might involve extracting video frames, running pose estimation (e.g., using OpenPose), and organizing the data into the format expected by `datasets.py`.
*   **`create_label_files.py`**: Generates JSON files (like `nslt_100.json`, `nslt_1000.json`) that map video IDs or sample IDs to their corresponding glosses or text translations, often used during fine-tuning and evaluation.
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
    *   Run the data preparation scripts if necessary (e.g., pose extraction for WLASL).
      ```bash
      # Example for WLASL (adjust based on actual script usage)
      bash prepare_wlasl.sh
      ```
    *   Generate label files:
      ```bash
      python create_label_files.py --config config.py # Adjust arguments as needed
      ```
*   **Download Pre-trained Weights:**
    *   Download necessary backbone weights (EfficientNet, BART, T5, etc.) and place them in `pretrained_weight/` or update paths in `config.py`.
    *   If starting from a pre-trained UniSign model, place the checkpoint (e.g., `best_checkpoint.pth`) in `pretrained_weight/`.

### 2. Configure

*   Modify `config.py` to set paths, select models, define hyperparameters (learning rate, batch size, epochs), and specify which GPUs to use. Pay close attention to:
    *   `data_path`, `label_path`, `output_path`, `pretrained_ckpt_path`
    *   `visual_backbone`, `text_backbone`
    *   Training parameters (`lr`, `batch_size`, `epochs`, `num_workers`)
    *   Dataset specific settings

### 3. Run Stages

Use the provided shell scripts in the `script/` directory or run the Python scripts directly.


*   **Stage : Fine-tuning/Training (e.g., on WLASL)**
    ```bash
    # Using the script (local)
    bash train_wlasl_slurm.sh 

    # Using the script (SLURM)

    Make sure to change the folowing based on the subset;
    - output dir
    - checkpoint path
    - num_classes
    - n_folds if cross validating

    --rgb_support and --use_classifier_head should always be true
    
    sbatch train_wlasl_slurm.sh rgb true

    
    *   Make sure to specify the correct dataset configuration (e.g., `WLASL`) and potentially the label file (`nslt_100.json`, `nslt_300.json`, etc.) via arguments or `config.py`.
    *   The `--load_ckpt` argument should point to the checkpoint saved during pre-training (Stage 1) or another relevant checkpoint.

*   **Evaluation**
    ```bash
    Make sure to change the folowing based on the subset;
    - output dir
    - checkpoint path
    - num_classes
    - n_folds if cross validating

    --rgb_support and --use_classifier_head should always be true

    # Using the script
    bash script/eval_stage3.sh rgb true



    # Or directly (often evaluation is part of fine_tuning.py with an --eval flag)
    python fine_tuning.py --config config.py --load_ckpt <path_to_finetuned_checkpoint> --eval # Add args
    ```
    *   Ensure the `--load_ckpt` points to the fine-tuned model checkpoint.
    *   Evaluation results and metrics will typically be saved in the directory specified by `output_path` in `config.py`.

**Note:** The exact commands and arguments might vary. Refer to the argument parsers within the Python scripts (`pre_training.py`, `fine_tuning.py`) and the contents of the shell scripts (`script/*.sh`, `train_wlasl*.sh`) for precise usage.
