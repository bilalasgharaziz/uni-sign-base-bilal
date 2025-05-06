# Uni-Sign for Isolated Sign Language Recognition on WLASL

## Abstract

This document describes an approach for Isolated Sign Language Recognition (ISLR) leveraging a pre-trained multimodal model, Uni-Sign. Uni-Sign is initially pre-trained on large-scale Continuous Sign Language datasets (CSL-Daily, CSL-News) using a Sign Language Translation (SLT) objective in two stages: first using only pose data, and then continuing training using combined RGB and pose data. This process aligns visual features with text via an MT5 encoder-decoder. For the ISLR task on the WLASL dataset (variants with 100, 300, 1000, and 2000 classes), we adapt the final pre-trained model by utilizing the MT5 encoder's output. Specifically, pose features extracted by the Uni-Sign backbone are projected and fed into the pre-trained MT5 encoder. The resulting contextualized hidden states are then temporally pooled using an attention mechanism and classified by a simple MLP head. We employ a two-stage fine-tuning strategy for ISLR: first training only the pooling and classification layers, followed by end-to-end fine-tuning of the entire architecture. This approach investigates the effectiveness of leveraging adapted language model encoder representations for discriminative sign recognition tasks.

## 1. Introduction

Sign Language Recognition (SLR) is a crucial area of research aiming to bridge the communication gap between the deaf and hearing communities. SLR tasks can be broadly categorized into Continuous Sign Language Recognition/Translation (CSLR/SLT) and Isolated Sign Language Recognition (ISLR). While CSLR/SLT deals with recognizing or translating sequences of signs forming sentences, ISLR focuses on identifying individual signs performed in isolation.

Large pre-trained models have shown significant success in various domains. Recent works like Uni-Sign explore cross-modal pre-training for sign language, typically focusing on generative tasks like SLT. These models learn rich representations by aligning visual (pose/RGB) and textual modalities, often through multi-stage pre-training strategies. However, the direct applicability of these generative models or their learned representations to discriminative tasks like ISLR requires investigation.

This work explores the adaptation of a pre-trained Uni-Sign model (using an MT5 base), which underwent a two-stage pre-training (pose-only, then RGB-pose) on CSL datasets, for the ISLR task on the WLASL dataset. Instead of using the model's generative capabilities, we hypothesize that the contextualized representations produced by the MT5 encoder, adapted through cross-modal pre-training, can serve as powerful features for classifying isolated signs. We propose using the encoder's output, followed by temporal attention pooling and a classification head, and evaluate this approach using a two-stage fine-tuning strategy on different subsets of the WLASL dataset.

## 2. Methodology

### 2.1 Pre-training Strategy (CSL Datasets)

Before fine-tuning on ISLR, the Uni-Sign model undergoes a two-stage pre-training process on CSL-Daily and CSL-News using the SLT objective:

1.  **Stage 1: Pose-Only Pre-training:** The model (Uni-Sign backbone + MT5 encoder-decoder) is trained using only skeletal pose data as the visual input, aligning it with the corresponding text translations.
2.  **Stage 2: RGB-Pose Pre-training:** Starting from the best checkpoint of Stage 1, training continues using both RGB video frames and pose data as visual inputs. The model learns to fuse information from both modalities (using components like the EfficientNet backbone for RGB, projection layers, and fusion mechanisms like Deformable Attention and gating) and align the combined visual representation with the text translations.

The final checkpoint from Stage 2 pre-training serves as the initialization for the ISLR fine-tuning task.

### 2.2 ISLR Model Architecture (WLASL Fine-tuning)

The architecture used for ISLR fine-tuning consists of three main components, initialized from the Stage 2 pre-trained model:

1.  **Uni-Sign Pose Backbone:** This follows the original Uni-Sign architecture, potentially including RGB components if they were part of the pre-trained model, though only pose input is strictly required for the ISLR adaptation described here. It processes skeletal pose data, applies GCNs, and projects features to the MT5 dimension (768).

2.  **MT5 Encoder:** The sequence of projected pose embeddings (shape `B, T, 768`) is fed into the pre-trained encoder of the MT5-Base model (`MT5ForConditionalGeneration.encoder`).

3.  **Temporal Pooling and Classification Head:** This final stage processes the sequence of contextualized embeddings from the MT5 encoder to produce class predictions.
    *   **Temporal Attention Pooling (`TemporalAttentionPooling`):** The MT5 encoder outputs a sequence of hidden states, one for each time step (`B, T, 768`). Since the subsequent classifier requires a single, fixed-size vector representation for the entire sign instance, temporal pooling is necessary. Instead of simple averaging or max pooling, attention pooling is used. This mechanism learns to assign different importance weights to the hidden states at different time steps. It calculates attention scores based on the hidden states themselves, allowing the model to focus on the most discriminative temporal segments of the sign for classification. The result is a weighted sum of the encoder's hidden states, producing a single context vector (`B, 768`) that summarizes the relevant information across the time dimension.
    *   **MLP Classifier (`classifier`):** This is a standard feed-forward neural network, typically consisting of one or more linear layers, potentially interleaved with activation functions (like ReLU) and dropout for regularization. It takes the pooled temporal representation (`B, 768`) as input and maps it to the final output layer, which produces raw, unnormalized scores (logits) for each possible sign class (`B, num_classes`). These logits can then be converted into probabilities using a softmax function for prediction or used directly with a cross-entropy loss function during training.

### 2.3 ISLR Fine-tuning Strategy (WLASL)

The overall strategy involves fully fine-tuning the model on the largest dataset (WLASL-2000) and then efficiently adapting it for smaller subsets (WLASL-1000, WLASL-300, WLASL-100) by only retraining the final classification layer.

**A. Full Fine-tuning on WLASL-2000:**

A two-stage fine-tuning strategy is employed for the largest dataset (WLASL-2000), controlled by the `--freeze_backbone` argument:

1.  **Stage 1: Probe Head Training (`--freeze_backbone True`)**
    *   **Objective:** Adapt the pooling and classifier layers using the WLASL-2000 data.
    *   **Initialization:** Load the final checkpoint from the RGB-Pose CSL pre-training.
    *   **Frozen Components:** Uni-Sign Backbone and MT5 Encoder.
    *   **Trainable Components:** `TemporalAttentionPooling` and `classifier`.
    *   **Learning Rate:** Higher (e.g., 1e-3).

2.  **Stage 2: Full Model Fine-tuning (`--freeze_backbone False`)**
    *   **Objective:** Fine-tune the entire network end-to-end on WLASL-2000.
    *   **Initialization:** Load the best checkpoint from Stage 1 (WLASL-2000 Probe Head Training).
    *   **Frozen Components:** None.
    *   **Trainable Components:** Entire model.
    *   **Learning Rate:** Lower (e.g., 1e-5).

**B. Adaptation for WLASL-1000, WLASL-300, WLASL-100:**

To efficiently evaluate on smaller class subsets without repeating the full fine-tuning process:

1.  **Initialization:** Load the best checkpoint obtained from the **Stage 2 Full Model Fine-tuning on WLASL-2000**.
2.  **Architecture Modification:** The model is instantiated with the target number of classes (e.g., `--num_classes 1000`). When loading the WLASL-2000 checkpoint, the weights for the final classification layer (`classifier.3`) are automatically skipped due to the size mismatch (as handled in `fine_tuning.py`). This leaves the final layer randomly initialized for the new number of classes.
3.  **Final Layer Fine-tuning:** Only the parameters of this newly initialized final classification layer (`classifier.3`) are trained on the target subset (e.g., WLASL-1000). All other parts of the model (Backbone, MT5 Encoder, Pooling layer, earlier classifier layers) remain frozen.
    *   **Frozen Components:** Uni-Sign Backbone, MT5 Encoder, `TemporalAttentionPooling`, `classifier.0`, `classifier.2`.
    *   **Trainable Components:** `classifier.3` (the final linear layer).
    *   **Learning Rate:** A suitable learning rate for classifier fine-tuning (e.g., 1e-3 or 1e-4) can be used.

## 3. Experiments

### 3.1 Datasets

*   **Pre-training (CSL):** CSL-Daily and CSL-News are used for the two-stage (pose-only, then RGB-pose) SLT pre-training.
*   **Fine-tuning (ISLR):** The WLASL dataset (subsets 100, 300, 1000, 2000) is used for ISLR fine-tuning and evaluation.

### 3.2 Evaluation Metrics

For the ISLR task:
*   Top-K Accuracy (K=1, 3, 5, 7, 10).
*   Per-Instance (PI) and Per-Class (PC) variants.

### 3.3 Implementation Details

PyTorch, DeepSpeed (fp16), Hugging Face `transformers`, AdamW, Cosine LR scheduler.

**Pre-training Configuration (CSL Datasets):**

| Config                 | Stage 1 (Pose-Only) | Stage 2 (RGB-Pose) |
| :--------------------- | :-----------------: | :----------------: |
| Optimizer              |        AdamW        |
| Base Learning Rate     |        3e-4         |        1e-4        |
| Weight Decay           |        1e-4         |
| Optimizer Momentum     | β1, β2 = 0.9, 0.999 |
| Learning Rate Schedule |    Cosine Decay     |
| Training Epochs        |         20          |         5          |
| Batch Size             |         16          |         4          |
| Gradient Accumulation  |         8           |         8          |

**ISLR Fine-tuning Configuration (WLASL):**

| Config                 | Stage 1 (Probe Head) | Stage 2 (Full FT)   | Stage 3 (Final Layer) |
| :--------------------- | :------------------: | :---------------:   | :-------------------: |
| Optimizer              |         AdamW                              |
| Base Learning Rate     |         1e-3         |        1e-5         |         1e-4          |
| Weight Decay           |         1e-4                               |
| Optimizer Momentum     | β1, β2 = 0.9, 0.999                        |
| Learning Rate Schedule |      Cosine Decay                          |
| Training Epochs        |          20          |         20          |          20           |
| Batch Size             |          32           |        32           |         32           |
| Gradient Accumulation  |          1           |         1           |           1           |

*Note: Stage 1 & 2 apply to WLASL-2000. Stage 3 applies when adapting the WLASL-2000 checkpoint to WLASL-100/300/1000 by training only the final layer. Batch Size and Gradient Accumulation might vary based on available hardware.*

## 4. Results

The performance of the adapted Uni-Sign model (using MT5-Base encoder) was evaluated using several methods:

*   **Standard Train/Test Split:** Evaluation on the predefined test set after the adaptation process (full fine-tuning on WLASL-2000, then final layer tuning for subsets).
*   **5-Fold Cross-Validation:** Mean performance across 5 folds, following the same adaptation process within each fold.
*   **Fine-tuning Dev/Test Split:** Evaluation on the development and test sets *during* the fine-tuning process (specifically, after the final layer tuning stage for the subsets).

**A. Standard Train/Test Split Results (Post-Adaptation Evaluation):**

The Top-K Per-Instance (PI) and Per-Class (PC) accuracies (%) on the standard **test** set, evaluated *after* the full adaptation process, are summarized below. These results correspond to the `outputs/wlasl_eval/*/test_metrics.json` files.

| Dataset     | Metric | Top-1 | Top-3 | Top-5 | Top-7 | Top-10 |
| :---------- | :----- | :---: | :---: | :---: | :----: | :----: |
| **WLASL-100** | PI     | 92.25 | 96.51 | 98.06 | 98.45  | 98.45  |
|             | PC     | 92.25 | 96.75 | 98.08 | 98.58  | 98.58  |
| **WLASL-300** | PI     | 89.52 | 96.41 | 97.46 | 98.50  | 98.80  |
|             | PC     | 90.07 | 96.58 | 97.64 | 98.69  | 98.97  |
| **WLASL-1000**| PI     | 77.93 | 92.75 | 95.68 | 96.48  | 97.39  |
|             | PC     | 77.83 | 92.72 | 95.62 | 96.46  | 97.28  |
| **WLASL-2000**| PI     | 66.66 | 89.72 | 93.89 | 95.17 | 96.49  |
|             | PC     | 61.88 | 89.87 | 93.85 | 95.18 | 96.10  |

**B. 5-Fold Cross-Validation Results (Mean Accuracy):**

The mean Top-K Per-Instance (PI) and Per-Class (PC) accuracies (%) across 5 folds are summarized below. These results correspond to the `outputs/wlasl_eval/*/cross_val_mean_metrics.json` files.

| Dataset     | Metric | Top-1 | Top-3 | Top-5 | Top-7 | Top-10 |
| :---------- | :----- | :---: | :---: | :---: | :----: | :----: |
| **WLASL-100** | PI     | 95.15 | 97.12 | 97.12 | 97.12  | 97.12  |
|             | PC     | 96.67 | 98.06 | 98.06 | 98.06  | 98.06  |
| **WLASL-300** | PI     | 89.55 | 96.57 | 96.57 | 96.88  | 97.45  |
|             | PC     | 89.46 | 96.31 | 96.31 | 96.65  | 97.29  |
| **WLASL-1000**| PI     | 75.88 | 92.48 | 94.36 | 95.17  | 96.23  |
|             | PC     | 74.96 | 92.26 | 94.13 | 94.93  | 96.01  |
| **WLASL-2000**| PI     | 63.55 | 86.26 | 88.57 | 91.71 | 93.23  |
|             | PC     | 63.71 | 86.26 | 88.40 | 91.65 | 93.22  |

**C. Fine-tuning Results (Dev/Test Splits):**

These results show the performance on the development and test sets evaluated *during* the fine-tuning process (specifically, likely representing the best checkpoint performance during the final layer tuning stage). These results correspond to the `outputs/wlasl_finetuning_*/dev_metrics.json` and `outputs/wlasl_finetuning_*/test_metrics.json` files.

**Development Set:**

| Dataset     | Metric | Top-1 | Top-3 | Top-5 | Top-7 | Top-10 |
| :---------- | :----- | :---: | :---: | :---: | :----: | :----: |
| **WLASL-100** | PI     | 94.08 | 98.52 | 98.82 | 99.41  | 99.70  |
|             | PC     | 94.08 | 98.50 | 98.75 | 99.42  | 99.67  |
| **WLASL-300** | PI     | 90.79 | 97.45 | 97.89 | 98.56  | 98.89  |
|             | PC     | 91.00 | 97.42 | 97.92 | 98.58  | 98.92  |
| **WLASL-1000**| PI     | 80.22 | 94.14 | 96.21 | 96.98  | 97.63  |
|             | PC     | 79.99 | 94.22 | 96.18 | 96.99  | 97.67  |
| **WLASL-2000**| PI     | 65.00 | 88.83 | 93.19 | 94.57 | 95.66  |
|             | PC     | 62.85 | 88.46 | 93.03 | 94.50 | 95.63  |

**Test Set:**

| Dataset     | Metric | Top-1 | Top-3 | Top-5 | Top-7 | Top-10 |
| :---------- | :----- | :---: | :---: | :---: | :----: | :----: |
| **WLASL-100** | PI     | 91.09 | 97.29 | 98.06 | 98.45  | 98.45  |
|             | PC     | 91.25 | 97.42 | 98.08 | 98.58  | 98.58  |
| **WLASL-300** | PI     | 88.62 | 96.41 | 97.60 | 97.90  | 98.80  |
|             | PC     | 89.13 | 96.53 | 97.69 | 98.03  | 98.97  |
| **WLASL-1000**| PI     | 77.99 | 92.86 | 95.52 | 96.43  | 97.33  |
|             | PC     | 77.86 | 92.82 | 95.45 | 96.39  | 97.23  |
| **WLASL-2000**| PI     | 65.09 | 88.40 | 92.36 | 94.03 | 95.48  |
|             | PC     | 63.07 | 87.88 | 91.96 | 93.76 | 95.24  |

Detailed metrics, including loss values and individual fold results, can be found in the JSON files saved in the respective output directories (e.g., `outputs/wlasl_eval/mt5_100/test_metrics.json`, `outputs/wlasl_eval/mt5_100/cross_val_mean_metrics.json`, `outputs/wlasl_finetuning_100/dev_metrics.json`).

## 5. Conclusion

This work adapts a Uni-Sign model, pre-trained in two stages (pose, then RGB-pose) on CSL datasets, for ISLR on WLASL. By using the adapted MT5 encoder's output with a classification head and employing a two-stage fine-tuning approach, we investigate the transferability of representations learned via generative, multimodal pre-training to discriminative tasks.

## 6. References

*(Placeholder)*

