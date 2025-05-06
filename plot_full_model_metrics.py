#!/usr/bin/env python3
import json
import os
import matplotlib.pyplot as plt
import numpy as np

# Import functions from the main plotting script if it exists
try:
    from plot_training_metrics import read_log_file, extract_metrics
except ImportError:
    # Define the functions directly if the main script doesn't exist
    def read_log_file(log_file):
        """Read and parse a log file that contains JSON entries line by line."""
        data = []
        with open(log_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:  # Skip empty lines
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError:
                        print("Warning: Could not parse line: {}".format(line))
        return data

    def extract_metrics(data, metric_name):
        """Extract a specific metric from the parsed log data."""
        return [entry.get(metric_name, None) for entry in data if metric_name in entry]

def plot_full_model_metrics(log_file, output_dir):
    """Create and save detailed plots for the full model training."""
    
    print("Parsing log file: {}".format(log_file))
    # Parse the log file
    data = read_log_file(log_file)
    name = "WLASL 2000 Full Model"
    
    # Create a figure with a 2x2 grid of subplots
    fig, axes = plt.subplots(2, 2, figsize=(18, 16))
    
    # Plot losses
    train_loss = extract_metrics(data, 'train_loss')
    test_loss = extract_metrics(data, 'test_loss')
    epochs = list(range(len(train_loss)))
    
    axes[0, 0].plot(epochs, train_loss, label="Train Loss", color='#1f77b4', marker='o', markevery=5)
    axes[0, 0].plot(epochs, test_loss, label="Test Loss", color='#d62728', marker='s', markevery=5)
    axes[0, 0].set_title('{} - Losses'.format(name))
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, linestyle='--', alpha=0.6)
    axes[0, 0].legend()
    
    # Plot learning rate
    lr = extract_metrics(data, 'train_lr')
    axes[0, 1].plot(epochs, lr, label="Learning Rate", color='#2ca02c', marker='D', markevery=5)
    axes[0, 1].set_title('{} - Learning Rate'.format(name))
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Learning Rate')
    axes[0, 1].grid(True, linestyle='--', alpha=0.6)
    
    # Plot PI accuracies
    top1_pi = extract_metrics(data, 'test_top1_acc_pi')
    top3_pi = extract_metrics(data, 'test_top3_acc_pi')
    top5_pi = extract_metrics(data, 'test_top5_acc_pi')
    top7_pi = extract_metrics(data, 'test_top7_acc_pi')
    top10_pi = extract_metrics(data, 'test_top10_acc_pi')
    
    axes[1, 0].plot(epochs, top1_pi, label="Top-1", color='#1f77b4')
    axes[1, 0].plot(epochs, top3_pi, label="Top-3", color='#ff7f0e')
    axes[1, 0].plot(epochs, top5_pi, label="Top-5", color='#2ca02c')
    axes[1, 0].plot(epochs, top7_pi, label="Top-7", color='#d62728')
    axes[1, 0].plot(epochs, top10_pi, label="Top-10", color='#9467bd')
    axes[1, 0].set_title('{} - PI Accuracies'.format(name))
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].grid(True, linestyle='--', alpha=0.6)
    axes[1, 0].legend()
    
    # Plot PC accuracies
    top1_pc = extract_metrics(data, 'test_top1_acc_pc')
    top3_pc = extract_metrics(data, 'test_top3_acc_pc')
    top5_pc = extract_metrics(data, 'test_top5_acc_pc')
    top7_pc = extract_metrics(data, 'test_top7_acc_pc')
    top10_pc = extract_metrics(data, 'test_top10_acc_pc')
    
    axes[1, 1].plot(epochs, top1_pc, label="Top-1", color='#1f77b4')
    axes[1, 1].plot(epochs, top3_pc, label="Top-3", color='#ff7f0e')
    axes[1, 1].plot(epochs, top5_pc, label="Top-5", color='#2ca02c')
    axes[1, 1].plot(epochs, top7_pc, label="Top-7", color='#d62728')
    axes[1, 1].plot(epochs, top10_pc, label="Top-10", color='#9467bd')
    axes[1, 1].set_title('{} - PC Accuracies'.format(name))
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].grid(True, linestyle='--', alpha=0.6)
    axes[1, 1].legend()
    
    # Set the main title and adjust layout
    plt.suptitle('Full Model Training Metrics for {}'.format(name), fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    
    # Save the plot
    os.makedirs(output_dir, exist_ok=True)
    plot_path = os.path.join(output_dir, 'full_model_training_metrics.png')
    plt.savefig(plot_path, dpi=300)
    print("Saved detailed plot to {}".format(plot_path))
    plt.close(fig)
    
    # Create a separate figure for PI vs PC comparison
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # Top-1 PI vs PC comparison
    axes[0].plot(epochs, top1_pi, label="PI Top-1", color='#1f77b4', marker='o', markevery=5)
    axes[0].plot(epochs, top1_pc, label="PC Top-1", color='#d62728', marker='s', markevery=5)
    axes[0].set_title('{} - Top-1 Accuracy Comparison'.format(name))
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].grid(True, linestyle='--', alpha=0.6)
    axes[0].legend()
    
    # Top-5 PI vs PC comparison
    axes[1].plot(epochs, top5_pi, label="PI Top-5", color='#2ca02c', marker='o', markevery=5)
    axes[1].plot(epochs, top5_pc, label="PC Top-5", color='#ff7f0e', marker='s', markevery=5)
    axes[1].set_title('{} - Top-5 Accuracy Comparison'.format(name))
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].grid(True, linestyle='--', alpha=0.6)
    axes[1].legend()
    
    plt.suptitle('PI vs PC Accuracy Comparison for {}'.format(name), fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    
    # Save the comparison plot
    comparison_path = os.path.join(output_dir, 'pi_vs_pc_comparison.png')
    plt.savefig(comparison_path, dpi=300)
    print("Saved comparison plot to {}".format(comparison_path))
    plt.close(fig)

if __name__ == "__main__":
    # Define the log file path
    log_file = "/home/woody/iwi5/iwi5286h/uni-sign-base/outputs/wlasl_finetuning_2000/log_full.txt"
    
    # Define the output directory
    output_dir = "/home/woody/iwi5/iwi5286h/uni-sign-base/outputs/wlasl_finetuning_2000/"
    
    # Create and save the plots
    plot_full_model_metrics(log_file, output_dir)
    print("All plots have been created and saved successfully!")