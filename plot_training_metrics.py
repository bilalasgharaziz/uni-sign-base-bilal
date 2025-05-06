import json
import os
import matplotlib.pyplot as plt
import numpy as np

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

def plot_metric(ax, metric_name, logs_data, log_names, colors, markers, title, ylabel):
    """Plot a specific metric for all dataset sizes."""
    for i, (data, name, color, marker) in enumerate(zip(logs_data, log_names, colors, markers)):
        metric_values = extract_metrics(data, metric_name)
        epochs = list(range(len(metric_values)))
        ax.plot(epochs, metric_values, label=name, color=color, marker=marker, markevery=5, markersize=8)
    
    ax.set_title(title)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend()

def save_plots(log_files, output_dirs):
    """Create and save plots for each log file."""
    
    # Define colors and markers for consistent styling
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    markers = ['o', 's', 'D', '^']
    
    # Parse the log files
    log_data = []
    log_names = []
    
    for log_file in log_files:
        # Extract dataset size from file path (100, 300, 1000, or 2000)
        size = log_file.split('_')[-1].split('/')[0]
        log_names.append("WLASL {}".format(size))
        
        # Parse the log file
        data = read_log_file(log_file)
        log_data.append(data)
    
    # Create a 2x2 subplot grid for different metrics
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    # Plot learning rate
    plot_metric(axes[0, 0], 'train_lr', log_data, log_names, colors, markers,
                'Learning Rate vs. Epoch', 'Learning Rate')
    
    # Plot losses
    for i, (data, name, color, marker) in enumerate(zip(log_data, log_names, colors, markers)):
        train_loss = extract_metrics(data, 'train_loss')
        test_loss = extract_metrics(data, 'test_loss')
        epochs = list(range(len(train_loss)))
        
        axes[0, 1].plot(epochs, train_loss, label="{} - Train".format(name), color=color, linestyle='-')
        axes[0, 1].plot(epochs, test_loss, label="{} - Test".format(name), color=color, linestyle='--', alpha=0.7)
    
    axes[0, 1].set_title('Training and Test Loss vs. Epoch')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].grid(True, linestyle='--', alpha=0.6)
    axes[0, 1].legend()
    
    # Plot Top-1 and Top-5 accuracies for pi
    for i, (data, name, color, marker) in enumerate(zip(log_data, log_names, colors, markers)):
        top1_pi = extract_metrics(data, 'test_top1_acc_pi')
        top5_pi = extract_metrics(data, 'test_top5_acc_pi')
        epochs = list(range(len(top1_pi)))
        
        axes[1, 0].plot(epochs, top1_pi, label="{} - Top1".format(name), color=color, linestyle='-')
        axes[1, 0].plot(epochs, top5_pi, label="{} - Top5".format(name), color=color, linestyle='--', alpha=0.7)
    
    axes[1, 0].set_title('Test Accuracy (PI) vs. Epoch')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].grid(True, linestyle='--', alpha=0.6)
    axes[1, 0].legend()
    
    # Plot Top-1 and Top-5 accuracies for pc
    for i, (data, name, color, marker) in enumerate(zip(log_data, log_names, colors, markers)):
        top1_pc = extract_metrics(data, 'test_top1_acc_pc')
        top5_pc = extract_metrics(data, 'test_top5_acc_pc')
        epochs = list(range(len(top1_pc)))
        
        axes[1, 1].plot(epochs, top1_pc, label="{} - Top1".format(name), color=color, linestyle='-')
        axes[1, 1].plot(epochs, top5_pc, label="{} - Top5".format(name), color=color, linestyle='--', alpha=0.7)
    
    axes[1, 1].set_title('Test Accuracy (PC) vs. Epoch')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].grid(True, linestyle='--', alpha=0.6)
    axes[1, 1].legend()
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plots to each output directory
    for output_dir in output_dirs:
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'training_metrics_summary.png'), dpi=300)
        print("Saved summary plot to {}".format(os.path.join(output_dir, 'training_metrics_summary.png')))
    
    plt.close(fig)
    
    # Create individual plots for each dataset with more detailed metrics
    for data, name, output_dir in zip(log_data, log_names, output_dirs):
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
        
        plt.suptitle('Training Metrics for {}'.format(name), fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.97])
        
        plt.savefig(os.path.join(output_dir, 'training_metrics_detailed.png'), dpi=300)
        print("Saved detailed plot to {}".format(os.path.join(output_dir, 'training_metrics_detailed.png')))
        plt.close(fig)

if __name__ == "__main__":
    # Define the log files
    log_files = [
        "/home/woody/iwi5/iwi5286h/uni-sign-base/outputs/wlasl_finetuning_100/log.txt",
        "/home/woody/iwi5/iwi5286h/uni-sign-base/outputs/wlasl_finetuning_300/log.txt",
        "/home/woody/iwi5/iwi5286h/uni-sign-base/outputs/wlasl_finetuning_1000/log.txt",
        "/home/woody/iwi5/iwi5286h/uni-sign-base/outputs/wlasl_finetuning_2000/log.txt"
    ]
    
    # Define the corresponding output directories (same as log file directories)
    output_dirs = [
        "/home/woody/iwi5/iwi5286h/uni-sign-base/outputs/wlasl_finetuning_100/",
        "/home/woody/iwi5/iwi5286h/uni-sign-base/outputs/wlasl_finetuning_300/",
        "/home/woody/iwi5/iwi5286h/uni-sign-base/outputs/wlasl_finetuning_1000/",
        "/home/woody/iwi5/iwi5286h/uni-sign-base/outputs/wlasl_finetuning_2000/"
    ]
    
    save_plots(log_files, output_dirs)
    print("All plots have been created and saved successfully!")