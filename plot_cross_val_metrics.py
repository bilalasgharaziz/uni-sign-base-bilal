import json
import os
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
import plotly.express as px

def load_json(file_path):
    """Load JSON data from file."""
    with open(file_path, 'r') as f:
        return json.load(f)

def main():
    themes = ["plotly", "plotly_white", "plotly_dark", "ggplot2", "seaborn", "simple_white", "none"]
    
    # Define the datasets
    datasets = ['100', '300', '1000', '2000']
    
    # Initialize dictionaries to store metrics
    pi_metrics = {k: [] for k in ['top1_acc_pi', 'top3_acc_pi', 'top5_acc_pi', 'top7_acc_pi', 'top10_acc_pi']}
    pc_metrics = {k: [] for k in ['top1_acc_pc', 'top3_acc_pc', 'top5_acc_pc', 'top7_acc_pc', 'top10_acc_pc']}
    
    # Load data from each dataset (This is done once, outside the theme loop)
    for dataset in datasets:
        file_path = f'outputs/wlasl_eval/mt5_{dataset}/cross_val_mean_metrics.json'
        data = load_json(file_path)
        
        # Extract metrics
        for key in pi_metrics:
            pi_metrics[key].append(data[key])
        
        for key in pc_metrics:
            pc_metrics[key].append(data[key])

    for theme in themes:
        print(f"Generating plots for theme: {theme}")
        pio.templates.default = theme
        output_dir = f'outputs/plots_{theme}'
        os.makedirs(output_dir, exist_ok=True)
    
        # Plot PI metrics (Pose Input) using Plotly
        fig_pi = go.Figure()
    
        for i, key in enumerate(['top1_acc_pi', 'top3_acc_pi', 'top5_acc_pi', 'top7_acc_pi', 'top10_acc_pi']):
            fig_pi.add_trace(go.Bar(
                x=datasets,
                y=pi_metrics[key],
                name=key.replace('_acc_pi', ''),
                text=[f"{value:.2f}%" for value in pi_metrics[key]],
                textposition='auto'
            ))
    
        fig_pi.update_layout(
            title='Cross Validation Accuracy (Mean) - Per Instance (PI)',
            xaxis_title='Dataset Size',
            yaxis_title='Accuracy (%)',
            barmode='group',
            xaxis_type='category',
            yaxis=dict(range=[50, 100]),
            legend=dict(x=1.05, y=1, xanchor='left', yanchor='top'),
            height=600,
            width=900,
            margin=dict(l=50, r=150, t=100, b=50)
        )

        fig_pi.write_html(f'{output_dir}/cross_val_pi_metrics.html')
        fig_pi.write_image(f'{output_dir}/cross_val_pi_metrics.png', scale=2)

        # Plot PC metrics (Per Class) using Plotly
        fig_pc = go.Figure()
    
        for i, key in enumerate(['top1_acc_pc', 'top3_acc_pc', 'top5_acc_pc', 'top7_acc_pc', 'top10_acc_pc']):
            fig_pc.add_trace(go.Bar(
                x=datasets,
                y=pc_metrics[key],
                name=key.replace('_acc_pc', ''),
                text=[f"{value:.2f}%" for value in pc_metrics[key]],
                textposition='auto'
            ))
    
        fig_pc.update_layout(
            title='Cross Validation Accuracy (Mean) - Per Class (PC)',
            xaxis_title='Dataset Size',
            yaxis_title='Accuracy (%)',
            barmode='group',
            xaxis_type='category',
            yaxis=dict(range=[50, 100]),
            legend=dict(x=1.05, y=1, xanchor='left', yanchor='top'),
            height=600,
            width=900,
            margin=dict(l=50, r=150, t=100, b=50)
        )

        fig_pc.write_html(f'{output_dir}/cross_val_pc_metrics.html')
        fig_pc.write_image(f'{output_dir}/cross_val_pc_metrics.png', scale=2)

        # Create a line plot comparing all PI and PC metrics using Plotly
        fig_line = go.Figure()
    
        markers = ['circle', 'square', 'diamond', 'cross', 'x']
    
        # Plot PI metrics
        for i, key in enumerate(['top1_acc_pi', 'top3_acc_pi', 'top5_acc_pi', 'top7_acc_pi', 'top10_acc_pi']):
            fig_line.add_trace(go.Scatter(
                x=datasets,
                y=pi_metrics[key],
                mode='lines+markers+text',
                name=f'PI: {key.replace("_acc_pi", "")}',
                line=dict(width=2),
                marker=dict(symbol=markers[i % len(markers)], size=10),
                text=[f"{value:.2f}%" for value in pi_metrics[key]],
                textposition='top center',
                textfont=dict(size=10)
            ))
    
        # Plot PC metrics
        for i, key in enumerate(['top1_acc_pc', 'top3_acc_pc', 'top5_acc_pc', 'top7_acc_pc', 'top10_acc_pc']):
            fig_line.add_trace(go.Scatter(
                x=datasets,
                y=pc_metrics[key],
                mode='lines+markers+text',
                name=f'PC: {key.replace("_acc_pc", "")}',
                line=dict(dash='dash', width=2),
                marker=dict(symbol=markers[i % len(markers)], size=10),
                text=[f"{value:.2f}%" for value in pc_metrics[key]],
                textposition='bottom center',
                textfont=dict(size=10)
            ))
    
        fig_line.update_layout(
            title='Cross Validation Accuracy (Mean) - All Metrics Comparison',
            xaxis_title='Dataset Size',
            yaxis_title='Accuracy (%)',
            legend=dict(x=1.05, y=1, xanchor='left', yanchor='top'),
            xaxis_type='category',
            yaxis=dict(range=[60, 100]),
            height=600,
            width=1000,
            margin=dict(l=50, r=200, t=100, b=50)
        )

        fig_line.write_html(f'{output_dir}/cross_val_all_metrics_line.html')
        fig_line.write_image(f'{output_dir}/cross_val_all_metrics_line.png', scale=2)

        # Create comparison plots for top 1, 3, 5, 7, and 10 accuracies using Plotly
        metrics_names = ['top1_acc', 'top3_acc', 'top5_acc', 'top7_acc', 'top10_acc']
        titles_names = ['Top-1', 'Top-3', 'Top-5', 'Top-7', 'Top-10']
    
        for idx, metric_name in enumerate(metrics_names):
            pi_key = f"{metric_name}_pi"
            pc_key = f"{metric_name}_pc"
            
            fig_compare = go.Figure()
            
            fig_compare.add_trace(go.Bar(
                x=datasets,
                y=[pi_metrics[pi_key][i] for i in range(len(datasets))],
                name='Per Instance (PI)',
                text=[f"{pi_metrics[pi_key][i]:.2f}%" for i in range(len(datasets))],
                textposition='auto'
            ))
            
            fig_compare.add_trace(go.Bar(
                x=datasets,
                y=[pc_metrics[pc_key][i] for i in range(len(datasets))],
                name='Per Class (PC)',
                text=[f"{pc_metrics[pc_key][i]:.2f}%" for i in range(len(datasets))],
                textposition='auto'
            ))
            
            fig_compare.update_layout(
                title=f'Cross Validation {titles_names[idx]} Mean Accuracy Comparison',
                xaxis_title='Dataset Size',
                yaxis_title=f'{titles_names[idx]} Accuracy (%)',
                barmode='group',
                xaxis_type='category',
                yaxis=dict(range=[60, 100]),
                legend=dict(x=1.05, y=1, xanchor='left', yanchor='top'),
                height=600,
                width=900,
                margin=dict(l=50, r=150, t=100, b=50)
            )
            
            fig_compare.write_html(f'{output_dir}/cross_val_{metric_name}_comparison.html')
            fig_compare.write_image(f'{output_dir}/cross_val_{metric_name}_comparison.png', scale=2)

        print(f"Plots for theme '{theme}' saved to '{output_dir}' directory.")
    
    print("All plots generated for all specified themes.")

if __name__ == "__main__":
    main()
