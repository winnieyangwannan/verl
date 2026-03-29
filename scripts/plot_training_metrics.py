#!/usr/bin/env python3
"""
Extract training metrics from VERL log files and plot accuracy over steps.
Usage: python scripts/plot_training_metrics.py <log_file> [--output <output_path>]
"""

import re
import argparse
import matplotlib.pyplot as plt
from collections import defaultdict


def parse_log_file(log_path):
    """Parse VERL training log and extract metrics."""
    metrics = defaultdict(list)
    
    step_pattern = re.compile(r'step:(\d+)')
    
    # Metrics to extract
    metric_patterns = {
        'score_mean': re.compile(r'critic/score/mean:([\d.]+)'),
        'score_max': re.compile(r'critic/score/max:([\d.]+)'),
        'score_min': re.compile(r'critic/score/min:([\d.]+)'),
        'entropy': re.compile(r'actor/entropy:([\d.]+)'),
        'kl_loss': re.compile(r'actor/kl_loss:([\d.]+)'),
        'grad_norm': re.compile(r'actor/grad_norm:([\d.]+)'),
        'response_length_mean': re.compile(r'response_length/mean:([\d.]+)'),
        'throughput': re.compile(r'perf/throughput:([\d.]+)'),
        'val_acc': re.compile(r'val-core/.*/acc/mean@1:([\d.]+)'),
    }
    
    with open(log_path, 'r') as f:
        for line in f:
            if 'step:' not in line:
                continue
            
            step_match = step_pattern.search(line)
            if not step_match:
                continue
            
            step = int(step_match.group(1))
            
            for metric_name, pattern in metric_patterns.items():
                match = pattern.search(line)
                if match:
                    value = float(match.group(1))
                    metrics[metric_name].append((step, value))
    
    return metrics


def plot_metrics(metrics, output_path=None):
    """Plot extracted metrics."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('GRPO Training Metrics', fontsize=14)
    
    # Plot 1: Score/Accuracy over steps
    ax1 = axes[0, 0]
    if metrics['score_mean']:
        steps, values = zip(*metrics['score_mean'])
        ax1.plot(steps, values, 'b-', label='Mean Score', alpha=0.7)
        ax1.fill_between(steps, 
                         [v[1] for v in metrics['score_min']] if metrics['score_min'] else values,
                         [v[1] for v in metrics['score_max']] if metrics['score_max'] else values,
                         alpha=0.2)
    if metrics['val_acc']:
        steps, values = zip(*metrics['val_acc'])
        ax1.scatter(steps, values, c='red', marker='*', s=100, label='Val Accuracy', zorder=5)
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Score/Accuracy')
    ax1.set_title('Training Score & Validation Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Entropy over steps
    ax2 = axes[0, 1]
    if metrics['entropy']:
        steps, values = zip(*metrics['entropy'])
        ax2.plot(steps, values, 'g-', alpha=0.7)
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Entropy')
    ax2.set_title('Actor Entropy')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: KL Loss over steps
    ax3 = axes[1, 0]
    if metrics['kl_loss']:
        steps, values = zip(*metrics['kl_loss'])
        ax3.plot(steps, values, 'r-', alpha=0.7)
    ax3.set_xlabel('Step')
    ax3.set_ylabel('KL Loss')
    ax3.set_title('KL Divergence Loss')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Response Length over steps
    ax4 = axes[1, 1]
    if metrics['response_length_mean']:
        steps, values = zip(*metrics['response_length_mean'])
        ax4.plot(steps, values, 'm-', alpha=0.7)
    ax4.set_xlabel('Step')
    ax4.set_ylabel('Response Length')
    ax4.set_title('Mean Response Length')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {output_path}")
    else:
        plt.show()
    
    return fig


def print_summary(metrics):
    """Print summary statistics."""
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    
    if metrics['score_mean']:
        steps, values = zip(*metrics['score_mean'])
        print(f"Steps completed: {max(steps)}")
        print(f"Score (mean): {values[-1]:.4f} (latest), {max(values):.4f} (best)")
    
    if metrics['val_acc']:
        steps, values = zip(*metrics['val_acc'])
        print(f"Validation Accuracy: {values[-1]:.4f} (latest), {max(values):.4f} (best)")
    
    if metrics['entropy']:
        _, values = zip(*metrics['entropy'])
        print(f"Entropy: {values[-1]:.4f} (latest)")
    
    if metrics['throughput']:
        _, values = zip(*metrics['throughput'])
        print(f"Throughput: {sum(values)/len(values):.2f} tokens/sec (avg)")
    
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Plot VERL training metrics')
    parser.add_argument('log_file', help='Path to the log file')
    parser.add_argument('--output', '-o', help='Output path for the plot (e.g., metrics.png)')
    args = parser.parse_args()
    
    print(f"Parsing log file: {args.log_file}")
    metrics = parse_log_file(args.log_file)
    
    print_summary(metrics)
    plot_metrics(metrics, args.output)


if __name__ == '__main__':
    main()
