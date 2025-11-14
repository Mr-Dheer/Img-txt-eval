import re
import matplotlib.pyplot as plt
import numpy as np
import argparse

def parse_log_file(log_path):
    """Parse SASRec log format: 
    <epoch> (<val_ndcg>, <val_hr>) (<test_ndcg>, <test_hr>)
    """
    epochs = []
    val_ndcg = []
    val_hr = []
    test_ndcg = []
    test_hr = []

    line_pattern = re.compile(
        r"(\d+)\s*"
        r"\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)\s*"
        r"\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)"
    )

    with open(log_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("epoch"):
                continue

            m = line_pattern.match(line)
            if not m:
                continue  # skip malformed lines

            epoch = int(m.group(1))
            v_ndcg = float(m.group(2))
            v_hr = float(m.group(3))
            t_ndcg = float(m.group(4))
            t_hr = float(m.group(5))

            epochs.append(epoch)
            val_ndcg.append(v_ndcg)
            val_hr.append(v_hr)
            test_ndcg.append(t_ndcg)
            test_hr.append(t_hr)

    return {
        "epochs": epochs,
        "val_ndcg": val_ndcg,
        "val_hr": val_hr,
        "test_ndcg": test_ndcg,
        "test_hr": test_hr,
    }


def compare_all_experiments(logs, labels, output_path='all_experiments_comparison.png'):
    """Compare all experiments and generate comprehensive plots."""
    
    
    # Parse all logs
    results = {}
    for label, log_path in zip(labels, logs):
        try:
            results[label] = parse_log_file(log_path)
            print(f"✓ Loaded: {label}")
        except Exception as e:
            print(f"✗ Failed to load {label}: {e}")
            results[label] = None
    
    # Filter out failed loads
    results = {k: v for k, v in results.items() if v is not None}
    
    if not results:
        print("No valid results to compare!")
        return
    
    # Create comprehensive comparison
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('SASRec: Complete Experimental Comparison', fontsize=16, fontweight='bold')
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    # Plot 1: Test NDCG@10 (most important)
    ax = axes[0, 0]
    for i, (label, data) in enumerate(results.items()):
        ax.plot(data['epochs'], data['test_ndcg'], 'o-', label=label, 
                color=colors[i % len(colors)], linewidth=2, markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('NDCG@10')
    ax.set_title('Test NDCG@10 (Primary Metric)', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Test HR@10
    ax = axes[0, 1]
    for i, (label, data) in enumerate(results.items()):
        ax.plot(data['epochs'], data['test_hr'], 'o-', label=label,
                color=colors[i % len(colors)], linewidth=2, markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('HR@10')
    ax.set_title('Test HR@10')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Validation NDCG@10
    ax = axes[0, 2]
    for i, (label, data) in enumerate(results.items()):
        ax.plot(data['epochs'], data['val_ndcg'], 'o-', label=label,
                color=colors[i % len(colors)], linewidth=2, markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('NDCG@10')
    ax.set_title('Validation NDCG@10')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Validation HR@10
    ax = axes[1, 0]
    for i, (label, data) in enumerate(results.items()):
        ax.plot(data['epochs'], data['val_hr'], 'o-', label=label,
                color=colors[i % len(colors)], linewidth=2, markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('HR@10')
    ax.set_title('Validation HR@10')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Best Test NDCG Comparison (Bar chart)
    ax = axes[1, 1]
    best_ndcg = {label: max(data['test_ndcg']) for label, data in results.items()}
    labels_list = list(best_ndcg.keys())
    values = list(best_ndcg.values())
    bars = ax.bar(range(len(values)), values, color=colors[:len(values)])
    ax.set_xticks(range(len(labels_list)))
    ax.set_xticklabels(labels_list, rotation=45, ha='right')
    ax.set_ylabel('NDCG@10')
    ax.set_title('Best Test NDCG@10 Comparison', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.4f}',
                ha='center', va='bottom', fontsize=9)
    
    # Plot 6: Summary Table
    ax = axes[1, 2]
    ax.axis('off')
    
    # Create summary data
    summary_data = []
    baseline_ndcg = None
    for label, data in results.items():
        best_val_ndcg = max(data['val_ndcg'])
        best_test_ndcg = max(data['test_ndcg'])
        best_test_hr = max(data['test_hr'])
        
        if 'Baseline' in label or 'baseline' in label:
            baseline_ndcg = best_test_ndcg
        
        summary_data.append([label, f"{best_val_ndcg:.4f}", 
                            f"{best_test_ndcg:.4f}", f"{best_test_hr:.4f}"])
    
    # Add improvement column
    if baseline_ndcg is not None:
        for i, row in enumerate(summary_data):
            test_ndcg = float(row[2])
            improvement = ((test_ndcg - baseline_ndcg) / baseline_ndcg) * 100
            row.append(f"{improvement:+.1f}%")
    
    table = ax.table(cellText=summary_data,
                     colLabels=['Experiment', 'Val NDCG', 'Test NDCG', 'Test HR', 'vs Baseline'],
                     cellLoc='center',
                     loc='center',
                     bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style header
    num_cols = len(summary_data[0])
    for i in range(num_cols):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(summary_data) + 1):
        for j in range(num_cols):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#E7E6E6')
    
    ax.set_title('Summary Statistics', fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved comparison plot: {output_path}")
    
    # Print text summary
    print("\n" + "="*70)
    print("EXPERIMENTAL RESULTS SUMMARY")
    print("="*70)
    
    for label, data in results.items():
        best_val_ndcg = max(data['val_ndcg'])
        best_test_ndcg = max(data['test_ndcg'])
        best_test_hr = max(data['test_hr'])
        
        improvement = ""
        if baseline_ndcg and label not in ['Baseline', 'baseline']:
            imp = ((best_test_ndcg - baseline_ndcg) / baseline_ndcg) * 100
            improvement = f" ({imp:+.1f}% vs baseline)"
        
        print(f"\n{label}:")
        print(f"  Best Val NDCG@10:  {best_val_ndcg:.4f}")
        print(f"  Best Test NDCG@10: {best_test_ndcg:.4f}{improvement}")
        print(f"  Best Test HR@10:   {best_test_hr:.4f}")
    
    print("\n" + "="*70)

def main():
    parser = argparse.ArgumentParser(description='Compare all SASRec experiments')
    parser.add_argument('--logs', nargs='+', required=True,
                       help='Paths to log files')
    parser.add_argument('--labels', nargs='+', required=True,
                       help='Labels for each experiment')
    parser.add_argument('--output', default='all_experiments_comparison.png',
                       help='Output plot path')
    
    args = parser.parse_args()
    
    if len(args.logs) != len(args.labels):
        raise ValueError("Number of logs must match number of labels")
    
    compare_all_experiments(args.logs, args.labels, args.output)

if __name__ == '__main__':
    main()
