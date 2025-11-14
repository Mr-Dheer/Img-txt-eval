import re
import matplotlib.pyplot as plt
import numpy as np

def parse_log_file(log_path):
    """
    Parse SASRec log file and extract metrics.
    
    Format: epoch (val_ndcg, val_hr) (test_ndcg, test_hr)
    Example: 20 (0.0234, 0.0567) (0.0289, 0.0612)
    """
    epochs = []
    val_ndcg = []
    val_hr = []
    test_ndcg = []
    test_hr = []
    
    with open(log_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('epoch'):
                continue
            
            # Parse: epoch (val_ndcg, val_hr) (test_ndcg, test_hr)
            parts = line.split()
            if len(parts) >= 5:
                try:
                    epoch = int(parts[0])
                    
                    # Extract validation metrics
                    val_str = ' '.join(parts[1:3])  # "(0.0234, 0.0567)"
                    val_nums = re.findall(r'[\d.]+', val_str)
                    
                    # Extract test metrics
                    test_str = ' '.join(parts[3:5])  # "(0.0289, 0.0612)"
                    test_nums = re.findall(r'[\d.]+', test_str)
                    
                    if len(val_nums) >= 2 and len(test_nums) >= 2:
                        epochs.append(epoch)
                        val_ndcg.append(float(val_nums[0]))
                        val_hr.append(float(val_nums[1]))
                        test_ndcg.append(float(test_nums[0]))
                        test_hr.append(float(test_nums[1]))
                except:
                    continue
    
    return {
        'epochs': epochs,
        'val_ndcg': val_ndcg,
        'val_hr': val_hr,
        'test_ndcg': test_ndcg,
        'test_hr': test_hr
    }

def compare_models(baseline_log, clip_log, output_dir='./'):
    """
    Compare baseline and CLIP models, generate plots and summary.
    """
    print("="*60)
    print("SASRec: Baseline vs CLIP Comparison")
    print("="*60)
    
    # Parse logs
    print("\nParsing log files...")
    baseline = parse_log_file(baseline_log)
    clip = parse_log_file(clip_log)
    
    if not baseline['epochs'] or not clip['epochs']:
        print("Error: Could not parse log files!")
        return
    
    # Print best results
    print("\n" + "-"*60)
    print("BASELINE (ID-only)")
    print("-"*60)
    print(f"Best Validation NDCG@10: {max(baseline['val_ndcg']):.4f}")
    print(f"Best Validation HR@10:   {max(baseline['val_hr']):.4f}")
    print(f"Best Test NDCG@10:       {max(baseline['test_ndcg']):.4f}")
    print(f"Best Test HR@10:         {max(baseline['test_hr']):.4f}")
    
    print("\n" + "-"*60)
    print("WITH CLIP")
    print("-"*60)
    print(f"Best Validation NDCG@10: {max(clip['val_ndcg']):.4f}")
    print(f"Best Validation HR@10:   {max(clip['val_hr']):.4f}")
    print(f"Best Test NDCG@10:       {max(clip['test_ndcg']):.4f}")
    print(f"Best Test HR@10:         {max(clip['test_hr']):.4f}")
    
    # Calculate improvements
    print("\n" + "-"*60)
    print("RELATIVE IMPROVEMENT")
    print("-"*60)
    
    val_ndcg_imp = (max(clip['val_ndcg']) - max(baseline['val_ndcg'])) / max(baseline['val_ndcg']) * 100
    val_hr_imp = (max(clip['val_hr']) - max(baseline['val_hr'])) / max(baseline['val_hr']) * 100
    test_ndcg_imp = (max(clip['test_ndcg']) - max(baseline['test_ndcg'])) / max(baseline['test_ndcg']) * 100
    test_hr_imp = (max(clip['test_hr']) - max(baseline['test_hr'])) / max(baseline['test_hr']) * 100
    
    print(f"Validation NDCG@10: {val_ndcg_imp:+.2f}%")
    print(f"Validation HR@10:   {val_hr_imp:+.2f}%")
    print(f"Test NDCG@10:       {test_ndcg_imp:+.2f}%")
    print(f"Test HR@10:         {test_hr_imp:+.2f}%")
    
    # Create plots
    print("\n" + "-"*60)
    print("Generating plots...")
    print("-"*60)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('SASRec: Baseline vs CLIP Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: Validation NDCG@10
    axes[0, 0].plot(baseline['epochs'], baseline['val_ndcg'], 'o-', label='Baseline', linewidth=2)
    axes[0, 0].plot(clip['epochs'], clip['val_ndcg'], 's-', label='CLIP', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('NDCG@10')
    axes[0, 0].set_title('Validation NDCG@10')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Validation HR@10
    axes[0, 1].plot(baseline['epochs'], baseline['val_hr'], 'o-', label='Baseline', linewidth=2)
    axes[0, 1].plot(clip['epochs'], clip['val_hr'], 's-', label='CLIP', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('HR@10')
    axes[0, 1].set_title('Validation HR@10')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Test NDCG@10
    axes[1, 0].plot(baseline['epochs'], baseline['test_ndcg'], 'o-', label='Baseline', linewidth=2)
    axes[1, 0].plot(clip['epochs'], clip['test_ndcg'], 's-', label='CLIP', linewidth=2)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('NDCG@10')
    axes[1, 0].set_title('Test NDCG@10')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Test HR@10
    axes[1, 1].plot(baseline['epochs'], baseline['test_hr'], 'o-', label='Baseline', linewidth=2)
    axes[1, 1].plot(clip['epochs'], clip['test_hr'], 's-', label='CLIP', linewidth=2)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('HR@10')
    axes[1, 1].set_title('Test HR@10')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = f'{output_dir}/comparison_plot.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved plot to: {output_path}")
    
    # Save numerical comparison
    summary_path = f'{output_dir}/comparison_summary.txt'
    with open(summary_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("SASRec: Baseline vs CLIP Comparison\n")
        f.write("="*60 + "\n\n")
        
        f.write("-"*60 + "\n")
        f.write("BASELINE (ID-only)\n")
        f.write("-"*60 + "\n")
        f.write(f"Best Validation NDCG@10: {max(baseline['val_ndcg']):.4f}\n")
        f.write(f"Best Validation HR@10:   {max(baseline['val_hr']):.4f}\n")
        f.write(f"Best Test NDCG@10:       {max(baseline['test_ndcg']):.4f}\n")
        f.write(f"Best Test HR@10:         {max(baseline['test_hr']):.4f}\n\n")
        
        f.write("-"*60 + "\n")
        f.write("WITH CLIP\n")
        f.write("-"*60 + "\n")
        f.write(f"Best Validation NDCG@10: {max(clip['val_ndcg']):.4f}\n")
        f.write(f"Best Validation HR@10:   {max(clip['val_hr']):.4f}\n")
        f.write(f"Best Test NDCG@10:       {max(clip['test_ndcg']):.4f}\n")
        f.write(f"Best Test HR@10:         {max(clip['test_hr']):.4f}\n\n")
        
        f.write("-"*60 + "\n")
        f.write("RELATIVE IMPROVEMENT\n")
        f.write("-"*60 + "\n")
        f.write(f"Validation NDCG@10: {val_ndcg_imp:+.2f}%\n")
        f.write(f"Validation HR@10:   {val_hr_imp:+.2f}%\n")
        f.write(f"Test NDCG@10:       {test_ndcg_imp:+.2f}%\n")
        f.write(f"Test HR@10:         {test_hr_imp:+.2f}%\n")
    
    print(f"✓ Saved summary to: {summary_path}")
    print("\n" + "="*60)

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) != 3:
        print("Usage: python compare_results.py <baseline_log.txt> <clip_log.txt>")
        print("\nExample:")
        print("  python compare_results.py \\")
        print("    All_Beauty_baseline_run1/log.txt \\")
        print("    All_Beauty_clip_run1/log.txt")
        sys.exit(1)
    
    baseline_log = sys.argv[1]
    clip_log = sys.argv[2]
    
    compare_models(baseline_log, clip_log)
