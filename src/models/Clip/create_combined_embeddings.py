import numpy as np
import argparse

"""
Combine CLIP text and image embeddings for multimodal recommendation.

Supports multiple combination strategies:
- concat: [text; image] (1024-dim)
- mean: (text + image) / 2 (512-dim)
- weighted: α*text + (1-α)*image (512-dim, learnable α)
- max: element-wise max(text, image) (512-dim)
"""

def combine_embeddings(text_embs, image_embs, strategy='concat', alpha=0.5):
    """
    Combine text and image embeddings.
    
    Args:
        text_embs: (N, 512) numpy array
        image_embs: (N, 512) numpy array
        strategy: 'concat', 'mean', 'weighted', or 'max'
        alpha: weight for 'weighted' strategy
        
    Returns:
        combined: (N, D) numpy array where D depends on strategy
    """
    assert text_embs.shape == image_embs.shape, \
        f"Shape mismatch: text {text_embs.shape} vs image {image_embs.shape}"
    
    N, D = text_embs.shape
    
    if strategy == 'concat':
        # Concatenate: [text; image]
        combined = np.concatenate([text_embs, image_embs], axis=1)
        print(f"Strategy: Concatenation")
        print(f"Output shape: {combined.shape} (2x input dim)")
        
    elif strategy == 'mean':
        # Average: (text + image) / 2
        combined = (text_embs + image_embs) / 2.0
        print(f"Strategy: Mean")
        print(f"Output shape: {combined.shape} (same as input)")
        
    elif strategy == 'weighted':
        # Weighted average: α*text + (1-α)*image
        combined = alpha * text_embs + (1 - alpha) * image_embs
        print(f"Strategy: Weighted (α={alpha:.2f})")
        print(f"Output shape: {combined.shape} (same as input)")
        
    elif strategy == 'max':
        # Element-wise maximum
        combined = np.maximum(text_embs, image_embs)
        print(f"Strategy: Element-wise max")
        print(f"Output shape: {combined.shape} (same as input)")
        
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    return combined


def main():
    parser = argparse.ArgumentParser(description='Combine CLIP text and image embeddings')
    parser.add_argument('--text-embeddings', required=True, 
                        help='Path to text embeddings (.npy)')
    parser.add_argument('--image-embeddings', required=True,
                        help='Path to image embeddings (.npy)')
    parser.add_argument('--output', required=True,
                        help='Output path for combined embeddings (.npy)')
    parser.add_argument('--strategy', default='concat',
                        choices=['concat', 'mean', 'weighted', 'max'],
                        help='Combination strategy')
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='Weight for text in weighted strategy (0-1)')
    
    args = parser.parse_args()
    
    # Validate alpha
    if args.strategy == 'weighted' and not (0 <= args.alpha <= 1):
        raise ValueError(f"Alpha must be in [0, 1], got {args.alpha}")
    
    # Load embeddings
    print("="*60)
    print("Combining CLIP Text and Image Embeddings")
    print("="*60)
    
    print(f"\nLoading text embeddings: {args.text_embeddings}")
    text_embs = np.load(args.text_embeddings)
    print(f"  Shape: {text_embs.shape}")
    print(f"  Dtype: {text_embs.dtype}")
    
    print(f"\nLoading image embeddings: {args.image_embeddings}")
    image_embs = np.load(args.image_embeddings)
    print(f"  Shape: {image_embs.shape}")
    print(f"  Dtype: {image_embs.dtype}")
    
    # Check alignment
    if text_embs.shape[0] != image_embs.shape[0]:
        raise ValueError(
            f"Number of items mismatch! "
            f"Text: {text_embs.shape[0]}, Image: {image_embs.shape[0]}"
        )
    
    # Combine
    print(f"\nCombining embeddings...")
    combined = combine_embeddings(text_embs, image_embs, args.strategy, args.alpha)
    
    # Statistics
    print(f"\nCombined embeddings statistics:")
    print(f"  Shape: {combined.shape}")
    print(f"  Mean: {np.mean(combined):.6f}")
    print(f"  Std: {np.std(combined):.6f}")
    print(f"  Min: {np.min(combined):.6f}")
    print(f"  Max: {np.max(combined):.6f}")
    
    # Check for NaN or Inf
    if np.any(np.isnan(combined)):
        print(f"  ⚠ WARNING: {np.sum(np.isnan(combined))} NaN values detected!")
    if np.any(np.isinf(combined)):
        print(f"  ⚠ WARNING: {np.sum(np.isinf(combined))} Inf values detected!")
    
    # Save
    print(f"\nSaving combined embeddings: {args.output}")
    np.save(args.output, combined.astype(np.float32))
    
    print("\n✓ Done!")
    print("="*60)
    
    # Usage examples
    print("\nNext steps:")
    print("  1. For concat (1024-dim), you'll need to modify model:")
    print("     self.clip_projection = nn.Linear(1024, hidden_units)")
    print()
    print("  2. For mean/weighted/max (512-dim), use existing model:")
    print(f"     python main_clip_v3_simple.py --clip_embeddings_path={args.output}")
    print()
    
    # Recommendations
    print("Recommendations:")
    if args.strategy == 'concat':
        print("  • Concat gives model most flexibility but doubles parameters")
        print("  • Use hidden_units=128 or 256 to control model size")
    elif args.strategy == 'mean':
        print("  • Mean is simple and works well when both modalities equally important")
    elif args.strategy == 'weighted':
        print(f"  • Weighted (α={args.alpha}) assumes text/image importance differs")
        print(f"  • α={args.alpha} means {args.alpha*100:.0f}% text, {(1-args.alpha)*100:.0f}% image")
    elif args.strategy == 'max':
        print("  • Max takes best feature from either modality")
        print("  • Good when modalities capture different aspects")


if __name__ == '__main__':
    main()