import numpy as np
import torch
import pickle
from collections import OrderedDict

# ============================================================================
# Configuration - UPDATE THESE PATHS
# ============================================================================
ITEMMAP_PATH = '/home/kavach/Dev/NewPublication/src/SASRec/python/data/All_Beauty_itemmap.pkl'
CLIP_IDS_PATH = '/home/kavach/Dev/NewPublication/data/processed/embeddings/all_beauty_titles_clip_ids.txt'  # UPDATE THIS
CLIP_EMBEDDINGS_NPY_PATH = '/home/kavach/Dev/NewPublication/data/processed/embeddings/all_beauty_titles_clip_embeddings.npy'  # UPDATE THIS
OUTPUT_PATH = '/home/kavach/Dev/NewPublication/src/SASRec/python/data/All_Beauty_clip_aligned.npy'

# ============================================================================
# Load itemmap (SASRec item_id -> parent_asin)
# ============================================================================
print("Loading itemmap...")
with open(ITEMMAP_PATH, 'rb') as f:
    itemmap = pickle.load(f)

# itemmap: {parent_asin: item_id}
# We need reverse: {item_id: parent_asin}
id_to_asin = {v: k for k, v in itemmap.items()}
num_items = len(itemmap)
print(f"Loaded {num_items} items from itemmap")
print(f"Item ID range: 1 to {num_items}")

# ============================================================================
# Load CLIP IDs (in the order they appear in the embedding file)
# ============================================================================
print("\nLoading CLIP IDs...")
clip_ids = []
with open(CLIP_IDS_PATH, 'r') as f:
    for line in f:
        clip_ids.append(line.strip())

print(f"Loaded {len(clip_ids)} CLIP IDs")

# Create mapping: asin -> clip_index
asin_to_clip_idx = {asin: idx for idx, asin in enumerate(clip_ids)}

# ============================================================================
# Load CLIP embeddings
# ============================================================================
print("\nLoading CLIP embeddings...")
clip_embeddings = np.load(CLIP_EMBEDDINGS_NPY_PATH)
print(f"CLIP embeddings shape: {clip_embeddings.shape}")

if clip_embeddings.shape[0] != len(clip_ids):
    raise ValueError(f"Mismatch: {clip_embeddings.shape[0]} embeddings but {len(clip_ids)} IDs")

embedding_dim = clip_embeddings.shape[1]
print(f"Embedding dimension: {embedding_dim}")

# ============================================================================
# Align embeddings with SASRec item IDs
# ============================================================================
print("\nAligning embeddings with SASRec item IDs...")

# Initialize aligned embeddings array
# Index 0 will be padding (zeros), indices 1 to num_items will be actual items
aligned_embeddings = np.zeros((num_items + 1, embedding_dim), dtype=np.float32)

matched = 0
missing = []

for item_id in range(1, num_items + 1):
    asin = id_to_asin[item_id]
    
    if asin in asin_to_clip_idx:
        clip_idx = asin_to_clip_idx[asin]
        aligned_embeddings[item_id] = clip_embeddings[clip_idx]
        matched += 1
    else:
        # Item in SASRec but not in CLIP embeddings
        missing.append((item_id, asin))
        # Leave as zeros (will be learned from scratch if used)

print(f"\n{'='*60}")
print(f"Alignment Results:")
print(f"{'='*60}")
print(f"Total SASRec items: {num_items}")
print(f"Matched with CLIP: {matched} ({matched/num_items*100:.2f}%)")
print(f"Missing CLIP embeddings: {len(missing)} ({len(missing)/num_items*100:.2f}%)")

if missing:
    print(f"\nFirst 10 missing items:")
    for item_id, asin in missing[:10]:
        print(f"  Item ID {item_id}: {asin}")

# ============================================================================
# Save aligned embeddings
# ============================================================================
print(f"\nSaving aligned embeddings to: {OUTPUT_PATH}")
np.save(OUTPUT_PATH, aligned_embeddings)

print("\n✓ Alignment complete!")
print(f"Aligned embeddings shape: {aligned_embeddings.shape}")
print(f"  - Index 0: Padding (all zeros)")
print(f"  - Index 1-{num_items}: Item embeddings")

# ============================================================================
# Verification
# ============================================================================
print("\n" + "="*60)
print("Verification:")
print("="*60)

# Check a few random items
import random
sample_items = random.sample(range(1, min(11, num_items + 1)), min(5, num_items))

for item_id in sample_items:
    asin = id_to_asin[item_id]
    has_embedding = np.any(aligned_embeddings[item_id] != 0)
    print(f"Item {item_id} ({asin}): {'✓' if has_embedding else '✗'} has embedding")

print(f"\nPadding embedding (should be all zeros): {np.sum(np.abs(aligned_embeddings[0])):.6f}")


