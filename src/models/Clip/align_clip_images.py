import numpy as np
import torch
import pickle
from collections import OrderedDict

# ============================================================================
# Configuration - UPDATE THESE PATHS
# ============================================================================
ITEMMAP_PATH = '/home/kavach/Dev/NewPublication/src/SASRec/python/data/All_Beauty_itemmap.pkl'
CLIP_IDS_PATH = '/home/kavach/Dev/NewPublication/data/processed/embeddings/all_beauty_images_clip_ids.txt'  # UPDATE THIS
CLIP_EMBEDDINGS_NPY_PATH = '/home/kavach/Dev/NewPublication/data/processed/embeddings/all_beauty_images_clip_embeddings.npy'  # UPDATE THIS
OUTPUT_PATH = '/home/kavach/Dev/NewPublication/src/SASRec/python/data/All_Beauty_clip_images_aligned.npy'

print("="*60)
print("Aligning CLIP IMAGE Embeddings")
print("="*60)

# Load itemmap
print("\nLoading itemmap...")
with open(ITEMMAP_PATH, 'rb') as f:
    itemmap = pickle.load(f)

id_to_asin = {v: k for k, v in itemmap.items()}
num_items = len(itemmap)
print(f"Loaded {num_items} items from itemmap")

# Load CLIP IDs
print("\nLoading CLIP image IDs...")
clip_ids = []
with open(CLIP_IDS_PATH, 'r') as f:
    for line in f:
        clip_ids.append(line.strip())
print(f"Loaded {len(clip_ids)} CLIP IDs")

asin_to_clip_idx = {asin: idx for idx, asin in enumerate(clip_ids)}

# Load CLIP embeddings
print("\nLoading CLIP image embeddings...")
clip_embeddings = np.load(CLIP_EMBEDDINGS_NPY_PATH)
print(f"CLIP embeddings shape: {clip_embeddings.shape}")

embedding_dim = clip_embeddings.shape[1]

# Align
print("\nAligning image embeddings...")
aligned_embeddings = np.zeros((num_items + 1, embedding_dim), dtype=np.float32)

matched = 0
for item_id in range(1, num_items + 1):
    asin = id_to_asin[item_id]
    if asin in asin_to_clip_idx:
        clip_idx = asin_to_clip_idx[asin]
        aligned_embeddings[item_id] = clip_embeddings[clip_idx]
        matched += 1

print(f"\nMatched: {matched}/{num_items} ({matched/num_items*100:.2f}%)")

np.save(OUTPUT_PATH, aligned_embeddings)
print(f"\n✓ Saved to: {OUTPUT_PATH}")
print(f"Shape: {aligned_embeddings.shape}")
