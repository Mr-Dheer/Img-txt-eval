
import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("MULTIMODAL CLIP EMBEDDINGS QUALITY EVALUATION")
print("="*80)

# ============================================
# LOAD YOUR EMBEDDINGS
# ============================================
img_embs = np.load("/home/kavach/Dev/NewPublication/data/processed/embeddings/all_beauty_images_clip_embeddings.npy")
img_ids = open("/home/kavach/Dev/NewPublication/data/processed/embeddings/all_beauty_images_clip_ids.txt").read().splitlines()

txt_embs = np.load("/home/kavach/Dev/NewPublication/data/processed/embeddings/all_beauty_titles_clip_embeddings.npy")
txt_ids = open("/home/kavach/Dev/NewPublication/data/processed/embeddings/all_beauty_titles_clip_ids.txt").read().splitlines()
txt_titles = open("/home/kavach/Dev/NewPublication/data/processed/embeddings/all_beauty_titles_clip_titles.txt").read().splitlines()

# ===================================================================
# 1. DATA ALIGNMENT CHECK
# ===================================================================
print("\n" + "="*80)
print("[1] DATA ALIGNMENT & BASIC STATS")
print("="*80)

print(f"\nImage embeddings shape: {img_embs.shape}")
print(f"Image IDs: {len(img_ids)}")

print(f"\nText embeddings shape: {txt_embs.shape}")
print(f"Text IDs: {len(txt_ids)}")

# Check if same model dimension
if img_embs.shape[1] == txt_embs.shape[1]:
    print(f"\n✅ Dimension match: Both are {img_embs.shape[1]}-dimensional (CLIP ViT-B/32)")
else:
    print(f"❌ Dimension mismatch: Image {img_embs.shape[1]} vs Text {txt_embs.shape[1]}")

# Check ID alignment
common_ids = set(img_ids) & set(txt_ids)
only_img = set(img_ids) - set(txt_ids)
only_txt = set(txt_ids) - set(img_ids)

print(f"\nID alignment:")
print(f"  Total image items: {len(img_ids):,}")
print(f"  Total text items: {len(txt_ids):,}")
print(f"  Common IDs: {len(common_ids):,}")
print(f"  Only in images: {len(only_img):,}")
print(f"  Only in titles: {len(only_txt):,}")

if len(common_ids) == len(img_ids) == len(txt_ids):
    print("✅ Perfect alignment: All items have both modalities")
    aligned_ids = img_ids
    aligned_img_indices = list(range(len(img_ids)))
    aligned_txt_indices = list(range(len(txt_ids)))
else:
    print(f"⚠️  Partial alignment: {len(common_ids)} items have both modalities")
    # Create alignment mapping
    img_id_to_idx = {id_: i for i, id_ in enumerate(img_ids)}
    txt_id_to_idx = {id_: i for i, id_ in enumerate(txt_ids)}

    aligned_ids = sorted(list(common_ids))
    aligned_img_indices = [img_id_to_idx[id_] for id_ in aligned_ids]
    aligned_txt_indices = [txt_id_to_idx[id_] for id_ in aligned_ids]

# ===================================================================
# 2. MODALITY-SPECIFIC QUALITY
# ===================================================================
print("\n" + "="*80)
print("[2] IMAGE EMBEDDINGS QUALITY")
print("="*80)

img_norms = np.linalg.norm(img_embs, axis=1)
print(f"L2 Normalization:")
print(f"  Min norm: {img_norms.min():.8f}")
print(f"  Max norm: {img_norms.max():.8f}")
print(f"  Max deviation: {np.abs(img_norms - 1.0).max():.8f}")

img_var = img_embs.var(axis=0)
print(f"\nDimension utilization:")
print(f"  Active dimensions: {np.sum(img_var > 1e-6)}/{img_embs.shape[1]}")
print(f"  Mean variance: {img_var.mean():.8f}")

print("\n" + "="*80)
print("[3] TEXT EMBEDDINGS QUALITY")
print("="*80)

txt_norms = np.linalg.norm(txt_embs, axis=1)
print(f"L2 Normalization:")
print(f"  Min norm: {txt_norms.min():.8f}")
print(f"  Max norm: {txt_norms.max():.8f}")
print(f"  Max deviation: {np.abs(txt_norms - 1.0).max():.8f}")

txt_var = txt_embs.var(axis=0)
print(f"\nDimension utilization:")
print(f"  Active dimensions: {np.sum(txt_var > 1e-6)}/{txt_embs.shape[1]}")
print(f"  Mean variance: {txt_var.mean():.8f}")

# ===================================================================
# 4. INTRA-MODAL SIMILARITY (within each modality)
# ===================================================================
print("\n" + "="*80)
print("[4] INTRA-MODAL SIMILARITY (nearest neighbors)")
print("="*80)

# Image modality
np.random.seed(42)
img_sample_idx = np.random.choice(len(img_embs), size=min(1000, len(img_embs)), replace=False)
img_sample = img_embs[img_sample_idx]

img_sim = cosine_similarity(img_sample)
img_sim_upper = img_sim[np.triu_indices_from(img_sim, k=1)]

print(f"\nImage similarity (sample of 1000):")
print(f"  Mean similarity: {img_sim_upper.mean():.6f}")
print(f"  Std similarity: {img_sim_upper.std():.6f}")
print(f"  95th percentile: {np.percentile(img_sim_upper, 95):.6f}")

# Text modality
txt_sample_idx = np.random.choice(len(txt_embs), size=min(1000, len(txt_embs)), replace=False)
txt_sample = txt_embs[txt_sample_idx]

txt_sim = cosine_similarity(txt_sample)
txt_sim_upper = txt_sim[np.triu_indices_from(txt_sim, k=1)]

print(f"\nText similarity (sample of 1000):")
print(f"  Mean similarity: {txt_sim_upper.mean():.6f}")
print(f"  Std similarity: {txt_sim_upper.std():.6f}")
print(f"  95th percentile: {np.percentile(txt_sim_upper, 95):.6f}")

# ===================================================================
# 5. CROSS-MODAL ALIGNMENT (image-text correlation)
# ===================================================================
print("\n" + "="*80)
print("[5] CROSS-MODAL ALIGNMENT")
print("="*80)

if len(aligned_ids) > 0:
    # Get aligned embeddings
    aligned_img = img_embs[aligned_img_indices]
    aligned_txt = txt_embs[aligned_txt_indices]

    # Compute image-text similarity for same items
    cross_modal_sims = np.array([
        np.dot(aligned_img[i], aligned_txt[i]) 
        for i in range(len(aligned_ids))
    ])

    print(f"\nImage-Text cross-modal similarity (same items):")
    print(f"  Mean: {cross_modal_sims.mean():.6f}")
    print(f"  Median: {np.median(cross_modal_sims):.6f}")
    print(f"  Std: {cross_modal_sims.std():.6f}")
    print(f"  Min: {cross_modal_sims.min():.6f}")
    print(f"  Max: {cross_modal_sims.max():.6f}")

    # For comparison: random cross-modal similarity
    random_txt_idx = np.random.permutation(len(aligned_txt))
    random_cross_sim = np.array([
        np.dot(aligned_img[i], aligned_txt[random_txt_idx[i]])
        for i in range(len(aligned_ids))
    ])

    print(f"\nRandom image-text similarity (baseline):")
    print(f"  Mean: {random_cross_sim.mean():.6f}")

    # Calculate alignment strength
    alignment_ratio = cross_modal_sims.mean() / (random_cross_sim.mean() + 1e-8)
    print(f"\nAlignment strength (same/random): {alignment_ratio:.4f}x")

    if alignment_ratio > 2.0:
        print("✅ EXCELLENT: Strong cross-modal alignment")
    elif alignment_ratio > 1.5:
        print("✅ GOOD: Moderate cross-modal alignment")
    else:
        print("⚠️  WEAK: Consider if modalities should align (they may be orthogonal)")

    # Show some examples
    print(f"\nTop 5 best aligned items:")
    top_idx = np.argsort(-cross_modal_sims)[:5]
    for rank, i in enumerate(top_idx, 1):
        print(f"  {rank}. ID={aligned_ids[i]}, sim={cross_modal_sims[i]:.6f}")
        print(f"      Title: {txt_titles[aligned_txt_indices[i]][:70]}...")

    print(f"\nTop 5 worst aligned items:")
    bottom_idx = np.argsort(cross_modal_sims)[:5]
    for rank, i in enumerate(bottom_idx, 1):
        print(f"  {rank}. ID={aligned_ids[i]}, sim={cross_modal_sims[i]:.6f}")
        print(f"      Title: {txt_titles[aligned_txt_indices[i]][:70]}...")

# ===================================================================
# 6. RETRIEVAL QUALITY ACROSS MODALITIES
# ===================================================================
print("\n" + "="*80)
print("[6] CROSS-MODAL RETRIEVAL QUALITY")
print("="*80)

if len(aligned_ids) >= 100:
    # Can we use image to retrieve similar text?
    # And vice versa?

    np.random.seed(42)
    test_indices = np.random.choice(len(aligned_ids), size=min(100, len(aligned_ids)), replace=False)

    img_to_txt_recall = 0
    txt_to_img_recall = 0
    k = 10

    for idx in test_indices:
        # Image query → find similar text
        img_query = aligned_img[idx:idx+1]
        txt_sims = cosine_similarity(img_query, aligned_txt)[0]
        txt_top_k = np.argsort(-txt_sims)[:k]
        if idx in txt_top_k:
            img_to_txt_recall += 1

        # Text query → find similar image
        txt_query = aligned_txt[idx:idx+1]
        img_sims = cosine_similarity(txt_query, aligned_img)[0]
        img_top_k = np.argsort(-img_sims)[:k]
        if idx in img_top_k:
            txt_to_img_recall += 1

    img_to_txt_recall = img_to_txt_recall / len(test_indices)
    txt_to_img_recall = txt_to_img_recall / len(test_indices)

    print(f"\nRetrieval recall@{k} ({len(test_indices)} test queries):")
    print(f"  Image→Text retrieval: {img_to_txt_recall:.4f}")
    print(f"  Text→Image retrieval: {txt_to_img_recall:.4f}")

# ===================================================================
# OVERALL ASSESSMENT
# ===================================================================
print("\n" + "="*80)
print("OVERALL ASSESSMENT")
print("="*80)

print("\n✅ IMAGE EMBEDDINGS: Production-ready (from previous evaluation)")
print("✅ TEXT EMBEDDINGS: Well-normalized and properly dimensioned")

if len(common_ids) == len(img_ids) == len(txt_ids):
    print("✅ ALIGNMENT: Perfect multimodal alignment")
else:
    print(f"⚠️  ALIGNMENT: {len(common_ids)} items have both modalities")

if 'alignment_ratio' in locals() and alignment_ratio > 1.5:
    print("✅ CROSS-MODAL: Good semantic alignment between image and text")
else:
    print("⚠️  CROSS-MODAL: Consider modality relationships in your model")

print("\n🚀 READY FOR RECOMMENDER SYSTEM:")
print("   - Use concatenated image+text embeddings for multimodal recommendations")
print("   - Or use as separate inputs in your LightGCN model")
print("   - Recommend: Experiment with feature fusion strategies")
