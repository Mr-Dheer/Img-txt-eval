


import argparse
import json
import os
import random
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

# Optional deps
try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover - optional
    faiss = None  # type: ignore

# Optional sklearn for clustering metrics
try:
    from sklearn.metrics import silhouette_score
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
except Exception:  # pragma: no cover - optional
    silhouette_score = None  # type: ignore
    train_test_split = None  # type: ignore
    KNeighborsClassifier = None  # type: ignore


# -----------------------
# I/O helpers
# -----------------------

def read_lines(path: str) -> List[str]:
    with open(path, 'r', encoding='utf-8') as f:
        return [ln.rstrip('\n') for ln in f]


def ensure_unit_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return (x / n).astype(np.float32, copy=False)


def align_by_intersection(
    ids_a: List[str], emb_a: np.ndarray, ids_b: List[str], emb_b: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray, np.ndarray]:
    """
    Intersect on ids and return arrays sorted by the common id list.
    Returns: emb_a_aln, emb_b_aln, common_ids, idx_a, idx_b
    """
    map_a = {k: i for i, k in enumerate(ids_a)}
    map_b = {k: i for i, k in enumerate(ids_b)}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    ia = np.fromiter((map_a[k] for k in common), dtype=np.int64)
    ib = np.fromiter((map_b[k] for k in common), dtype=np.int64)
    return emb_a[ia], emb_b[ib], common, ia, ib


def choose_subset(N: int, max_eval: Optional[int], seed: int) -> np.ndarray:
    if not max_eval or max_eval <= 0 or max_eval >= N:
        return np.arange(N, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(N, size=max_eval, replace=False))


# -----------------------
# FAISS search helpers
# -----------------------

def build_faiss_index(db: np.ndarray, use_gpu: bool = False):
    """Build a cosine (inner-product) FAISS index for db vectors."""
    if faiss is None:
        return None
    d = db.shape[1]
    index = faiss.IndexFlatIP(d)
    if use_gpu:
        try:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        except Exception:
            pass  # fallback to CPU
    index.add(db.astype(np.float32, copy=False))
    return index


def faiss_topk(q: np.ndarray, index, k: int) -> Tuple[np.ndarray, np.ndarray]:
    D, I = index.search(q.astype(np.float32, copy=False), k)
    return D, I


# -----------------------
# NumPy fallback retrieval (when FAISS isn't installed)
# -----------------------

def numpy_topk_search(q: np.ndarray, db: np.ndarray, k: int, batch: int = 2048) -> Tuple[np.ndarray, np.ndarray]:
    """Brute-force cosine search using NumPy in batches.
    Assumes q and db are L2-normalized. Returns (D, I) with shapes (nq, k).
    """
    D_all: List[np.ndarray] = []
    I_all: List[np.ndarray] = []
    dbT = db.T  # (D, N)
    N = db.shape[0]
    for i in range(0, q.shape[0], batch):
        qb = q[i:i+batch]
        sims = qb @ dbT  # (b, N)
        # partial top-k per row
        idx_part = np.argpartition(-sims, kth=min(k, N)-1, axis=1)[:, :k]
        part_scores = np.take_along_axis(sims, idx_part, axis=1)
        order = np.argsort(-part_scores, axis=1)
        I = np.take_along_axis(idx_part, order, axis=1)
        D = np.take_along_axis(part_scores, order, axis=1)
        D_all.append(D.astype(np.float32, copy=False))
        I_all.append(I.astype(np.int64, copy=False))
    return np.vstack(D_all), np.vstack(I_all)


# -----------------------
# Metrics
# -----------------------

def recall_at_k_from_neighbors(I: np.ndarray, gold_idx: np.ndarray, ks=(1, 5, 10)) -> Dict[str, float]:
    """
    I: (nq, K) indices of neighbors in the database for each query.
    gold_idx: (nq,) the correct index for each query (i.e., i if aligned).
    """
    nq, K = I.shape
    out = {}
    for k in ks:
        k = min(k, K)
        hits = (I[:, :k] == gold_idx[:, None]).any(axis=1).mean()
        out[f"R@{k}"] = float(hits)
    # approx MRR using K-depth: reciprocal rank is 1/(pos+1) if within topK else 0
    rr = []
    where = (I == gold_idx[:, None])
    for i in range(nq):
        pos = np.where(where[i])[0]
        rr.append(1.0 / (pos[0] + 1) if pos.size else 0.0)
    out["MRR@K"] = float(np.mean(rr))
    return out


def alignment_auc(gold: np.ndarray, rand: np.ndarray) -> float:
    """Fraction of pairs where gold similarity > random similarity."""
    return float((gold[:, None] > rand[None, :]).mean())


# -----------------------
# Duplicate finding
# -----------------------

def nearest_neighbor_excluding_self(emb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (nn_index, nn_sim) for each row, excluding itself.
    Uses small trick: set diagonal to -inf after a matmul in chunks.
    For larger sets, FAISS is preferred; here we only need the top-1.
    """
    N, D = emb.shape
    bs = max(1, 8192 // max(1, D // 64))  # heuristic batch size
    nn_idx = np.empty(N, dtype=np.int64)
    nn_sim = np.full(N, -np.inf, dtype=np.float32)
    for i in range(0, N, bs):
        a = emb[i:i+bs]
        sims = a @ emb.T  # (bs, N)
        rows = np.arange(i, min(i+bs, N)) - i
        sims[rows, np.arange(i, min(i+bs, N))] = -np.inf  # exclude self
        idx = np.argmax(sims, axis=1)
        val = sims[np.arange(sims.shape[0]), idx]
        nn_idx[i:i+bs] = idx
        nn_sim[i:i+bs] = val
    return nn_idx, nn_sim


# -----------------------
# Optional clustering sanity
# -----------------------

def clustering_sanity(emb: np.ndarray, labels: List[str], seed: int) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if silhouette_score is not None:
        try:
            out["silhouette"] = float(silhouette_score(emb, labels, metric="cosine"))
        except Exception:
            pass
    if KNeighborsClassifier is not None and train_test_split is not None:
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                emb, labels, test_size=0.2, random_state=seed, stratify=labels
            )
            clf = KNeighborsClassifier(n_neighbors=20, metric="cosine")
            clf.fit(X_train, y_train)
            acc = float(clf.score(X_test, y_test))
            out["knn20_acc_cosine"] = acc
        except Exception:
            pass
    return out


# -----------------------
# Main
# -----------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img-emb', default='/home/kavach/Dev/NewPublication/data/processed/embeddings/all_beauty_images_clip_embeddings.npy')
    ap.add_argument('--img-ids', default='/home/kavach/Dev/NewPublication/data/processed/embeddings/all_beauty_images_clip_ids.txt')
    ap.add_argument('--txt-emb', default='/home/kavach/Dev/NewPublication/data/processed/embeddings/all_beauty_titles_clip_embeddings.npy')
    ap.add_argument('--txt-ids', default='/home/kavach/Dev/NewPublication/data/processed/embeddings/all_beauty_titles_clip_ids.txt')
    ap.add_argument('--titles', default=None, help='Optional path to titles.txt for qualitative output')
    ap.add_argument('--items-csv', default=None, help='Optional items table (CSV) to pull labels from')
    ap.add_argument('--label-col', default=None, help='Column name inside items-csv to use as label')

    ap.add_argument('--out-dir', default='eval')
    ap.add_argument('--topk', type=int, default=10)
    ap.add_argument('--use-gpu', action='store_true', help='Use FAISS GPU if available')
    ap.add_argument('--max-eval', type=int, default=50000, help='Max queries for retrieval metrics (0=all)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--numpy-batch', type=int, default=2048, help='Batch size for NumPy fallback retrieval')

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Load embeddings + ids
    img_emb = np.load(args.img_emb)
    txt_emb = np.load(args.txt_emb)
    img_ids = read_lines(args.img_ids)
    txt_ids = read_lines(args.txt_ids)

    # Normalize (idempotent if already normalized)
    img_emb = ensure_unit_norm(img_emb)
    txt_emb = ensure_unit_norm(txt_emb)

    # Align by common ids
    img_aln, txt_aln, ids, idx_img, idx_txt = align_by_intersection(img_ids, img_emb, txt_ids, txt_emb)
    N = img_aln.shape[0]
    print(f"Aligned pairs: {N}")
    if N == 0:
        raise SystemExit("No overlapping ids between image and text embeddings.")

    # Optional titles map
    titles_map: Dict[str, str] = {}
    if args.titles and os.path.exists(args.titles):
        titles_list = read_lines(args.titles)
        # titles file is aligned to txt_ids order, build map
        titles_map = {asin: titles_list[i] for i, asin in enumerate(txt_ids)}

    # Optional labels
    labels: Optional[List[str]] = None
    if args.items_csv and args.label_col:
        try:
            import pandas as pd  # local import to keep base deps minimal
            df = pd.read_csv(args.items_csv)
            if 'asin' in df.columns and args.label_col in df.columns:
                sub = df[['asin', args.label_col]].dropna()
                lab_map = dict(zip(sub['asin'].astype(str), sub[args.label_col].astype(str)))
                labels = [lab_map.get(a, None) for a in ids]
                # drop unlabeled if too many missing
                if sum(x is None for x in labels) < len(labels):
                    keep = np.array([x is not None for x in labels])
                    img_aln = img_aln[keep]
                    txt_aln = txt_aln[keep]
                    ids = [ids[i] for i in np.where(keep)[0]]
                    labels = [x for x in labels if x is not None]
                    N = img_aln.shape[0]
                    print(f"Labeled pairs kept: {N}")
                else:
                    labels = None
        except Exception as e:
            print("Label loading skipped:", e)
            labels = None

    # ----------------------------
    # 1) Retrieval metrics
    # ----------------------------
    subset_idx = choose_subset(N, args.max_eval, args.seed)
    img_q = img_aln[subset_idx]
    txt_q = txt_aln[subset_idx]

    # Build FAISS indexes
    index_txt = build_faiss_index(txt_aln, use_gpu=args.use_gpu)
    index_img = build_faiss_index(img_aln, use_gpu=args.use_gpu)

    metrics = {}

    def do_retrieval(direction: str, queries: np.ndarray, gold_in_db_offset: np.ndarray, index, db_emb: np.ndarray):
        nonlocal metrics
        if index is not None:
            D, I = faiss_topk(queries, index, k=args.topk)
        else:
            # NumPy fallback
            print(f"FAISS not available — using NumPy fallback for {direction} (batch={args.numpy_batch}).")
            D, I = numpy_topk_search(queries, db_emb, k=args.topk, batch=args.numpy_batch)

        # For aligned data, the gold index in the full DB equals the subset index remapped to full order
        gold = gold_in_db_offset
        m = recall_at_k_from_neighbors(I, gold_idx=gold, ks=(1, 5, 10))
        for k, v in m.items():
            metrics[f"{direction}_{k}"] = v
        # Save qualitative CSV
        import pandas as pd
        rows = []
        for qi in range(I.shape[0]):
            qid = ids[subset_idx[qi]]
            row = {"query_id": qid}
            if direction == 'img2txt' and titles_map:
                row["query_title"] = titles_map.get(qid, "")
            for r in range(I.shape[1]):
                db_i = I[qi, r]
                row[f"rank{r+1}_id"] = ids[db_i]
                row[f"rank{r+1}_sim"] = float(D[qi, r])
                if titles_map and direction == 'img2txt':
                    row[f"rank{r+1}_title"] = titles_map.get(ids[db_i], "")
            row["hit_in_topk"] = bool((I[qi] == gold[qi]).any())
            rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, f"retrieval_{direction}_topk.csv"), index=False)

        # Hard cases CSV
        hard = [qi for qi in range(I.shape[0]) if not (I[qi] == gold[qi]).any()]
        if hard:
            pd.DataFrame({
                'query_id': [ids[subset_idx[qi]] for qi in hard]
            }).to_csv(os.path.join(args.out_dir, f"hard_cases_{direction}.csv"), index=False)

    # For aligned data, gold index for query i is i in the full DB. After subsetting, gold index vector is subset_idx itself. After subsetting, gold index vector is subset_idx itself.
    do_retrieval('img2txt', img_q, gold_in_db_offset=subset_idx, index=index_txt, db_emb=txt_aln)
    do_retrieval('txt2img', txt_q, gold_in_db_offset=subset_idx, index=index_img, db_emb=img_aln)

    # ----------------------------
    # 2) Pair alignment & AUC-like score
    # ----------------------------
    rng = np.random.default_rng(args.seed)
    M = min(20000, N)  # sample for negatives
    samp = choose_subset(N, M, args.seed)
    gold_cos = np.sum(img_aln[samp] * txt_aln[samp], axis=1)
    # Random negatives: for each i, compare with a random j != i
    jrand = np.array([(j if (j := int(rng.integers(0, N))) != i else (j+1) % N) for i in samp])
    rand_cos = np.sum(img_aln[samp] * txt_aln[jrand], axis=1)
    metrics["pair_alignment_mean"] = float(np.mean(gold_cos))
    metrics["pair_alignment_std"] = float(np.std(gold_cos))
    metrics["rand_alignment_mean"] = float(np.mean(rand_cos))
    metrics["rand_alignment_std"] = float(np.std(rand_cos))
    metrics["alignment_auc_like"] = alignment_auc(gold_cos, rand_cos)

    import pandas as pd
    pd.DataFrame({
        'asin': [ids[i] for i in samp],
        'gold_cos': gold_cos,
        'rand_cos_vs_random': rand_cos,
    }).to_csv(os.path.join(args.out_dir, 'alignment_scores.csv'), index=False)

    # ----------------------------
    # 3) Duplicate suspects within each modality
    # ----------------------------
    def write_dupes(mod: str, emb: np.ndarray):
        # For large N this can be heavier; do a sample if too big.
        n_for_dupes = min(N, 40000)  # cap for speed; tune as needed
        sd_idx = choose_subset(N, n_for_dupes, args.seed)
        e = emb[sd_idx]
        nn_idx, nn_sim = nearest_neighbor_excluding_self(e)
        rows = []
        for r, s in zip(nn_idx, nn_sim):
            if s >= 0.95:  # threshold for near-duplicates
                a = ids[sd_idx[np.where(nn_sim == s)[0][0]]]  # current id (approx)
                b = ids[sd_idx[r]]
                rows.append({"id": a, "nn_id": b, "sim": float(s)})
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, f'duplicates_{mod}.csv'), index=False)

    write_dupes('images', img_aln)
    write_dupes('titles', txt_aln)

    # ----------------------------
    # 4) Optional clustering sanity with labels
    # ----------------------------
    if labels is not None and len(set(labels)) >= 2:
        cl_img = clustering_sanity(img_aln, labels, args.seed)
        cl_txt = clustering_sanity(txt_aln, labels, args.seed)
        metrics.update({f"cluster_img_{k}": v for k, v in cl_img.items()})
        metrics.update({f"cluster_txt_{k}": v for k, v in cl_txt.items()})
        with open(os.path.join(args.out_dir, 'cluster_report.json'), 'w', encoding='utf-8') as f:
            json.dump({"img": cl_img, "txt": cl_txt}, f, indent=2)

    # Save metrics JSON
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    # Pretty-print a short summary
    print("\n=== Summary ===")
    for k in sorted(metrics.keys()):
        if k.endswith(('R@1', 'R@5', 'R@10', 'MRR@K', 'alignment_auc_like')) or 'pair_alignment_mean' in k:
            print(f"{k:28s}: {metrics[k]:.4f}")
    print(f"\nWrote outputs to: {args.out_dir}")


if __name__ == '__main__':
    main()
