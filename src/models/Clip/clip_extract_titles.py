#!/usr/bin/env python3
"""
Extract CLIP **text** embeddings for product titles (e.g., Amazon All_Beauty).

Input: CSV (or JSON/JSONL) with:
  - item id column (e.g., 'asin')
  - title column (e.g., 'title' or reviews 'summary')

Outputs:
  <prefix>_embeddings.npy   # [N, D] float32 (L2-normalized)
  <prefix>_embeddings.pt    # dict {'ids','titles','embeddings' (torch.FloatTensor)}
  <prefix>_ids.txt          # N lines
  <prefix>_titles.txt       # N lines
"""





import argparse
import gzip
import json
import os
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


# ---------- I/O helpers ----------

def read_table(path: str, fmt: str) -> pd.DataFrame:
    fmt = fmt.lower()
    if fmt == "auto":
        if path.endswith(".csv"):
            fmt = "csv"
        elif path.endswith(".json") or path.endswith(".jsonl") or path.endswith(".gz"):
            fmt = "json"
        else:
            fmt = "csv"

    if fmt == "csv":
        return pd.read_csv(path)

    if fmt == "json":
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        return pd.DataFrame(rows)

    raise ValueError(f"Unsupported format: {fmt}")


# ---------- CLIP text encoding ----------

@torch.no_grad()
def encode_titles(
    titles: List[str],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
    batch_size: int,
    fp16: bool,
) -> np.ndarray:
    embs = []
    total = (len(titles) + batch_size - 1) // batch_size
    for i in tqdm(range(0, len(titles), batch_size), desc="Encoding titles", total=total):
        batch = titles[i : i + batch_size]
        inputs = processor.tokenizer(batch, padding=True, truncation=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        if fp16 and device.type == "cuda":
            with torch.cuda.amp.autocast(dtype=torch.float16):
                feats = model.get_text_features(**inputs)
        else:
            feats = model.get_text_features(**inputs)

        feats = F.normalize(feats, dim=-1)  # cosine-normalized
        embs.append(feats.cpu())
    return torch.cat(embs, dim=0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to CSV/JSON/JSONL(.gz)")
    ap.add_argument("--format", default="auto", choices=["auto", "csv", "json"])
    ap.add_argument("--id-col", default="asin", help="Item id column")
    ap.add_argument("--title-col", default="title", help="Title/summary column")
    ap.add_argument("--model-id", default="openai/clip-vit-base-patch32")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--fp16", action="store_true", help="Use float16 autocast (CUDA only)")
    ap.add_argument("--outfile-prefix", default="clip_titles")
    ap.add_argument("--output-dir", default=None, help="Defaults to input dir")
    args = ap.parse_args()

    # device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # load data
    print(f"Reading: {args.input}")
    df = read_table(args.input, args.format)
    assert args.id_col in df.columns, f"Missing id column: {args.id_col}"
    assert args.title_col in df.columns, f"Missing title column: {args.title_col}"

    df = df[[args.id_col, args.title_col]].copy()
    df[args.title_col] = df[args.title_col].astype(str).str.strip()
    df = df[df[args.title_col].notna() & (df[args.title_col] != "")]
    df = df.drop_duplicates(subset=[args.id_col], keep="first").reset_index(drop=True)
    df = df.sort_values(by=args.id_col).reset_index(drop=True)

    ids = df[args.id_col].astype(str).tolist()
    titles = df[args.title_col].astype(str).tolist()
    print(f"Rows after clean/dedup: {len(df)}")

    # CLIP
    print(f"Loading CLIP: {args.model_id}")
    model = CLIPModel.from_pretrained(args.model_id, use_safetensors=True).to(device)
    processor = CLIPProcessor.from_pretrained(args.model_id)
    model.eval()

    # encode
    embs = encode_titles(titles, model, processor, device, args.batch_size, args.fp16)
    N, D = embs.shape
    print(f"Embeddings: {N} x {D}")

    # outputs
    out_dir = args.output_dir or os.path.dirname(os.path.abspath(args.input)) or "."
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, args.outfile_prefix)

    np.save(base + "_embeddings.npy", embs)
    with open(base + "_ids.txt", "w", encoding="utf-8") as f:
        for x in ids: f.write(str(x) + "\n")
    with open(base + "_titles.txt", "w", encoding="utf-8") as f:
        for t in titles: f.write(" ".join(t.split()) + "\n")

    torch.save({"ids": ids, "titles": titles, "embeddings": torch.from_numpy(embs)},
               base + "_embeddings.pt")

    print("Saved:")
    print("  ", base + "_embeddings.npy")
    print("  ", base + "_embeddings.pt")
    print("  ", base + "_ids.txt")
    print("  ", base + "_titles.txt")

    # quick NN sanity check
    try:
        idx = 0
        sims = (embs[idx:idx+1] @ embs.T).ravel()
        top5 = np.argsort(-sims)[:5]
        print("\nSanity check (nearest neighbors for row 0):")
        for rank, j in enumerate(top5, start=1):
            print(f"  {rank}. id={ids[j]}  sim={float(sims[j]):.4f}  title={titles[j][:120]}")
    except Exception as e:
        print("Sanity check skipped:", e)


if __name__ == "__main__":
    main()
