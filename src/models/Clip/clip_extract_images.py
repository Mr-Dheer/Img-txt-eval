#!/usr/bin/env python3
"""
CLIP image embeddings for Amazon items.

Reads an aligned CSV produced by your preprocessor:
    images.csv  with columns:  asin,image
where `image` is either a local file path OR an HTTP(S) URL.

Outputs (aligned with input row order):
    <prefix>_embeddings.npy   # [N, D] float32 (L2-normalized)
    <prefix>_embeddings.pt    # dict {'ids','embeddings': torch.FloatTensor}
    <prefix>_ids.txt          # N lines (asin per row)

If an image fails to load, we insert a 224x224 black image to PRESERVE alignment.
"""

import argparse
import csv
import io
import os
from typing import List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


# -----------------------------
# I/O
# -----------------------------
def read_image_list(path: str) -> Tuple[List[str], List[str]]:
    asins, imgs = [], []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        try:
            asin_idx = header.index("asin")
            img_idx = header.index("image")
        except ValueError:
            raise ValueError("CSV must have headers 'asin' and 'image'")
        for row in r:
            asins.append(row[asin_idx])
            imgs.append(row[img_idx])
    return asins, imgs


# -----------------------------
# Image loading
# -----------------------------
def fetch_url_bytes(url: str, timeout: int = 15) -> bytes:
    # Try requests, fallback to urllib
    try:
        import requests
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        return resp.content
    except Exception:
        try:
            from urllib.request import urlopen
            with urlopen(url, timeout=timeout) as resp:
                return resp.read()
        except Exception:
            raise

def load_image_any(path_or_url: str) -> Image.Image:
    if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
        data = fetch_url_bytes(path_or_url)
        return Image.open(io.BytesIO(data)).convert("RGB")
    else:
        return Image.open(path_or_url).convert("RGB")


# -----------------------------
# CLIP encoding
# -----------------------------
@torch.no_grad()
def encode_images(
    img_paths: List[str],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
    batch_size: int,
    fp16: bool,
) -> np.ndarray:
    embs = []
    total = (len(img_paths) + batch_size - 1) // batch_size
    for i in tqdm(range(0, len(img_paths), batch_size), total=total, desc="Encoding images"):
        batch = img_paths[i:i+batch_size]
        images = []
        for p in batch:
            try:
                img = load_image_any(p)
            except Exception:
                # keep alignment if image fails
                img = Image.new("RGB", (224, 224), (0, 0, 0))
            images.append(img)

        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)

        if fp16 and device.type == "cuda":
            with torch.cuda.amp.autocast(dtype=torch.float16):
                feats = model.get_image_features(pixel_values=pixel_values)
        else:
            feats = model.get_image_features(pixel_values=pixel_values)

        feats = F.normalize(feats, dim=-1)  # cosine-normalized
        embs.append(feats.cpu())

    return torch.cat(embs, dim=0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to images.csv (columns: asin,image)")
    ap.add_argument("--out-dir", required=True, help="Directory to save outputs")
    ap.add_argument("--outfile-prefix", default="all_beauty_images_clip")
    ap.add_argument("--model-id", default="openai/clip-vit-base-patch32")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    # device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # data
    print(f"Reading: {args.input}")
    asins, img_paths = read_image_list(args.input)
    print(f"Rows: {len(asins)}")

    # model
    print(f"Loading CLIP: {args.model_id}")
    model = CLIPModel.from_pretrained(args.model_id, use_safetensors=True).to(device)
    processor = CLIPProcessor.from_pretrained(args.model_id)
    model.eval()

    # encode
    embs = encode_images(img_paths, model, processor, device, args.batch_size, args.fp16)
    N, D = embs.shape
    print(f"Embeddings: {N} x {D}")

    # save
    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.join(args.out_dir, args.outfile_prefix)

    np.save(base + "_embeddings.npy", embs)
    with open(base + "_ids.txt", "w", encoding="utf-8") as f:
        for a in asins:
            f.write(a + "\n")
    torch.save({"ids": asins, "embeddings": torch.from_numpy(embs)}, base + "_embeddings.pt")

    print("Saved:")
    print("  ", base + "_embeddings.npy")
    print("  ", base + "_embeddings.pt")
    print("  ", base + "_ids.txt")


if __name__ == "__main__":
    main()
