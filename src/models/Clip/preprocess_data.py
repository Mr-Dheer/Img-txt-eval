# preprocess_data.py
# Unified preprocessing for Amazon All_Beauty with your schema examples.
# Produces aligned CSVs:
#   items_both.csv: asin,title,image_url,image_path
#   titles.csv:     asin,title
#   images.csv:     asin,image
#
# If --download-dir is provided, tries to download images and records image_path.
# Use --require-local to keep only items with successfully downloaded local images.

import argparse, os, csv, json, gzip, re
from collections import defaultdict, Counter
from urllib.parse import urlparse
from pathlib import Path

def read_jsonl(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

def sanitize_filename(s):
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", s)
    return s[:180]

def maybe_download(url, out_dir, timeout=15):
    try:
        import requests
        os.makedirs(out_dir, exist_ok=True)
        name = sanitize_filename(os.path.basename(urlparse(url).path) or "img.jpg")
        local = os.path.join(out_dir, name)
        if not os.path.exists(local):
            r = requests.get(url, timeout=timeout)
            if r.status_code == 200 and r.content:
                with open(local, "wb") as f:
                    f.write(r.content)
            else:
                return None
        return local
    except Exception:
        return None

# --- pickers tailored to your example schema ---

def pick_image_from_metadata(meta_item):
    """
    metadata 'images' is a list of dicts with keys like: hi_res, large, thumb, variant
    Prefer hi_res > large > thumb.
    """
    imgs = meta_item.get("images")
    if isinstance(imgs, list):
        # collect candidates by priority
        for key in ["hi_res", "large", "thumb"]:
            for d in imgs:
                if isinstance(d, dict):
                    v = d.get(key)
                    if isinstance(v, str) and v.strip():
                        return v.strip()
    # some dumps may also have single string fields; include fallback
    for k in ["imageURLHighRes", "imUrl", "imageURL"]:
        v = meta_item.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
        if isinstance(v, list) and v:
            return v[0]
    return None

def pick_image_from_review(review_obj):
    """
    review 'images' is a list of dicts with small_image_url / medium_image_url / large_image_url
    Prefer large > medium > small.
    """
    imgs = review_obj.get("images")
    if isinstance(imgs, list):
        # prefer any entry that has large
        for pref in ["large_image_url", "medium_image_url", "small_image_url"]:
            for d in imgs:
                if isinstance(d, dict):
                    v = d.get(pref)
                    if isinstance(v, str) and v.strip():
                        return v.strip()
    return None

def main(args):
    # Collect per-asin info
    # We'll fill: title (product title), image_url (best we can find), image_path (if downloaded)
    items = {}  # asin -> {"title": None, "image_url": None, "image_path": None}
    review_titles = defaultdict(list)  # asin -> list of review titles (for fallback)

    # 1) Read metadata first (product title + images)
    for obj in read_jsonl(args.meta):
        asin = obj.get("asin") or obj.get(args.id_col)
        if not asin:
            continue
        rec = items.setdefault(asin, {"title": None, "image_url": None, "image_path": None})

        # product title
        t = obj.get(args.title_col)
        if t and not rec["title"]:
            rec["title"] = str(t).strip()

        # product image
        url = pick_image_from_metadata(obj)
        if url and not rec["image_url"]:
            rec["image_url"] = url

    # 2) Optionally scan reviews to help fill gaps
    if args.reviews:
        for obj in read_jsonl(args.reviews):
            asin = obj.get("asin") or obj.get(args.id_col)
            if not asin:
                continue
            # record review titles (user headlines) for fallback if no product title
            rt = obj.get(args.reviews_title_fallback)
            if rt:
                review_titles[asin].append(str(rt).strip())
            # if no image in metadata, try review images
            if asin in items and not items[asin]["image_url"]:
                url = pick_image_from_review(obj)
                if url:
                    items[asin]["image_url"] = url

    # 3) Fallback: if product title missing, use most frequent review title (if any)
    for asin, rec in items.items():
        if not rec["title"]:
            c = Counter([t for t in review_titles.get(asin, []) if t])
            if c:
                # pick most common, break ties by earliest occurrence
                most = max(c.items(), key=lambda kv: (kv[1], -review_titles[asin].index(kv[0])))[0]
                rec["title"] = most

    # 4) Filter to items with BOTH title and image_url
    asins = [a for a, r in items.items() if r["title"] and r["image_url"]]
    asins.sort()  # fixed order for alignment

    # 5) Optional download
    if args.download_dir:
        print(f"Downloading images to: {args.download_dir}")
        ok = 0
        for a in asins:
            local = maybe_download(items[a]["image_url"], args.download_dir, timeout=args.download_timeout)
            items[a]["image_path"] = local
            if local:
                ok += 1
        print(f"Downloaded OK: {ok}/{len(asins)}")

        if args.require_local:
            asins = [a for a in asins if items[a]["image_path"]]

    # 6) Write outputs (aligned)
    os.makedirs(args.out_dir, exist_ok=True)
    both_path = os.path.join(args.out_dir, "items_both.csv")
    titles_path = os.path.join(args.out_dir, "titles.csv")
    images_path = os.path.join(args.out_dir, "images.csv")

    with open(both_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["asin", "title", "image_url", "image_path"])
        for a in asins:
            r = items[a]
            w.writerow([a, r["title"], r["image_url"], r["image_path"] or ""])

    with open(titles_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["asin", "title"])
        for a in asins:
            w.writerow([a, items[a]["title"]])

    with open(images_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["asin", "image"])
        for a in asins:
            img = items[a]["image_path"] or items[a]["image_url"]
            w.writerow([a, img])

    print("Saved:")
    print(" ", both_path)
    print(" ", titles_path)
    print(" ", images_path)
    print("Aligned rows:", len(asins))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--meta", required=True, help="Path to meta json(.gz)")
    p.add_argument("--reviews", default=None, help="(Optional) reviews json(.gz) to fill missing title/images")
    p.add_argument("--id-col", default="parent_asin")
    p.add_argument("--title-col", default="title", help="Product title field in metadata")
    p.add_argument("--reviews-title-fallback", default="title", help="Review headline field (your sample uses 'title')")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--download-dir", default=None)
    p.add_argument("--require-local", action="store_true")
    p.add_argument("--download-timeout", type=int, default=15)
    args = p.parse_args()
    main(args)


# preprocess_data.py
# Enhanced preprocessing with validation, retries, and progress tracking

# import argparse, os, csv, json, gzip, re, hashlib
# from collections import defaultdict, Counter
# from urllib.parse import urlparse
# from pathlib import Path
# from io import BytesIO

# # Optional but recommended
# try:
#     from tqdm import tqdm
#     TQDM_AVAILABLE = True
# except ImportError:
#     TQDM_AVAILABLE = False
#     print("Warning: tqdm not found. Install with: pip install tqdm")

# def read_jsonl(path):
#     opener = gzip.open if path.endswith(".gz") else open
#     with opener(path, "rt", encoding="utf-8") as f:
#         for line in f:
#             line = line.strip()
#             if line:
#                 yield json.loads(line)

# def sanitize_filename(s):
#     s = re.sub(r"[^a-zA-Z0-9._-]+", "_", s)
#     return s[:180]

# def get_unique_filename(url, out_dir):
#     """Generate unique filename using URL hash."""
#     url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
#     ext = os.path.splitext(urlparse(url).path)[1] or ".jpg"
#     return f"img_{url_hash}{ext}"

# def validate_image(local_path):
#     """Validate that file is a readable image."""
#     try:
#         from PIL import Image
#         img = Image.open(local_path)
#         img.verify()
#         return True
#     except Exception:
#         return False

# def create_session_with_retries(retries=3, backoff_factor=1):
#     """Create requests session with retry strategy."""
#     import requests
#     from requests.adapters import HTTPAdapter
#     from urllib3.util.retry import Retry
    
#     session = requests.Session()
#     retry_strategy = Retry(
#         total=retries,
#         backoff_factor=backoff_factor,
#         status_forcelist=[500, 502, 503, 504],
#         allowed_methods=["GET"]
#     )
#     adapter = HTTPAdapter(max_retries=retry_strategy)
#     session.mount("https://", adapter)
#     session.mount("http://", adapter)
#     return session

# def maybe_download(url, out_dir, timeout=15, session=None):
#     """Download and validate image with retry logic."""
#     try:
#         import requests
#         from PIL import Image
        
#         if session is None:
#             session = create_session_with_retries()
        
#         os.makedirs(out_dir, exist_ok=True)
#         name = get_unique_filename(url, out_dir)
#         local = os.path.join(out_dir, name)
        
#         if not os.path.exists(local):
#             r = session.get(url, timeout=timeout)
#             if r.status_code == 200 and r.content:
#                 try:
#                     # Validate before saving
#                     img = Image.open(BytesIO(r.content))
#                     img.verify()
#                     with open(local, "wb") as f:
#                         f.write(r.content)
#                 except Exception:
#                     return None
#             else:
#                 return None
        
#         # Verify saved file is readable
#         if validate_image(local):
#             return local
#         else:
#             try:
#                 os.remove(local)
#             except:
#                 pass
#             return None
            
#     except Exception:
#         return None

# def pick_image_from_metadata(meta_item):
#     """Prefer hi_res > large > thumb images from metadata."""
#     imgs = meta_item.get("images")
#     if isinstance(imgs, list):
#         for key in ["hi_res", "large", "thumb"]:
#             for d in imgs:
#                 if isinstance(d, dict):
#                     v = d.get(key)
#                     if isinstance(v, str) and v.strip():
#                         return v.strip()
    
#     for k in ["imageURLHighRes", "imUrl", "imageURL"]:
#         v = meta_item.get(k)
#         if isinstance(v, str) and v.strip():
#             return v.strip()
#         if isinstance(v, list) and v:
#             return v[0]
#     return None

# def pick_image_from_review(review_obj):
#     """Prefer large > medium > small images from reviews."""
#     imgs = review_obj.get("images")
#     if isinstance(imgs, list):
#         for pref in ["large_image_url", "medium_image_url", "small_image_url"]:
#             for d in imgs:
#                 if isinstance(d, dict):
#                     v = d.get(pref)
#                     if isinstance(v, str) and v.strip():
#                         return v.strip()
#     return None

# def main(args):
#     items = {}
#     review_titles = defaultdict(list)
    
#     # 1) Read metadata
#     print("Reading metadata...")
#     for obj in read_jsonl(args.meta):
#         asin = obj.get("asin") or obj.get(args.id_col)
#         if not asin:
#             continue
#         rec = items.setdefault(asin, {
#             "title": None, 
#             "image_url": None, 
#             "image_path": None
#         })
        
#         t = obj.get(args.title_col)
#         if t and not rec["title"]:
#             rec["title"] = str(t).strip()
        
#         url = pick_image_from_metadata(obj)
#         if url and not rec["image_url"]:
#             rec["image_url"] = url
    
#     print(f"Found {len(items)} items with metadata")
    
#     # 2) Optional: scan reviews for gaps
#     if args.reviews:
#         print("Reading reviews...")
#         for obj in read_jsonl(args.reviews):
#             asin = obj.get("asin") or obj.get(args.id_col)
#             if not asin:
#                 continue
            
#             rt = obj.get(args.reviews_title_fallback)
#             if rt:
#                 review_titles[asin].append(str(rt).strip())
            
#             if asin in items and not items[asin]["image_url"]:
#                 url = pick_image_from_review(obj)
#                 if url:
#                     items[asin]["image_url"] = url
    
#     # 3) Fallback titles
#     print("Filling missing titles...")
#     for asin, rec in items.items():
#         if not rec["title"]:
#             c = Counter([t for t in review_titles.get(asin, []) if t])
#             if c:
#                 most = max(
#                     c.items(), 
#                     key=lambda kv: (kv[1], -review_titles[asin].index(kv[0]))
#                 )[0]
#                 rec["title"] = most
    
#     # 4) Filter items with both title and image_url
#     asins = [a for a, r in items.items() if r["title"] and r["image_url"]]
#     asins.sort()
    
#     print(f"Items with title + image_url: {len(asins)}")
    
#     # 5) Download images
#     if args.download_dir:
#         print(f"Downloading images to: {args.download_dir}")
#         session = create_session_with_retries()
#         ok = 0
#         failed = []
        
#         iterator = tqdm(asins, desc="Downloading") if TQDM_AVAILABLE else asins
        
#         for a in iterator:
#             local = maybe_download(
#                 items[a]["image_url"],
#                 args.download_dir,
#                 timeout=args.download_timeout,
#                 session=session
#             )
#             items[a]["image_path"] = local
#             if local:
#                 ok += 1
#             else:
#                 failed.append(a)
        
#         print(f"\nDownloaded OK: {ok}/{len(asins)}")
        
#         if failed:
#             print(f"Failed: {len(failed)}")
#             if len(failed) <= 10:
#                 print(f"Failed ASINs: {failed}")
            
#             with open(os.path.join(args.out_dir, "failed_downloads.txt"), "w") as f:
#                 f.write("\n".join(failed))
        
#         if args.require_local:
#             asins = [a for a in asins if items[a]["image_path"]]
#             print(f"After filtering local-only: {len(asins)}")
    
#     # 6) Write outputs
#     os.makedirs(args.out_dir, exist_ok=True)
#     both_path = os.path.join(args.out_dir, "items_both.csv")
#     titles_path = os.path.join(args.out_dir, "titles.csv")
#     images_path = os.path.join(args.out_dir, "images.csv")
    
#     with open(both_path, "w", newline="", encoding="utf-8") as f:
#         w = csv.writer(f)
#         w.writerow(["asin", "title", "image_url", "image_path"])
#         for a in asins:
#             r = items[a]
#             w.writerow([a, r["title"], r["image_url"], r["image_path"] or ""])
    
#     with open(titles_path, "w", newline="", encoding="utf-8") as f:
#         w = csv.writer(f)
#         w.writerow(["asin", "title"])
#         for a in asins:
#             w.writerow([a, items[a]["title"]])
    
#     # For CLIP: use local paths only
#     with open(images_path, "w", newline="", encoding="utf-8") as f:
#         w = csv.writer(f)
#         w.writerow(["asin", "image_path"])
#         for a in asins:
#             if items[a]["image_path"]:  # Only include locally downloaded
#                 w.writerow([a, items[a]["image_path"]])
    
#     print("\nSaved:")
#     print(f"  {both_path}")
#     print(f"  {titles_path}")
#     print(f"  {images_path}")
#     print(f"Aligned rows: {len(asins)}")

# if __name__ == "__main__":
#     p = argparse.ArgumentParser()
#     p.add_argument("--meta", required=True, help="Path to metadata json(.gz)")
#     p.add_argument("--reviews", default=None, help="Path to reviews json(.gz)")
#     p.add_argument("--id-col", default="parent_asin")
#     p.add_argument("--title-col", default="title")
#     p.add_argument("--reviews-title-fallback", default="title")
#     p.add_argument("--out-dir", required=True)
#     p.add_argument("--download-dir", default=None, help="Directory to download images")
#     p.add_argument("--require-local", action="store_true", help="Keep only locally downloaded images")
#     p.add_argument("--download-timeout", type=int, default=15)
#     args = p.parse_args()
#     main(args)
