# import gzip
# import json
# from collections import defaultdict

# dataset_name = 'All_Beauty'
# src_path = '/home/kavach/Dev/NewPublication/src/SASRec/python/data/raw/All_Beauty.jsonl.gz'

# def parse(path):
#     with gzip.open(path, 'rt', encoding='utf-8') as g:
#         for l in g:
#             l = l.strip()
#             if l:
#                 yield json.loads(l)

# countU = defaultdict(int)
# countP = defaultdict(int)

# # 1st pass: count
# for l in parse(src_path):
#     rev = l.get('user_id')
#     asin = l.get('parent_asin') or l.get('asin')
#     time = l.get('timestamp') or l.get('sort_timestamp')
#     if not rev or not asin or time is None:
#         continue

#     countU[rev] += 1
#     countP[asin] += 1

# # 2nd pass: filter + map + collect
# usermap, itemmap = {}, {}
# usernum = itemnum = 0
# User = defaultdict(list)

# for l in parse(src_path):
#     rev = l.get('user_id')
#     asin = l.get('parent_asin') or l.get('asin')
#     time = l.get('timestamp') or l.get('sort_timestamp')
#     if not rev or not asin or time is None:
#         continue

#     if countU[rev] < 5 or countP[asin] < 5:
#         continue

#     if rev not in usermap:
#         usernum += 1
#         usermap[rev] = usernum
#     if asin not in itemmap:
#         itemnum += 1
#         itemmap[asin] = itemnum

#     userid = usermap[rev]
#     itemid = itemmap[asin]
#     User[userid].append([time, itemid])

# # sort by time
# for userid in User:
#     User[userid].sort(key=lambda x: x[0])

# print(usernum, itemnum)

# # write interactions
# with open(f'{dataset_name}.txt', 'w') as f:
#     for userid in User:
#         for _, itemid in User[userid]:
#             f.write(f'{userid} {itemid}\n')


import gzip
import json
from collections import defaultdict
from datetime import datetime
import numpy as np

dataset_name = 'All_Beauty'
src_path = '/home/kavach/Dev/NewPublication/src/SASRec/python/data/raw/All_Beauty.jsonl.gz'
out_path = f'/home/kavach/Dev/NewPublication/src/SASRec/python/data/{dataset_name}.txt'


MIN_USER_INTER = 5
MIN_ITEM_INTER = 5

def to_unix(t):
    """Normalize timestamps to integer seconds since epoch. Returns None if invalid."""
    if t is None:
        return None
    if isinstance(t, (int, float)):
        # Heuristic: if it's too big, assume ms
        if t > 10**12:
            return int(t / 1000)
        return int(t)
    if isinstance(t, str):
        t = t.strip()
        if not t:
            return None

        # Try int-like strings
        if t.isdigit():
            ts = int(t)
            if ts > 10**12:
                ts = ts // 1000
            return ts

        # Try ISO formats
        # Handles ...Z, timezone offsets, etc.
        for fmt in (
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%S.%f%z",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d"
        ):
            try:
                # Add UTC if naive and fmt expects %z
                if "%z" in fmt and ("+" not in t and "-" not in t[-6:] and "Z" not in t):
                    continue
                ts = datetime.strptime(t.replace("Z", "+0000"), fmt).timestamp()
                return int(ts)
            except ValueError:
                continue
        return None
    return None

def parse(path):
    with gzip.open(path, 'rt', encoding='utf-8') as g:
        for line in g:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue

# ---------- PASS 1: count raw + valid ----------

countU = defaultdict(int)
countP = defaultdict(int)

total_raw = 0
total_valid = 0

for d in parse(src_path):
    total_raw += 1

    uid = d.get('user_id')
    asin = d.get('asin') or d.get('parent_asin')
    rating = d.get('rating') or d.get('overall')
    ts = to_unix(d.get('timestamp') or d.get('sort_timestamp'))

    if not uid or not asin or ts is None or rating is None:
        continue

    total_valid += 1
    countU[uid] += 1
    countP[asin] += 1

total_users = len(countU)
total_items = len(countP)
total_interactions = sum(countU.values())

filtered_users = sum(1 for u, c in countU.items() if c >= MIN_USER_INTER)
filtered_items = sum(1 for i, c in countP.items() if c >= MIN_ITEM_INTER)

print("=== PASS 1 STATS (before joint filter) ===")
print(f"Raw lines: {total_raw}")
print(f"Valid interactions (uid+asin+time+rating): {total_valid}")
print(f"Total users (valid): {total_users}")
print(f"Users with >= {MIN_USER_INTER} interactions: {filtered_users} "
      f"({filtered_users / max(1, total_users):.2%})")
print(f"Total items (valid): {total_items}")
print(f"Items with >= {MIN_ITEM_INTER} interactions: {filtered_items} "
      f"({filtered_items / max(1, total_items):.2%})")
print(f"Total interactions (valid): {total_interactions}")

# ---------- PASS 2: apply joint filter + remap + build sequences ----------

usermap = {}
itemmap = {}
usernum = 0
itemnum = 0

User = defaultdict(list)

for d in parse(src_path):
    uid = d.get('user_id')
    asin = d.get('asin') or d.get('parent_asin')
    rating = d.get('rating') or d.get('overall')
    ts = to_unix(d.get('timestamp') or d.get('sort_timestamp'))

    if not uid or not asin or ts is None or rating is None:
        continue

    # apply same thresholds as 2018: both user and item must be frequent
    if countU[uid] < MIN_USER_INTER or countP[asin] < MIN_ITEM_INTER:
        continue

    if uid not in usermap:
        usernum += 1
        usermap[uid] = usernum
    if asin not in itemmap:
        itemnum += 1
        itemmap[asin] = itemnum

    u = usermap[uid]
    i = itemmap[asin]
    User[u].append((ts, i))

# sort each user sequence by time
for u in User:
    User[u].sort(key=lambda x: x[0])

# recompute final stats
final_interactions = sum(len(seq) for seq in User.values())
seq_lengths = [len(seq) for seq in User.values()] or [0]

print("\n=== FINAL STATS (after joint filter) ===")
print(f"Kept users: {len(User)}")
print(f"Kept items: {itemnum}")
print(f"Kept interactions: {final_interactions} "
      f"({final_interactions / max(1, total_interactions):.2%} of valid)")
print(f"Avg seq len: {np.mean(seq_lengths):.2f}")
print(f"Median seq len: {np.median(seq_lengths):.2f}")
print(f"Max seq len: {np.max(seq_lengths)}")

# ---------- WRITE OUTPUT (SASRec format) ----------

with open(out_path, 'w') as f:
    for u in User:
        for _, i in User[u]:
            f.write(f"{u} {i}\n")

print(f"\nWrote interactions to: {out_path}")
