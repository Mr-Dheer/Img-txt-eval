
import gzip
import json
from collections import defaultdict
import numpy as np

dataset_name = 'All_Beauty'
dataset_path = '/home/kavach/Dev/NewPublication/src/SASRec/python/data/raw/All_Beauty.json.gz'
out_path = f'/home/kavach/Dev/NewPublication/src/SASRec/python/data/{dataset_name}.txt'


MIN_USER_INTER = 5
MIN_ITEM_INTER = 5

def parse(path):
    with gzip.open(path, 'rt', encoding='utf-8') as g:
        for l in g:
            l = l.strip()
            if l:
                yield json.loads(l)

countU = defaultdict(int)
countP = defaultdict(int)

total_raw = 0
total_valid = 0

# PASS 1: count
for l in parse(dataset_path):
    total_raw += 1
    uid = l.get('reviewerID')
    asin = l.get('asin')
    ts = l.get('unixReviewTime')
    rating = l.get('overall')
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

print("=== 2018 PASS 1 STATS (before joint filter) ===")
print(f"Raw lines: {total_raw}")
print(f"Valid interactions: {total_valid}")
print(f"Total users (valid): {total_users}")
print(f"Users with >= {MIN_USER_INTER} interactions: {filtered_users} "
      f"({filtered_users / max(1, total_users):.2%})")
print(f"Total items (valid): {total_items}")
print(f"Items with >= {MIN_ITEM_INTER} interactions: {filtered_items} "
      f"({filtered_items / max(1, total_items):.2%})")
print(f"Total interactions (valid): {total_interactions}")

# PASS 2: joint filter + map + sequences
usermap, itemmap = {}, {}
usernum = itemnum = 0
User = defaultdict(list)

for l in parse(dataset_path):
    uid = l.get('reviewerID')
    asin = l.get('asin')
    ts = l.get('unixReviewTime')
    rating = l.get('overall')
    if not uid or not asin or ts is None or rating is None:
        continue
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

for u in User:
    User[u].sort(key=lambda x: x[0])

final_interactions = sum(len(seq) for seq in User.values())
seq_lengths = [len(seq) for seq in User.values()] or [0]

print("\n=== 2018 FINAL STATS (after joint filter) ===")
print(f"Kept users: {len(User)}")
print(f"Kept items: {itemnum}")
print(f"Kept interactions: {final_interactions} "
      f"({final_interactions / max(1, total_interactions):.2%} of valid)")
print(f"Avg seq len: {np.mean(seq_lengths):.2f}")
print(f"Median seq len: {np.median(seq_lengths):.2f}")
print(f"Max seq len: {np.max(seq_lengths)}")

with open(out_path, 'w') as f:
    for u in User:
        for _, i in User[u]:
            f.write(f"{u} {i}\n")

print(f"\nWrote interactions to: {out_path}")
