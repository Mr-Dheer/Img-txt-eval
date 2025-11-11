import gzip
import json
from collections import defaultdict

dataset_name = 'All_Beauty'
src_path = '/home/kavach/Dev/NewPublication/src/SASRec/python/data/raw/All_Beauty.jsonl.gz'

def parse(path):
    with gzip.open(path, 'rt', encoding='utf-8') as g:
        for l in g:
            l = l.strip()
            if l:
                yield json.loads(l)

countU = defaultdict(int)
countP = defaultdict(int)

# 1st pass: count
for l in parse(src_path):
    rev = l.get('user_id')
    asin = l.get('parent_asin') or l.get('asin')
    time = l.get('timestamp') or l.get('sort_timestamp')
    if not rev or not asin or time is None:
        continue

    countU[rev] += 1
    countP[asin] += 1

# 2nd pass: filter + map + collect
usermap, itemmap = {}, {}
usernum = itemnum = 0
User = defaultdict(list)

for l in parse(src_path):
    rev = l.get('user_id')
    asin = l.get('parent_asin') or l.get('asin')
    time = l.get('timestamp') or l.get('sort_timestamp')
    if not rev or not asin or time is None:
        continue

    if countU[rev] < 5 or countP[asin] < 5:
        continue

    if rev not in usermap:
        usernum += 1
        usermap[rev] = usernum
    if asin not in itemmap:
        itemnum += 1
        itemmap[asin] = itemnum

    userid = usermap[rev]
    itemid = itemmap[asin]
    User[userid].append([time, itemid])

# sort by time
for userid in User:
    User[userid].sort(key=lambda x: x[0])

print(usernum, itemnum)

# write interactions
with open(f'{dataset_name}.txt', 'w') as f:
    for userid in User:
        for _, itemid in User[userid]:
            f.write(f'{userid} {itemid}\n')
