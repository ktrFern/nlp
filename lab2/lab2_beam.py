import os
import urllib.request
import numpy as np
from gensim.models import KeyedVectors

TARGET = ("шишка", "футболка")
SHOW = 10
NEIGHBORS = 150
MAX_WORDS = 4
BEAM = 10
URL = "https://marigostra.ru/static/nlp/cbow.txt"

base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
path = os.path.join(base_dir, "cbow.txt")
if not os.path.exists(path):
    print("Скачивание cbow.txt")
    urllib.request.urlretrieve(URL, path)

model = KeyedVectors.load_word2vec_format(path, binary=False)
nouns = [w for w in model.index_to_key if w.endswith("_NOUN")]
idx = {w: i for i, w in enumerate(nouns)}
M = model.vectors[[model.key_to_index[w] for w in nouns]].astype(np.float32)
M /= np.linalg.norm(M, axis=1, keepdims=True)

missing = [t for t in TARGET if t + "_NOUN" not in idx]
if missing:
    raise SystemExit(f"Нет в словаре: {missing}")
ia, ib = (idx[t + "_NOUN"] for t in TARGET)

def near(v, n):
    return np.argsort(-(M @ v))[:n]

mid = M[ia] + M[ib]
pool = np.array(sorted((set(near(M[ia], NEIGHBORS)) | set(near(M[ib], NEIGHBORS)) | set(near(mid, NEIGHBORS))) - {ia, ib}))
S = M @ M[pool].T
cols = np.arange(len(pool))

def vec(items):
    return sum((s * M[j] for j, s in items), np.zeros(M.shape[1], dtype=np.float32))

def ranks(items):
    base = M @ vec(items)
    out = []
    for sign in ((1, -1) if items else (1,)):
        sims = base[:, None] + sign * S
        sims[[j for j, _ in items], :] = -np.inf
        sims[pool, cols] = -np.inf
        ra = (sims > sims[ia]).sum(0) + 1
        rb = (sims > sims[ib]).sum(0) + 1
        out.append((sign, ra, rb))
    return out

beam = [()]
best = None
for depth in range(MAX_WORDS):
    scored = []
    for items in beam:
        for sign, ra, rb in ranks(items):
            cost = np.log(ra) + np.log(rb)
            for j in np.argsort(cost)[:BEAM]:
                scored.append((float(cost[j]), int(ra[j]), int(rb[j]), items + ((int(pool[j]), sign),)))
    scored.sort(key=lambda x: x[0])
    valid = [x for x in scored if x[1] <= SHOW and x[2] <= SHOW]
    if valid:
        best = valid[0]
        break
    seen, beam = set(), []
    for cost, ra, rb, items in scored:
        key = frozenset(items)
        if key in seen:
            continue
        seen.add(key)
        beam.append(items)
        if best is None or cost < best[0]:
            best = (cost, ra, rb, items)
        if len(beam) == BEAM:
            break

pos = [nouns[j][:-5] for j, s in best[3] if s > 0]
neg = [nouns[j][:-5] for j, s in best[3] if s < 0]
print("POS =", pos)
print("NEG =", neg)
dist = model.most_similar(positive=[w + "_NOUN" for w in pos], negative=[w + "_NOUN" for w in neg], topn=5000)
top = [w[:-5] for w, _ in dist if w.endswith("_NOUN")]
for i, w in enumerate(top[:SHOW], 1):
    print(f"{i:>2}. {w:<15}{'<== цель' if w in TARGET else ''}".rstrip())
for t in TARGET:
    print(t, top.index(t) + 1 if t in top else "дальше 5000 ближайших слов")