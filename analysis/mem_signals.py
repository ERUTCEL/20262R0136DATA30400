"""Which memory signal identifies the same product? (proxy, CPU, old fine-tuned MiniLM = checkpoints/biencoder_ft)

Val products: 3 reviews = query, the other 2 = memory (seen half S only). Memory bank = S (1,000) + the
18,000 train_split products with 2 random reviews each, so every memory entry has 2 reviews.
Signals for (query, memory product):
  pooled  cos(enc(q3 joined), enc(m2 joined))                       (the current method)
  max     max over the 3x2 single-review cosines
  mean    mean over the 3x2 single-review cosines
  time    -log1p(|median timestamp_q - median timestamp_m| in days)
  rating  -|mean rating_q - mean rating_m|
Reports for the seen rows: rank of the gold memory among 19k (R@1, R@10), and AUC of the best memory
score of a row for seen-vs-unseen; then simple combinations.
"""
import json, os, sys, time
import numpy as np

ROOT = sys.argv[1]
os.chdir(ROOT)
sys.path.insert(0, "src")
from sentence_transformers import SentenceTransformer

WPR = 50
rs = np.random.RandomState(0)
val = json.load(open("data/val_split.json", encoding="utf-8"))
tr = json.load(open("data/train_split.json", encoding="utf-8"))
full = {q["query_id"]: q["reviews"] for q in json.load(open("data/train_gold.json", encoding="utf-8"))}
for q in val + tr:
    assert [r["text"] for r in full[q["query_id"]]] == q["reviews"], q["query_id"]
    q["reviews"] = full[q["query_id"]]
nv = len(val)
perm = np.random.RandomState(42).permutation(nv)
seen = np.zeros(nv, bool)
seen[perm[: nv // 2]] = True


def clip(t):
    return " ".join(str(t).split()[:WPR])


def split_val(q):
    idx = rs.permutation(len(q["reviews"]))
    return [q["reviews"][i] for i in idx[:3]], [q["reviews"][i] for i in idx[3:5]]


Q, Mv = zip(*[split_val(q) for q in val])
Mtr = [[t["reviews"][i] for i in rs.choice(len(t["reviews"]), 2, replace=False)] for t in tr]
mem = [Mv[i] for i in np.where(seen)[0]] + Mtr          # memory entries (lists of 2 reviews)
mem_owner = list(np.where(seen)[0]) + [-1] * len(Mtr)   # val row of the seen memories
gold_mem = np.full(nv, -1)
for j, r in enumerate(mem_owner[: seen.sum()]):
    gold_mem[r] = j

model = SentenceTransformer("checkpoints/biencoder_ft", device="cpu")
model.max_seq_length = 256
enc = lambda texts: model.encode(texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
t0 = time.time()
qp = enc([" | ".join(clip(r["text"]) for r in q) for q in Q])
mp = enc([" | ".join(clip(r["text"]) for r in m) for m in mem])
print(f"pooled encoded ({time.time() - t0:.0f}s)", flush=True)
qr = enc([clip(r["text"]) for q in Q for r in q]).reshape(nv, 3, -1)
mr = enc([clip(r["text"]) for m in mem for r in m]).reshape(len(mem), 2, -1)
print(f"single reviews encoded ({time.time() - t0:.0f}s)", flush=True)

med = lambda rv: np.median([r["timestamp"] for r in rv]) / 86400000.0
qt = np.array([med(q) for q in Q]); mt = np.array([med(m) for m in mem])
qrt = np.array([np.mean([r["rating"] for r in q]) for q in Q]); mrt = np.array([np.mean([r["rating"] for r in m]) for m in mem])

S = {}
S["pooled"] = qp @ mp.T
S["max"] = np.empty((nv, len(mem)), np.float32)
S["mean"] = np.empty((nv, len(mem)), np.float32)
mr2 = mr.reshape(-1, mr.shape[-1])
for s in range(0, nv, 100):
    p = (qr[s : s + 100].reshape(-1, qr.shape[-1]) @ mr2.T).reshape(-1, 3, len(mem), 2)
    S["max"][s : s + 100] = p.max(axis=(1, 3))
    S["mean"][s : s + 100] = p.mean(axis=(1, 3))
del p
S["time"] = -np.log1p(np.abs(qt[:, None] - mt[None, :]))
S["rating"] = -np.abs(qrt[:, None] - mrt[None, :])


def report(name, sc):
    rows = np.where(seen)[0]
    g = sc[rows, gold_mem[rows]][:, None]
    rank = (sc[rows] > g).sum(1)
    best = sc.max(1)
    y = seen
    o = np.argsort(best); r = np.empty(nv); r[o] = np.arange(nv)
    auc = (r[y].sum() - y.sum() * (y.sum() - 1) / 2) / (y.sum() * (~y).sum())
    print(f"{name:28s} seen: R@1 {np.mean(rank < 1):.3f}  R@10 {np.mean(rank < 10):.3f}  | AUC seen-vs-unseen (best score) {auc:.3f}", flush=True)


for k in ("pooled", "max", "mean", "time", "rating"):
    report(k, S[k])
z = lambda x: (x - x.mean()) / x.std()
for a in (0.5, 1.0):
    report(f"pooled+max*{a}", z(S["pooled"]) + a * z(S["max"]))
for wt in (0.05, 0.1, 0.2, 0.4):
    report(f"pooled+time*{wt}", z(S["pooled"]) + wt * z(S["time"]))
    report(f"pooled+max+time*{wt}", z(S["pooled"]) + z(S["max"]) + wt * z(S["time"]))
for wr in (0.05, 0.1, 0.2):
    report(f"pooled+max+time.2+rating*{wr}", z(S["pooled"]) + z(S["max"]) + 0.2 * z(S["time"]) + wr * z(S["rating"]))
