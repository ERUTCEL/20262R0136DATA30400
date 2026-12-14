"""Timestamp memory (Kaggle 0.838) + capacity penalty on train products over the real test set.
Env: WO (overlap weight), TAU, RMIX (mix of the review-set encoder emb15_R into the memory similarity), DUMP,
VARIANTS ("name:beta:alpha,..."), OUT (output path for a single variant).
Final submission (Kaggle 0.84640, file 69):
  WO=0.05 TAU=0.22 VARIANTS="final:20:0.5" OUT=submissions/2022130213_final.csv python analysis/make_sub_claim.py .

Each train product answers at most one test query. Per query keep the top-50 train products and the
top-10 other products with their final scores S (make_sub_time.py, wt 0.04, tau 0.22, overlap wo).
For every train product c: pen_c = logsumexp over all test queries of beta * S[q, c] (sparse, top-50 only);
S'[q, c] = S[q, c] - alpha * (pen_c - median pen) / beta. Non-train products are unchanged.
  python analysis/make_sub_claim.py <repo root>
"""
import csv, hashlib, json, os, sys, time
import numpy as np

os.chdir(sys.argv[1])
sys.path.insert(0, "analysis")
from fusion_v7 import bank_lse, load

EMBS = ["checkpoints/emb7_B", "checkpoints/emb9_D", "checkpoints/emb10_E", "checkpoints/emb11_F"]
W = [0.3, 0.3, 0.2, 0.2]
BETA, ALPHA, CH, DAY = 20.0, 0.5, 500, 86400000.0
LAM, TAU, WT, WO, KM = 0.5, float(os.environ.get("TAU", "0.22")), 0.04, float(os.environ.get("WO", "0.0")), 50
RMIX = float(os.environ.get("RMIX", "0"))   # share of the review-set encoder (emb15_R) in the memory similarity
VARIANTS = [("62_claim_b10_a25", 10, 0.25), ("63_claim_b10_a50", 10, 0.5), ("64_claim_b20_a50", 20, 0.5), ("check_no_claim", 10, 0.0)]
if os.environ.get("VARIANTS"):   # e.g. VARIANTS="65_x:20:0.5,66_y:40:1.0"
    VARIANTS = [(n, float(b), float(a)) for n, b, a in (v.split(":") for v in os.environ["VARIANTS"].split(","))]

val = json.load(open("data/val_split.json", encoding="utf-8"))
models = []
for e in EMBS:
    cat, item_ids = load(e, "catalog"); qt, qids = load(e, "test"); tr, tr_ids = load(e, "train"); va, _ = load(e, "val")
    models.append(dict(cat=cat, qt=qt, mem=np.vstack([tr, va]), lse=bank_lse(qt, cat, BETA)))
if RMIX:
    qr, _ = load("checkpoints/emb15_R", "test"); rtr, rtr_ids = load("checkpoints/emb15_R", "train"); rva, _ = load("checkpoints/emb15_R", "val")
    assert rtr_ids == tr_ids
    rmem = np.vstack([rtr, rva])
pos = {iid: i for i, iid in enumerate(item_ids)}
mem_ids = tr_ids + [q["item_id"] for q in val]
mem_idx = np.array([pos[i] for i in mem_ids])
nonmem = np.ones(len(item_ids), bool); nonmem[mem_idx] = False
gold_reviews = {q["item_id"]: q["reviews"] for q in json.load(open("data/train_gold.json", encoding="utf-8"))}
mem_ts = np.array([[r["timestamp"] / DAY for r in gold_reviews[i]] for i in mem_ids])
test = {q["query_id"]: q for q in json.load(open("data/test_queries.json", encoding="utf-8"))}
q_ts = np.array([[r["timestamp"] / DAY for r in test[q]["reviews"]] for q in qids])
N = len(qids)
MI = np.zeros((N, KM), np.int32); MS = np.zeros((N, KM)); NI = np.zeros((N, 10), np.int32); NS = np.zeros((N, 10))
t0 = time.time()
for s in range(0, N, CH):
    meta, ms = 0, 0
    for w, m in zip(W, models):
        q = m["qt"][s : s + CH]
        meta = meta + w * (q @ m["cat"].T - (ALPHA / BETA) * m["lse"][None, :])
        ms = ms + w * (q @ m["mem"].T)
    if RMIX:
        ms = (1 - RMIX) * ms + RMIX * (qr[s : s + CH] @ rmem.T)
    qt5 = q_ts[s : s + CH]
    near = np.full((len(qt5), len(mem_ids)), np.inf)
    for a in range(5):
        for b in range(5):
            np.minimum(near, np.abs(qt5[:, a, None] - mem_ts[None, :, b]), out=near)
    qmin, qmax = qt5.min(1), qt5.max(1)
    inter = np.minimum(qmax[:, None], mem_ts.max(1)[None, :]) - np.maximum(qmin[:, None], mem_ts.min(1)[None, :])
    span = np.maximum(np.minimum((qmax - qmin)[:, None], (mem_ts.max(1) - mem_ts.min(1))[None, :]), 1.0)
    smem = meta[:, mem_idx] + LAM * (ms - TAU) + WT * (-np.log1p(near)) + WO * np.clip(inter / span, -1, 1)
    p = np.argpartition(-smem, KM, 1)[:, :KM]
    MI[s : s + CH] = p; MS[s : s + CH] = np.take_along_axis(smem, p, 1)
    snon = np.where(nonmem[None, :], meta, -np.inf)
    p = np.argpartition(-snon, 10, 1)[:, :10]
    NI[s : s + CH] = p; NS[s : s + CH] = np.take_along_axis(snon, p, 1)
print(f"scored ({time.time() - t0:.0f}s)", flush=True)
if os.environ.get("DUMP"):   # per-query top-50 train products and their scores, for pseudo pairs
    np.savez(os.environ["DUMP"], MI=MI, MS=MS, mem_ids=np.array(mem_ids), qids=np.array(qids))
    print("dumped", os.environ["DUMP"], flush=True)
flat = MI.ravel()
for name, beta, alpha in VARIANTS:
    L = (beta * MS).ravel()
    mx = np.full(len(mem_ids), -np.inf); np.maximum.at(mx, flat, L)
    sm = np.zeros(len(mem_ids)); np.add.at(sm, flat, np.exp(L - mx[flat]))
    pen = (mx + np.log(sm))[flat].reshape(MS.shape)
    S2 = MS - alpha * (pen - np.median(pen)) / beta if alpha else MS
    allS = np.hstack([S2, NS]); allI = np.hstack([mem_idx[MI], NI])
    o = np.argsort(-allS, 1)[:, :10]
    top = np.take_along_axis(allI, o, 1)
    path = "checkpoints/claim_check.csv" if name.startswith("check") else (os.environ.get("OUT") or f"submissions/kaggle/{name}.csv")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for q, row in zip(qids, top):
            wr.writerow([q] + [item_ids[j] for j in row])
    print(name, beta, alpha, "| top-1 is a train product", round(float((~nonmem[top[:, 0]]).mean()), 3),
          "| md5", hashlib.md5(open(path, "rb").read()).hexdigest(), "->", path, flush=True)
if os.path.exists("submissions/kaggle/58_time_w040_t22.csv"):
    print("58_time_w040_t22 md5 (claim_check must match when WO=0)",
          hashlib.md5(open("submissions/kaggle/58_time_w040_t22.csv", "rb").read()).hexdigest(), flush=True)
