"""Eligible-checkpoint ensembles only: emb_M (msmarco-MiniLM-L12-cos-v5, 18k), E20 (all-roberta-large-v1
refit, 20k), emb11_F (all-roberta-large-v1 continuation, 18k), emb10_E (18k),
emb_RB (FacebookAI/roberta-base, 18k).

Candidates are recomputed from scratch for every weight set (no cache81.npz, no competition81.json).
For each weight set: date/vote evidence gamma in {0.5, 0.75, 1.0}; memory slots set by an untrained
offset over {2.6 .. 4.0} plus the unadjusted ranking. Writes one CSV per combination and a JSON summary.

usage: python full20/eligible_grid.py OUT_DIR NAME=w,NAME=w [more weight sets ...]
"""
import csv, hashlib, json, sys, os
from pathlib import Path
import numpy as np
import make_full20_submission as m
from vote_check import capacity, adjust_test
from competition81 import match_share

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
SETS = [dict((kv.split("=")[0], float(kv.split("=")[1])) for kv in s.split(",")) for s in sys.argv[2:]]
ALLOWED = {"emb_M", "emb10_E", "emb11_F", "E20", "emb_RB"}
if not SETS or any(not set(w) <= ALLOWED or abs(sum(w.values())-1) > 1e-9
                   or any(not 0 < v <= 1 for v in w.values()) for w in SETS):
    raise SystemExit("Expected positive weights summing to one for M, E, F, E20 or RB only")
GAMMAS = tuple(float(x) for x in os.environ.get("GAMMAS", "0.5,0.75,1.0").split(","))
SLOTS = tuple(float(x) for x in os.environ.get("SLOTS", "2.6,2.8,3.0,3.2,3.4,3.6,3.8,4.0").split(","))

data = ROOT / "data"
ids, hashes = m.check(data)
archives = {"E20": HERE / "verified_exports" / "full20_E20.zip"}
summary = {}


def tag(weights):
    return "_".join(f"{k.replace('emb_', '').replace('emb11_', '').replace('emb10_', '')}{int(round(w*100))}"
                    for k, w in weights.items())


def write(name, top):
    p = OUT / f"{name}.csv"
    with p.open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp); w.writerow(m.HEADER)
        for q, row in zip(ids["test"], top, strict=True):
            w.writerow([q, *[ids["catalog"][i] for i in row]])
    m.validate(p, ids)
    return hashlib.sha256(p.read_bytes()).hexdigest()


for weights in SETS:
    t = tag(weights)
    models = {n: (w, m.read_model(n, ROOT, archives, ids, hashes)) for n, w in weights.items()}
    mi, ms, ni, ns, col, train_ids = m.shortlist(models, ids, data, nonmemory_k=60)
    half = adjust_test(data, ids, train_ids, mi, ms)
    idx = np.hstack([col[mi], ni])
    for g in GAMMAS:
        raw = ms + g * ((half - ms) / .5)
        base = np.hstack([capacity(mi, raw), ns])
        top = np.argsort(-base, axis=1)[:, :10]
        if os.environ.get("FINAL_ONLY") != "1":
            name = f"{t}_g{int(g*100)}_free"
            summary[name] = dict(weights=weights, gamma=g, slots=float((top < 50).sum(1).mean()),
                                 sha256=write(name, np.take_along_axis(idx, top, axis=1)))
            print(name, summary[name]["slots"], flush=True)
        for k in SLOTS:
            t2 = np.argsort(-match_share(base, k / 10), axis=1)[:, :10]
            name = f"{t}_g{int(g*100)}_s{int(round(k*100))}"
            summary[name] = dict(weights=weights, gamma=g, slots=float((t2 < 50).sum(1).mean()),
                                 sha256=write(name, np.take_along_axis(idx, t2, axis=1)))
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print("done", t, flush=True)
