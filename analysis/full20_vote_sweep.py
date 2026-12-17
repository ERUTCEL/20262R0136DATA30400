"""Reuse the full20 scorer once, cache candidates, write date/vote-blend variants at several weights."""
import csv, hashlib, sys
from pathlib import Path

# Usage (repo root): python analysis/full20_vote_sweep.py OUT_DIR 0.5 0.75 1.0
# The final file (78) is OUT_DIR/full20_votes075.csv; 0.5 reproduces file 77 byte for byte.
ROOT = Path(__file__).resolve().parent.parent
CODEX = ROOT / "full20"  # scorer, classifier and verified_exports/ (B20, D20 ZIPs) from full20/README.md
OUT = Path(sys.argv[1])
WEIGHTS = [float(w) for w in sys.argv[2:]] or [0.5, 0.75, 1.0]
sys.path.insert(0, str(CODEX))

import numpy as np
import make_full20_submission as m
import vote_check

cache = OUT / "full20_cands.npz"
data = ROOT / "data"
ids, hashes = m.check(data)
if cache.exists():
    z = np.load(cache)
    mi, ms, ni, ns, col, delta = (z[k] for k in ["mi", "ms", "ni", "ns", "col", "delta"])
else:
    archives = {}
    for p in sorted(CODEX.glob("backup_*/full20_*.zip")) + sorted((CODEX / "verified_exports").glob("full20_*.zip")):
        archives.setdefault(p.stem.removeprefix("full20_").split(" (")[0], p)
    weights = m.models_for(archives)
    print("models", weights, flush=True)
    models = {n: (w, m.read_model(n, ROOT, archives, ids, hashes)) for n, w in weights.items()}
    gen = m.score(models, ids, data, with_votes=False)
    _ = next(gen)
    f = gen.gi_frame.f_locals
    mi, ms, ni, ns, col, train_ids = f["mi"], f["ms"], f["ni"], f["ns"], f["col"], f["train_ids"]
    adj = vote_check.adjust_test(data, ids, train_ids, mi, ms)
    delta = (adj - ms) / .5
    np.savez(cache, mi=mi, ms=ms, ni=ni, ns=ns, col=col, delta=delta)

header = ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]
for w in WEIGHTS:
    raw = ms + w * delta
    scores = np.hstack([vote_check.capacity(mi, raw), ns])
    top = np.take_along_axis(np.hstack([col[mi], ni]), np.argsort(-scores, axis=1)[:, :10], axis=1)
    path = OUT / f"full20_votes{int(round(w * 100)):03d}.csv"
    with path.open("w", newline="", encoding="utf-8") as fp:
        wr = csv.writer(fp)
        wr.writerow(header)
        for q, row in zip(ids["test"], top, strict=True):
            wr.writerow([q, *[ids["catalog"][i] for i in row]])
    m.validate(path, ids)
    print(w, path.name, hashlib.md5(path.read_bytes()).hexdigest(), flush=True)
