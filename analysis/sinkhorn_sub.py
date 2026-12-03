"""SINK_MODE=meta: normalise the meta (no-memory) scores, then add the memory term.
Sparse inverted softmax / Sinkhorn over the B+D+E ensemble top-400 (checkpoints/sink_cands.npz,
built by analysis/sinkhorn_cands.py; test rows include review memory). Grid on val, then writes
submissions/kaggle/<prefix>_b<beta>_a<alpha>_i<iters>.csv for the given settings."""
import csv, sys
exec(open("analysis/sinkhorn_eval.py").read().split('print("raw"')[0])
MODE = __import__("os").environ.get("SINK_MODE", "full")
X = d["M"].astype(np.float64) if MODE == "meta" else V
def run(beta, alpha, iters):
    L = beta * X
    for it in range(iters):
        if it: L = L - row_lse(L)
        L = L - alpha * col_lse(L)[flat].reshape(L.shape)
    if MODE == "meta":  # memory added after the normalisation
        L = L / beta + (V - X)
    return L
if sys.argv[1] == "grid":
    for beta in (2, 3, 4, 5):
        for alpha in (0.15, 0.2, 0.3, 0.4):
            print(beta, alpha, [round(r10(run(beta, alpha, k)), 4) for k in (1, 2, 3)], flush=True)
else:
    prefix = sys.argv[1]; qids, item_ids = d["qids"], d["item_ids"]
    for spec in sys.argv[2:]:
        beta, alpha, iters = float(spec.split(",")[0]), float(spec.split(",")[1]), int(spec.split(",")[2])
        L = run(beta, alpha, iters); print(spec, "val", round(r10(L), 4))
        top = np.take_along_axis(I, np.argsort(-L, 1)[:, :10], 1)[nv:]
        path = f"submissions/kaggle/{prefix}_b{beta:g}_a{alpha:g}_i{iters}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
            for q, row in zip(qids, top): w.writerow([q] + [item_ids[j] for j in row])
        print("wrote", path, flush=True)
