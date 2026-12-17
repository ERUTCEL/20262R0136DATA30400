"""Build a versioned DATA304 CSV from verified full20 exports, without uploading."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np
from queue20 import check, JOBS, load

HERE = Path(__file__).resolve().parent
HEADER = ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]
EPOCHS = {j[0]: j[2] for j in JOBS}
OFFICIAL = "2022130213_final.csv"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def models_for(archives):
    # Preserve the established MiniLM / MPNet / RoBERTa total weights.
    families = [
        (.3, ["B20", "Bhard"], ["emb7_B"]),
        (.3, ["D20", "Dlong", "Dhard"], ["emb9_D"]),
        (.4, ["E20", "F20", "Elong", "Ehard"], ["emb10_E", "emb11_F"]),
    ]
    weights = {}
    for total, names, fallback in families:
        chosen = [x for x in names if x in archives] or fallback
        for name in chosen:
            weights[name] = total / len(chosen)
    return weights


def read_model(name, root, archives, wanted, hashes):
    arrays = {}
    if name in archives:
        with zipfile.ZipFile(archives[name]) as z:
            if z.testzip() is not None:
                raise ValueError(f"CRC failure: {name}")
            m = json.loads(z.read("manifest.json"))
            hist = json.loads(z.read(f"model_{name}/train_log.json"))
            if m["inputs"] != hashes or m["train_n"] != 20000 or hist["args"]["val"]:
                raise ValueError(f"Training inputs do not match: {name}")
            if len(hist["history"]) != EPOCHS[name] or not all(np.isfinite(r["loss"]) for r in hist["history"]):
                raise ValueError(f"Incomplete training: {name}")
            for k, expected in wanted.items():
                stem = f"emb_{name}/{k}"
                if json.loads(z.read(stem + "_ids.json")) != expected:
                    raise ValueError(f"ID mismatch {stem}")
                arrays[k] = np.load(io.BytesIO(z.read(stem + ".npy")), allow_pickle=False)
    else:
        folder = root / "checkpoints" / name
        for k, expected in wanted.items():
            if load(folder / (k + "_ids.json")) != expected:
                raise ValueError(f"ID mismatch {name}/{k}")
            arrays[k] = np.load(folder / (k + ".npy"), allow_pickle=False)
    dim = arrays["catalog"].shape[1]
    for k, x in arrays.items():
        if x.shape != (len(wanted[k]), dim):
            raise ValueError(f"Wrong shape {name}/{k}")
        for i in range(0, len(x), 1024):
            norms = np.linalg.norm(x[i:i+1024].astype(np.float32), axis=1)
            if not np.all(np.abs(norms - 1) < .01):
                raise ValueError(f"Invalid vectors {name}/{k}")
    return arrays


def bank_lse(q, catalog):
    # Same inverted softmax as fusion_v7, with smaller working blocks.
    lse = np.full(len(catalog), -np.inf, dtype=np.float64)
    for i in range(0, len(q), 256):
        b = (q[i:i+256] @ catalog.T).astype(np.float64)
        b *= 20
        m = np.maximum(lse, b.max(0))
        b -= m
        np.exp(b, out=b)
        lse = m + np.log(np.exp(lse - m) + b.sum(0))
    return lse.astype(np.float32)


def shortlist(models, ids, data, nonmemory_k=10):
    # Timestamp, overlap and product-capacity terms from analysis/make_sub_claim.py.
    train_ids = ids["train"] + [q["item_id"] for q in load(data / "val_split.json")]
    lookup = {v: i for i, v in enumerate(ids["catalog"])}
    col = np.array([lookup[v] for v in train_ids])
    gold = {r["item_id"]: r["reviews"] for r in load(data / "train_gold.json")}
    test = {r["query_id"]: r["reviews"] for r in load(data / "test_queries.json")}
    def days(rows, keys):
        return np.array([[r["timestamp"] / 86400000. for r in rows[k]] for k in keys])
    t = days(gold, train_ids)
    tq = days(test, ids["test"])
    del gold, test
    tmin, tmax = t.min(1), t.max(1)
    n = len(tq)
    mi, ms = np.empty((n, 50), np.int32), np.empty((n, 50))
    ni, ns = np.empty((n, nonmemory_k), np.int32), np.empty((n, nonmemory_k))
    correction = np.zeros(len(lookup), np.float32)
    for name, (w, a) in models.items():
        print("Calibrating", name, flush=True)
        cat = a["catalog"].astype(np.float32, copy=False)
        correction += w * .025 * bank_lse(a["test"].astype(np.float32, copy=False), cat)
        del cat
    # Keep only one 50k-item float32 matrix resident per model during scoring.
    banks = [(w, a["catalog"].astype(np.float32, copy=False),
              np.vstack([a["train"], a["val"]]).astype(np.float32), a["test"])
             for w, a in models.values()]
    models.clear()
    for s in range(0, n, 192):
        if s % 1920 == 0:
            print("Ranking", s, "/", n, flush=True)
        sl = slice(s, s + 192)
        qt = tq[sl]
        meta = np.broadcast_to(-correction, (len(qt), len(lookup))).copy()
        mem = np.zeros((len(qt), len(t)), np.float32)
        for w, cat, bank, q in banks:
            x = q[sl].astype(np.float32)
            meta += w * (x @ cat.T)
            mem += w * (x @ bank.T)
        near = np.full(mem.shape, np.inf)
        buf = np.empty_like(near)
        for a1 in qt.T:
            for b in t.T:
                np.subtract(a1[:, None], b, out=buf)
                np.abs(buf, out=buf)
                np.minimum(near, buf, out=near)
        qmin, qmax = qt.min(1)[:, None], qt.max(1)[:, None]
        overlap = np.minimum(qmax, tmax) - np.maximum(qmin, tmin)
        overlap /= np.maximum(np.minimum(qmax-qmin, tmax-tmin), 1.)
        sm = meta[:, col] + .5 * (mem - .22) - .04 * np.log1p(near) + .05 * np.clip(overlap, -1, 1)
        mi[sl] = np.argpartition(-sm, 49, axis=1)[:, :50]
        ms[sl] = np.take_along_axis(sm, mi[sl], axis=1)
        meta[:, col] = -np.inf
        ni[sl] = np.argpartition(-meta, nonmemory_k-1, axis=1)[:, :nonmemory_k]
        ns[sl] = np.take_along_axis(meta, ni[sl], axis=1)
    del banks, cat, bank, a
    return mi, ms, ni, ns, col, train_ids


def score(models, ids, data, with_votes=False, votes75=False):
    mi, ms, ni, ns, col, train_ids = shortlist(models, ids, data)
    from vote_check import capacity, adjust_test
    def rank(raw):
        scores = np.hstack([capacity(mi, raw), ns])
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite candidate score")
        return np.take_along_axis(np.hstack([col[mi], ni]), np.argsort(-scores, axis=1)[:, :10], axis=1)
    yield "base", rank(ms)
    if with_votes or votes75:
        print("Checking alternate review-date and helpful-vote ranking", flush=True)
        half = adjust_test(data, ids, train_ids, mi, ms)
        if votes75:
            yield "votes75", rank(ms + .75 * ((half - ms) / .5))
        if with_votes:
            yield "votes50", rank(half)


def validate(path, ids):
    known = set(ids["catalog"])
    with path.open(encoding="utf-8", newline="") as fp:
        rows = csv.reader(fp)
        if next(rows) != HEADER or len(ids["test"]) != 19858:
            raise ValueError("Wrong header or test count")
        for q, row in zip(ids["test"], rows, strict=True):
            if len(row) != 11 or row[0] != q or len(set(row[1:])) != 10 or not set(row[1:]) <= known:
                raise ValueError(f"Invalid row {q}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=HERE.parent)
    ap.add_argument("--add", type=Path, nargs="*", default=[])
    ap.add_argument("--final", action="store_true", help="Use after training ends")
    ap.add_argument("--verify-only", action="store_true", help="Back up new ZIPs without ranking")
    ap.add_argument("--with-votes", action="store_true", help="Also write a separate 50%% date/vote blend")
    ap.add_argument("--votes75", action="store_true", help="Also score the 75%% date/vote blend")
    ap.add_argument("--compare-e20", action="store_true", help="Swap only E for E20 in file 78, retaining the original F")
    args = ap.parse_args()
    if args.compare_e20:
        args.votes75 = True
    data = args.root / "data"
    ids, hashes = check(data)
    pool = HERE / "verified_exports"
    pool.mkdir(exist_ok=True)
    archives = {}
    for p in [*sorted(HERE.glob("backup_*/full20_*.zip")), *pool.glob("full20_*.zip"), *args.add]:
        key = p.stem.removeprefix("full20_").split(" (")[0]
        if key not in EPOCHS or not p.is_file():
            raise ValueError(f"Invalid archive {p}")
        if key in archives and sha(p) != sha(archives[key]):
            raise ValueError(f"Conflicting files for {key}")
        archives.setdefault(key, p)
    if not {"B20", "D20"} <= archives.keys():
        raise ValueError("B20 and D20 required")
    weights = models_for(archives)
    if args.compare_e20:
        if "E20" not in archives:
            raise ValueError("E20 export required for this comparison")
        archives = {k: archives[k] for k in ("B20", "D20", "E20")}
        weights = {"B20": .3, "D20": .3, "E20": .2, "emb11_F": .2}
    models = {}
    digests = {}
    for name, w in weights.items():
        print("Checking", name, w, flush=True)
        if args.verify_only:
            if name not in archives:
                continue
            read_model(name, args.root, archives, ids, hashes)
        else:
            models[name] = (w, read_model(name, args.root, archives, ids, hashes))
        if name in archives:
            src = archives[name]
            digests[name] = sha(src)
            if src in args.add and src.parent != pool:
                dst = pool / f"full20_{name}.zip"
                if not dst.exists():
                    with tempfile.TemporaryDirectory(dir=pool) as stage:
                        tmp = Path(stage) / dst.name
                        shutil.copyfile(src, tmp)
                        if sha(tmp) != digests[name]:
                            raise ValueError("Archive copy mismatch")
                        tmp.rename(dst)
    if args.verify_only:
        print("Verified archives", digests, flush=True)
        return
    out = HERE / "submissions"
    out.mkdir(exist_ok=True)
    base = out / (("final_" if args.final else "preview_") + "_".join(k for k in EPOCHS if k in archives))
    if args.compare_e20:
        base = base.with_name(base.name + "_legacyF")
    destinations = {"base": base}
    if args.votes75:
        destinations["votes75"] = base.with_name(base.name + "_votes75")
    if args.with_votes:
        destinations["votes50"] = base.with_name(base.name + "_votes50")
    if all(f.exists() for f in destinations.values()):
        outputs = ((key, None) for key in destinations)
    else:
        outputs = score(models, ids, data, args.with_votes, args.votes75)
    for key, top in outputs:
        save_result(destinations[key], top, ids, weights, digests, hashes, args.final, key)


def save_result(dest, top, ids, weights, digests, hashes, final, key):
    out = dest.parent
    csvname = "submisson.csv"
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=out) as stage:
            folder = Path(stage) / "results"
            folder.mkdir()
            with (folder / csvname).open("x", newline="", encoding="utf-8") as fp:
                writer = csv.writer(fp)
                writer.writerow(HEADER)
                for q, row in zip(ids["test"], top, strict=True):
                    writer.writerow([q, *[ids["catalog"][i] for i in row]])
            validate(folder / csvname, ids)
            shutil.copyfile(folder / csvname, folder / OFFICIAL)
            meta = dict(weights=weights, archives=digests, inputs=hashes, rows=len(top),
                        csv_sha256=sha(folder / csvname), final=final, ranking=key)
            (folder / "build.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            folder.rename(dest)
    meta = load(dest / "build.json")
    if (meta["archives"] != digests or meta["weights"] != weights or meta["inputs"] != hashes
            or meta.get("ranking", "base") != key):
        raise ValueError("Existing output uses different inputs")
    for f in (csvname, OFFICIAL):
        validate(dest / f, ids)
        if sha(dest / f) != meta["csv_sha256"]:
            raise ValueError("Output digest mismatch")
    print("Verified 19858 x 10", dest, meta["csv_sha256"], flush=True)


if __name__ == "__main__":
    main()
