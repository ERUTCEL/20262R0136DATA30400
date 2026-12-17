"""Rebuild file 81's candidate scores locally. Never publish the NPZ."""
import argparse
from pathlib import Path
from make_full20_submission import check, read_model, shortlist, sha, np, HERE
from vote_check import adjust_test

WEIGHTS = {"B20": .3, "D20": .3, "E20": .2, "emb11_F": .2}
REF = "8d1f5b33b6c51dbd228e2af6382c95f0b7326016413544e29aec025a7551756e"


def inputs(root):
    ids, hashes = check(root / "data")
    archives = {}
    for name in ("B20", "D20", "E20"):
        candidates = sorted(HERE.glob(f"backup_*/full20_{name}.zip"))
        archives[name] = (candidates or [HERE / "verified_exports" / f"full20_{name}.zip"])[0]
    return ids, hashes, archives, {k: sha(v) for k, v in archives.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("cache", type=Path)
    a = ap.parse_args()
    if a.cache.exists():
        raise FileExistsError(a.cache)
    ids, hashes, archives, digests = inputs(a.root)
    models = {}
    for n, w in WEIGHTS.items():
        print("Reading", n, flush=True)
        models[n] = (w, read_model(n, a.root, archives, ids, hashes))
    data = a.root / "data"
    mi, ms, ni, ns, col, train_ids = shortlist(models, ids, data, nonmemory_k=60)
    print("Calibrating vote scores", flush=True)
    half = adjust_test(data, ids, train_ids, mi, ms)
    raw = ms + .75 * ((half-ms)/.5)
    with a.cache.open("xb") as f:
        np.savez(f, mi=mi, raw=raw, ni=ni, ns=ns, col=col, ms=ms,
                 archives=list(digests.values()), inputs=list(hashes.values()))


if __name__ == "__main__":
    main()
