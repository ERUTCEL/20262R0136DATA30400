"""RoBERTa-only replacement: all-roberta-large-v1 derivatives (E20 refit, original E, original F).

No MiniLM / MPNet scores enter anywhere. Writes candidates with 50% / 75% date-vote evidence and
an untrained offset that sets the mean number of memory slots (no re-scorer coefficients).
"""
import csv, sys, zipfile, shutil, os
from pathlib import Path
import numpy as np
import make_full20_submission as m
from vote_check import capacity, adjust_test
from competition81 import match_share

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "submissions"
OUT.mkdir(parents=True, exist_ok=True)
EXPECTED = {
    "90_roberta_E20F_v75_s320": "2b736bac57ec81cf33c38661b3a5503861f5bcef084de489c89e57ed916ec818",
    "91_roberta_E20F_v75": "9be67632ea4953046eb52d88a7d14c51c9455d514dd8296dedf7e6d08fc2fc3a",
    "92_roberta_E20EF_v75_s320": "c18245b23eeb60c2fd9aaf77b4de5bf1a5136bd24d4b3182c981467ba973b68b",
}
FINAL = "90_roberta_E20F_v75_s320"
LABELS = {"R1_v75_s320": FINAL, "R1_v75": "91_roberta_E20F_v75",
          "R2_v75_s320": "92_roberta_E20EF_v75_s320"}
SETS = {"R1": {"E20": .5, "emb11_F": .5}, "R2": {"E20": .4, "emb10_E": .2, "emb11_F": .4}}
names = sys.argv[1:] or ["R1"]
if not set(names) <= SETS.keys():
    raise SystemExit("Expected R1 (90/91) or R2 (92)")
bundle = ROOT / "release_embeddings.zip"
e20 = HERE / "verified_exports" / "full20_E20.zip"
for path, expected in [
    (bundle, "b19f800c35433d8e6d91f66470cc289b03994200c8c00a72f580d89e5a3b479b"),
    (e20, "f51446a79f58d815ea2af8ed3f378d5a27425977f4a4b2799509f24e9837e3b3"),
]:
    if not path.is_file() or m.sha(path) != expected:
        raise SystemExit(f"Missing or incorrect release file {path}. See README.md")
with zipfile.ZipFile(bundle) as z:
    for arm in (["emb11_F", "emb10_E"] if "R2" in names else ["emb11_F"]):
        for split in ("train", "val", "catalog", "test"):
            for ext in (".npy", "_ids.json"):
                z.extract(f"checkpoints/{arm}/{split}{ext}", ROOT)

data = ROOT / "data"
ids, hashes = m.check(data)
archives = {"E20": HERE / "verified_exports" / "full20_E20.zip"}


def write(name, top):
    name = LABELS.get(name, name)
    p = OUT / f"{name}.csv"
    with p.open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp); w.writerow(m.HEADER)
        for q, row in zip(ids["test"], top, strict=True):
            w.writerow([q, *[ids["catalog"][i] for i in row]])
    m.validate(p, ids)
    digest = m.sha(p)
    print(name, digest, flush=True)
    if name in EXPECTED and digest != EXPECTED[name]:
        raise ValueError(f"SHA-256 mismatch for {name}. Check BLAS and package versions.")
    if name == FINAL:
        target = OUT / m.OFFICIAL
        if target.exists() and m.sha(target) != digest:
            backup = OUT / ("archived_" + m.sha(target) + ".csv")
            if not backup.exists():
                shutil.copyfile(target, backup)
            if m.sha(backup) != m.sha(target):
                raise RuntimeError("Previous submission was not backed up")
        temp = target.with_suffix(".tmp")
        shutil.copyfile(p, temp)
        if m.sha(temp) != EXPECTED[FINAL]:
            raise ValueError("Final copy failed verification")
        os.replace(temp, target)
        print("Verified", target, digest, flush=True)


for key in names:
    weights = SETS[key]
    models = {n: (w, m.read_model(n, ROOT, archives, ids, hashes)) for n, w in weights.items()}
    mi, ms, ni, ns, col, train_ids = m.shortlist(models, ids, data, nonmemory_k=60)
    half = adjust_test(data, ids, train_ids, mi, ms)
    if os.environ.get('SAVE_CACHE') == '1':
        np.savez(OUT / f"{key}_cache.npz", mi=mi, ms=ms, half=half, ni=ni, ns=ns, col=col)
    idx = np.hstack([col[mi], ni])
    for g in (0.5, 0.75):
        raw = ms + g * ((half - ms) / .5)
        base = np.hstack([capacity(mi, raw), ns])
        top = np.argsort(-base, axis=1)[:, :10]
        slots = (top < 50).sum(1).mean()
        print(key, g, "memory slots", slots, flush=True)
        write(f"{key}_v{int(g*100)}", np.take_along_axis(idx, top, axis=1))
        for target in (3.2,):
            s = match_share(base, target / 10)
            t2 = np.argsort(-s, axis=1)[:, :10]
            print(key, g, "slots ->", (t2 < 50).sum(1).mean(), flush=True)
            write(f"{key}_v{int(g*100)}_s{int(target*100)}", np.take_along_axis(idx, t2, axis=1))
