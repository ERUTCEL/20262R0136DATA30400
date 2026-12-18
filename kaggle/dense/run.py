"""DATA304 dense-retrieval baseline with an eligible checkpoint, no fine-tuning:
sentence-transformers/msmarco-MiniLM-L12-cos-v5 (MS MARCO only). Cosine top-10 over the 50k catalog."""
import glob, os, shutil, subprocess, sys, zipfile, csv, json
import numpy as np
for zp in glob.glob("/kaggle/input/**/data304.zip", recursive=True):
    zipfile.ZipFile(zp).extractall("/kaggle/working/ds")
src = os.path.dirname((glob.glob("/kaggle/input/**/biencoder_v7.py", recursive=True) +
                       glob.glob("/kaggle/working/ds/**/biencoder_v7.py", recursive=True))[0])
REPO = "/kaggle/working/repo"
for d in ("src", "data", "checkpoints"): os.makedirs(f"{REPO}/{d}", exist_ok=True)
for f in os.listdir(src):
    if f.endswith(".py"): shutil.copy(os.path.join(src, f), f"{REPO}/src/{f}")
    elif f.endswith((".json", ".txt")): shutil.copy(os.path.join(src, f), f"{REPO}/data/{f}")
BASE = "sentence-transformers/msmarco-MiniLM-L12-cos-v5"
subprocess.run([sys.executable, "-u", "src/export_embeddings.py", "--model", BASE, "--out", "checkpoints/emb_M0"],
               check=True, cwd=REPO)
E = f"{REPO}/checkpoints/emb_M0"
cat = np.load(f"{E}/catalog.npy").astype(np.float32); cid = json.load(open(f"{E}/catalog_ids.json"))
out = {}
for split in ("val", "test"):
    q = np.load(f"{E}/{split}.npy").astype(np.float32); qid = json.load(open(f"{E}/{split}_ids.json"))
    top = np.vstack([np.argsort(-(q[i:i+512] @ cat.T), axis=1)[:, :10] for i in range(0, len(q), 512)])
    out[split] = (qid, top)
val = json.load(open(f"{REPO}/data/val_split.json"))
gold = {v["query_id"]: v["item_id"] for v in val}
qid, top = out["val"]
r = np.mean([gold[q] in {cid[j] for j in row} for q, row in zip(qid, top)])
print("val R@10 (off-the-shelf, cosine)", round(float(r), 4), flush=True)
qid, top = out["test"]
with open("/kaggle/working/dense_msmarco_minilm_l12.csv", "w", newline="") as fp:
    w = csv.writer(fp); w.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
    for q, row in zip(qid, top): w.writerow([q] + [cid[j] for j in row])
with zipfile.ZipFile("/kaggle/working/emb_M0.zip", "w") as z:
    for f in sorted(os.listdir(E)): z.write(f"{E}/{f}", f"emb_M0/{f}")
json.dump({"val_recall10": float(r)}, open("/kaggle/working/dense_val.json", "w"))
shutil.rmtree(REPO)
