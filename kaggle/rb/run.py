"""Train RoBERTa-base on the 18k course split and export the best checkpoint."""
import glob, os, shutil, subprocess, sys, time, zipfile
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

t0 = time.time()
src = None
for zp in glob.glob("/kaggle/input/**/data304.zip", recursive=True):
    os.makedirs("/kaggle/working/ds", exist_ok=True)
    zipfile.ZipFile(zp).extractall("/kaggle/working/ds")
for p in glob.glob("/kaggle/input/**/biencoder_v7.py", recursive=True) + glob.glob("/kaggle/working/ds/**/biencoder_v7.py", recursive=True):
    src = os.path.dirname(p)
    break
assert src, "dataset not mounted"
REPO = "/kaggle/working/repo"
os.makedirs(f"{REPO}/src", exist_ok=True)
os.makedirs(f"{REPO}/data", exist_ok=True)
os.makedirs(f"{REPO}/checkpoints", exist_ok=True)
for f in os.listdir(src):
    if f.endswith(".py"):
        shutil.copy(os.path.join(src, f), f"{REPO}/src/{f}")
    elif f.endswith((".json", ".txt")) and f != "dataset-metadata.json":
        shutil.copy(os.path.join(src, f), f"{REPO}/data/{f}")
print("files", os.listdir(f"{REPO}/data"), flush=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers>=3"], check=False)
import torch
print("GPU", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, flush=True)

BASE = "FacebookAI/roberta-base"
OUT = "checkpoints/bi_RB"
cmd = [sys.executable, "-u", "src/biencoder_v7.py", "--train", "data/train_split.json", "--val", "data/val_split.json",
       "--base-model", BASE, "--out", OUT, "--epochs", "8", "--batch-size", "64", "--chunk", "32",
       "--review-weight", "1.0", "--mine-at", "0", "3", "6", "--eval-every", "2"]
print(" ".join(cmd), flush=True)
subprocess.run(cmd, check=True, cwd=REPO)
print("trained in", round((time.time() - t0) / 60, 1), "min", flush=True)

subprocess.run([sys.executable, "-u", "src/export_embeddings.py", "--model", OUT, "--out", "checkpoints/emb_RB"],
               check=True, cwd=REPO)
with zipfile.ZipFile("/kaggle/working/emb_RB.zip", "w", zipfile.ZIP_STORED) as z:
    for f in sorted(os.listdir(f"{REPO}/checkpoints/emb_RB")):
        z.write(f"{REPO}/checkpoints/emb_RB/{f}", f"emb_RB/{f}")
    for f in glob.glob(f"{REPO}/{OUT}/*.json"):
        z.write(f, "model_RB/" + os.path.basename(f))
shutil.make_archive("/kaggle/working/model_RB", "zip", f"{REPO}/{OUT}")
shutil.rmtree(REPO)
print("done in", round((time.time() - t0) / 60, 1), "min", flush=True)
