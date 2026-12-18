"""Rebuild the submitted ranking with only the three pinned exports."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from make_full20_submission import sha, OFFICIAL

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EX = HERE / "verified_exports"
INPUTS = {
    ROOT / "release_embeddings.zip": "b19f800c35433d8e6d91f66470cc289b03994200c8c00a72f580d89e5a3b479b",
    EX / "full20_E20.zip": "f51446a79f58d815ea2af8ed3f378d5a27425977f4a4b2799509f24e9837e3b3",
    EX / "emb_M.zip": "c4461b94940538cce42dd33f8cc6b16a0d6e6306cee0bb9e5947e1c3aa69a074",
}
EXPECTED = "c4635db990b1d25c03552e6162b9fa52c33b02693166462a2f47547aaac29a4a"
TAG = "M30_E2040_F30_g100_s280"


def prepare():
    for path, digest in INPUTS.items():
        if not path.is_file() or sha(path) != digest:
            raise SystemExit(f"Missing or incorrect release file {path}. See README.md")
    with zipfile.ZipFile(EX / "full20_E20.zip") as z:
        args = json.loads(z.read("model_E20/train_log.json"))["args"]
        if args["base_model"] != "sentence-transformers/all-roberta-large-v1":
            raise ValueError("Unexpected E20 base")
    for path, arm, prefix in [(ROOT / "release_embeddings.zip", "emb11_F", "checkpoints/"),
                              (EX / "emb_M.zip", "emb_M", "")]:
        folder = ROOT / "checkpoints" / arm
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path) as z:
            if arm == "emb_M":
                args = json.loads(z.read("model_M/train_log.json"))["args"]
                if (args["base_model"] != "sentence-transformers/msmarco-MiniLM-L12-cos-v5"
                    or args["train"] != ["data/train_split.json"] or args["epochs"] != 8):
                    raise ValueError("Unexpected M training inputs")
            for key in ("train", "val", "test", "catalog"):
                for ext in (".npy", "_ids.json"):
                    name = key + ext
                    with z.open(prefix + arm + "/" + name) as src:
                        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as dest:
                            shutil.copyfileobj(src, dest)
                    os.replace(dest.name, folder / name)


def main():
    prepare()
    out = ROOT / "submissions"
    out.mkdir(exist_ok=True)
    final = out / OFFICIAL
    with tempfile.TemporaryDirectory(dir=out) as temp:
        subprocess.run([sys.executable, str(HERE / "eligible_grid.py"), temp,
                        "emb_M=0.3,E20=0.4,emb11_F=0.3"], check=True, cwd=ROOT,
                       env=dict(os.environ, GAMMAS="1.0", SLOTS="2.8", FINAL_ONLY="1"))
        candidate = Path(temp) / (TAG + ".csv")
        digest = sha(candidate)
        if digest != EXPECTED:
            raise ValueError(f"File 110 SHA-256 mismatch ({digest}). Check versions and BLAS.")
        if final.exists() and sha(final) != digest:
            backup = out / ("archived_" + sha(final) + ".csv")
            if not backup.exists():
                shutil.copyfile(final, backup)
            if sha(backup) != sha(final):
                raise RuntimeError("Previous submission backup failed")
        os.replace(candidate, final)
    print("Verified", final, sha(final), flush=True)


if __name__ == "__main__":
    main()
