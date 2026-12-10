# DATA304 Final Project — Which Product Are These Reviews About?

Each query is five reviews of one unknown product; the task is to return the 10 most likely
products out of a catalog of 50,000 (metric: Recall@10).

- Student ID `2022130213`, Kaggle team `korea-dt-08`
- Final submission: `submissions/2022130213_final.csv`, **Kaggle Recall@10 0.80471**
- Full experiment log: [`RESULTS.md`](RESULTS.md); method history and failure analysis: [`REPORT_NOTES.md`](REPORT_NOTES.md)

## Final method

```
5 reviews ──► query text ──► bi-encoder B (MiniLM-L6)     ──► cosine to 50k product embeddings ─┐
                         ├─► bi-encoder D (MPNet-base)    ──► cosine to 50k product embeddings ─┤
                         ├─► bi-encoder E (RoBERTa-large) ──► cosine to 50k product embeddings ─┤
                         └─► bi-encoder F (RoBERTa-large) ──► cosine to 50k product embeddings ─┤
                                                                                             ▼
      per model:  s = cos(q, product)                                 metadata match
                    - (alpha/beta) * logsumexp_q' beta*cos(q', product)  inverted softmax over all test queries
                    + lam * (cos(q, train reviews of product) - tau)     review memory, train products only
                                                                                             ▼
             final score = 0.3 * s_B + 0.3 * s_D + 0.2 * s_E + 0.2 * s_F  ──►  top 10 product IDs
```

1. **Query / product text.** A query is the five reviews, each cut to its first 50 words, joined with
   ` | `. A product is its title, store, features and description.
2. **Fine-tuned bi-encoders** (`src/biencoder_v7.py`). Symmetric InfoNCE (scale 20) between queries and
   their products with: in-batch negatives drawn from the same category (groups of 8 instances per
   category), one hard negative per query re-mined with the current model, review augmentation
   (shuffled review order, occasionally a random 50-word window instead of the first 50 words), and an auxiliary review-to-review loss (3 reviews
   of a product must retrieve its other 2). Large batches for MPNet use a gradient cache.
   - Arm **B**: `all-MiniLM-L6-v2`, 8 epochs, batch 64 (val Recall@10 0.6275).
   - Arm **C**: `all-mpnet-base-v2`, 2 epochs, batch 16 (val 0.685). Arm **D**: C continued for
     6 epochs at batch 64 (val 0.712).
   - Arm **E**: `all-roberta-large-v1`, 4 epochs, batch 64 (val 0.707). Arm **F**: E continued for
     4 epochs (val 0.7035).
3. **Inverted softmax** (`beta` 20, `alpha` 0.5). The 19,858 test queries describe distinct products,
   so a product that is close to many queries is penalised. No labels are used.
4. **Train-review memory** (`lam` 0.5, `tau` 0.48). 20,000 catalog products have five labelled reviews
   in `train_gold.json`; for those products the similarity between the query and the embedding of
   these reviews is added to the score. An estimated 40-50% of the test products are such products.
5. **Ensemble.** Weighted sum of the four models' scores (B 0.3, D 0.3, E 0.2, F 0.2), weights from a
   grid search on val (`analysis/ens_grid.py`).

All hyper-parameters except `tau` were chosen on the 2,000-instance validation split, whose
products never occur in the training split. `tau` cannot be validated offline (validation
products have no memory) and was chosen from the Kaggle scores listed in `RESULTS.md`.

## Results (Kaggle Recall@10)

| Method | val | Kaggle |
|---|---|---|
| BM25 | 0.1825 | 0.1981 |
| Dense retrieval, `all-MiniLM-L6-v2` zero-shot | 0.3440 | 0.3569 |
| Dense top-30 + fine-tuned cross-encoder (learning to rank) | 0.3770 | 0.3951 |
| Fine-tuned bi-encoder top-100 + cross-encoder, rank fusion | 0.6355 | 0.65132 |
| Arm B + inverted softmax | 0.6470 | 0.66905 |
| Arm B + inverted softmax + review memory | – | 0.71396 |
| Arm C + inverted softmax + review memory | – | 0.74509 |
| Ensemble B + C, inverted softmax + review memory | 0.7145 | 0.77127 |
| Ensemble B + D, inverted softmax + review memory | 0.7320 | 0.78688 |
| Ensemble B + D + E, inverted softmax + review memory | 0.7520 | 0.80179 |
| **Ensemble B + D + E + F, inverted softmax + review memory (final)** | 0.7535 | **0.80471** |

val numbers are without review memory (validation products have none).

## Reproduction

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put the course files in `data/`: `catalog.json`, `train_gold.json`, `test_queries.json`,
`category_taxonomy.txt`. Then:

```bash
./run_pipeline.sh          # writes submissions/2022130213_final.csv
```

| Stage | Command run by `run_pipeline.sh` | Output |
|---|---|---|
| 1 | `src/split.py` | `data/train_split.json` (18,000), `data/val_split.json` (2,000) |
| 2 | `src/biencoder_v7.py` (MiniLM) | `checkpoints/bi7_B` |
| 3 | `src/biencoder_v7.py` (MPNet, 2 epochs) | `checkpoints/bi7_C` |
| 4 | `src/biencoder_v7.py` (continue C) | `checkpoints/bi9_D` |
| 5 | `src/biencoder_v7.py` (RoBERTa-large, 4 epochs) | `checkpoints/bi10_E` |
| 6 | `src/biencoder_v7.py` (continue E) | `checkpoints/bi11_F` |
| 7 | `src/export_embeddings.py` | `checkpoints/emb7_B`, `emb9_D`, `emb10_E`, `emb11_F` |
| 8 | `analysis/make_sub_ens.py` | `submissions/2022130213_final.csv` |

Stages 2–7 need a GPU (we used one NVIDIA L4, 24 GB: arm B 25 min, arm D 2.4 h, arm E 2.8 h, arm F 2.9 h). A stage is
skipped when its output exists, so the script can be restarted and can start from the released
files below. Use `PYTHON=/path/to/python ./run_pipeline.sh` to select an interpreter.

### Released files

GPU training with mixed precision is not bit-for-bit deterministic, and arm C is the epoch-2
checkpoint of a run that was cut short (the pipeline reproduces it with `--max-steps`). The
exact artifacts behind the Kaggle score are therefore released:

- Download link: **TODO — add the Google Drive link before the deadline**
- `emb7_B/`, `emb9_D/`, `emb10_E/`, `emb11_F/` — exported embeddings (float16). Unpack into
  `checkpoints/`; `./run_pipeline.sh` then runs only stage 8 on CPU in about 10 minutes and
  reproduces the submitted file byte for byte (md5 `354ca45c2687982344ebb4017bf1a4ec`).
- `bi7_B/`, `bi7_C/`, `bi9_D/` — trained models. Unpack into `checkpoints/` to skip training and
  re-export the embeddings (stage 7).

## Pretrained models

All were checked against their model cards: no training set contains Amazon product data.

| Model | Use | Training data |
|---|---|---|
| [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | arm B, dense baseline | 1B sentence pairs listed on the card |
| [`sentence-transformers/all-mpnet-base-v2`](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) | arms C / D | same collection |
| [`sentence-transformers/all-roberta-large-v1`](https://huggingface.co/sentence-transformers/all-roberta-large-v1) | arms E / F | same collection |
| [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | learning-to-rank baseline only | MS MARCO |
| [`cross-encoder/ms-marco-electra-base`](https://huggingface.co/cross-encoder/ms-marco-electra-base) | reranker experiment (`src/rerank_ce.py`), not in the final model | MS MARCO |

No external data is used. No external LLM API is called anywhere in the code, so there are no
prompt logs. Test reviews are used only as an unlabelled query bank (inverted softmax), which the
assignment allows.

## Reproducibility

Seeds are fixed to 42 for Python `random`, NumPy and PyTorch (including CUDA) by
`src/config.py::set_seed()`, called at the start of every training and export script; the
train/val split, review augmentation and batch order use the same seed.

## Baselines and other experiments

The scripts of the earlier stages are kept for the comparisons in the report:
`src/bm25_baseline.py` (BM25), `src/dense_retrieval.py` (zero-shot dense),
`src/ltr_finetune.py` + `src/predict.py` (cross-encoder learning to rank),
`src/biencoder_finetune.py`, `src/rerank_fuse.py`, `src/fuse.py`, `src/memory.py` (v4 pipeline),
and the analyses in `analysis/`. Notebooks under `sagemaker/` and `colab/` are the drivers that
ran these scripts on the course GPU instance. Commands and scores are in `RESULTS.md`.
