# DATA304 Final Project — Which Product Are These Reviews About?

Each query is five reviews of one unknown product; the task is to return the 10 most likely
products out of a catalog of 50,000 (metric: Recall@10).

- Student ID `2022130213`, Kaggle team `korea-dt-08`
- File 88 achieved the best public Recall@10 of **0.87742** using B20, D20, E20 and the original F.
  It keeps the 75% date and helpful-vote blend and adjusts how many training products each query receives.
  The top ten contain 3.20 training products on average across all queries.
- **Reproduce the final submission:** put the course data in `data/`, prepare the release files below and run `./run_pipeline.sh`
  (see [Reproducing the final submission](#reproducing-the-final-submission)). It writes
  `submissions/2022130213_final.csv` = file 88 and checks its SHA-256
  (`48de4a36fa00c315147982f9e0f11c57977792ddb57e91b549305385983c77af`).
- [Full-data scoring instructions](full20/README.md) and [training log](FULL20_LOG.md)
- Full experiment log: [`RESULTS.md`](RESULTS.md); method history and failure analysis: [`REPORT_NOTES.md`](REPORT_NOTES.md)

## Reference ensemble (file 69)

```
5 reviews ──► query text ──► bi-encoder B (MiniLM-L6)     ──► cosine to 50k product embeddings ─┐
                         ├─► bi-encoder D (MPNet-base)    ──► cosine to 50k product embeddings ─┤
                         ├─► bi-encoder E (RoBERTa-large) ──► cosine to 50k product embeddings ─┤
                         └─► bi-encoder F (RoBERTa-large) ──► cosine to 50k product embeddings ─┤
                                                                                             ▼
      meta(q, p) = sum_m w_m * [ cos_m(q, p) - (alpha/beta) * logsumexp_q' beta*cos_m(q', p) ]
                   weights B 0.3, D 0.3, E 0.2, F 0.2          metadata match + inverted softmax over the test queries
                                                                                             ▼
      train products only (dated review memory):
      S(q, p) = meta(q, p) + lam * (sum_m w_m cos_m(q, train reviews of p) - tau)
                           + wt * near(q, p) + wo * overlap(q, p)        review dates of q vs. the train reviews of p
      capacity: S(q, p) -= alpha_c * (logsumexp_q' beta_c * S(q', p) - median) / beta_c
                (each train product answers at most one test query)
                                                                                             ▼
                       top 10 of  {S on train products} U {meta on the other products}
```

1. **Query / product text.** A query is the five reviews, each cut to its first 50 words, joined with
   ` | `. A product is its title, store, features and description.
2. **Fine-tuned bi-encoders** (`src/biencoder_v7.py`). Symmetric InfoNCE (scale 20) between queries and
   their products with: in-batch negatives drawn from the same category (groups of 8 instances per
   category), one randomly sampled negative from the 30 highest-ranked incorrect products per query,
   shuffled review order and, for reviews over 50 words, a 30% chance of sampling a random 50-word
   window, and an auxiliary review-to-review loss (3 reviews
   of a product must retrieve its other 2). Large batches for MPNet use a gradient cache.
   - Arm **B**: `all-MiniLM-L6-v2`, 8 epochs, batch 64 (val Recall@10 0.6275).
   - Arm **C**: `all-mpnet-base-v2`, 2 epochs, batch 16 (val 0.685). Arm **D**: C continued for
     6 epochs at batch 64 (val 0.712).
   - Arm **E**: `all-roberta-large-v1`, 4 epochs, batch 64 (val 0.707). Arm **F**: E continued for
     4 epochs (val 0.7035).
3. **Inverted softmax** (`beta` 20, `alpha` 0.5). Assuming distinct queries tend to describe different
   products, we penalise products close to many test queries. This step uses no test labels.
4. **Ensemble.** Weighted sum of the four models' scores (B 0.3, D 0.3, E 0.2, F 0.2), weights from a
   grid search on val (`analysis/ens_grid.py`).
5. **Dated train-review memory** (`analysis/make_sub_claim.py`; `lam` 0.5, `tau` 0.22). The 20,000
   `train_gold` products have five labelled reviews each. Their share among test targets is unknown.
   For these products the reference score includes review similarity and two date terms.
   The first is `-0.04 * log1p(min_gap)`, with the smallest of the 25 pairwise gaps in days.
   The second uses the signed overlap `min(end_q, end_t) - max(start_q, start_t)`.
   Divide by `max(1, min(span_q, span_t))`, clip to [-1, 1], then multiply by 0.05.
   Among the 500 predicted pairs with the largest similarity margins, 96% had overlapping date
   ranges and the median closest pair was 12 days apart. For 2,000 random pairs these values
   were 40% and 250 days. These comparisons use predictions, with no test labels.
6. **Capacity penalty** (`beta_c` 20, `alpha_c` 0.5). We assume distinct queries tend to describe
   different products. A sparse inverted-softmax step over the top 50 training products per query
   discourages repeated matches. A product can still rank first for more than one query.

Hyper-parameters of steps 1-4 were chosen on the 2,000-instance validation split, whose products
never occur in the training split. Steps 5-6 concern train products, which the validation split cannot
contain; they were first checked on a test-like proxy (`analysis/proxy_cands.py`: 3 val reviews as the
query, the other 2 in the memory for half of the products) and the final values were chosen from the
Kaggle scores listed in `RESULTS.md`.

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
| Ensemble B + D + E + F, inverted softmax + review memory | 0.7535 | 0.80471 |
| + review-date proximity in the memory | – | 0.83794 |
| + review-date range overlap | – | 0.84520 |
| + capacity penalty on train products (file 69) | – | 0.84640 |
| Refit B and D on 20,000 products with the same scoring rule (file 76) | – | 0.84590 |
| + 50% date and helpful-vote blend (file 77) | – | 0.86514 |
| + 75% date and helpful-vote blend (file 78) | – | 0.86554 |
| 100% date and helpful-vote blend (file 79) | – | 0.86383 |
| + E refit on 20,000 products (E20), 75% blend (file 81) | – | 0.86735 |
| Query-specific allocation, mean of 3.98 training products (file 85) | – | 0.87108 |
| Mean of 3.50 training products (file 87) | – | 0.87571 |
| **Mean of 3.20 training products (file 88, selected)** | – | **0.87742** |
| Mean of 2.60 training products (file 89) | – | 0.87712 |

val numbers are without review memory (validation products have none).

## Reproducing the final submission

`run_pipeline.sh` runs every stage and writes the final file 88 to `submissions/2022130213_final.csv`
(file 69, the reference ensemble, goes to `submissions/reference_file69.csv`). Intermediate variants
(files 76-86) are rebuilt with the commands in [full20/README.md](full20/README.md) and "Released files" below.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put the course files in `data/`: `catalog.json`, `train_gold.json`, `test_queries.json`,
`category_taxonomy.txt`. For CPU reproduction, extract release v1.0 at the repository root and place the three
v1.1 ZIPs, still compressed, in `full20/verified_exports/`. See [Released files](#released-files).
While the repository is private, download the assets with an authorized GitHub account before running the script.
The automatic download in stage 9 uses unauthenticated curl. Run the following command in Bash.

```bash
./run_pipeline.sh          # writes submissions/2022130213_final.csv (file 88, 0.87742)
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
| 8 | `analysis/make_sub_claim.py` (ensemble, inverted softmax, dated review memory, capacity penalty; CPU) | `submissions/reference_file69.csv` |
| 9 | downloads `full20_B20/D20/E20.zip` from release v1.1 into `full20/verified_exports/` if missing; `full20/cache81.py` (B20 0.3, D20 0.3, E20 0.2, F 0.2, 75% learned date/vote evidence); `full20/tune85.py --targets 3.20` (per-query slot allocation, 3.20 memory slots; CPU) | `submissions/2022130213_final.csv`, SHA-256 checked |

Stages 2–7 need a GPU (we used one NVIDIA L4, 24 GB: arm B 25 min, arm D 2.4 h, arm E 2.8 h, arm F 2.9 h). A stage is
skipped when its output exists, so the script can be restarted and can start from the released
files below. With the four `checkpoints/emb*` folders from release v1.0 and the three ZIPs of release v1.1,
only stages 8 and 9 run (CPU, about 20-30 minutes). The full-data refits B20, D20 and E20 were trained on
SageMaker with `full20/queue20.py` (`python full20/pack.py .` regenerates that notebook); stage 9 uses their
released embeddings. Use `PYTHON=/path/to/python ./run_pipeline.sh` to select an interpreter.

### Released files

GPU training with mixed precision is not bit-for-bit deterministic, and arm C is the epoch-2
checkpoint of a run that was cut short (the pipeline reproduces it with `--max-steps`). The
the embeddings for file 69 are available in release v1.0:

- Download: GitHub release **v1.0**, https://github.com/ERUTCEL/20262R0136DATA30400/releases/download/v1.0/release_embeddings.zip
  (579 MB, md5 `bed2a59049866b04f894af1ecca533c2`). GitHub refuses files over 100 MB in commits, so the
  embeddings are attached to the release instead.
- `release_embeddings.zip`: `checkpoints/emb7_B/`, `emb9_D/`, `emb10_E/`, `emb11_F/` — exported embeddings (float16). Unzip in the repository root (it creates them under
  `checkpoints/`); `./run_pipeline.sh` skips training and export. Stage 8 reproduces reference file 69
  byte for byte (md5 `aaff267970347952591f42833d5e1fd7`).
- `bi7_B/`, `bi7_C/`, `bi9_D/`, `bi10_E/`, `bi11_F/` — trained models (optional). Unpack into
  `checkpoints/` to skip training and re-export the embeddings (stage 7).
- Full-data files 77, 78, 81, 85 and final 88: GitHub release **v1.1**,
  https://github.com/ERUTCEL/20262R0136DATA30400/releases/tag/v1.1 — `full20_B20.zip` (70 MB),
  `full20_D20.zip` (139 MB) and `full20_E20.zip` (185 MB), the embeddings of B, D and E refit on all
  20,000 products, with `SHA256SUMS_full20.txt`. Unzip v1.0 as above (for the original E and F).
  - Files 77/78: put only the B20 and D20 ZIPs in `full20/verified_exports/`, then
    `python analysis/full20_vote_sweep.py OUT 0.5 0.75` writes file 77 (md5 `49fd481d...`) and 78 (md5 `710c34ad...`).
  - File 81 (0.86735): `python full20/make_full20_submission.py --compare-e20 --add /path/to/full20_E20.zip`
    writes `full20/submissions/preview_B20_D20_E20_legacyF_votes75/2022130213_final.csv`
    (SHA-256 `8d1f5b33b6c51dbd228e2af6382c95f0b7326016413544e29aec025a7551756e`).
  - File 85 (0.87108), with the three ZIPs in `full20/verified_exports/`:
    `python full20/competition81.py . full20/competition81.json`,
    `python full20/cache81.py . full20/cache81.npz`, then
    `python full20/build_gap81.py . full20/cache81.npz full20/submissions full20/competition81.json full20/gap81_summary.json`
    writes `full20/submissions/preview_81_gap_fixed/2022130213_final.csv`
    (SHA-256 `81065921a5017ce27d808ee8686e42496faf5d6faaee4e14b1f6a103334a40c2`).
  - To reproduce the selected file 88 (0.87742), reuse the cache and coefficients from file 85.
    Run `python full20/tune85.py . full20/slots85.json --cache full20/cache81.npz --targets 3.50 3.20 3.80 2.60 2.80`.
    The output for file 88 is `full20/submissions/preview_85_slots320/2022130213_final.csv`
    (SHA-256 `48de4a36fa00c315147982f9e0f11c57977792ddb57e91b549305385983c77af`).

## Pretrained models

The published model cards below do not list Amazon product data among the fine-tuning datasets.

| Model | Use | Training data |
|---|---|---|
| [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | arm B, dense baseline | 1B sentence pairs listed on the card |
| [`sentence-transformers/all-mpnet-base-v2`](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) | arms C / D | same collection |
| [`sentence-transformers/all-roberta-large-v1`](https://huggingface.co/sentence-transformers/all-roberta-large-v1) | arms E / F | same collection |
| [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | learning-to-rank baseline only | MS MARCO |
| [`cross-encoder/ms-marco-electra-base`](https://huggingface.co/cross-encoder/ms-marco-electra-base) | reranker experiment (`src/rerank_ce.py`), not in the final model | MS MARCO |
| [`cross-encoder/ms-marco-MiniLM-L-12-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-12-v2) | reranker comparison (`sagemaker/improve_v6.ipynb`), not in the final model | MS MARCO |

The prediction pipeline uses the course files and pretrained checkpoints. It makes no external LLM API
calls. We used Codex and Claude for coding and report preparation. Unlabelled test reviews contribute
to retrieval, normalisation across queries, date and helpful-vote features, and competition between
queries. We also tried self-training on predicted matches. File 88 excludes that experimental encoder.

## Checking the report

The final allocation model considers 50 products with training reviews and 60 other products per query.
Its training labels come from the split-review proxy. The final fit used 1,876 queries with the correct
product in the shortlist. The five-fold evaluation counted all 2,000 queries, including 124 misses
outside the shortlist. At a target mean of 3.20 slots, 1,486 queries were correct (0.7430).
This diagnostic uses the original 18k models. It does not estimate the private leaderboard score.

For the Section 7 cases, run `python analysis/case_overlap.py` after creating the validation split.
Run `python analysis/case_study.py` with the v1.0 embeddings to check the ranks. Both scripts report
identifiers and statistics without printing review text. The title-overlap calculation uses validation
labels only for analysis and is separate from prediction.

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
