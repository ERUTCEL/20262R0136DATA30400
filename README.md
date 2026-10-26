# DATA304 Final Project — Which Product Are These Reviews About?

Matches 5-review query instances to the correct product among 50,000 catalog
items, returning a ranked top-10 of candidate item IDs. Scored by Recall@10.

## Status

Pipeline skeleton only — **data has not been downloaded yet**. See TODO below.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Place the provided files in `data/`:

```
data/catalog.json
data/train_gold.json
data/test_queries.json
data/category_taxonomy.txt
```

Then sanity-check the schema matches what `src/data_utils.py` expects:

```bash
cd src && python data_utils.py
```

(If any field names differ from `ITEM_ID_KEYS` / `REVIEW_KEYS` in
`data_utils.py`, add the real key there — everything downstream reads
through this one module.)

## Pipeline

| Stage | Script | What it does |
|---|---|---|
| 0 | `src/split.py` | 90/10 train/val split of `train_gold.json` for offline Recall@10 |
| 1 | `src/bm25_baseline.py` | BM25 over catalog metadata, reviews as query |
| 2 | `src/dense_retrieval.py` | Pretrained bi-encoder (`all-MiniLM-L6-v2`) cosine retrieval |
| 3 | `src/ltr_finetune.py` | Fine-tunes a cross-encoder reranker (learning-to-rank) on BM25 hard negatives |
| 4 | `src/predict.py` | Final pipeline: BM25 top-50 candidates -> fine-tuned reranker -> top 10; writes the Kaggle CSV |
| - | `src/evaluate.py` | Local Recall@10 against `val_split.json` |
| - | `src/dummy_baseline.py` | Random-prediction sanity check of the submission format |

Run everything end to end:

```bash
STUDENT_ID=<your_User_ID_from_User_IDs.xlsx> ./run_pipeline.sh
```

## TODO before this is submittable

- [ ] **Get the dataset download link** (the PDF's "Link" didn't resolve to
      an actual URL in the text extraction) and populate `data/`.
- [ ] Confirm `train_gold.json` / `test_queries.json` field names against
      `REVIEW_KEYS` / `ITEM_ID_KEYS` in `src/data_utils.py`.
- [ ] Download the real `sample_submission.csv` from Kaggle and confirm the
      column layout matches `write_submission()` in `src/predict.py`
      (currently assumes `query_id,item_id_1..item_id_10`; a long format is
      also supported via `--format long`).
- [ ] Set `STUDENT_ID` / Kaggle team name to the assigned User ID
      (`User_IDs.xlsx`) — this is mandatory for grading credit.
- [ ] Verify any pretrained models used (e.g. `all-MiniLM-L6-v2`,
      `cross-encoder/ms-marco-MiniLM-L-6-v2`) were **not** fine-tuned on
      Amazon product data, per the honor code.
- [ ] If GPT-4o mini is used anywhere in the code path, log every
      prompt/output pair under `llm_logs/`, stay under 1,000 calls total,
      and never pass review text (or summaries/rewrites of it) to the API —
      only catalog metadata may be sent externally.
- [ ] Make >=10 commits before the deadline for the participation extra
      credit.
- [ ] Keep the repo private until after submission, then make it public.

## Reproducibility

Seeds are fixed via `src/config.py::set_seed()` (Python `random`, NumPy,
and PyTorch, including CUDA), called at the start of every entry-point
script, per the assignment's reproducibility requirement.

## Report

Must cover, per the assignment spec: (1) model/method with a pipeline
figure, (2) training process (how the 5 reviews were combined, loss
functions, any regularization/augmentation), (3) a results table
comparing at least BM25, dense retrieval, and fine-tuned
learning-to-rank by Kaggle Recall@10, and (4) a success + failure case
study. Max 8 pages, English, using the provided template.
