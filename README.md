# DATA304 Final Project — Which Product Are These Reviews About?

Student 2022130213 · Team korea-dt-08 · Public Recall@10 **0.87350** · **File 131**

The submitted predictions combine M (0.20), E20 (0.40), F (0.20) and RB (0.20), with full date and vote
evidence and a 2.80 mean training-item count. File 88 (0.87742) used excluded checkpoints.
We retain it only as a historical measurement. The required file is `submissions/2022130213_final.csv`.
Its SHA-256 is `9b69be1a16d97b84f4ff4c310d1ba09500b26e2686e96b4ca3921b3e72d4f2de`.

[Report](report/main.pdf) · [Experiments](RESULTS.md) · [Training log](FULL20_LOG.md) · [Analysis notes](REPORT_NOTES.md)

## Reproducing file 131

Use a fresh checkout and the four course files. The CPU script reads the original exports.
It regenerates the split with seed 42 and loads no saved prediction cache. Start in the repository root.

1. Put `catalog.json`, `train_gold.json`, `test_queries.json` and `category_taxonomy.txt` in `data/`.
2. Install Python 3.10 and the scoring dependencies below. Our CPU environment used Python 3.10.5
   on Windows with Git Bash. Set `PYTHON` if your Python interpreter has a different name.
3. Download the three linked archives with repository access. The **fourth required ZIP**, `emb_RB.zip`,
   is a separate local export. It is not included in the repository or its releases. Exact CPU reproduction
   requires the original file. The [RB training script](kaggle/rb/run.py) generates a new export if needed,
   but retraining can change the vectors and the checksum. Leave all four ZIPs intact.

| Release | Place in the checkout | SHA-256 |
|---|---|---|
| [v1.0](https://github.com/ERUTCEL/20262R0136DATA30400/releases/download/v1.0/release_embeddings.zip) | `release_embeddings.zip` | `b19f800c35433d8e6d91f66470cc289b03994200c8c00a72f580d89e5a3b479b` |
| [v1.1](https://github.com/ERUTCEL/20262R0136DATA30400/releases/download/v1.1/full20_E20.zip) | `full20/verified_exports/full20_E20.zip` | `f51446a79f58d815ea2af8ed3f378d5a27425977f4a4b2799509f24e9837e3b3` |
| [v1.2](https://github.com/ERUTCEL/20262R0136DATA30400/releases/download/v1.2/emb_M.zip) | `full20/verified_exports/emb_M.zip` | `c4461b94940538cce42dd33f8cc6b16a0d6e6306cee0bb9e5947e1c3aa69a074` |
| Local RB export | `full20/verified_exports/emb_RB.zip` | `eff31f5a1f442478bb1cb083118982be593270342530a2cf538bf7f5836b8bd0` |

```bash
python -m pip install numpy==2.2.6 scipy==1.15.3 scikit-learn==1.7.2 torch
gh release download v1.0 -p release_embeddings.zip
gh release download v1.1 -p full20_E20.zip -D full20/verified_exports
gh release download v1.2 -p emb_M.zip -D full20/verified_exports
# Place the original emb_RB.zip in full20/verified_exports/ before running the next command.
bash run_pipeline.sh
```

The runner verifies the archives and extracts only F from the combined v1.0 ZIP, M from v1.2 and RB from the local export.
It reads E20 from v1.1 directly. Do not download the B20 or D20 archives for this run.
The scorer checks training, validation, test and catalog ID order, dimensions and vector norms.
It recomputes every shortlist. It checks all 19,858 query IDs, ten distinct valid item IDs per query
and the SHA-256 before installing the student file. A different previous CSV is backed up by hash.
If a numerical difference causes a mismatch, check NumPy, BLAS and scikit-learn versions.
Training again on different GPU hardware can change the exported vectors.

### What the runner computes

The fixed configuration in [reproduce131.py](full20/reproduce131.py) runs
[eligible_grid.py](full20/eligible_grid.py) with `emb_M=0.2,E20=0.4,emb11_F=0.2,emb_RB=0.2`,
`GAMMAS=1.0`, `SLOTS=2.8` and `FINAL_ONLY=1`. This yields `M20_E2040_F20_RB20_g100_s280.csv`
in a temporary directory. Only the verified copy becomes `submissions/2022130213_final.csv`.

Each query uses up to 50 words from each of five reviews. Each encoder scores the catalog by
cosine and corrects for item popularity by inverted softmax over unlabelled test queries.
The system compares review sets for 20,000 labelled products. Initial date proximity and overlap
help retain 50 training items. Another 60 items enter by catalog score only.
A histogram gradient booster learns from dates and helpful votes on split review sets from the
18,000 training products, with four within-category negatives per positive.
At γ = 1 its evidence replaces the initial date terms on the shortlist. A soft capacity penalty
discourages repeated assignments. The 28th percentile of ten thresholds per query gives a common
shift and a mean of 2.80 training items per list. This last step fits no parameters.

### Training and report checks

- E and F each ran four epochs on 18,000 labels with gradient-cache chunks of 12. F continues E.
  E20 was independently trained for four epochs on 20,000 labels with chunks of 10.
  Batch size was 64, review loss weight 1.0 and mining epochs 0 and 2, counted from zero.
- [M](kaggle/run.py) uses the MS MARCO base, 18,000 training labels, 2,000 validation labels,
  eight epochs, batch 64, chunk 32, review weight 1.0, mining epochs 0, 3 and 6 and evaluation
  every two epochs. The best validation checkpoint was epoch 8.
- [RB](kaggle/rb/run.py) trains RoBERTa-base on the same 18,000 products with the M schedule.
  The best saved checkpoint is epoch 6 of 8. It uses mean pooling.
- [M0](kaggle/dense/run.py) uses the frozen checkpoint and ranks the 50,000 products by cosine
  after casting exported float16 vectors to float32. It writes `dense_msmarco_minilm_l12.csv`.
- To retrain M or RB, run `python src/split.py` from the repository root first. In a private
  `data304.zip`, put the Python files from `src/` and the four course files in the **same directory**
  as `train_split.json` and `val_split.json`. The scripts locate `biencoder_v7.py` and copy
  its sibling files. Keep reviews and raw course files out of Git.
- Use a fresh Kaggle GPU session for each run with the private archive under `/kaggle/input/`,
  dependencies from `requirements.txt` and access to the base checkpoint. With the repository
  as the working directory, run `python kaggle/run.py` for M or `python kaggle/rb/run.py` for RB.
  Each script creates and removes its temporary `/kaggle/working/repo` directory. Use a different
  directory for the checkout. The exports are `/kaggle/working/emb_M.zip` and
  `/kaggle/working/emb_RB.zip`. These scripts are separate from CPU scoring, which verifies
  the original archives by hash.
- For the report cases, run the commands below after the main script. R2 extracts E as well as F.
  The diagnostics compare the 18k E and F models with equal weights. They use validation labels
  for analysis and print counts and identifiers. File 131 remains unchanged.
- Codex and Claude assisted with programming and report preparation. The prediction scripts make no
  external LLM calls. The public leaderboard informed model and parameter selection.

```bash
python full20/roberta_only.py R1 R2
python analysis/case_study.py
python analysis/case_overlap.py
```

## Pretrained models

The project permits general language modelling such as MLM on Amazon text. It excludes checkpoints
trained for downstream tasks such as retrieval or QA on Amazon data, even in a mixture.
The two affected training configurations include `amazon-qa-train-pairs.jsonl.gz` with weight 247.
The training scripts use sampling weights. The checkpoint revision and objective matter for this decision.

| Exact checkpoint | Evidence | Scope |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | [data_config.json](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/data_config.json) and [train_script.py](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/train_script.py) | † Excluded. Dense baseline 2, candidates for 4, B and B20 |
| `sentence-transformers/all-mpnet-base-v2` | [data_config.json](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/data_config.json) and [train_script.py](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/train_script.py) | † Excluded. C, D and D20 |
| [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base/blob/e2da8e2f811d1448a5b465c236feacd80ffbac7b/README.md) | Masked language modelling on BookCorpus, English Wikipedia, CC-News, OpenWebText and Stories | RB, mean pooling and course fine-tuning. No Amazon QA or retrieval objective is listed. |
| `sentence-transformers/all-roberta-large-v1` | [data_config.json](https://huggingface.co/sentence-transformers/all-roberta-large-v1/blob/cf74d8acd4f198de950bf004b262e6accfed5d2c/data_config.json) and [train_script.py](https://huggingface.co/sentence-transformers/all-roberta-large-v1/blob/cf74d8acd4f198de950bf004b262e6accfed5d2c/train_script.py) | No Amazon source listed in the configuration. E, F and E20 |
| sentence-transformers/[msmarco-MiniLM-L12-cos-v5](https://huggingface.co/sentence-transformers/msmarco-MiniLM-L12-cos-v5/blob/09660d808c6038205655b469ac62c39fe7288ed4/README.md) | The card documents MS MARCO training. The [configuration](https://huggingface.co/sentence-transformers/msmarco-MiniLM-L12-cos-v5/blob/09660d808c6038205655b469ac62c39fe7288ed4/config.json) points to the MS MARCO v3 encoder. | M0 frozen baseline and final arm M |
| [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | MS MARCO | File 3 uses BM25 candidates |
| [cross-encoder/ms-marco-MiniLM-L-12-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-12-v2) | MS MARCO | Historical reranker comparison |
| [cross-encoder/ms-marco-electra-base](https://huggingface.co/cross-encoder/ms-marco-electra-base) | MS MARCO | Historical reranker comparison |

† Retained for the experiment record only. This also excludes predictions from any intermediate candidate
generator or proxy trained with the affected encoders. We set aside file 2 and files 4–89, including
the 0.87742 version of `2022130213_final.csv` (file 88). File 1 and file 3 remain valid baselines.
The former per-query model in `competition81.json` was fitted on a B/D proxy. Its weights and cache
are outside the scoring path. Only the deterministic `match_share` function is imported from that module.

The authors document training for [MS MARCO v3](https://github.com/UKPLab/sentence-transformers/blob/v2.2.2/docs/pretrained-models/msmarco-v3.md)
and describe the cosine models in [MS MARCO v5](https://github.com/UKPLab/sentence-transformers/blob/v2.2.2/docs/pretrained-models/msmarco-v5.md)
as v3 with an added normalisation layer. The v3 entry and the v5 card identify MS MARCO passage retrieval.
The v5 card does not name an initial language-model revision. We rely on the documented downstream
training and make no claim of individual TA approval. The [RoBERTa card](https://huggingface.co/sentence-transformers/all-roberta-large-v1)
points to a weighted mixture. None of the 123 configuration entries explicitly identifies Amazon as a source.

## File 131 review · 2026-12-19 KST

The CPU check used the original four exports. On 2,000 validation queries the E encoder
retrieved 1,414 targets in its top ten before inverted softmax and 1,418 after correction.
The equal E+F mixture retrieved 1,406 and 1,416 respectively. File 131 contains 1,742
lists with no training product and 161 with ten. In total, 1,658 distinct training
products rank first for more than one query. Relative to file 110, the top-ten sets
differ for 14,982 queries. Summing the number of products newly included per query gives
21,872 replacements. Reordering alone contributes zero. Public scores retain the recorded precision.

The selected file uses M 0.20, E20 0.40, F 0.20 and RB 0.20. The reranking coefficient γ is 1.0.
The target is 2.80 training products per top ten, with 50 training and 60 other candidates.
The SHA-256 of the student file identifies the exact version. Earlier student files have the same name.

RB used the course split, eight epochs, batch 64, chunk 32, review weight 1.0 and negative mining at
zero-based epochs 0, 3 and 6. Training took about 245 minutes on a T4. Recall@10 before inverted softmax
at epochs 2, 4, 6 and 8 was 0.5910, 0.6305, 0.6450 and 0.6435. The best saved checkpoint was epoch 6.
With inverted softmax, RB alone achieved 0.6595 on the 2,000 validation queries without memory.

The best validation weights for M/E/F/RB were 0.1/0.2/0.3/0.4 at 0.7415. E20 includes all labels
so it cannot replace E in this validation comparison. With E20 and an offset target of 2.80,
these weights reached 0.86675 on the public leaderboard (139).

File 119 reached 0.86836 with M/E20/F at 0.3/0.5/0.2 and a mean of 2.60. Files 125–128 tested M20,
a separate eight-epoch refit of M on all 20,000 labelled products. Its best score was also 0.86836
(file 127, mean 2.80). The selected pipeline uses M trained on 18,000 products. In the generated
name `M20_E2040_F20_RB20_g100_s280`, `M20` means 20% weight on `emb_M`. The refit would use
the distinct key `emb_M20` and is excluded from the final run.

Compared with 110, file 131 moves 0.10 weight each from M and F to RB, adding 0.00544
at fixed E20 weight, γ and mean count. Against 119 the gain is 0.00514 with multiple changes.
The gap between 131 and 130 is 0.00010. Public selection may overstate private performance.

## Selected results · 2026-12-19 KST

| Run | Method | Validation | Public Recall@10 |
|---|---|---:|---:|
| 1 | BM25 | 0.1825 | 0.1981 |
| 3 | BM25 top 50 + MS MARCO cross-encoder fine-tuned with pointwise BCE (LTR) | 0.2895 | 0.3229 |
| 93 | M0, frozen MS MARCO MiniLM-L12 cosine, Kaggle 60053657 | 0.3180 | 0.33789 |
| E | Cosine / inverted softmax | 0.7070 / 0.7090 | — |
| F | Cosine / inverted softmax | 0.7035 / 0.7065 | — |
| E+F | Equal weights, cosine / inverted softmax | 0.7030 / 0.7080 | — |
| 90 | `90_roberta_E20F_v75_s320.csv` · E20/F 0.5/0.5, 75%, 3.20 | — | 0.85426 |
| 91 | `91_roberta_E20F_v75.csv` · same, no offset | — | 0.85164 |
| 92 | `92_roberta_E20EF_v75_s320.csv` · E20/E/F 0.4/0.2/0.4, 75%, 3.20 | — | 0.85406 |
| M | 18k MS MARCO MiniLM + IS | 0.6130 | — |
| M + E | 0.3 / 0.7, IS | 0.7290 | — |
| M + E + F | 0.3 / 0.4 / 0.3, IS | 0.7255 | — |
| 94 | M 0.3 / E20 0.2 / F 0.5, γ 0.50, free, 3.99 slots | — | 0.85436 |
| 95 | M 0.3 / E20 0.2 / F 0.5, γ 0.50, 3.20 slots | — | 0.85899 |
| 96 | M 0.3 / E20 0.2 / F 0.5, γ 0.75, free, 4.16 slots | — | 0.85497 |
| 97 | M 0.3 / E20 0.2 / F 0.5, γ 0.75, 3.20 slots | — | 0.86312 |
| 98 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, free, 4.44 slots | — | 0.85124 |
| 99 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 3.20 slots | — | 0.86393 |
| 100 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 2.60 slots | — | 0.86735 |
| 101 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 2.80 slots | — | 0.86695 |
| 102 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 3.00 slots | — | 0.86614 |
| 103 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 3.40 slots | — | 0.86242 |
| 104 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 3.60 slots | — | 0.86081 |
| 105 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 3.80 slots | — | 0.85869 |
| 106 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 4.00 slots | — | 0.85658 |
| 107 | M 0.3 / E20 0.2 / F 0.5, γ 0.75, 2.80 slots | — | 0.86504 |
| 108 | M 0.3 / E20 0.2 / F 0.5, γ 0.75, 3.00 slots | — | 0.86423 |
| 109 | M 0.3 / E20 0.4 / F 0.3, γ 1.00, 2.60 slots | — | 0.86745 |
| 110 | M 0.3 / E20 0.4 / F 0.3, γ 1.00, 2.80 slots | — | 0.86806 |
| 111 | M 0.3 / E20 0.4 / F 0.3, γ 1.00, 3.00 slots | — | 0.86755 |
| 112 | M 1.0, γ 0.75, 3.20 slots | — | 0.78316 |
| 113 | E20 1.0, γ 0.75, 3.20 slots | — | 0.84953 |
| 114 | F 1.0, γ 0.75, 3.20 slots | — | 0.84540 |
| RB | RoBERTa-base with IS | 0.6595 | — |
| M + E + F + RB | 0.1 / 0.2 / 0.3 / 0.4, IS | 0.7415 | — |
| 115 | M 0.3 / E20 0.4 / F 0.3, γ 1.00, 2.20 slots | — | 0.86574 |
| 116 | M 0.3 / E20 0.4 / F 0.3, γ 1.00, 2.40 slots | — | 0.86725 |
| 117 | M 0.3 / E20 0.7, γ 1.00, 2.60 slots | — | 0.86604 |
| 118 | M 0.3 / E20 0.7, γ 1.00, 2.80 slots | — | 0.86544 |
| 119 | M 0.3 / E20 0.5 / F 0.2, γ 1.00, 2.60 slots | — | 0.86836 |
| 120 | M 0.3 / E20 0.5 / F 0.2, γ 1.00, 2.80 slots | — | 0.86796 |
| 121 | M 0.4 / E20 0.3 / F 0.3, γ 1.00, 2.60 slots | — | 0.86695 |
| 122 | M 0.4 / E20 0.3 / F 0.3, γ 1.00, 2.80 slots | — | 0.86614 |
| 123 | M 0.2 / E20 0.5 / F 0.3, γ 1.00, 2.60 slots | — | 0.86745 |
| 124 | M 0.2 / E20 0.5 / F 0.3, γ 1.00, 2.80 slots | — | 0.86594 |
| 125 | M20 0.3 / E20 0.5 / F 0.2, γ 1.00, 2.40 slots | — | 0.86715 |
| 126 | M20 0.3 / E20 0.5 / F 0.2, γ 1.00, 2.60 slots | — | 0.86766 |
| 127 | M20 0.3 / E20 0.5 / F 0.2, γ 1.00, 2.80 slots | — | 0.86836 |
| 128 | M20 0.3 / E20 0.5 / F 0.2, γ 1.00, 3.00 slots | — | 0.86735 |
| 129 | M 0.2 / E20 0.4 / F 0.2 / RB 0.2, γ 1.00, 2.40 slots | — | 0.87219 |
| 130 | M 0.2 / E20 0.4 / F 0.2 / RB 0.2, γ 1.00, 2.60 slots | — | 0.87340 |
| 131 | M 0.2 / E20 0.4 / F 0.2 / RB 0.2, γ 1.00, 2.80 slots | — | 0.87350 |
| 132 | M 0.2 / E20 0.4 / F 0.2 / RB 0.2, γ 1.00, 3.00 slots | — | 0.87279 |
| 133 | M 0.3 / E20 0.4 / F 0.1 / RB 0.2, γ 1.00, 2.40 slots | — | 0.87168 |
| 134 | M 0.3 / E20 0.4 / F 0.1 / RB 0.2, γ 1.00, 2.60 slots | — | 0.87118 |
| 135 | M 0.3 / E20 0.4 / F 0.1 / RB 0.2, γ 1.00, 2.80 slots | — | 0.87148 |
| 136 | M 0.3 / E20 0.4 / F 0.1 / RB 0.2, γ 1.00, 3.00 slots | — | 0.87058 |
| 137 | M 0.1 / E20 0.2 / F 0.3 / RB 0.4, γ 1.00, 2.40 slots | — | 0.86594 |
| 138 | M 0.1 / E20 0.2 / F 0.3 / RB 0.4, γ 1.00, 2.60 slots | — | 0.86685 |
| 139 | M 0.1 / E20 0.2 / F 0.3 / RB 0.4, γ 1.00, 2.80 slots | — | 0.86675 |
| 140 | M 0.1 / E20 0.2 / F 0.3 / RB 0.4, γ 1.00, 3.00 slots | — | 0.86735 |
| 141 | M 0.2 / E20 0.1 / F 0.4 / RB 0.3, γ 1.00, 2.40 slots | — | 0.86866 |
| 142 | M 0.2 / E20 0.1 / F 0.4 / RB 0.3, γ 1.00, 2.60 slots | — | 0.86917 |
| 143 | M 0.2 / E20 0.1 / F 0.4 / RB 0.3, γ 1.00, 2.80 slots | — | 0.86937 |
| 144 | M 0.2 / E20 0.1 / F 0.4 / RB 0.3, γ 1.00, 3.00 slots | — | 0.86907 |
| 145 | M 0.1 / E20 0.4 / F 0.2 / RB 0.3, γ 1.00, 2.60 slots | — | 0.86967 |
| 146 | M 0.1 / E20 0.4 / F 0.2 / RB 0.3, γ 1.00, 2.80 slots | — | 0.87037 |
| 147 | M 0.2 / E20 0.4 / F 0.1 / RB 0.3, γ 1.00, 2.60 slots | — | 0.87078 |
| 148 | M 0.2 / E20 0.4 / F 0.1 / RB 0.3, γ 1.00, 2.80 slots | — | 0.87078 |
| 149 | M 0.2 / E20 0.5 / F 0.1 / RB 0.2, γ 1.00, 2.60 slots | — | 0.87178 |
| 150 | M 0.2 / E20 0.5 / F 0.1 / RB 0.2, γ 1.00, 2.80 slots | — | 0.87128 |
| **Final** | **File 131 predictions as `2022130213_final.csv`** | — | **0.87350** |

The final row identifies the same predictions as file 131. The manifests for [94–114](full20/submissions_94_114.json) and [115–150](full20/submissions_115_150.json) record each delivered hash and score. E20 includes the 2,000 validation products.
Scores are public leaderboard measurements. A private score is unavailable.

| Output | SHA-256 |
|---|---|
| 90 | `2b736bac57ec81cf33c38661b3a5503861f5bcef084de489c89e57ed916ec818` |
| 91 | `9be67632ea4953046eb52d88a7d14c51c9455d514dd8296dedf7e6d08fc2fc3a` |
| 92 | `c18245b23eeb60c2fd9aaf77b4de5bf1a5136bd24d4b3182c981467ba973b68b` |
| M0 | `be16173a50cb2aabe8955b55540c778ea556b7a86b784d34743efc5da5469f56` |
| 110 | `c4635db990b1d25c03552e6162b9fa52c33b02693166462a2f47547aaac29a4a` |
| 119 | `f450c55ffce81379b1d5b7b01b897a233ae06ee8b202500f4e29c3c376bf63b7` |
| 131 | `9b69be1a16d97b84f4ff4c310d1ba09500b26e2686e96b4ca3921b3e72d4f2de` |

## Historical results †

All rows below use excluded checkpoints or their predictions.

| Method | Validation | Public |
|---|---:|---:|
| † Dense retrieval, `all-MiniLM-L6-v2` zero-shot | 0.3440 | 0.3569 |
| † Dense top-30 + fine-tuned cross-encoder (learning to rank) | 0.3770 | 0.3951 |
| † Fine-tuned bi-encoder top-100 + cross-encoder, rank fusion | 0.6355 | 0.65132 |
| † Arm B + inverted softmax | 0.6470 | 0.66905 |
| † Arm B + inverted softmax + review memory | – | 0.71396 |
| † Arm C + inverted softmax + review memory | – | 0.74509 |
| † Ensemble B + C, inverted softmax + review memory | 0.7145 | 0.77127 |
| † Ensemble B + D, inverted softmax + review memory | 0.7320 | 0.78688 |
| † Ensemble B + D + E, inverted softmax + review memory | 0.7520 | 0.80179 |
| † Ensemble B + D + E + F, inverted softmax + review memory | 0.7535 | 0.80471 |
| † + review-date proximity in the memory | – | 0.83794 |
| † + review-date range overlap | – | 0.84520 |
| † + capacity penalty on train products (file 69) | – | 0.84640 |
| † Refit B and D on 20,000 products with the same scoring rule (file 76) | – | 0.84590 |
| † + 50% date and helpful-vote blend (file 77) | – | 0.86514 |
| † + 75% date and helpful-vote blend (file 78) | – | 0.86554 |
| † 100% date and helpful-vote blend (file 79) | – | 0.86383 |
| † + E refit on 20,000 products (E20), 75% blend (file 81) | – | 0.86735 |
| † Query-specific allocation, mean of 3.98 training products (file 85) | – | 0.87108 |
| † Mean of 3.50 training products (file 87) | – | 0.87571 |
| † Mean of 3.20 training products (file 88, excluded) | – | 0.87742 |
| † Mean of 2.60 training products (file 89) | – | 0.87712 |
