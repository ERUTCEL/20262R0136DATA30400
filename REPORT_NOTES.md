# Report Notes

## Selected results · 2026-12-19 KST

| Run | Method | Validation | Public Recall@10 |
|---|---|---:|---:|
| 1 | BM25 | 0.1825 | 0.1981 |
| 3 | BM25 top 50 + MS MARCO cross-encoder | 0.2895 | 0.3229 |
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
points to a weighted mixture. Its 123 configuration entries have no Amazon-named dataset.

## File 131 review · 2026-12-19 KST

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
File 131 has 1,742 lists with no training product, 161 with ten and 1,658 distinct training items
at rank one for multiple queries. Relative to 110, 14,982 lists change membership and 21,872
items are replaced. These counts concern predictions only.

## Earlier file 110 review · 2026-12-18 KST

M ran for 93 minutes on a T4 plus about four minutes for export. After an initial out-of-memory
error at chunk 0, the run used chunk 32. At epochs 2, 4, 6 and 8, validation Recall@10 before
inverted softmax measured 0.5485, 0.5860, 0.5975 and 0.5985. E20 trained on all labels.
The 18k M/E/F mixture at 0.3/0.4/0.3 reached 0.7255 with IS. Substituting E20 removes that
held-out interpretation. The M/E pair at 0.3/0.7 reached 0.7290.

Files 95, 97 and 99 fix weights and a mean of 3.20. Their scores are 0.85899, 0.86312 and 0.86393.
Files 98 and 101 isolate the 2.80 offset at γ = 1.0, a gain of 0.01571. Files 101 and 110 shift
0.20 weight from F to E20, a gain of 0.00111. The difference of 0.01380 between 90 and 110
reflects multiple changes. Repeated tuning on public scores may bias the reported result.

E+F on the 2,000 validation queries achieved 0.7080 with IS and no memory. TR00577, TR03207,
TR04729, TR11302 and TR00413 ranked 1, 1, 10, 7 and 373. These ranks exclude E20.
The earlier proxy, date and Sinkhorn analyses involving B or D are historical only.

The manifests for [94–114](full20/submissions_94_114.json) and [115–150](full20/submissions_115_150.json) record filenames, weights, realised counts, public scores and SHA-256 values.

The earlier training and submission records below are retained for disclosure.
Any earlier best, final or reproduction instruction refers to its dated experiment.
Use the root README for the current procedure.

## Historical records through file 89 †

Raw material for the 8-page report: what was tried, why, what happened, in
order. Numbers are Recall@10; "val" = 2,000 instances held out of
`train_gold.json` (`src/split.py`, seed 42), "Kaggle" = public leaderboard.
Up-to-date tables live in `RESULTS.md`.

## 1. Data facts worth stating

- Catalog: 50,000 products (title, store, features, description). Title
  always present (median 19 words); features 97% present (median 119 words);
  **description empty for 39.7%**; store usually one word.
- train_gold: 20,000 instances x 5 reviews, with item_id and category_path
  (500 leaf categories, all used). **Every train product is distinct.**
- test: 19,858 instances x 5 reviews. Review fields: text, rating,
  helpful_vote, verified_purchase, timestamp. Train and test reviews look
  alike (median ~50 words/review, mean rating 4.0, 89% verified).
- Concatenated 5 reviews: mean 390 words, median 297 -- longer than the
  256-token window of MiniLM, so naive concatenation silently drops reviews
  3-5.
- The exclusion experiment in Section 4 supports train/test product overlap.
  The proportion of test products seen in training is unknown.
- Only review `text` is used so far; rating/votes/verified/timestamp and
  category labels are unused.

## 2. Methods, in the order they were tried

### 2.1 BM25 (required baseline)
- Corpus = title + store + features + description; query = 5 reviews
  concatenated; lowercase alphanumeric tokens.
- `rank_bm25` took ~10 s/query on 50k documents (pure-Python scoring), too
  slow for ~40k queries; switched to `bm25s` (sparse-matrix scoring),
  ~75 ms/query.
- val 0.1825, Kaggle 0.1981.

### 2.2 Dense retrieval (required baseline)
- `sentence-transformers/all-MiniLM-L6-v2`, cosine similarity, catalog
  embeddings cached. Query = 5 reviews concatenated (truncated at 256 tokens).
- val 0.3440, Kaggle 0.3569. Nearly 2x BM25: reviews describe usage and
  experience ("fits my condo bathroom", "colors are true") rather than the
  catalog's spec vocabulary, so lexical overlap is weak.
- Encoding each review separately and averaging: +0.003 only.

### 2.3 Learning-to-rank cross-encoder (required)
- `cross-encoder/ms-marco-MiniLM-L-6-v2`, pointwise BCE: (reviews, gold
  product) = 1, (reviews, hard negative from the candidate list) = 0.
- On BM25 candidates: 3k instances / 1 epoch / 2 negatives (CPU) 0.2805;
  full 18k / 2 epochs / 4 negatives (GPU) 0.2895, Kaggle 0.3229.
  6x the data gave +0.009 -> not undertrained. BM25 top-50 contains the gold
  only 37.8% of the time, and plain dense retrieval (0.344) already beats
  BM25+LTR. **Candidate generation was the bottleneck.**
- Same recipe on dense candidates: 3k 0.3565; full 18k 0.3770, Kaggle
  0.3951. Here more data did help (+0.02) because the candidates contain the
  answer more often.
- CPU speed issue: uncapped pairs (~600 words) made training ~29 s/step;
  capping to 256 tokens + using all CPU threads gave 3.2x.
- Pitfall: `CrossEncoder.fit()` (this sentence-transformers version) does
  not save a checkpoint unless an evaluator with `save_best_model` is given;
  a 78-minute run was lost before adding an explicit `model.save()`.

### 2.4 Fine-tuning the bi-encoder (largest single gain)
- `biencoder_finetune.py`: MultipleNegativesRankingLoss (InfoNCE) on 18k
  (reviews, product) pairs; batch 64 -> 63 in-batch negatives + 1 hard
  negative per query mined from the base model's top-30; 3 epochs; fp16;
  max_seq_length 384; **each review clipped to its first 50 words and the 5
  joined with " | "** so all five fit (query format saved next to the model
  so inference matches training).
- val 0.3440 -> **0.5730**, Kaggle **0.5776**.
- Candidate recall (val, `analysis/cand_table.py`):

  | Retriever | R@10 | R@50 | R@100 | R@200 | R@500 |
  |---|---|---|---|---|---|
  | dense, base | 0.344 | 0.604 | 0.735 | 0.829 | 0.911 |
  | dense, fine-tuned | 0.573 | 0.809 | 0.896 | 0.943 | 0.982 |
  | BM25 | 0.183 | 0.378 | 0.480 | 0.607 | 0.732 |

  Fine-tuning improves every depth, not just the top 10. At @200, 52 golds
  are found only by the base model vs. 280 only by the fine-tuned one;
  unioning base dense or BM25 into the pool at a fixed size does not help.

### 2.5 Reranking fine-tuned dense candidates
- v2 reranker (`checkpoints/ce_v2`): same base cross-encoder, BCE, 7
  negatives, 2 epochs, 512 tokens, 50 words/review. (It was trained on
  hybrid+exclusion candidates -- see 2.6.)
- Rescue/loss analysis on val (`analysis/rerank_depth.py`): rescue = gold at
  retrieval rank 11..K ends in the final top 10; loss = gold already in the
  retrieval top 10 is pushed out.

  | Depth | Dense | Reranker only | Fused (w=1) | Rescue (CE) | Loss (CE) |
  |---|---|---|---|---|---|
  | 30 | 0.573 | 0.607 | 0.624 | 65% | 13% |
  | 100 | 0.573 | 0.589 | 0.635 | 40% | 19% |
  | 200 | 0.573 | 0.572 | 0.635 | 33% | 21% |

  The reranker rescues many golds but also drops many that retrieval already
  had, and gets worse with depth. Rank fusion
  `1/(60+rank_CE) + w/(60+rank_dense)` keeps most of both (best ~0.635).
  BCE scores are not calibrated probabilities, so ranks rather than raw
  scores are fused.

### 2.6 Failure: excluding train products (important for the discussion)
- Observation: all 20,000 train products are distinct and no val product
  occurs in train_split. Dropping train-labelled products from the
  candidates raised val from 0.347 to 0.431 (dense) and the full v2 system
  to **0.7215 on val**.
- Kaggle: v2 scored **0.3539**. Isolating with the same fine-tuned
  bi-encoder: no exclusion 0.5776 vs. exclusion **0.3184**.
- Why val was misleading: val was carved out of train, so "val products are
  never train products" holds by construction and says nothing about test.
  The public score dropped by 44.9% relative to the unfiltered ranking.
  Filtering also promotes alternative candidates, so the overlap rate cannot be read off this drop.
- A similarity-based overlap check (nearest-train-query cosine for test vs.
  val, `analysis/overlap.py`) showed identical distributions and failed to
  detect the overlap: five other reviews of the same product are not
  measurably closer than reviews of similar products at the instance level.
- Lesson: a validation split can only test assumptions it does not bake in;
  structural priors about the test set need a direct test (here, two Kaggle
  submissions differing only in that prior).

### 2.7 v4: reranking fine-tuned-dense candidates with fusion (Kaggle 0.65132)
- Pipeline: fine-tuned bi-encoder top-100 (no train-product exclusion) ->
  v2 cross-encoder scores each pool once -> weighted rank fusion with the
  dense rank. Val 0.6355 vs. dense alone 0.5730; Kaggle 0.65132 vs. 0.5776.
- Train-review memory (dense and BM25 over train reviews -> item_id) was
  added as extra pool/rank channels. Tuned on a proxy split (half of val gets
  2 reviews in memory), it got weight 0: mem_dense alone 0.217 and mem_bm25
  0.0865 Recall@10 on the proxy, far below dense (0.4625). Honest reading:
  this memory design did not help; it does not prove the real test overlap
  is useless, because the proxy gives memory only 2 reviews per product.
- Pool recall ceiling (val) is 0.8955, so the reranker/fusion still leaves
  ~26pp on the table.

### 2.8 v5: retrained listwise reranker (negative result, val 0.6265)
- Setup: same pools as v4 (fine-tuned dense top-100, no exclusion). New
  `ms-marco-MiniLM-L-6-v2` cross-encoder trained listwise (1 positive + 7 hard
  negatives from the fine-tuned dense top-50 + 2 in-batch negatives), 2 epochs
  on all 18k `train_split` queries, batch 4, max length 384 (batch 8 / length
  512 ran out of memory on a 15 GB T4: 80 pairs x 512 tokens).
- Result on val: reranker alone 0.5780 (v2: 0.5765), fused 0.6265 (v4: 0.6355).
  Not submitted. A 4,000-query / 1-epoch Colab pilot had already shown the same
  picture (fused 0.630 vs 0.632 on 500 val queries).
- Interpretation: matching the training negatives to the inference pools and
  switching to a listwise loss did not move the reranker; a 6-layer MiniLM
  cross-encoder seems to saturate around 0.58 alone. The gain over dense comes
  mostly from fusing the two rankings, so capacity (a larger reranker) or a
  better first stage is the next lever, not more tuning of this model.

### 2.9 In progress / not yet evaluated
- Train-review memory (`src/memory.py`): when test products have
  train reviews, match the query's reviews against train reviews (dense
  with the fine-tuned encoder, and BM25) and add those item_ids as a channel.
  Validated with a proxy split (`src/make_proxy.py`: half of val gets 2
  reviews in memory, queries use the other 3).
- Listwise reranker loss (softmax over 1 positive + 7 hard + 2 in-batch
  negatives, `ltr_finetune.py --loss listwise`): implemented and
  smoke-tested, not evaluated.
- Larger bi-encoder `all-mpnet-base-v2`: planned. `ms-marco-MiniLM-L-12-v2`
  rejected: same MS MARCO score as L6 (74.31 vs 74.30 NDCG@10) at half speed.

### 2.10 v7 bi-encoder recipe (`src/biencoder_v7.py`) and the final ensemble
- Custom contrastive loop: symmetric InfoNCE (scale 20), same-category batches
  (8 instances per fine category), one hard negative re-mined with the current
  model, review augmentation (shuffled order, random 50-word windows),
  review<->review loss (3 vs 2 reviews of a product), gradient cache so large
  encoders train at batch 64 on a 24 GB L4.
- Arms (val R@10 with inverted softmax): B MiniLM 0.647, D MPNet 0.715,
  E RoBERTa-large 0.709, F = E continued 0.7065.
- Inverted softmax over the test query bank (beta 20, alpha 0.5): one-to-one
  prior, B 0.6275 -> 0.647 on val, Kaggle 0.669.
- Train-review memory (lam 0.5, tau 0.48): Kaggle 0.669 -> 0.714 for arm B.
- Ensembles (val / Kaggle): B+C 0.7145 / 0.77127, B+D 0.732 / 0.78688,
  B+D+E 0.752 / 0.80179, **B+D+E+F 0.7535 / 0.80471 (final)**.
  Ensembling different backbones helps; continued checkpoints of the same
  backbone (C with D) add little.

### 2.11 Negative results after the final recipe (for the discussion)
- Cross-encoder reranker over the ensemble top-50 (`src/rerank_ce.py`,
  ms-marco-electra-base, listwise): the run failed on SageMaker; not used.
- Sparse Sinkhorn (iterated inverted softmax): val 0.752 -> 0.82, Kaggle
  0.796-0.76 (worse). Claim post-processing: written, not scored.
- BM25 fused into the ensemble: val unchanged (0.752 at best).
- Lesson: val products never have a train instance while some test
  products do, so one-to-one post-processing tuned on val does not transfer;
  model improvements (training, ensembling) moved val and Kaggle together.

### 2.12 Case study material

Section 7 uses the 18k B/D/E/F ensemble on validation without review memory. Both analysis scripts
report only identifiers and numeric results. No test labels are used. The overlap count uses the
known validation title to explain a prediction after scoring.

| Validation ID | Rank | Distinct title tokens | Shared tokens | Titles containing all shared tokens |
|---|---:|---:|---:|---:|
| TR00577 | 1 | 5 | 4 | 1 |
| TR03207 | 1 | 30 | 10 | 1 |
| TR04729 | 11 | 14 | 3 | 1 |
| TR11302 | 18 | 17 | 4 | 98 |
| TR00413 | 380 | 24 | 6 | 25 |

Run `python analysis/case_study.py` for the validation ranks and `python analysis/case_overlap.py`
for token counts. The first script uses the released v1.0 embeddings. The second counts distinct
lowercase alphanumeric tokens in titles and in the first 50 words per review. The correct title
is included when counting titles that contain all shared tokens.

## 3. Setup / reproducibility details

- The base seed for training is 42. Hardware was one NVIDIA L4 (24 GB) in SageMaker with fp16.
- The 2026-12-18 audit found that two training configurations include Amazon QA. See the audit above.
- The prediction pipeline makes no external LLM API calls. We used Codex and Claude for coding and report preparation.

## 4. Final report checks

The ACM Small report includes the pipeline figure, the required leaderboard baselines, successful and
failed validation cases, and a separate discussion of the design in the assignment illustration.
Recomputing the case ranks gave validation Recall@10 of 0.7535, with 311 confident successes, 260 near
misses and 28 far misses. The case analysis uses numeric overlap counts without review quotations.
The dated entries below document earlier stages. The selected predictions are file 88.

## File 77 (2026-12-17) — public leaderboard evidence for the final revision

| File | Encoders | Review metadata | Public Recall@10 |
|---|---|---|---:|
| 69 † | B, D, E, F | Date proximity and overlap | 0.84640 |
| 76 † | B20, D20, E, F | Same as 69 | 0.84590 |
| 77 † | B20, D20, E, F | Equal blend of the date rule and a learned date/helpful-vote score | **0.86514** |

Only MiniLM and MPNet were refit on all 20,000 labelled products. Both ran for eight epochs. The two RoBERTa encoders retained their development weights. No independent validation score is available for this refit. The original 2,000 validation products entered training.

Files 76 and 77 share the encoders, weights (0.3, 0.3, 0.2, 0.2), shortlists and capacity correction. The metadata change raised public Recall@10 by 1.924 percentage points. The net gain over file 69 was 1.874 points. This comparison does not isolate the contribution of helpful votes alone. The classifier also changes how the dates are represented and scored.

For the 50 shortlisted training products per query, mix the fixed date and threshold terms equally with 0.05 times the clipped log likelihood ratio minus 0.225. Keep the review cosine term and recompute the capacity penalty. The classifier used 18,000 positive pairs and 72,000 within-category negatives. See FULL20_LOG.md for the 3-versus-2 proxy, limitations and CSV digests. The submitted file has SHA-256 efd866976a980994d5369cc5c272f16bc9f7b48504229e30e97462c1d6d30bfb.

## File 78 and E20 comparison (2026-12-17)

The same shortlist gave public Recall@10 of 0.86514, 0.86554 and 0.86383 at 50%, 75% and 100% learned evidence. File 78 gained 1.964 percentage points over file 76 and 1.914 over file 69. The 0.040-point gap over file 77 is small. The comparison changes the entire metadata correction, including date features. It does not identify the effect of helpful votes alone.

File 78 retained the original E and F encoders. The E20 experiment replaces E alone and keeps the 75% blend. Keep its result separate from the 18k validation analysis and the file 78 public score.

E20 mean training loss fell from 2.5340 to 1.6251 over four epochs on all 20,000 products. The unordered top-ten set changed for 9,120 of 19,858 queries relative to file 78 (45.93%). This measures prediction changes only. Measuring the effect on Recall@10 requires a public score for the E20 CSV. The run had no held-out validation set.

### File 81 public result (2026-12-17, 23:19 KST)

Replacing E with E20 raised public Recall@10 from 0.86554 to 0.86735 (+0.181 percentage points). B20, D20, the original F, all four weights and the 75% date/vote blend stayed fixed. The submission archive and current final CSV match the E20 comparison digest in FULL20_LOG.md. Use the five-digit scores to compute the difference before rounding the table entries to 0.8655 and 0.8674. File 81 is the reference for testing a later replacement of F alone.

### F20 training (2026-12-18 KST)

F20 continued from E20 for four epochs on 20,000 products at a learning rate of 1e-5. Mean training loss was 1.4150, 1.2875, 1.2713 and 1.3140. The final checkpoint was saved and embedding export began at 00:56:49. The third epoch had the lowest training loss. There was no held-out split for selecting an epoch. For comparison with file 81, keep B20, D20 and E20, the 0.3/0.3/0.2/0.2 weights and the 75% date/vote blend fixed and replace the original F with F20.

### Interpretation of the three-model candidates (2026-12-18)

The 75% variant reallocates the original F weight to E20. Compared with file 81, the unordered set of ten recommendations changed for 11,201 of 19,858 queries. This measures prediction differences only. A controlled test of F20 still requires its verified export and the 0.3/0.3/0.2/0.2 weights used for file 81. The AWS startup denial gives no evidence about the cause of the stop or the amount of GPU time left.

### Gap calibration and generalization (2026-12-18)

The full calibration rescued 47 queries and lost 25. Recall rose from 0.807 to 0.853 on the 1,000 queries with a matching memory and fell from 0.661 to 0.637 on the other 1,000. A constant offset with the same average memory allocation achieved 0.7410. The reference used the same shortlist and capacity correction. Calibration excluded missing targets during fitting and counted them as misses in evaluation. Several methods were explored on the same folds. The 3-vs-2 proxy uses older encoders, while the 5-vs-5 predictions use file 81 models. Do not add these gains to the public score.

In full20/competition81.json the sensitivity keys encode vote blend and memory-score offset. Entries give correct counts [total, with memory, without memory] for reference, half blend, full calibration and fixed share, in that order. These nine perturbations reuse the same queries.

### Removing the original F (public results, 2026-12-18)

File 81 to 82 held the 75% blend fixed and reallocated F's 0.2 to E20. Recall@10 fell by 0.403 percentage points (0.86735 to 0.86332). File 82 to 83 kept those three encoders and reduced the blend to 50%, losing another 0.080 points (0.86252). Only the first comparison isolates the F-to-E20 reallocation. Neither comparison evaluates F20 or the gap variants.

### Public comparison of query-specific allocation (files 84–86)

File 85 preserved the average number of training products per query (3.9801). Its top-ten sets differed from file 81 for 10,155 queries, and public Recall@10 rose from 0.86735 to 0.87108 (+0.373 percentage points). File 84 averaged 4.4422 training products and scored 0.86514. File 86 averaged 4.9675 and scored 0.86061 despite leading on the local proxy. The comparison of 85 and 86 isolates the common offset (+1.047 percentage points). The selected CSV matches file 85 byte for byte.

### Mean number of training products in the top ten (2026-12-18)

With the four encoders and the 75% date and vote blend held fixed, only the common offset on training products changed. Mean counts of 3.98, 3.50, 3.20 and 2.60 scored 0.87108, 0.87571, 0.87742 and 0.87712 on the public leaderboard. File 88 gained 0.634 percentage points over file 85 and led file 89 by 0.030 points. It changed the top-ten sets for 11,661 of 19,858 queries relative to file 85. The selected CSV matches the archived file 88.

The 3-vs-2 proxy at a target of 3.98 gave 1,486 hits out of 2,000. The earlier 0.7390 result used the proxy’s own reference mean of 3.1125. Test file 85 used 3.9801. Comparisons on the public leaderboard guided selection and do not establish private performance.

From the repository root, reuse the cache from cache81.py and the coefficients from competition81.json. The first command runs five-fold validation on the original split. The second builds the test candidates. The tuning script verifies that files 81, 85 and 86 reproduce exactly before writing test variants.

```bash
python full20/tune85.py . full20/proxy85.json
python full20/tune85.py . full20/slots85.json --cache full20/cache81.npz --targets 3.50 3.20 3.80 2.60 2.80
```

### Independent CPU reproduction of file 88 (2026-12-18)

The scoring run rebuilt the 18k/2k split and the score cache from the course files and released embeddings. It reused the fitted coefficients in `full20/competition81.json`. With Python 3.10.5, NumPy 2.2.6, SciPy 1.15.3 and scikit-learn 1.7.2, the output matched the archived file 88 byte for byte. A separate run of stage 9 used this new cache and the archived reference file 69. The test verifies scoring from exported embeddings. It does not test GPU retraining or measure private Recall@10.
