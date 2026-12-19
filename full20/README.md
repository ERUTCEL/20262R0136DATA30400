# File 131 · current result 0.87350

Use the [current README](../README.md) for reproduction and checkpoint eligibility.
The material below is historical. B, C, D, B20, D20, their candidate lists and their
fitted proxy coefficients are excluded from file 131. Do not run the old commands for submission.

# Full-data experiments 76–79

These four submissions use the same four encoders. MiniLM and MPNet were refit on all 20,000 products.
The two RoBERTa models retain their original weights. File 76 scored 0.84590 on the public leaderboard.
File 77 changed the metadata correction and scored 0.86514, a gain of 1.924 percentage points.
The refit includes the original validation products, so there is no held-out score for these runs.

## Build files 76 and 77

Use Python 3.10+ with the repository requirements. Run the commands in the repository root.
Use the course data and the original seed-42 split in `data/`, including train_gold.json, train_split.json,
val_split.json, test_queries.json and catalog.json. Obtain `checkpoints/emb10_E` and `checkpoints/emb11_F`
from release v1.0. The B20 and D20 exports are attached to release v1.1 (`full20_B20.zip`, `full20_D20.zip`,
checked by `SHA256SUMS_full20.txt`); they can also be regenerated with the training run below.

Use a clean full20 directory with only the two indicated ZIPs for this comparison. The scorer automatically
includes other verified exports when present and divides each family's weight among its available models.

```bash
python full20/make_full20_submission.py --verify-only --add /path/to/full20_B20.zip /path/to/full20_D20.zip
python full20/make_full20_submission.py --with-votes
```

Both CSVs have 19,858 queries and ten distinct catalogue IDs per query. Each output directory under
`full20/submissions/` contains `2022130213_final.csv`, its alias `submisson.csv`, and `build.json`.

| Directory | File | SHA-256 of the scored CSV |
|---|---|---|
| preview_B20_D20 | 76 | `fefbc8766810559f5506110ac009f24c6d5b42775c7f2cf71dd20e1614a960f7` |
| preview_B20_D20_votes50 | 77 | `efd866976a980994d5369cc5c272f16bc9f7b48504229e30e97462c1d6d30bfb` |

File 77 keeps the original shortlist of 50 training products and 10 others. For training products it
averages the original date and threshold adjustment with a learned adjustment using timestamps and
log-transformed helpful-vote counts. The classifier uses 18,000 positive and 72,000 within-category
negative review pairs. The cosine term stays fixed. The scorer then recomputes the product capacity penalty.
The JSON diagnostics describe development experiments on split reviews. They are separate from Kaggle scores.

## Training provenance

`python full20/pack.py .` generates the original course notebook and source files locally without launching
training. The notebook targets the designated SageMaker instance with the course data already in place.
Running its code cell launches a GPU queue with a 24-hour limit, a fixed course deadline and automatic
instance shutdown on exit. B20 and D20 are the first two exports. Keep the corresponding ZIPs from
`full20_v16/` for local scoring. Mixed precision can change results between training runs. The hashes above
identify the original predictions. The repository excludes the course data, exports and generated CSVs.

## File 78 and the controlled E20 comparison

With only B20 and D20 in the export pool and the original E and F in checkpoints,
`python full20/make_full20_submission.py --votes75` adds the 75% blend from file 78
(public Recall@10 0.86554). Its SHA-256 is
`d5e5c229a86df907dc0ad936891487e5a3bb0decf9b95f0341c9c29caa5e54f9`.
File 79 used 100% and scored 0.86383.

After E20 finishes, run
`python full20/make_full20_submission.py --compare-e20 --add /path/to/full20_E20.zip`.
This fixes weights at B20 0.3, D20 0.3, E20 0.2 and original F 0.2. Only the E checkpoint
changes relative to file 78. The 75% variant is in
`full20/submissions/preview_B20_D20_E20_legacyF_votes75/`. Check build.json for its input
and output hashes. It is a separate experiment with no inherited leaderboard score.
