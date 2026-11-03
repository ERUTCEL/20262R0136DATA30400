"""Shared paths, constants, and the seed fix required by the assignment."""
import os
import random

import numpy as np
import torch

SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(os.cpu_count() or 1)


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
SUB_DIR = os.path.join(ROOT, "submissions")
LLM_LOG_DIR = os.path.join(ROOT, "llm_logs")

CATALOG_PATH = os.path.join(DATA_DIR, "catalog.json")
TRAIN_GOLD_PATH = os.path.join(DATA_DIR, "train_gold.json")
TEST_QUERIES_PATH = os.path.join(DATA_DIR, "test_queries.json")
TAXONOMY_PATH = os.path.join(DATA_DIR, "category_taxonomy.txt")

N_CATALOG = 50_000
N_TEST = 19_858
TOP_K = 10

# Queries concatenate 5 reviews (avg ~380 words) and products average ~226
# words; uncapped, pairs run well past the typical 512-token cross-encoder
# limit and are prohibitively slow to train/score on CPU. Cap to keep
# per-pair cost bounded -- still long enough to cover most review/product
# text.
CROSS_ENCODER_MAX_LENGTH = 256

# Submission filename uses the student ID; the Kaggle team name is the
# User ID from User_IDs.xlsx (korea-dt-08) -- they are different.
STUDENT_ID = os.environ.get("STUDENT_ID", "2022130213")
