"""Random baseline -- sanity-checks the Kaggle submission format end to end."""
import argparse
import random

from config import CKPT_DIR, STUDENT_ID, SUB_DIR, TOP_K, set_seed
from data_utils import load_catalog, load_test_queries
from predict import write_submission


def main():
    set_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--csv-out", default=None)
    ap.add_argument("--format", choices=["wide", "long"], default="wide")
    args = ap.parse_args()

    catalog = load_catalog()
    item_ids = list(catalog.keys())
    instances = load_test_queries(args.queries)

    rng = random.Random(42)
    predictions = {inst.query_id: rng.sample(item_ids, TOP_K) for inst in instances}

    csv_out = args.csv_out or f"{SUB_DIR}/{STUDENT_ID}_final.csv"
    write_submission(predictions, csv_out, fmt=args.format)
    print(f"wrote random-baseline submission -> {csv_out}")


if __name__ == "__main__":
    main()
