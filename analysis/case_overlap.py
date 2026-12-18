"""Reproduce Section 7 title-overlap counts without printing review or title text.

Run from the repository root with python analysis/case_overlap.py.
This diagnostic needs the validation labels. It is never used for prediction.
"""
from pathlib import Path
import json
import re

DATA = Path(__file__).resolve().parents[1] / "data"
CASES = ("TR00577", "TR03207", "TR04729", "TR11302", "TR00413")


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def main():
    catalog = json.loads((DATA / "catalog.json").read_text(encoding="utf-8"))
    val = json.loads((DATA / "val_split.json").read_text(encoding="utf-8"))
    titles = {row["item_id"]: tokens(row["title"] or "") for row in catalog}
    queries = {row["query_id"]: row for row in val}
    print("query_id,title_tokens,shared_tokens,matching_titles")
    for qid in CASES:
        row = queries[qid]
        query = set()
        for review in row["reviews"]:
            text = review["text"] if isinstance(review, dict) else review
            query.update(tokens(" ".join(text.split()[:50])))
        title = titles[row["item_id"]]
        shared = query & title
        matches = sum(shared <= other for other in titles.values())
        print(qid, len(title), len(shared), matches, sep=",")


if __name__ == "__main__":
    main()
