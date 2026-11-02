"""Loading and normalizing catalog / train / test files.

The exact field names were not visible before the data was downloaded, so
every loader is defensive: it accepts a couple of plausible key spellings
and fails loudly (listing the keys it actually saw) rather than silently
mis-reading a field. Once data/catalog.json etc. exist, run this file
directly (`python src/data_utils.py`) to sanity-check the schema; adjust
the *_KEYS tuples below if your real files use different field names.
"""
import json
import os
from dataclasses import dataclass, field
from typing import Optional

from config import CATALOG_PATH, TAXONOMY_PATH, TEST_QUERIES_PATH, TRAIN_GOLD_PATH

REVIEW_KEYS = ("reviews", "review", "review_texts")
ITEM_ID_KEYS = ("item_id", "product_id", "asin")
QUERY_ID_KEYS = ("query_id", "id")
CATEGORY_KEYS = ("category_path", "category")


def _first_present(d: dict, keys: tuple[str, ...], required: bool = True):
    for k in keys:
        if k in d:
            return d[k]
    if required:
        raise KeyError(f"None of {keys} found in record with keys {list(d.keys())}")
    return None


@dataclass
class Product:
    item_id: str
    title: str = ""
    store: str = ""
    features: str = ""
    description: str = ""

    def to_text(self) -> str:
        """Flatten metadata into one string for BM25 / dense-encoder input."""
        parts = [self.title, self.store, self.features, self.description]
        return " ".join(p for p in parts if p)


@dataclass
class ReviewInstance:
    query_id: str
    reviews: list[str]
    item_id: Optional[str] = None
    category_path: Optional[str] = None

    def to_text(self, words_per_review: Optional[int] = None) -> str:
        """Concatenate reviews; with words_per_review, clip each review so all
        five fit inside a model's token limit instead of only the first one or two."""
        if not words_per_review:
            return " ".join(self.reviews)
        return " | ".join(" ".join(r.split()[:words_per_review]) for r in self.reviews)


def _coerce_reviews(raw) -> list[str]:
    if isinstance(raw, list):
        out = []
        for r in raw:
            if isinstance(r, dict):
                out.append(str(r.get("text", "")))
            else:
                out.append(str(r))
        return out
    if isinstance(raw, dict):
        return [str(v) for v in raw.values()]
    raise TypeError(f"Unexpected reviews field type: {type(raw)}")


def _coerce_feature_text(raw) -> str:
    if raw is None:
        return ""
    if isinstance(raw, list):
        return " ".join(str(x) for x in raw)
    return str(raw)


def load_catalog(path: str = CATALOG_PATH) -> dict[str, Product]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    items = raw["items"] if isinstance(raw, dict) and "items" in raw else raw
    catalog = {}
    for rec in items:
        item_id = str(_first_present(rec, ITEM_ID_KEYS))
        catalog[item_id] = Product(
            item_id=item_id,
            title=_coerce_feature_text(rec.get("title")),
            store=_coerce_feature_text(rec.get("store")),
            features=_coerce_feature_text(rec.get("features")),
            description=_coerce_feature_text(rec.get("description")),
        )
    return catalog


def _load_instances(path: str, require_label: bool) -> list[ReviewInstance]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    items = raw["instances"] if isinstance(raw, dict) and "instances" in raw else raw
    out = []
    for rec in items:
        qid = str(_first_present(rec, QUERY_ID_KEYS))
        reviews = _coerce_reviews(_first_present(rec, REVIEW_KEYS))
        item_id = _first_present(rec, ITEM_ID_KEYS, required=require_label)
        category = _first_present(rec, CATEGORY_KEYS, required=False)
        out.append(
            ReviewInstance(
                query_id=qid,
                reviews=reviews,
                item_id=str(item_id) if item_id is not None else None,
                category_path=category,
            )
        )
    return out


def load_train_gold(path: str = TRAIN_GOLD_PATH) -> list[ReviewInstance]:
    return _load_instances(path, require_label=True)


def load_test_queries(path: str = TEST_QUERIES_PATH) -> list[ReviewInstance]:
    return _load_instances(path, require_label=False)


def load_taxonomy(path: str = TAXONOMY_PATH) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


if __name__ == "__main__":
    for p in (CATALOG_PATH, TRAIN_GOLD_PATH, TEST_QUERIES_PATH, TAXONOMY_PATH):
        if not os.path.exists(p):
            print(f"[missing] {p}")
    if os.path.exists(CATALOG_PATH):
        catalog = load_catalog()
        print(f"catalog: {len(catalog)} products")
        print(next(iter(catalog.values())))
    if os.path.exists(TRAIN_GOLD_PATH):
        train = load_train_gold()
        print(f"train_gold: {len(train)} instances")
        print(train[0])
