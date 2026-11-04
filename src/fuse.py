"""Blend the reranker rank with each retrieval channel's rank.

The cross-encoder alone throws away the retrievers' opinions; where they
disagree the retriever is often right (the reranker drops 13-21% of golds
the dense retriever already had in its top 10). Final score per candidate:

    1 / (K0 + reranker_rank) + sum_c  w_c / (K0 + rank_c)

where rank_c is the candidate's rank in channel c (term omitted if c did not
return it). Weights are tuned on a labelled dump (`--tune`), optionally
reported on other labelled dumps (`--report`), and applied to the test dump
(`--apply`) to write the submission.

Accepts dumps from rerank_fuse.py ({"candidates", "ce", "ranks"}) and the
older predict.py --scores-out format ({"candidates", "scores"}), treated as a
single "retrieval" channel.
"""
import argparse
import itertools
import json

import numpy as np

from config import TOP_K
from data_utils import load_train_gold
from predict import write_submission

K0 = 60
GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]


def load_dump(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for qid, e in raw.items():
        if "ranks" in e:
            out[qid] = e
        else:
            out[qid] = {"candidates": e["candidates"], "ce": e["scores"], "ranks": {"retrieval": e["candidates"]}}
    return out


def channels_of(dump: dict) -> list[str]:
    return sorted(next(iter(dump.values()))["ranks"])


def term_matrix(entry: dict, channels: list[str]) -> np.ndarray:
    """(n_candidates, 1 + n_channels) reciprocal-rank terms; column 0 is the reranker."""
    cands = entry["candidates"]
    order = np.argsort(-np.asarray(entry["ce"]), kind="stable")
    ce_rank = np.empty(len(cands))
    ce_rank[order] = np.arange(len(cands))
    M = np.zeros((len(cands), 1 + len(channels)))
    M[:, 0] = 1.0 / (K0 + ce_rank)
    pos = {c: i for i, c in enumerate(cands)}
    for j, ch in enumerate(channels, start=1):
        for r, cid in enumerate(entry["ranks"][ch]):
            M[pos[cid], j] = 1.0 / (K0 + r)
    return M


def recall_by_weights(dump: dict, gold: dict, channels: list[str], W: np.ndarray) -> np.ndarray:
    """Recall@10 for every weight row in W (n_combos, n_channels)."""
    full = np.hstack([np.ones((len(W), 1)), W])
    hits = np.zeros(len(W))
    for qid, g in gold.items():
        e = dump[qid]
        if g not in e["candidates"]:
            continue
        S = term_matrix(e, channels) @ full.T
        gi = e["candidates"].index(g)
        hits += (S > S[gi]).sum(0) < TOP_K
    return hits / len(gold)


def fuse(dump: dict, channels: list[str], w: np.ndarray) -> dict[str, list[str]]:
    full = np.concatenate([[1.0], w])
    out = {}
    for qid, e in dump.items():
        s = term_matrix(e, channels) @ full
        out[qid] = [e["candidates"][i] for i in np.argsort(-s, kind="stable")[:TOP_K]]
    return out


def single_channel_report(dump, gold, channels):
    for ch in channels:
        r = np.mean([g in dump[q]["ranks"][ch][:TOP_K] for q, g in gold.items()])
        print(f"  {ch} alone: Recall@10={r:.4f}")
    ce_only = recall_by_weights(dump, gold, channels, np.zeros((1, len(channels))))[0]
    print(f"  reranker alone: Recall@10={ce_only:.4f}")
    pool = np.mean([g in dump[q]["candidates"] for q, g in gold.items()])
    print(f"  pool recall (ceiling): {pool:.4f}")


def gold_of(path: str) -> dict:
    return {inst.query_id: inst.item_id for inst in load_train_gold(path)}


def parse_weights(s: str, channels: list[str]) -> np.ndarray:
    given = dict(kv.split("=") for kv in s.split(","))
    return np.array([float(given.get(ch, 0.0)) for ch in channels])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", help="labelled dump to tune weights on")
    ap.add_argument("--tune-gold")
    ap.add_argument("--weights", help="fixed weights instead of tuning, e.g. dense=1,mem_dense=2")
    ap.add_argument("--report", nargs=2, action="append", default=[], metavar=("DUMP", "GOLD"))
    ap.add_argument("--apply", help="test dump to write a submission from")
    ap.add_argument("--csv-out")
    # backwards-compatible names used by the v2/v3 notebooks
    ap.add_argument("--val-scores", dest="tune")
    ap.add_argument("--val-gold", dest="tune_gold")
    ap.add_argument("--test-scores", dest="apply")
    args = ap.parse_args()

    ref = load_dump(args.tune or args.apply)
    channels = channels_of(ref)

    if args.weights:
        w = parse_weights(args.weights, channels)
    else:
        gold = gold_of(args.tune_gold)
        print(f"tuning on {args.tune} ({len(gold)} queries), channels {channels}")
        single_channel_report(ref, gold, channels)
        W = np.array(list(itertools.product(GRID, repeat=len(channels))))
        rec = recall_by_weights(ref, gold, channels, W)
        for i in np.argsort(-rec)[:8]:
            print("  " + ", ".join(f"{c}={x}" for c, x in zip(channels, W[i])) + f"  Recall@10={rec[i]:.4f}")
        w = W[int(np.argmax(rec))]
    print("using weights: " + ", ".join(f"{c}={x}" for c, x in zip(channels, w)))

    for dump_path, gold_path in args.report:
        d, g = load_dump(dump_path), gold_of(gold_path)
        print(f"report {dump_path}:")
        single_channel_report(d, g, channels)
        print(f"  fused with these weights: Recall@10={recall_by_weights(d, g, channels, w[None])[0]:.4f}")

    if args.apply:
        write_submission(fuse(load_dump(args.apply), channels, w), args.csv_out)
        print(f"wrote fused submission -> {args.csv_out}")


if __name__ == "__main__":
    main()
