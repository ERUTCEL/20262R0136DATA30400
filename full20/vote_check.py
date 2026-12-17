"""Recheck date/vote reranking under a 50-item memory shortlist and sparse capacity correction."""
from pathlib import Path
import json
from diagnose import (np, SEED, HistGradientBoostingClassifier, prepare,
                      evidence, contrastive_pairs, comparison, strata)


def train_vote(tr, rt):
    a, b, y = contrastive_pairs(tr, rt)
    clf = HistGradientBoostingClassifier(max_iter=110, max_leaf_nodes=15, learning_rate=.075,
        min_samples_leaf=100, l2_regularization=3, early_stopping=False, random_state=SEED)
    x = evidence(a, b)
    return clf.fit(np.hstack([x["dates"], x["vote"]]), y)


def vote_signal(clf, x):
    llr = clf.decision_function(np.hstack([x["dates"], x["vote"]])) + np.log(4.)
    return np.clip(llr, -7, 7)


def capacity(mi, ms):
    flat = mi.ravel()
    logits = 20 * ms.ravel()
    mx = np.full(flat.max()+1, -np.inf)
    np.maximum.at(mx, flat, logits)
    sums = np.bincount(flat, weights=np.exp(logits - mx[flat]))
    penalty = mx[mi] + np.log(sums[mi])
    return ms - .025 * (penalty - np.median(penalty))


def adjust_test(data, ids, train_ids, mi, ms):
    """Half blend on a fixed shortlist. Fit only on the original training split."""
    from diagnose import fields, read
    gold = {x["item_id"]: fields(x["reviews"]) for x in read(data/"train_gold.json")}
    test = {x["query_id"]: fields(x["reviews"]) for x in read(data/"test_queries.json")}
    tr = read(data/"train_split.json")
    rt = np.array([gold[i] for i in train_ids])
    tq = np.array([test[q] for q in ids["test"]])
    del gold, test
    assert [r["item_id"] for r in tr] == train_ids[:len(tr)]
    clf = train_vote(tr, rt[:len(tr)])
    adjusted = ms.copy()
    for i in range(0, len(mi), 512):
        sl = slice(i, i+512)
        x = evidence(np.repeat(tq[sl], mi.shape[1], axis=0), rt[mi[sl].ravel()])
        near, overlap = x["dates"][:, :2].T
        old = -.11 - .04*near + .05*overlap
        new = -.225 + .05*vote_signal(clf, x)
        adjusted[sl] += .5*(new-old).reshape(mi[sl].shape)
    return adjusted


def evaluate(root):
    tr, rt, a, b, seen, hit, has, meta, sim = prepare(root)
    d = np.load(root/"checkpoints/proxy_cands.npz", allow_pickle=False)
    ids = d["I"][:len(seen)]
    clf = train_vote(tr, rt)
    r, c = np.where(has)
    x = evidence(a, b)
    near, overlap = x["dates"][:, :2].T
    old = -.11 - .04*near + .05*overlap
    new = -.225 + .05*vote_signal(clf, x)
    s = np.full_like(meta, -np.inf)
    s[r,c] = meta[r,c]+.5*sim[r,c]+old
    diff = np.zeros_like(meta)
    diff[r,c] = new - old
    t = np.arange(len(s))[:, None]
    ix = np.argpartition(-s, 49, axis=1)[:, :50]
    assert np.all(has[t,ix])
    jx = np.argpartition(-np.where(has, -np.inf, meta), 9, axis=1)[:, :10]
    assert np.isfinite(meta[t,jx]).all() and not has[t,jx].any()
    valid = np.hstack([hit[t,ix], hit[t,jx]])
    folds = strata(seen)
    results = {}
    for w in (0., .5, 1.):
        adj = capacity(ids[t,ix], s[t,ix] + w*diff[t,ix])
        all_scores = np.hstack([adj, meta[t,jx]])
        top = np.argsort(-all_scores, axis=1)[:,:10]
        wins = valid[t,top].any(1)
        if w == 0:
            ref = wins
        results[str(w)] = dict(r10=wins.mean(), seen=wins[seen].mean(), unseen=wins[~seen].mean(),
            matched=int(wins.sum()), folds=[int(wins[folds==i].sum()) for i in range(5)],
            change=comparison(ref,wins), train_slots=float((top<50).mean()))
    return dict(n=len(seen), shortlist_hits=int(valid.any(1).sum()), variants=results)


if __name__ == "__main__":
    result = evaluate(Path(__file__).resolve().parent.parent)
    print(result)
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
