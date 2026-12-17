"""Soft competition between queries, without a hard one-to-one assignment."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from vote_check import capacity, train_vote, vote_signal
from diagnose import prepare, evidence, comparison, strata


def pressure(idx, scores, beta=40., rounds=3):
    """Log odds that another query explains the product. Exclude this row.

    For one product, different queries are alternative explanations. For
    each query, its odds are relative to all *other* products. A slack
    weight of one admits products with no matching query.
    """
    penalty = np.zeros_like(scores)
    for _ in range(rounds):
        logits = beta * scores - penalty
        prob = softmax(logits, axis=1)
        # Remove the product's incoming message when sending odds back to it.
        odds = prob / np.maximum(1.-prob, 1e-10) * np.exp(penalty)
        odds = np.minimum(odds, 1e6)
        total = np.bincount(idx.ravel(), weights=odds.ravel())
        penalty = np.log1p(np.maximum(total[idx]-odds, 0.))
    return penalty / beta


def proxy(root, include_delta=False):
    tr, rt, a, b, seen, hit, has, meta, sim = prepare(root)
    with np.load(root/'checkpoints/proxy_cands.npz') as d:
        ids = d['I'][:len(seen)]
    x = evidence(a, b)
    near, overlap = x['dates'][:, :2].T
    old = -.11 - .04*near + .05*overlap
    new = -.225 + .05*vote_signal(train_vote(tr, rt), x)
    raw = np.full_like(meta, -np.inf)
    raw[has] = meta[has]+.5*sim[has]+old
    ix = np.argpartition(-raw, 49, axis=1)[:, :50]
    jx = np.argpartition(-np.where(has, -np.inf, meta), 59, axis=1)[:, :60]
    r = np.arange(len(ids))[:, None]
    assert has[r,ix].all() and not has[r,jx].any()
    ix_all = np.hstack([ix, jx])
    assert (ids[r,ix_all]>=0).all()
    delta = np.zeros_like(raw)
    delta[has] = new-old
    raw[has] += .75*delta[has]
    result = (ids[r,ix_all], raw[r,ix], meta[r,jx], hit[r,ix_all], seen)
    return result+(delta[r,ix],) if include_delta else result


def variants(idx, raw, ns):
    cap = capacity(idx[:, :50], raw)
    base = np.hstack([cap, ns])
    yield 'reference', base
    # Evaluate a prespecified family, without optimizing on leaderboard scores.
    p = pressure(idx, base)
    yield 'soft', base - .5*p
    yield 'full', base - p
    yield 'catalog', np.hstack([cap, ns-p[:, 50:]])
    yield 'memory', np.hstack([cap-p[:, :50], ns])
    yield 'sharp', base - pressure(idx, base, beta=70.)
    # Existing capacity suppresses even an uncontested item's own high score.
    # Compare replacing part of it while retaining its median offset.
    alt = np.hstack([.5*(cap+raw), ns])
    yield 'partial', alt - pressure(idx, alt)


def relative_features(idx, raw, ns):
    # Use only within-query contrasts to limit 3:2 -> 5:5 score shift.
    cap = capacity(idx[:, :50], raw)
    base = np.hstack([cap, ns])
    train = np.zeros_like(base)
    train[:, :50] = 1.
    anchor = np.partition(-ns, 9, axis=1)[:, 9:10]
    m = np.sort(-cap, axis=1)
    n = np.sort(-ns, axis=1)
    def stack(*cols):
        return np.stack(cols, axis=-1)
    # Each pair of columns contains nested feature sets for diagnostics.
    cols = [base+anchor, train, train*(base+anchor)]
    yield 'scale', stack(*cols)
    cols.extend([train*(m[:, 9:10]-m[:, :1]), train*(n[:, 9:10]-n[:, :1]),
                 train*(m[:, 4:5]-m[:, :1]), train*(n[:, 4:5]-n[:, :1]),
                 train*(m[:, 9:10]-n[:, 9:10])])
    yield 'gap', stack(*cols)
    raw_diff = np.hstack([raw-cap, np.zeros_like(ns)])
    cols.extend([raw_diff, train*(m[:, 1:2]-m[:, :1]),
                 train*(n[:, 1:2]-n[:, :1])])
    yield 'residual', stack(*cols)


def fit(x, hit):
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    from threadpoolctl import threadpool_limits
    use = hit.any(1)
    feats = x[use]
    y = hit[use]
    scale = np.maximum(feats.std((0,1)), 1e-5)
    feats = feats / scale
    def loss(w):
        z = feats @ w
        value = (logsumexp(z,axis=1)-z[y]).sum() + 1.5*(w@w)
        grad = np.einsum('ij,ijk->k', softmax(z,axis=1)-y, feats)+3*w
        return value, grad
    with threadpool_limits(limits=1):
        res = minimize(loss, np.zeros(len(scale)), jac=True, method='L-BFGS-B')
    if not res.success:
        raise ValueError(res.message)
    return res.x / scale


def fitted_variants(idx, raw, ns, hit, folds):
    for name, x in relative_features(idx, raw, ns):
        scores = np.empty_like(x[:,:,0])
        for k in range(5):
            test = folds==k
            scores[test] = x[test] @ fit(x[~test],hit[~test])
        yield name, scores
        base = np.hstack([capacity(idx[:,:50],raw), ns])
        # Blend logits after aligning the slope on non-memory items.
        scale = np.ptp(scores[:,50:],axis=1) / np.ptp(ns,axis=1)
        yield name+'_blend', .5*base+.5*scores/scale[:,None]
        if name=='gap':
            target = np.mean(np.argsort(-scores, axis=1)[:,:10]<50)
            yield 'matched_offset', match_share(base, target)
            share = np.mean(np.argsort(-base, axis=1)[:,:10]<50)
            yield 'gap_fixed_share', match_share(scores/scale[:,None], share)


def match_share(s, target):
    # Minimum shift to give memory products the same average slot count.
    # The kth memory item beats the (11-k)th non-memory item at this offset.
    cut = np.sort(s[:,50:],axis=1)[:,-10:] - np.sort(s[:,:50],axis=1)[:,-1:-11:-1]
    out = s.copy()
    out[:,:50] += np.quantile(cut, target)
    return out


def sensitivity(idx,raw,ns,hit,seen,delta):
    """Keep the original five fold fits. Perturb only the input at prediction time."""
    def design(s):
        return next(x for name,x in relative_features(idx,s,ns) if name=='gap')
    x = design(raw)
    folds = strata(seen)
    w = np.stack([fit(x[folds!=k],hit[folds!=k]) for k in range(5)])[folds]
    r = np.arange(len(hit))[:,None]
    def report(scores):
        ix = np.argsort(-scores,axis=1)[:,:10]
        ok = hit[r,ix].any(1)
        return [int(ok.sum()),int(ok[seen].sum()),int(ok[~seen].sum())]
    result = {}
    for v in (.50,.75,1.):
        s = raw+(v-.75)*delta
        base = np.hstack([capacity(idx[:,:50],s), ns])
        z = np.einsum('ijk,ik->ij',design(s),w)/w[:,0:1]
        for shift in (-.025,0.,.025):
            a = base.copy()
            a[:,:50] += shift
            g = z.copy()
            # Transfer the shift through the linear gap formula.
            g[:,:50] += shift*((w[:,0]+w[:,2]-w[:,7])/w[:,0])[:,None]
            target = np.mean(np.argsort(-a,axis=1)[:,:10]<50)
            scores = [a,.5*(a+g),g,match_share(g,target)]
            result[f'{v:.2f}/{shift:+.3f}'] = [report(b) for b in scores]
    return result


def evaluate(root):
    idx, raw, ns, hit, seen, delta = proxy(root, include_delta=True)
    folds = strata(seen)
    r = np.arange(len(idx))[:, None]
    out = {}
    from itertools import chain
    for name, s in chain(variants(idx, raw, ns), fitted_variants(idx,raw,ns,hit,folds)):
        top = np.argsort(-s, axis=1)[:, :10]
        ok = hit[r,top].any(1)
        if name == 'reference':
            ref = ok
        out[name] = dict(hits=int(ok.sum()), recall=ok.mean(), seen=ok[seen].mean(),
                         unseen=ok[~seen].mean(), slots=(top<50).mean()*10,
                         folds=[int((ok.astype(int)-ref)[folds==k].sum()) for k in range(5)],
                         **comparison(ref,ok))
        print(name, out[name], flush=True)
    gap = dict(relative_features(idx, raw, ns))['gap']
    out['gap_coefficients'] = fit(gap,hit).tolist()
    out['sensitivity'] = sensitivity(idx,raw,ns,hit,seen,delta)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    result = evaluate(args.root)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf8')
