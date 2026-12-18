"""Controlled change to the mean number of memory items in file 85.

Run the proxy and the test build separately. No downloads or submissions.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from build_gap81 import digest
from cache81 import inputs, WEIGHTS, REF
from competition81 import proxy, fit, relative_features, match_share, strata
from make_full20_submission import save_result, sha
from vote_check import capacity

REF85 = "81065921a5017ce27d808ee8686e42496faf5d6faaee4e14b1f6a103334a40c2"
REF86 = "13c86e5b23481a64aab8254461c69dcbf86627fa0a4913ebd830ecbb957da269"
GRID = (2.60, 2.80, 3.00, 3.20, 3.40, 3.50, 3.60, 3.70, 3.80, 3.90,
        4.00, 4.10, 4.20, 4.40, 4.60, 4.80)


def design(idx, raw, ns):
    return next(x for key, x in relative_features(idx,raw,ns) if key == 'gap')


def rank(s):
    if not np.isfinite(s).all():
        raise ValueError('Invalid scores')
    return np.argsort(-s,axis=1)[:,:10]


def counts(ix):
    return (ix < 50).sum(axis=1)


def grid(gap, ref_ix):
    start = counts(ref_ix)
    prev = np.zeros_like(start)
    for k in GRID:
        s = match_share(gap,k/10.)
        top = rank(s)
        n = counts(top)
        if (n < prev).any() or abs(n.sum()-k*len(n)) > 1.01:
            raise ValueError(f'Invalid slot count at {k}')
        prev = n
        diff = n-start
        changed = np.any(np.sort(top,axis=1)!=np.sort(ref_ix,axis=1),axis=1)
        if not np.array_equal(changed,diff!=0):
            raise ValueError('Unexpected within-group change')
        yield k,top,dict(mean=float(n.mean()), changed=int(changed.sum()),
                         swapped=int(abs(diff).sum()), zero=int((n==0).sum()),
                         ten=int((n==10).sum()))


def evaluate(root):
    idx,raw,ns,hit,seen = proxy(root)
    x = design(idx,raw,ns)
    folds = strata(seen)
    gap = np.empty_like(x[:,:,0])
    for k in range(5):
        test = folds==k
        w = fit(x[~test],hit[~test])
        gap[test] = (x[test] @ w) / w[0]
    r = np.arange(len(hit))[:,None]
    def hits(ix):
        return hit[r,ix].any(axis=1)
    out = {}
    ref_ix = rank(match_share(gap,.398))
    ref_hit = hits(ref_ix)
    out['3.98'] = dict(mean=float(counts(ref_ix).mean()),changed=0,swapped=0,
                       correct=int(ref_hit.sum()),with_reviews=int(ref_hit[seen].sum()),
                       without_reviews=int(ref_hit[~seen].sum()),
                       folds=[int(ref_hit[folds==i].sum()) for i in range(5)])
    for k,ix,stats in grid(gap,ref_ix):
        ok = hits(ix)
        stats.update(correct=int(ok.sum()), with_reviews=int(ok[seen].sum()),
                     without_reviews=int(ok[~seen].sum()),
                     rescued=int((ok&~ref_hit).sum()),lost=int((ref_hit&~ok).sum()),
                     folds=[int(ok[folds==i].sum()) for i in range(5)])
        out[f'{k:.2f}'] = stats
        print(k,stats['correct'],stats['with_reviews'],stats['without_reviews'],stats['folds'])
    return out


def build(root,cache,output,fitfile,targets):
    ids,hashes,_,digests = inputs(root)
    with np.load(cache,allow_pickle=False) as d:
        if (list(hashes.values()) != d['inputs'].tolist() or
            list(digests.values()) != d['archives'].tolist()):
            raise ValueError('Cache mismatch')
        mi,raw,ni,ns,col = (d[k] for k in ('mi','raw','ni','ns','col'))
    idx = np.hstack([col[mi],ni])
    base = np.hstack([capacity(mi,raw),ns])
    w = np.array(json.loads(fitfile.read_text(encoding='utf8'))['gap_coefficients'])
    gap = design(idx,raw,ns) @ w / w[0]
    gap += (base[:,50]-gap[:,50])[:,None]
    rows = np.arange(len(mi))[:,None]
    original = rank(base)
    fixed = rank(match_share(gap,counts(original).mean()/10))
    for ix,expected in ((original,REF),(fixed,REF85),(rank(gap),REF86)):
        if digest(ids,idx[rows,ix]) != expected:
            raise ValueError('Reference CSV mismatch')
    print('Reproduced 81, 85, 86. Mean for 85:',counts(fixed).mean(),flush=True)
    result = dict(reference=REF85, mean=float(counts(fixed).mean()), grid={})
    if not set(targets).issubset(GRID):
        raise ValueError('Target outside the configured grid')
    for k,ix,stats in grid(gap,fixed):
        result['grid'][f'{k:.2f}'] = stats
        if k in targets:
            name = f'preview_85_slots{round(100*k):03d}'
            dest = output/name
            top = idx[rows,ix]
            h = digest(ids,top)
            if h in (REF,REF85,REF86):
                raise ValueError('Duplicate reference')
            output.mkdir(exist_ok=True,parents=True)
            save_result(dest,top,ids,WEIGHTS,digests,hashes,False,name)
            if not all(sha(dest/f)==h for f in ('submisson.csv','2022130213_final.csv')):
                raise ValueError('Unexpected CSV hash')
            stats.update(folder=name,sha256=h)
        print(k, stats,flush=True)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('summary',type=Path)
    ap.add_argument('--cache',type=Path)
    ap.add_argument('--fitfile',type=Path,default=Path(__file__).with_name('competition81.json'))
    ap.add_argument('--output',type=Path,default=Path(__file__).with_name('submissions'))
    ap.add_argument('--targets',type=float,nargs='+',default=[])
    a = ap.parse_args()
    if a.cache is None and a.targets:
        ap.error('--targets requires --cache')
    result = evaluate(a.root) if a.cache is None else build(a.root,a.cache,a.output,a.fitfile,a.targets)
    a.summary.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
