"""Compare gap calibration to the exact #81 CSV without overwriting any submission."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import numpy as np
from cache81 import inputs, REF, WEIGHTS
from competition81 import relative_features, match_share
from make_full20_submission import HEADER, save_result, sha
from vote_check import capacity


def digest(ids, top):
    fp = io.StringIO(newline='')
    writer = csv.writer(fp)
    writer.writerow(HEADER)
    for q, row in zip(ids['test'], top, strict=True):
        writer.writerow([q, *[ids['catalog'][i] for i in row]])
    return hashlib.sha256(fp.getvalue().encode('utf8')).hexdigest()


def run(root, cache, output, fitfile):
    ids, hashes, _, digests = inputs(root)
    with np.load(cache, allow_pickle=False) as d:
        assert d['inputs'].tolist() == list(hashes.values())
        assert d['archives'].tolist() == list(digests.values())
        mi, raw, ni, ns, col = [d[k] for k in ('mi','raw','ni','ns','col')]
    idx = np.hstack([col[mi], ni])
    base = np.hstack([capacity(mi, raw), ns])
    def top(scores):
        if not np.isfinite(scores).all():
            raise ValueError('Invalid ranking')
        return np.take_along_axis(idx, np.argsort(-scores, axis=1)[:,:10], axis=1)
    ref = top(base)
    value = digest(ids, ref)
    print('Reproduced file 81:', value, flush=True)
    if value != REF:
        raise ValueError('Baseline mismatch')
    w = np.array(json.loads(fitfile.read_text(encoding='utf8'))['gap_coefficients'])
    if w[0]<=0 or w[0]+w[2]<=0:
        raise ValueError('Nonmonotone calibration')
    gap = next(x for name, x in relative_features(idx,raw,ns) if name=='gap') @ w / w[0]
    # Match the common per-row offset for straightforward interpolation.
    gap += (base[:,50]-gap[:,50])[:,None]
    ref_n = np.isin(ref,col).sum(1)
    metadata = dict(reference=REF, coefficients_sha256=sha(fitfile), variants={})
    for name, scores in [('gap50', .5*(base+gap)), ('gap100', gap),
                         ('gap_fixed', match_share(gap, ref_n.mean()/10))]:
        result = top(scores)
        dest = output / ('preview_81_'+name)
        if dest.exists() and sha(dest/'submisson.csv') != digest(ids,result):
            raise ValueError('Use a new output directory')
        save_result(dest,result,ids,WEIGHTS,digests,hashes,False,name)
        assert digest(ids,result)==sha(dest/'submisson.csv')==sha(dest/'2022130213_final.csv')
        n = np.isin(result,col).sum(1)
        changed = np.any(np.sort(result,axis=1)!=np.sort(ref,axis=1),axis=1)
        assert np.array_equal(changed, n!=ref_n)
        stats = dict(sha256=digest(ids,result), changed=int(changed.sum()),
                     more=int((n>ref_n).sum()), fewer=int((n<ref_n).sum()),
                     mean_memory_slots=float(n.mean()), slots_replaced=int(abs(n-ref_n).sum()))
        metadata['variants'][name] = stats
        print(name, stats, flush=True)
    return metadata


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for key in ['root','cache','output','fitfile','summary']:
        ap.add_argument(key,type=Path)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stats = run(args.root,args.cache,args.output,args.fitfile)
    args.summary.write_text(json.dumps(stats,indent=2),encoding='utf8')
