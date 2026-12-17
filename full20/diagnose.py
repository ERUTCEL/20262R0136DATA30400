"""Offline, aggregate-only design experiment. Reads existing splits and embedding caches.
No network, test-label access, exports of reviews, or competition prediction writer.
"""
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "3"

import argparse
import json
import random
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import binomtest

SEED = 42
DAY = 86400000
def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def fields(reviews):
    return [[r["timestamp"] / DAY, np.log1p(r["helpful_vote"]),
             float(r["verified_purchase"]), r["rating"], np.log1p(len(r["text"].split()))]
            for r in reviews]

def prepare(root):
    # Recreate the exact 3|2 split in src/export_embeddings.py. Check every row key.
    raw = {r["query_id"]: r for r in read(root/"data/train_gold.json")}
    val = read(root/"data/val_split.json")
    tr = read(root/"data/train_split.json")
    assert len(tr)==18000 and len(val)==2000
    assert len(set(x["item_id"] for x in tr + val)) == len(raw) == 20000
    for x in tr + val:
        r = raw[x["query_id"]]
        assert x["item_id"]==r["item_id"] and [a["text"] for a in r["reviews"]]==x["reviews"]
    rv = np.array([fields(raw[x["query_id"]]["reviews"]) for x in val])
    rt = np.array([fields(raw[x["query_id"]]["reviews"]) for x in tr])
    rng = random.Random(SEED)
    perms = []
    for _ in val:
        p = list(range(5))
        rng.shuffle(p)
        perms.append(p)
    rv = rv[np.arange(len(rv))[:,None],np.array(perms)]
    t2 = rt[np.arange(len(tr))[:,None], [rng.sample(range(5),2) for _ in tr]]
    d = np.load(root/"checkpoints/proxy_cands.npz", allow_pickle=False)
    n = int(d["nv"])
    seen, ids, gold = d["seen"], d["item_ids"], d["gold"]
    assert n==len(val) and seen.sum()==1000
    assert ids[gold].tolist()==[x["item_id"] for x in val]
    assert ids[d["mem_items"]].tolist()==[x["item_id"] for x in tr]+ids[gold[seen]].tolist()
    for name in ("emb7_B","emb9_D","emb10_E","emb11_F"):
        p=root/"checkpoints"/name
        assert read(p/"val_q3_ids.json")==[x["query_id"] for x in val]
        assert read(p/"val_m2_ids.json")==ids[gold].tolist()
        assert read(p/"train_m2_ids.json")==[x["item_id"] for x in tr]
        assert read(p/"catalog_ids.json")==ids.tolist()
    mem = np.concatenate([t2,rv[seen,3:]])
    I, meta, sim = (d[k][:n].copy() for k in ["I","META","MEM"])
    idx = np.full(len(ids)+1,-1)
    idx[d["mem_items"]] = np.arange(len(mem))
    has = idx[I]>=0
    assert (np.isfinite(sim)==has).all() and np.isneginf(meta[I<0]).all()
    hit = I==gold[:,None]
    assert (hit.sum(1)<=1).all()
    r,c = np.where(has)
    a,b = rv[r,:3],mem[idx[I[r,c]]]
    return tr, rt, a, b, seen, hit, has, meta.astype(float), sim.astype(float)

def contrastive_pairs(tr, rt):
    # Each positive is paired with four distinct negatives from that same leaf.
    cats = {}
    for j,x in enumerate(tr):
        cats.setdefault(x["category_path"],[]).append(j)
    rng = np.random.default_rng(SEED)
    other = np.empty((len(tr),4),int)
    for members in cats.values():
        assert len(members)>4
        v = rng.permutation(members)
        other[v] = np.stack([np.roll(v,i) for i in range(1,5)],axis=1)
    ids = np.arange(len(tr))
    shuf = np.argsort(rng.random((len(tr),5)),axis=1)
    rs = rt[ids[:,None],shuf]
    return np.repeat(rs[:,:3],5,axis=0),rs[np.column_stack([ids,other]).ravel(),3:],np.tile([1,0,0,0,0],len(tr))

def evidence(a,b):
    """Symmetric evidence about two sets. No product IDs, model scores or text tokens."""
    f = {}
    x,y = a[:,:,0],b[:,:,0]
    gap = np.abs(x[:,:,None]-y[:,None,:])
    near = np.log1p(gap.min((1,2)))
    lo = np.maximum(x.min(1),y.min(1))
    hi = np.minimum(x.max(1),y.max(1))
    dx,dy = np.ptp(x,1),np.ptp(y,1)
    overlap = np.clip((hi-lo)/np.maximum(np.minimum(dx,dy),1),-1,1)
    span = np.maximum(x.max(1),y.max(1))-np.minimum(x.min(1),y.min(1))
    f["dates"] = np.stack([near,overlap,np.log1p(abs(x.mean(1)-y.mean(1))),
        np.log1p(abs(np.median(x,1)-np.median(y,1))),np.log1p(span),
        np.log1p(np.minimum(dx,dy)),np.log1p(np.maximum(dx,dy)),
        (hi-lo)/(1+span),np.log1p(abs(x.min(1)-y.min(1))),
        np.log1p(abs(x.max(1)-y.max(1))),near-np.log1p(span),
        np.log1p(gap.min(1)).mean(1)+np.log1p(gap.min(2)).mean(1),
        np.log1p(span)-.5*(np.log1p(dx)+np.log1p(dy))],axis=1)
    for i,name in enumerate(["vote","verified","rating","length"],1):
        x,y=a[:,:,i],b[:,:,i]
        cols = []
        for op in ([np.mean] if i==2 else [np.mean,np.min,np.max,np.std]):
            u,v=op(x,axis=1),op(y,axis=1)
            cols.extend([abs(u-v), np.minimum(u,v), np.maximum(u,v)])
        if i!=2:
            g=abs(x[:,:,None]-y[:,None,:])
            cols.extend([g.min((1,2)),g.mean((1,2)),g.min(1).mean(1)+g.min(2).mean(1)])
        f[name]=np.stack(cols,axis=1)
    return {k:v.astype(np.float32) for k,v in f.items()}


def split(seen):
    rng = np.random.default_rng(SEED)
    dev = np.zeros(len(seen),bool)
    for group in (seen,~seen):
        dev[rng.permutation(np.flatnonzero(group))[:500]] = True
    return dev

def strata(seen):
    # For sensitivity analysis only. Each query contributes once per partition.
    rng=np.random.default_rng(SEED+1)
    folds=np.empty(len(seen),int)
    for group in (seen,~seen):
        ix=rng.permutation(np.flatnonzero(group))
        folds[ix]=np.arange(len(ix))%5
    return folds

def ranks(s,hit):
    gold = np.where(hit,s,-np.inf).max(1)
    return np.where(hit.any(1),(s>gold[:,None]).sum(1)+1,99999)

def stats(rank,mask,seen):
    return {name:round(float((rank[ix]<=10).mean()),5) for name,ix in
            [('all',mask),('seen',mask & seen),('unseen',mask & ~seen)]}

def comparison(old,new):
    # Multinomial bootstrap of the paired query differences {-1,0,1}.
    w,l=int((~old&new).sum()),int((old&~new).sum())
    n=len(new)
    a,b,_ = np.random.default_rng(SEED).multinomial(n,[w/n,l/n,1-(w+l)/n],size=20000).T
    return dict(rescued=w,lost=l,delta=(w-l)/n,
                ci95=np.round(np.quantile((a-b)/n,[.025,.975]),5).tolist(),
                paired_p=float(binomtest(w,w+l,.5).pvalue) if w+l else 1.)

def choose(meta,sim,has,hit,seen,dev,signal,grid):
    # Fix the coefficient of text memory at 0.5. Search only on the dev rows.
    # A bias shared by all memory candidates leaves their within-group order unchanged.
    r,c = np.where(has)
    old = meta[r,c]+.5*sim[r,c]
    cut = np.arange(-.36,.201,.005)
    peak = None
    for weight in grid:
        s = meta.copy()
        s[r,c] = old+weight*signal
        g = np.where(hit[dev],s[dev],-np.inf).max(1)
        z = s[dev]-np.where(np.isfinite(g),g,0)[:,None]
        h=has[dev]
        within = h==seen[dev,None]
        left=9-((z>0)&within).sum(1)
        boundary=np.partition(np.where(within,-np.inf,z),-10,axis=1)[:,-10:]
        boundary=np.sort(boundary,1)[np.arange(len(g)),-1-np.maximum(left,0)]
        ok = (left>=0) & hit[dev].any(1)
        wins = np.where(seen[dev,None],cut>boundary[:,None],-cut>boundary[:,None]) & ok[:,None]
        scores = wins.mean(0)
        # Pick a stable neighbourhood rather than a single lucky cutoff.
        smooth=np.convolve(scores,[.2,.2,.2,.2,.2],mode="valid")
        j=smooth.argmax()+2
        if peak is None or smooth.max()>peak[0]:
            peak=(smooth.max(),float(weight),float(cut[j]))
    _,w,bias=peak
    s=meta.copy()
    s[r,c] = old+w*signal+bias
    return s,dict(weight=round(w,6),bias=round(bias,6))

def run(root):
    tr,rt,a,b,seen,hit,has,meta,sim = prepare(root)
    dev=split(seen)
    print("Aligned all IDs. Candidate coverage",hit.any(1).mean(),flush=True)
    ta,tb,y=contrastive_pairs(tr,rt)
    xt,x=evidence(ta,tb),evidence(a,b)
    del ta,tb,a,b
    r,c=np.where(has)
    t,o=x["dates"][:,:2].T
    out={"n_train":len(tr),"proxy_candidates":int(hit.any(1).sum()),
         "eval_candidates":int(hit[~dev].any(1).sum()),"rows":{}}
    results={}
    def report(name,s,params=None):
        rr=ranks(s,hit)
        row=dict(dev=stats(rr,dev,seen),eval=stats(rr,~dev,seen),params=params,
                 eval_seen_at1_in_memory=round(float((ranks(np.where(has,s,-np.inf),hit)[~dev&seen]==1).mean()),5))
        results[name]=rr
        if 'tuned_dates' in results:
            row['vs_tuned_dates']=comparison(results['tuned_dates'][~dev]<=10,rr[~dev]<=10)
        out['rows'][name]=row
        print(name, row,flush=True)
    report('meta',meta)
    for name,wt,wo,tau in [('text_only',0,0,.426),('fixed_dates',.04,.05,.22)]:
        s=meta.copy()
        s[r,c]+=.5*(sim[r,c]-tau)-wt*t+wo*o
        report(name,s)
    grid=[.01,.015,.02,.025,.03,.035,.04,.045,.05,.06]
    signals={'tuned_dates': -t+1.25*o}
    report('tuned_dates',*choose(meta,sim,has,hit,seen,dev,signals['tuned_dates'],grid))
    for name,groups in [('time_lr',['dates']),('time_votes',['dates','vote']),
                        ('all_no_vote',['dates','verified','rating','length']),
                        ('all_fields',list(x))]:
        model=HistGradientBoostingClassifier(max_iter=110,max_leaf_nodes=15,learning_rate=.075,
            min_samples_leaf=100,l2_regularization=3,early_stopping=False,random_state=SEED)
        model.fit(np.hstack([xt[k] for k in groups]),y)
        llr=model.decision_function(np.hstack([x[k] for k in groups]))+np.log(4.)
        signals[name]=np.clip(llr,-7,7)
        report(name,*choose(meta,sim,has,hit,seen,dev,signals[name],grid))
    out["full_vs_time_model"]=comparison(results['time_lr'][~dev]<=10,results['all_fields'][~dev]<=10)
    out["full_vs_fixed"]=comparison(results['fixed_dates'][~dev]<=10,results['all_fields'][~dev]<=10)
    out["cv"]={}
    folds=strata(seen)
    for name,signal in signals.items():
        rr=np.zeros(len(seen),int)
        for f in range(5):
            sd,_=choose(meta,sim,has,hit,seen,folds!=f,signal,grid)
            rr[folds==f]=ranks(sd,hit)[folds==f]
        if name=='tuned_dates':
            ref=rr
        out['cv'][name]=dict(stats(rr,folds>=0,seen),
            fold_hits=[int((rr[folds==f]<=10).sum()) for f in range(5)],
            vs_dates=comparison(ref<=10,rr<=10))
        print('crossfit',name,out['cv'][name],flush=True)
    return out

if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("repo",type=Path)
    arg.add_argument("--out",type=Path,default=Path(__file__).with_name("diagnostic.json"))
    args=arg.parse_args()
    summary=run(args.repo)
    args.out.write_text(json.dumps(summary,indent=2),encoding="utf8")
