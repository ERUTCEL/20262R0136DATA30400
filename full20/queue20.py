"""Run from the isolated full20 directory. All writes stay there."""
import argparse, hashlib, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np

TOP=Path(__file__).resolve().parent
DATA=TOP.parent/'data'
KST=timezone(timedelta(hours=9))
END=datetime(2026,12,19,20,0,tzinfo=KST).timestamp()
def log(*args):
    print(datetime.now(KST).strftime("%m-%d %H:%M:%S KST"),*args,flush=True)
def load(path):
    return json.loads(path.read_text(encoding="utf8"))

def check(data):
    tr,v,te,cat=[load(data/(s+'.json')) for s in ['train_split','val_split','test_queries','catalog']]
    assert [len(x) for x in (tr,v,te,cat)]==[18000,2000,19858,50000]
    ids={x['item_id'] for x in cat}
    assert len(ids)==50000 and len({x["item_id"] for x in tr+v}&ids)==20000
    assert len({x['query_id'] for x in tr+v})==20000 and len({x['query_id'] for x in te})==19858
    assert all(len(x['reviews'])==5 for x in tr+v+te)
    assert len({x['category_path'] for x in tr+v})==500
    # No labels, products or reviews are removed. val is only an export partition.
    wanted={'train':[x['item_id'] for x in tr],'val':[x['query_id'] for x in v],
            'test':[x['query_id'] for x in te],'catalog':[x['item_id'] for x in cat]}
    hashes={}
    for key,rows in zip(('train','val','test','catalog'),(tr,v,te,cat)):
        h=hashlib.sha256()
        for row in rows:
            h.update(json.dumps(row,sort_keys=True,ensure_ascii=False).encode('utf8'))
        hashes[key]=h.hexdigest()
    log('verified 18000 + 2000 distinct products, 100000 reviews, 500 categories')
    return wanted,hashes

def verify_export(folder,wanted):
    d=None
    for name,ids in wanted.items():
        a=np.load(folder/(name+'.npy'),mmap_mode='r')
        assert load(folder/(name+'_ids.json'))==ids, name
        if d is None: d=a.shape[1]
        assert a.shape==(len(ids),d)
        for s in range(0,len(ids),1000):
            norm=np.linalg.norm(a[s:s+1000].astype(np.float32),axis=1)
            assert np.isfinite(norm).all() and np.all(abs(norm-1)<.01),name

def compact(job,wanted):
    folder=TOP/('emb_'+job)
    verify_export(folder,wanted)
    dest=TOP/('full20_'+job+'.zip')
    tmp=dest.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_STORED) as z:
        for path in sorted(folder.iterdir()):
            if path.suffix in {'.npy','.json'}: z.write(path,folder.name+'/'+path.name)
        for path in [TOP/('model_'+job)/'train_log.json',TOP/'manifest.json', TOP/'queue20.py',*sorted((TOP/'src').glob('*.py'))]:
            z.write(path,str(path.relative_to(TOP)))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(dest)
    log("READY",dest.name,dest.stat().st_size)

# Independent training followed by two complementary continuation runs.
B="sentence-transformers/all-MiniLM-L6-v2"
D="sentence-transformers/all-mpnet-base-v2"
E="sentence-transformers/all-roberta-large-v1"
JOBS=[
    ('B20',B,8,0,2e-5,[0,3,6],50,384,1),
    ('D20',D,8,24,2e-5,[0,2,4,6],50,384,1),
    ('E20',E,4,10,2e-5,[0,2],50,384,1),
    ('F20','model_E20',4,10,1e-5,[0,2],50,384,1),
    ('Dlong','model_D20',3,14,6e-6,[0,2],72,480,2),
    ('Elong','model_E20',3,8,6e-6,[0,2],72,480,2),
    ('Bhard',B,8,32,2e-5,[0,2,4,6],60,448,2),
    ('Dhard',D,7,16,2e-5,[0,2,4,6],60,448,2),
    ('Ehard',E,5,8,1.6e-5,[0,2,4],60,448,2),
]
def command(job):
    name,base,epochs,chunk,lr,mine,wpr,seq,neg=job
    return [sys.executable,'-u','src/biencoder_v7.py','--train',str(DATA/'train_split.json'),str(DATA/'val_split.json'),
            '--base-model',base,'--out','model_'+name,'--epochs',str(epochs),'--batch-size','64',
            '--chunk',str(chunk),'--lr',str(lr),'--words-per-review',str(wpr),'--max-seq-length',str(seq),
            '--hard-negs',str(neg),'--review-weight','1','--resume','--mine-at',*map(str,mine)]


def train(limit):
    import torch, sentence_transformers, transformers
    assert torch.cuda.is_available()
    log("DEVICE",torch.cuda.get_device_name(), torch.__version__,sentence_transformers.__version__,transformers.__version__)
    wanted,hashes=check(DATA)
    info={'inputs':hashes,'train_n':20000,'validation':None,'seed':42,'schedule':JOBS,
          'versions':[torch.__version__,sentence_transformers.__version__,transformers.__version__,np.__version__]}
    manifest=TOP/'manifest.json'
    meta=json.dumps(info,indent=2)
    if manifest.exists():
        assert load(manifest)['inputs']==hashes
    manifest.write_text(meta,encoding='utf8')
    def run(args):
        log('RUN',*args[2:])
        subprocess.run(args,check=True,timeout=max(1,limit-time.time()),cwd=TOP)
    for job in JOBS:
        name=job[0]
        if (TOP/('full20_'+name+'.zip')).is_file():
            log('already complete',name)
            continue
        if time.time()+300>limit or (TOP/'PAUSE').exists():
            log('window closed before',name)
            return
        if shutil.disk_usage(TOP).free<(12 if name.startswith(('E','F')) else 6)*1024**3:
            log('disk reserve reached')
            return
        m=TOP/('model_'+name)
        if not (m/'train_log.json').exists():
            run(command(job))
        history=load(m/'train_log.json')
        assert len(history['history'])==job[2] and not history['args']['val']
        assert all(np.isfinite(x['loss']) for x in history['history'])
        run([sys.executable,'-u','src/export_embeddings.py','--model',str(m),'--out','emb_'+name])
        compact(name,wanted)
        # Release our two transient optimizer slots only after the final export verifies.
        stage=TOP/('model_'+name+'_last')
        for slot in ['0','1']:
            for n in ['opt.pt','model.safetensors','pytorch_model.bin']:
                f=stage/slot/n
                if f.exists() and not f.is_symlink() and f.resolve().parent==stage/slot:
                    f.unlink()
    log('all planned runs complete')

if __name__=='__main__':
    import fcntl, traceback
    os.chdir(TOP)
    lock=open('run.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    limit=min(time.time()+float(os.environ.get('FULL20_HOURS','24'))*3600,END)
    log('GPU queue started, latest finish',datetime.fromtimestamp(limit,KST))
    try:
        train(limit)
        log('QUEUE_FINISHED')
    except BaseException:
        traceback.print_exc()
        log('QUEUE_INTERRUPTED')
        raise
    finally:
        if os.environ.get('FULL20_STOP')=='1':
            resource=load(Path('/opt/ml/metadata/resource-metadata.json'))['ResourceName']
            if resource=='ku-bda-08':
                log('stopping this course instance',resource)
                ret=subprocess.run(['aws','sagemaker','stop-notebook-instance','--notebook-instance-name',resource],timeout=60)
                log('stop return code',ret.returncode)
