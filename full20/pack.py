"""Assemble an upload notebook with the student's existing trainer, without datasets or model files."""
from pathlib import Path
import json,sys,hashlib
base=Path(__file__).resolve().parent
repo=Path(sys.argv[1])
files={'queue20.py':(base/'queue20.py').read_text(encoding='utf8')}
for filename in ('config','biencoder_v7','data_utils','dense_retrieval','export_embeddings'):
    name='src/'+filename+'.py'
    src=(repo/name).read_text(encoding='utf8')
    if filename=='config':
        src=src.replace('os.path.join(ROOT, "data")','os.path.join(os.path.dirname(ROOT), "data")')
    if filename=='biencoder_v7':
        src=src.replace('batch_size=256, desc=None','batch_size=64, desc=None')
        src=src.replace('    model.train()\n        run_loss','    model.train()\n        run_loss')
        src=src.replace('        for batch in make_batches(train, args.batch_size, args.cat_group, rng):',
            '''        batches = make_batches(train, args.batch_size, args.cat_group, rng)
        assert sorted(j for b in batches for j in b) == list(range(len(train)))
        print(f"epoch {epoch+1}: {len(train)} training rows, {len(batches)} batches", flush=True)
        for batch in batches:''')
        src=src.replace('            if step == 50:', '''            if step == 1 or step % 50 == 0:
                print(f"train step {step}/{total} | loss {loss.item():.4f} | GPU {torch.cuda.memory_allocated()/1e9:.2f} GB",flush=True)
            if step == 50:''')
        src=src.replace('    state = json.load(open(state_path, encoding="utf-8")) if args.resume and os.path.exists(state_path) else None',
        '''    if args.resume and os.path.exists(state_path):
        state = json.load(open(state_path, encoding="utf-8"))
        last_dir = state["model"]
    else:
        state = None''')
        src=src.replace('        for _ in range(step):\n            sched.step()', '''        snap = torch.load(os.path.join(last_dir,"opt.pt"),map_location="cpu",weights_only=True)
        opt.load_state_dict(snap["opt"])
        sched.load_state_dict(snap["sched"])
        scaler.load_state_dict(snap["scaler"])
        rng.setstate(snap["rng"])
        torch.set_rng_state(snap["torch"])
        if dev=="cuda": torch.cuda.set_rng_state(snap["cuda"])
        negs = state["negs"]
        del snap''')
        start=src.index('            model.save(last_dir)')
        end=src.index('        if last:\n            break',start)
        src=src[:start]+'''            os.makedirs(os.path.dirname(state_path),exist_ok=True)
            slot = os.path.join(os.path.dirname(state_path),str(epoch % 2))
            model.save(slot)
            torch.save(dict(opt=opt.state_dict(),sched=sched.state_dict(),scaler=scaler.state_dict(),
                            rng=rng.getstate(),torch=torch.get_rng_state(),
                            cuda=torch.cuda.get_rng_state() if dev=="cuda" else None),os.path.join(slot,"opt.pt"))
            with open(state_path+".tmp","w",encoding="utf-8") as f:
                json.dump(dict(epoch=epoch+1,best=best,history=history,step=step,model=slot,negs=negs),f)
            os.replace(state_path+".tmp",state_path)
            print("saved checkpoint",slot,flush=True)
''' +src[end:]
    if filename=='export_embeddings':
        src=src.replace('    model = SentenceTransformer(args.model)','    model = SentenceTransformer(args.model)\n    sets = {key: sets[key] for key in ("test","catalog","train","val")}')
    files[name]=src
for name,s in files.items():
    compile(s,name,'exec')
    dst=base/'source'/name
    dst.parent.mkdir(exist_ok=True,parents=True)
    dst.write_text(s,encoding='utf8')

intro="""# DATA304 · 20,000-product GPU refit
Use the course **conda_pytorch** kernel in the directory containing data/. Run the first code cell once. It starts a separate process and keeps this cell monitoring its log. Check full20_v16/run.log after reconnecting. All 20,000 labelled products enter training, with no validation or early stopping. The two exported partitions retain their original IDs for scoring compatibility. Each completed job yields an independent zip. The queue stops this course notebook after completion, error or the time limit. The quota can interrupt it sooner. Restarting the cell resumes the last completed epoch. To pause after an arm create an empty full20_v16/PAUSE file."""
head='''import sys, os, subprocess, json, time, hashlib
from pathlib import Path
HOURS=24
PROJECT=Path.cwd()
if not (PROJECT/'data/train_split.json').is_file():
    options=[p for p in (PROJECT/'3차 업데이트',PROJECT.parent,Path('/home/ec2-user/SageMaker/3차 업데이트')) if (p/'data/train_split.json').is_file()]
    assert options, 'Open from the existing course project containing data/'
    PROJECT=options[0]
for n in ('train_split','val_split','catalog','test_queries'):
    assert (PROJECT/'data'/(n+'.json')).is_file(),n
instance=json.loads(Path('/opt/ml/metadata/resource-metadata.json').read_text())['ResourceName']
assert instance=='ku-bda-08', 'Wrong instance'
dest=PROJECT/'full20_v16'
dest.mkdir(exist_ok=True)
print('Course GPU queue',instance,dest,flush=True)
'''
tail='''
import fcntl
with open(dest/'run.lock','a') as guard:
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name,src in payload.items():
        path=dest/name
        path.parent.mkdir(exist_ok=True,parents=True)
        if path.exists(): assert path.read_text(encoding='utf8')==src, 'Source changed: '+name
        else: path.write_text(src,encoding='utf8')
env=dict(os.environ,HF_HOME='/home/ec2-user/SageMaker/hf',FULL20_STOP='1',FULL20_HOURS=str(HOURS),
         PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_PROGRESS_BARS='1')
test='import torch, sentence_transformers, transformers; print(torch.cuda.is_available(),torch.__version__,sentence_transformers.__version__)'
if subprocess.run([sys.executable,'-c',test],env=env,capture_output=True).returncode:
    subprocess.run([sys.executable,'-m','pip','install','-q','sentence-transformers','datasets','accelerate'],check=True,env=env)
subprocess.run([sys.executable,'-c',test+'; assert torch.cuda.is_available()'],env=env,check=True)
logfile=dest/'run.log'
with open(logfile,'ab') as out:
    mark=out.tell()
    proc=subprocess.Popen([sys.executable,'-u','queue20.py'],env=env,cwd=dest,stdout=out,stderr=subprocess.STDOUT,
                          stdin=subprocess.DEVNULL,start_new_session=True)
print('PID',proc.pid,'|',logfile,flush=True)
with open(logfile,'rb') as fp:
    fp.seek(mark)
    while True:
        for line in fp.read().decode('utf8','replace').splitlines():
            if 'it/s' not in line and 's/it' not in line and 'Loading weights' not in line:
                print(line[-400:],flush=True)
        if proc.poll() is not None: break
        time.sleep(8)
print('Exit',proc.returncode)
'''
def cell(kind,code,i):
    a=dict(cell_type=kind,metadata={},id='full20-'+str(i),source=code.splitlines(True))
    if kind=='code': a.update(outputs=[],execution_count=None)
    return a
code=head+'payload='+repr(files)+'\n'+tail
compile(code,'cell','exec')
nb=dict(nbformat=4,nbformat_minor=5,
    metadata=dict(kernelspec=dict(display_name='conda_pytorch',language='python',name='conda_pytorch')),
    cells=[cell('markdown',intro,0),cell('code',code,1)])
dest=base/'DATA304_full20_v16.ipynb'
dest.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
print(dest,dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())
