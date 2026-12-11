"""Run SearchQA training and full evaluation with verified I/O recovery."""
import datetime,errno,gzip,fcntl,json,os,re,shutil,signal,subprocess,sys,tempfile,time
from pathlib import Path
from urllib.request import urlopen,Request
from omegaconf import OmegaConf
from searchqa_run_support import atomic_json,atomic_text
from storage_retry import retry as retry_read

RUN=Path(os.environ['SEARCHQA_RUN'])
CK=RUN/'checkpoints'
REC=RUN/'recovery'
TMP=Path(os.environ['SEARCHQA_LOCAL'])
RT=Path(os.environ['SEARCHQA_RUNTIME'])
ASSET=Path(os.environ['SEARCHQA_RETRIEVAL_DIR'])
CORPUS=Path(os.environ['SEARCHQA_CORPUS_DIR'])
PID_LOCK=Path(tempfile.gettempdir())/'props-searchqa-gpu.lock'
PORT=int(os.environ['SEARCHQA_RETRIEVER_PORT'])
BASE=f'http://127.0.0.1:{PORT}'
CONFIG=OmegaConf.load(RUN/'resolved.yaml')
SMOKE='profile_stop_step' in CONFIG.trainer
LAST=int(CONFIG.trainer.get('profile_stop_step', CONFIG.trainer.total_training_steps))
IO=re.compile(r'\[Errno 5\]|Input/output error|Input/output exception|\berrno 5\b',re.I)
owned=[]

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')

def status(phase,**fields):
    atomic_json(RUN/'run_status.json',{'phase':phase,'time':now(),'supervisor_pid':os.getpid(),**fields})

def retry(fn,action):
    for delay in (15,30,60,120,None):
        try:return retry_read(fn,action)
        except OSError as e:
            if e.errno!=errno.EIO or delay is None:raise
            print(f'Shared I/O retry in {delay}s for {action}',flush=True)
            time.sleep(delay)

def ready_inputs():
    for path in (ASSET/'ready.json', RUN/'data/val497.manifest.json'):
        if not path.is_file():
            raise FileNotFoundError(f'Missing prepared input: {path}')


def stop(proc):
    if proc is None or proc.poll() is not None:return
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=12)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGKILL)
        proc.wait(timeout=10)

def on_stop(signum,frame):
    signal.signal(signum,signal.SIG_IGN)
    for proc in reversed(owned):stop(proc)
    raise SystemExit(128+signum)

def start(args,out,env=None):
    with out.open('ab',buffering=0) as log,open(os.devnull,'rb') as stdin:
        child=subprocess.Popen(args,env=env,stdin=stdin,stdout=log,stderr=subprocess.STDOUT,
                              start_new_session=True,cwd=str(RT))
    owned.append(child)
    return child

def health():
    try:
        with urlopen(BASE+'/health',timeout=2) as req:
            return json.load(req)
    except OSError:
        return None

def materialize_corpus():
    root=CORPUS
    root.mkdir(parents=True, exist_ok=True)
    destination=root/'wiki-18.jsonl'
    identity=root/'source_sha256'
    assets=json.loads((ASSET/'ready.json').read_text())
    archive=ASSET/assets['wiki-18.jsonl.gz']['path']
    expected=assets['wiki-18.jsonl.gz']['sha256']
    if destination.is_file() and identity.is_file() and identity.read_text().strip()==expected:
        return
    print('Expanding the verified Wikipedia gzip for the baseline JSONL reader',flush=True)
    tmp=destination.with_suffix('.pending')
    with gzip.open(archive,'rb') as src, tmp.open('wb') as dst:
        shutil.copyfileobj(src,dst,8*1024*1024)
    os.replace(tmp,destination)
    atomic_text(identity,expected+'\n')


def start_retriever(log_path=None):
    if health():
        raise RuntimeError('The experiment retrieval port is already in use')
    CORPUS.mkdir(parents=True, exist_ok=True)
    with (CORPUS/'corpus.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        retry(materialize_corpus,'materialize verified Wikipedia corpus')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_DATASETS_CACHE=str(CORPUS/'hf-cache'))
    p=start([sys.executable,'-u',str(RT/'src/searchqa_retriever.py')],log_path or RUN/'logs/retriever.log',env)
    for _ in range(300):
        if p.poll() is not None:
            raise RuntimeError('SearchQA CPU retriever exited during initialization')
        check=health()
        if check and check['index_rows']==21015324 and check['topk']==3:
            probe=Request(BASE+'/retrieve',data=json.dumps({'query':'Where is the Eiffel Tower?','topk':3,
                          'return_scores':True}).encode(),headers={'Content-Type':'application/json'})
            with urlopen(probe,timeout=120) as f:
                returned=json.load(f)['result'][0]
                assert len(returned)==3 and all('document' in x and 'score' in x for x in returned)
            print('SearchQA exact CPU retrieval probe passed',flush=True)
            return p
        time.sleep(3)
    raise TimeoutError('SearchQA CPU retriever did not become ready')

def complete(root):
    mark=root/'checkpoint_complete.json'
    if not mark.is_file() or root.is_symlink():return False
    meta=json.loads(mark.read_text())
    if meta['global_step']!=int(root.name.rsplit('_',1)[1]):return False
    parts=[root/'data.pt',root/'es_opd_state.json',REC/'sampler_states'/f'{meta["global_step"]}.json']
    parts.extend(root/'actor'/f'{name}_world_size_4_rank_{rank}.pt'
                 for name in ('model','optim','extra_state') for rank in range(4))
    return all(p.is_file() and p.stat().st_size>0 for p in parts)

def checkpoint():
    candidates=[x for x in CK.glob('global_step_*') if x.name.rsplit('_',1)[1].isdigit()]
    valid={int(x.name.rsplit('_',1)[1]):json.loads((x/'checkpoint_complete.json').read_text())
           for x in candidates if complete(x)}
    if not valid:return 0,None
    last=max(valid)
    scores={k:v['panel_success_rate'] for k,v in valid.items() if v.get('panel_success_rate') is not None}
    best_step=max(scores,key=lambda s:(scores[s],-s)) if scores else None
    best={'step':best_step,'success_rate':scores[best_step]} if best_step is not None else None
    recent=sorted(k for k,v in valid.items() if v['regular'])[-2:]
    final=next((k for k,v in valid.items() if v['final']),None)
    keep=set(recent)|{x for x in (best_step,final) if x is not None}
    manifest=CK/'checkpoint_retention.json'
    state={'checkpoints':{str(k):{'regular':v['regular'],'panel_success_rate':v.get('panel_success_rate')}
                          for k,v in valid.items() if k in keep},'recent_regular_steps':recent,'best':best,'final':final}
    if not manifest.exists() or json.loads(manifest.read_text())!=state:
        from props_searchqa.checkpoint_policy import pointer
        for name,k in (('best',best_step),('final',final)):
            if k is not None:pointer(CK,name,k)
        atomic_json(manifest,state)
    for k in sorted(valid.keys()-keep):
        path=CK/f'global_step_{k}'
        if path.exists():shutil.rmtree(path)
    atomic_text(CK/'latest_checkpointed_iteration.txt',str(last)+'\n')
    return last,best

def move(path,root):
    if path.exists():
        peer=root/path.relative_to(RUN)
        peer.parent.mkdir(parents=True,exist_ok=True)
        os.rename(path,peer)

def reconcile(step,attempt):
    archive=attempt/'superseded'
    for f in CK.glob('global_step_*'):
        tail=f.name.rsplit('_',1)[1]
        if tail.isdigit() and int(tail)>step:move(f,archive)
    for f in (RUN/'evaluation/val497').glob('step_*'):
        if int(f.name.rsplit('_',1)[1])>step:move(f,archive)
    f=CK/'iteration_metrics.jsonl'
    if f.is_file():
        backup=archive/f.relative_to(RUN)
        if not backup.exists():
            backup.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(f,backup)
        raw=backup.read_text().splitlines()
        rows=[]
        for i,line in enumerate(raw):
            if not line.strip():continue
            try:row=json.loads(line)
            except json.JSONDecodeError:
                if i==len(raw)-1:break
                raise
            if row['step']<=step:rows.append(line)
        atomic_text(f,''.join(x+'\n' for x in rows))
    for folder in (CK/'props_rollouts', CK/'props/online_skills', CK/'props/gates',
                   CK/'rejected_rollouts', RUN/'rollouts', REC/'sampler_states'):
        if not folder.is_dir():
            continue
        for item in folder.iterdir():
            tail=item.stem.removeprefix('iteration_')
            if tail.isdigit() and int(tail)>step:
                move(item,archive)
    move(CK/'teacher_api_calls.jsonl',archive)
    move(CK/'sampling_progress.json',archive)

def tail(path):
    if not path.is_file():return ''
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-150000))
        return f.read().decode(errors='replace')

def io_failure(path):
    txt=tail(path)
    pos=txt.rfind('Traceback (most recent call last)')
    return bool(IO.search(txt[pos:] if pos>=0 else '\n'.join(txt.splitlines()[-50:])))

def mirror(reader,shared,offset):
    with reader.open('rb') as f:
        f.seek(offset);data=f.read()
    if data:
        with shared.open('r+b' if shared.exists() else 'w+b') as f:
            f.seek(offset);f.write(data);f.truncate()
        return offset+len(data)
    return offset

def attempts(kind,retriever,best=None):
    for tries in range(8):
        ckpt=best['step'] if kind=='full' else retry(checkpoint,'locate complete checkpoint')[0]
        if kind=='train' and ckpt==LAST:return retriever
        counter=max([int(p.name[4:]) for p in REC.glob('try_*') if p.name[4:].isdigit()],default=0)+1
        name=f'try_{counter:02}'
        attempt=REC/name
        retry(lambda:attempt.mkdir(exist_ok=True),'create restart attempt')
        if kind=='train':retry(lambda:reconcile(ckpt,attempt),'archive incomplete progress')
        phase='full51713' if kind=='full' else 'training'
        retry(lambda:status(phase,attempt=name,resume_checkpoint=ckpt),'write run status')
        log=TMP/f'{name}.log'
        metrics=(RUN/'evaluation/full51713/logged_metrics.jsonl' if kind=='full' else CK/'iteration_metrics.jsonl')
        metrics.parent.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,SEARCHQA_JOB=kind,SEARCHQA_RESUME_STEP=str(ckpt),
                 SEARCHQA_ATTEMPT=str(attempt),SEARCHQA_METRICS_FILE=str(metrics))
        print(f'{now()} {name} {kind}, checkpoint {ckpt}, {log}',flush=True)
        proc=start([sys.executable,'-u',str(RT/'runtime/train.py')],log,env)
        shared=RUN/'logs'/('full51713.log' if kind=='full' else 'train.log')
        offset=0
        lost_retriever=False
        while proc.poll() is None:
            if retriever.poll() is not None:
                stop(proc);lost_retriever=True;break
            try:offset=mirror(log,shared,offset)
            except OSError as e:
                if e.errno!=errno.EIO:raise
            time.sleep(5)
        rc=proc.wait()
        retry(lambda:mirror(log,shared,offset),'mirror final training log')
        retry(lambda:shutil.copyfile(log,attempt/'train.log'),'archive attempt log')
        retry(lambda:atomic_json(attempt/'exit.json',{'code':rc,'phase':kind,'time':now(),'loaded_step':ckpt}),'record exit')
        if rc==0 and not lost_retriever:
            return retriever
        if not (io_failure(log) or (lost_retriever and io_failure(RUN/'logs/retriever.log'))):
            raise RuntimeError(f'{kind} exited with {rc}; inspect {attempt/"train.log"}')
        if tries==7:raise RuntimeError(f'{kind} exhausted shared-storage I/O retries')
        delay=min(30*2**tries,300)
        print(f'I/O error, retrying {kind} from complete state in {delay}s',flush=True)
        time.sleep(delay)
        if lost_retriever:
            retriever=retry(start_retriever,'restart I/O-failed retriever')
    raise RuntimeError('Unreachable restart state')

def main():
    for signal_no in (signal.SIGTERM,signal.SIGINT): signal.signal(signal_no,on_stop)
    try:
        status('preparing_assets')
        ready_inputs()
        retry(lambda: shutil.copyfile(ASSET/'ready.json',RUN/'data/retrieval_manifest.json'), 'archive retrieval asset manifest')
        with PID_LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            status('retriever_startup')
            start(['nvidia-smi','--query-gpu=timestamp,index,memory.used,utilization.gpu',
                   '--format=csv,noheader,nounits','-l','2'],RUN/'logs/gpu_samples.csv')
            CK.mkdir(exist_ok=True)
            retriever=retry(start_retriever,'start exact CPU retrieval')
            retriever=attempts('train',retriever)
            if SMOKE:
                rows=[json.loads(line) for line in (CK/'iteration_metrics.jsonl').read_text().splitlines() if line.strip()]
                completed={r['step']:r for r in rows if r.get('step',0)>0}
                if set(completed)!={1}:
                    raise RuntimeError(f'Expected exactly one training step, got {sorted(completed)}')
                result=completed[1]
                if result['timing_s/update_actor']<=0 or any(result[f'props/{arm}_trajectories']!=512 for arm in ('base','guided')):
                    raise RuntimeError('Smoke test did not complete the expected optimizer update')
                atomic_json(RUN/'trial_metrics.json',result)
                status('completed',step=1,step_seconds=result['timing_s/step'])
            else:
                final, best=retry(checkpoint,'validate final and best checkpoints')
                if final!=LAST or best is None or not complete(CK/f'global_step_{best["step"]}'):
                    raise RuntimeError('The final training step and a complete best checkpoint are required')
                attempts('full',retriever,best)
                result=json.loads((RUN/'evaluation/full51713/metrics.json').read_text())
                if result['checkpoint_step']!=best['step'] or result['n']!=51713:
                    raise RuntimeError('Full evaluation did not cover all tasks with the best checkpoint')
                status('completed',step=final,best=best,test_accuracy=result['accuracy'])
    except Exception as e:
        retry(lambda:status('interrupted',error_type=type(e).__name__,message=str(e)), 'record failure status')
        raise
    finally:
        for proc in reversed(owned):stop(proc)


if __name__ == '__main__':
    main()
