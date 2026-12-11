"""SearchQA evaluation coverage and durable metrics for SearchQA runs."""
from collections import Counter
from pathlib import Path
import datetime,json,math,numbers,os,time

RUN=Path(os.environ['SEARCHQA_RUN'])

def atomic_text(p,text):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name('.'+p.name+'.pending')
    tmp.write_text(text)
    os.replace(tmp,p)

def atomic_json(p,data):
    atomic_text(p,json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n')

def progress(step,phase,**status):
    atomic_json(RUN/'checkpoints/sampling_progress.json',{
        'global_step':int(step),'phase':phase,'batch':'eval' if phase=='validation' else 'train',
        'updated_unix':datetime.datetime.now(datetime.timezone.utc).timestamp(),**status})

def log_metrics(data, step, path):
    row={'step':int(step)}
    for k,v in data.items():
        if isinstance(v,numbers.Real) and math.isfinite(v):
            row[k]=float(v)
    with Path(path).open('a') as writer:
        writer.write(json.dumps(row,allow_nan=False)+'\n')
        writer.flush()
        os.fsync(writer.fileno())

class SearchEval:
    def __init__(self,config,step):
        self.step=int(step)
        self.started_at=time.monotonic()
        self.batch_size=int(config.data.val_batch_size) if hasattr(config, "data") else None
        self.eval_workers=int(config.env.search.get("eval_max_workers", config.env.search.max_workers)) if hasattr(config, "env") else None
        self.full=config.trainer.get('searchqa_eval_kind')=='full'
        self.root=(RUN/'evaluation/full51713' if self.full else RUN/f'evaluation/val497/step_{self.step:04d}')
        self.rows={}
        j=json.loads((RUN/'data/val497.manifest.json').read_text())
        self.panel_ids=set(j['task_ids'])
        self.expected=set(range(j['source_count'])) if self.full else self.panel_ids
        self.root.mkdir(parents=True,exist_ok=True)
        progress(self.step,'validation',mode='full51713' if self.full else 'val497',completed=0,total=len(self.expected))

    def _add(self,rows,ids):
        if len(rows)!=len(ids) or set(ids)!={int(row['task_id']) for row in rows}:
            raise RuntimeError('SearchQA validation batch does not match requested row IDs')
        for row in rows:
            i=int(row['task_id'])
            if i in self.rows or i not in self.expected or row['correct'] not in (0,1):
                raise RuntimeError(f'Unexpected duplicate or invalid SearchQA result {i}')
            self.rows[i]=row
    def _file(self,batch):
        return self.root/'batches'/f'{batch:04d}.json'

    def restore(self,batch,ids):
        p=self._file(batch)
        if not self.full or not p.is_file():
            return False
        saved=json.loads(p.read_text())
        assert saved['checkpoint_step']==self.step
        self._add(saved['rows'],ids)
        return True

    def record(self,batch,ids,output):
        data=output.non_tensor_batch
        records={}
        uids={}
        for raw,uid,source,success in zip(data['searchqa_row_id'],data['traj_uid'],
                                          data['data_source'],data['es_episode_success'],strict=True):
            i=int(raw)
            row={'task_id':i,'data_source':str(source),'correct':int(bool(success))}
            if i in records and (records[i]!=row or uids[i]!=str(uid)):
                raise RuntimeError(f'Conflicting evaluation rows for task {i}')
            records[i]=row
            uids[i]=str(uid)
        rows=list(records.values())
        self._add(rows,ids)
        if self.full:
            atomic_json(self._file(batch),{'checkpoint_step':self.step,'rows':rows})
        progress(self.step,'validation',mode='full51713' if self.full else 'val497',
                 completed=len(self.rows),total=len(self.expected))
        print(f"[SearchQA {'full' if self.full else 'panel'}] {len(self.rows)}/{len(self.expected)} rows",flush=True)

    def finish(self):
        if set(self.rows)!=self.expected:
            raise RuntimeError(f'SearchQA expected {len(self.expected)} IDs, got {len(self.rows)}')
        counts=Counter(x['data_source'] for x in self.rows.values())
        wins=Counter(x['data_source'] for x in self.rows.values() if x['correct'])
        n=len(self.rows); k=sum(wins.values())
        by_source={d:{'n':counts[d],'correct':wins[d],'accuracy':wins[d]/counts[d]} for d in sorted(counts)}
        macro=sum(x['accuracy'] for x in by_source.values())/len(by_source)
        result={'checkpoint_step':self.step,'n':n,'correct':k,'accuracy':k/n,
                'macro_accuracy':macro,'by_dataset':by_source,'greedy':True,
                'wall_seconds':time.monotonic()-self.started_at,'eval_batch_size':self.batch_size,
                'eval_retrieval_workers':self.eval_workers}
        if self.full:
            unseen = [row for i,row in self.rows.items() if i not in self.panel_ids]
            result['excluding_val497'] = {'n':len(unseen),'correct':sum(row['correct'] for row in unseen),
                'accuracy':sum(row['correct'] for row in unseen)/len(unseen)}
            atomic_text(self.root/'per_task.jsonl',''.join(json.dumps(self.rows[i],ensure_ascii=False)+'\n' for i in sorted(self.rows)))
        atomic_json(self.root/'metrics.json',result)
        return {'val/success_rate':k/n,'val/episode_success_rate':k/n,'val/episode_success_macro':macro,
                'val/episode_count':n,**{f'val/{d}/episode_success_rate':x['accuracy'] for d,x in by_source.items()}}
