"""Serve the baseline E5 encoder and exact full FAISS index in CPU batches."""
import asyncio,os,time
from collections import OrderedDict
from pathlib import Path
import faiss
import torch
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from transformers import AutoModel,AutoTokenizer
import uvicorn
from retrieval_server import Config,DenseRetriever
from storage_retry import retry
import retrieval_server

ASSET=Path(os.environ['SEARCHQA_RETRIEVAL_DIR'])
threads=int(os.environ.get('SEARCHQA_RETRIEVAL_THREADS','20'))
torch.set_num_threads(threads)
torch.set_num_interop_threads(1)

def load_model(model_path,use_fp16=False):
    return (AutoModel.from_pretrained(model_path,local_files_only=True).eval(),
            AutoTokenizer.from_pretrained(model_path,use_fast=True,local_files_only=True))

retrieval_server.load_model=load_model
class CpuEncoder(retrieval_server.Encoder):
    @torch.inference_mode()
    def encode(self,queries,is_query=True):
        if isinstance(queries,str):
            queries=[queries]
        prefix='query: ' if is_query else 'passage: '
        inputs=self.tokenizer([prefix+q for q in queries],max_length=self.max_length,
                              padding=True,truncation=True,return_tensors='pt')
        output=self.model(**inputs,return_dict=True)
        vectors=retrieval_server.pooling(output.pooler_output,output.last_hidden_state,inputs['attention_mask'],'mean')
        return torch.nn.functional.normalize(vectors,dim=-1).numpy()

retrieval_server.Encoder=CpuEncoder
_faiss_read_index=faiss.read_index

def read_full_index(unused_path):
    # The published FAISS binary is split at a byte boundary.
    import json
    assets=json.loads((ASSET/'ready.json').read_text())
    pieces=[ASSET / assets[part]['path'] for part in ('part_aa', 'part_ab')]
    sizes=[p.stat().st_size for p in pieces]
    handles=[os.open(p,os.O_RDONLY) for p in pieces]
    current=0
    pos=0
    try:
        def next_bytes(n):
            nonlocal current,pos
            out=[]
            while n>0 and current<len(handles):
                if pos>=sizes[current]:
                    current+=1
                    pos=0
                    continue
                count=min(n,sizes[current]-pos)
                data=retry(lambda: os.pread(handles[current],count,pos),'read SearchQA FAISS shard')
                if not data:raise OSError('Unexpected EOF in SearchQA FAISS shard')
                out.append(data)
                n-=len(data)
                pos+=len(data)
            return b''.join(out)
        return _faiss_read_index(faiss.PyCallbackIOReader(next_bytes))
    finally:
        for fd in handles:os.close(fd)

retrieval_server.faiss.read_index=read_full_index

cfg=Config(retrieval_method='e5',index_path=str(ASSET/'e5_Flat.index'),corpus_path=str(Path(os.environ['SEARCHQA_CORPUS_DIR'])/'wiki-18.jsonl'),
           retrieval_topk=3,faiss_gpu=False,retrieval_model_path=str(ASSET/'e5-base-v2'),
           retrieval_pooling_method='mean',retrieval_query_max_length=256,retrieval_use_fp16=False,retrieval_batch_size=64)
retriever=DenseRetriever(cfg)
assert retriever.index.d==768 and retriever.index.ntotal==len(retriever.corpus)
assert retriever.index.metric_type==faiss.METRIC_INNER_PRODUCT
print(f'Exact CPU FAISS index ready: {retriever.index.ntotal} passages',flush=True)
queue=asyncio.Queue()
app=FastAPI()

class BulkQuery(BaseModel):
    queries: list[str]
    cache: bool = True
    window: int = 12


bulk_lock = asyncio.Lock()
bulk_cache = OrderedDict()
CACHE_LIMIT = 8192


class Query(BaseModel):
    query:str
    topk:int=3
    return_scores:bool=False

def search(queries):
    faiss.omp_set_num_threads(threads)
    return retriever.batch_search(queries,num=3,return_score=True)

@app.on_event('startup')
async def start():
    asyncio.create_task(drain())

async def drain():
    while True:
        first=await queue.get()
        await asyncio.sleep(.012)
        requests=[first]
        while len(requests)<64 and not queue.empty():
            requests.append(queue.get_nowait())
        pending=[(q,f) for q,f in requests if not f.cancelled()]
        if not pending:continue
        try:
            docs,scores=await asyncio.to_thread(search,[q for q,f in pending])
            for (_,f),d,s in zip(pending,docs,scores,strict=True):
                if not f.done():f.set_result((d,s))
        except Exception as exc:
            for _,f in pending:
                if not f.done():f.set_exception(exc)

async def submit_query(query):
    future = asyncio.get_running_loop().create_future()
    await queue.put((query,future))
    return await future


async def search_in_windows(queries, concurrency):
    limit = asyncio.Semaphore(concurrency)
    async def limited(query):
        async with limit:
            return await submit_query(query)
    return await asyncio.gather(*(limited(query) for query in queries))


@app.post('/retrieve_batch')
async def retrieve_batch(req:BulkQuery):
    if not 1 <= len(req.queries) <= 1024:
        raise HTTPException(422, "Expected 1–1024 queries")
    if not 4 <= req.window <= 32:
        raise HTTPException(422, "Expected a search window between 4 and 32")
    started = time.monotonic()
    unique = list(dict.fromkeys(req.queries))
    async with bulk_lock:
        results = {}
        cache_hits = 0
        if req.cache:
            for query in unique:
                if query in bulk_cache:
                    results[query] = bulk_cache[query]
                    bulk_cache.move_to_end(query)
                    cache_hits += 1
        missed = [query for query in unique if query not in results]
        if missed:
            found = await search_in_windows(missed, req.window)
            for query, (docs, distances) in zip(missed, found, strict=True):
                rows = [{"document": doc, "score": float(score)}
                        for doc, score in zip(docs, distances, strict=True)]
                results[query] = rows
                if req.cache:
                    bulk_cache[query] = rows
            while len(bulk_cache) > CACHE_LIMIT:
                bulk_cache.popitem(last=False)
    stats = {"submitted": len(req.queries), "unique": len(unique), "cache_hits": cache_hits,
             "searched": len(missed), "seconds": time.monotonic() - started}
    return {"result": [results[query] for query in req.queries], "stats": stats}


@app.get('/health')
async def health():
    return {'index_rows':retriever.index.ntotal,'topk':3,'backend':'faiss-cpu'}

@app.post('/retrieve')
async def retrieve(req:Query):
    if req.topk!=3:
        raise HTTPException(422,'This SearchQA baseline uses Top 3')
    docs,scores=await submit_query(req.query)
    rows=[{'document':d,'score':float(s)} for d,s in zip(docs,scores,strict=True)] if req.return_scores else docs
    return {'result':[rows]}

if __name__ == '__main__':
    uvicorn.run(app,host='127.0.0.1',port=int(os.environ['SEARCHQA_RETRIEVER_PORT']),access_log=False)
