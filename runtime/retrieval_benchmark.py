"""Compare the HTTP path with bounded bulk request modes on a user-supplied set of queries."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import json
import requests

def benchmark(base, queries_path, output):
    queries=json.loads(queries_path.read_text())["queries"]
    if not isinstance(queries, list) or not 1 <= len(queries) <= 1024 or not all(isinstance(q, str) for q in queries):
        raise ValueError("Expected a JSON object with a queries list of 1–1024 strings")
    def legacy(query):
        with requests.Session() as session:
            session.trust_env=False
            with session.post(base+"/retrieve",json={"query":query,"topk":3,"return_scores":True},
                              timeout=(5,120)) as response:
                response.raise_for_status()
                return response.json()["result"][0]

    legacy("Where is the Eiffel Tower?")
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=32) as executor:
        reference=list(executor.map(legacy,queries))
    legacy_seconds=perf_counter()-start
    expected=[[row["document"] for row in passages] for passages in reference]
    measurements=[]
    for window in (12,24):
        start=perf_counter()
        with requests.Session() as session:
            session.trust_env=False
            with session.post(base+"/retrieve_batch",
                              json={"queries":queries,"cache":False,"window":window},
                              timeout=(5,300)) as response:
                response.raise_for_status()
                body=response.json()
        elapsed=perf_counter()-start
        actual=[[row["document"] for row in passages] for passages in body["result"]]
        assert len(expected)==len(actual)==len(queries)
        matches=sum(a==b and len(a)==3 for a,b in zip(expected,actual,strict=True))
        trial={"window":window,"seconds":elapsed,"ordered_top3_matches":matches,
               "throughput_multiple":legacy_seconds/elapsed,"bulk_stats":body["stats"]}
        measurements.append(trial)
        print("SearchQA bulk window",json.dumps(trial),flush=True)
    ranked=sorted((m for m in measurements if m["ordered_top3_matches"]==len(queries)),key=lambda m:m["seconds"])
    result={"queries":len(queries),"unique":len(set(queries)),"legacy_http_workers":32,
            "legacy_seconds":legacy_seconds,"measurements":measurements,
            "selected_window":ranked[0]["window"] if ranked else None}
    pending=output.with_suffix(".pending")
    pending.write_text(json.dumps(result,indent=2)+"\n")
    pending.replace(output)
    if not ranked:
        raise RuntimeError("No bulk retrieval window preserved ordered Top-3")
    print("SearchQA request A/B",json.dumps(result),flush=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:54485")
    parser.add_argument("--queries", type=Path, required=True, help='JSON file with a "queries" array')
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark(args.base_url.rstrip("/"), args.queries, args.output)
