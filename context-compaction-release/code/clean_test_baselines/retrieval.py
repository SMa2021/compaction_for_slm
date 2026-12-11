"""Use the existing frozen BM25+dense/RRF60/top20 reranker pipeline."""
import gc
from pathlib import Path

from compaction_dpo.core import read, write, fingerprint


def query_key(record, target):
    return fingerprint([record['source'], target['question']])


def run(output):
    import torch
    from transformers import AutoTokenizer
    from experiments.retrieval_memory import retrievers
    from experiments.retrieval_memory.core import lexical_order, rrf
    from tools.hop_memory_pilot_v2 import chunk_text, retrieval_task
    output = Path(output)
    records = read(output/'data.json')['records']
    cfg = read('configs/mised_qwen35_4b.json')
    tok = AutoTokenizer.from_pretrained(cfg['model'], revision=cfg['revision'], local_files_only=True)
    specs = read('artifacts/retrieval-memory-models/models.json')
    pending = []
    for rec in records:
        for target in rec['qas'][0]['hop_targets']:
            key = query_key(rec, target)
            if not (output/'retrieval'/(key+'.json')).exists():
                pending.append((rec, target, key))
    if not pending:
        return
    dense = retrievers.Dense(specs['dense'], 'artifacts/retrieval-memory-models/cache')
    grouped = {}
    for rec, target, key in pending:
        grouped.setdefault(rec['id'], (rec, []))[1].append((target, key))
    with retrieval_task():
        for rec, targets in grouped.values():
            chunks = chunk_text(rec['source'], tok)
            dv, _ = dense.encode([c['paragraph_text'] for c in chunks])
            qv, _ = dense.encode([t['question'] for t, _ in targets], queries=True)
            for j, (target, key) in enumerate(targets):
                order = sorted(range(len(chunks)), key=lambda i: (-float((dv@qv[j])[i]), i))
                hybrid = rrf(lexical_order(target['question'], chunks), order)
                write(output/'dense'/(key+'.json'), {'chunks': chunks, 'hybrid': hybrid})
    del dense
    gc.collect()
    torch.cuda.empty_cache()
    reranker = retrievers.Reranker(specs['reranked'], 'artifacts/retrieval-memory-models/cache')
    with retrieval_task():
        for rec, target, key in pending:
            data = read(output/'dense'/(key+'.json'))
            candidates = data['hybrid'][:20]
            scores, cost = reranker.scores(target['question'], [data['chunks'][i]['paragraph_text'] for i in candidates])
            order = sorted(candidates, key=lambda i: (-scores[candidates.index(i)], candidates.index(i)))+data['hybrid'][20:]
            write(output/'retrieval'/(key+'.json'), {'source_sha256': fingerprint(rec['source']),
                'question': target['question'], 'chunks': data['chunks'], 'ranking': order,
                'model_specs': specs, 'cost': cost, 'pipeline': 'Frozen hybrid BM25+dense RRF60, Qwen reranker top20'})
            print('TEST150_RETRIEVED', rec['id'], target['id'], flush=True)
    del reranker
    gc.collect()
    torch.cuda.empty_cache()
