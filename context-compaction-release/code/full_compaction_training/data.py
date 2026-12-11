"""Prepare the full eligible corpus, protecting evaluation paragraphs without length filtering."""
from collections import Counter
from pathlib import Path
import argparse
import copy

from compaction_dpo.core import read, write, fingerprint, sha
from compaction_dpo.data import load_examples, group_passage_sets
from slm_baselines.common import public_input, render_context
from .protocol import hop_targets, validate_partition


ROOT = Path('artifacts/full-compaction-20261125')
BASE = Path('/home/gpuworker2/slm-compaction-baselines/data/musique')


def hashes(example):
    return [fingerprint([p['title'], p['paragraph_text']]) for p in example['paragraphs']]


def make_record(example, tokenizer, old=None):
    source = render_context(public_input(example)['paragraphs'])
    targets = hop_targets(example)
    q = dict(targets[-1], hops=len(targets), aliases=[example['answer']]+example.get('answer_aliases', []),
        retrieved='', hop_targets=targets)
    if old:
        if old['source'] != source: raise ValueError('Protected source rendering changed')
        q['retrieved'] = old['qas'][0]['retrieved']
        q['hop_targets'][-1]['retrieved'] = q['retrieved']
    return {'id': example['id'], 'source': source, 'source_tokens': len(tokenizer.encode(source, add_special_tokens=False)),
        'paragraph_hashes': hashes(example), 'qas': [q], 'metadata': {'hops':len(targets)}}


def prepare(root=ROOT):
    from transformers import AutoTokenizer
    path = root/'data.json'
    if path.exists():
        data=read(path); validate_partition(data); return data
    cfg=read('configs/mised_qwen35_4b.json')
    tok=AutoTokenizer.from_pretrained(cfg['model'], revision=cfg['revision'], local_files_only=True)
    train_path=BASE/'musique_ans_v1.0_train.jsonl'; dev_path=BASE/'musique_ans_v1.0_dev.jsonl'
    train=load_examples(train_path); official_dev=load_examples(dev_path)
    old=read('artifacts/compaction-dpo-pilot-20261121/data.json')
    by_id={e['id']:e for e in train}
    legacy_dev=[make_record(by_id[r['id']],tok,r) for r in old['splits']['dev']]
    reserved=[make_record(by_id[r['id']],tok,r) for r in old['splits']['test']]
    used={p for r in legacy_dev+reserved for p in r['paragraph_hashes']}
    fresh=[]; counts=Counter()
    for e in sorted(official_dev,key=lambda e:fingerprint([20261125,'validation',e['id']])):
        h=len(e['question_decomposition']); ps=set(hashes(e))
        if counts[h]>=16 or used.intersection(ps): continue
        fresh.append(make_record(e,tok));counts[h]+=1;used.update(ps)
        if len(fresh)==48: break
    if len(fresh)!=48: raise ValueError('Cannot construct fresh paragraph-disjoint dev panel')
    protected={q['id'] for r in legacy_dev+fresh+reserved for q in r['qas']}
    excluded=[]; candidates=[]
    for e in train:
        overlap=used.intersection(hashes(e))
        if e['id'] in protected or overlap:
            excluded.append({'id':e['id'],'protected_question':e['id'] in protected,'overlapping_paragraphs':len(overlap)})
        else: candidates.append(make_record(e,tok))
    records=group_passage_sets(candidates)
    records.sort(key=lambda r:fingerprint([20261125,'training_order',r['id']]))
    data={'version':1,'splits':{'train':records,'dev':legacy_dev+fresh,'test':reserved},
        'provenance':{'raw_train_questions':len(train),'raw_official_dev_questions':len(official_dev),
            'input_files':{str(p):sha(p) for p in (train_path,dev_path)},
            'protected_question_ids':sorted(protected),'legacy_dev_ids':[r['id'] for r in legacy_dev],
            'fresh_dev_ids':[r['id'] for r in fresh],'training_order':[r['id'] for r in records],
            'excluded_training_questions':excluded,'eligible_training_questions':len(candidates),
            'training_sources':len(records),'max_source_tokens':max(r['source_tokens'] for r in records),
            'train_hops':dict(Counter(q['hops'] for r in records for q in r['qas'])),
            'dev_hops':dict(Counter(q['hops'] for r in legacy_dev+fresh for q in r['qas'])),
            'length_filter':None,'grouping':'Identical passage multisets share one memory; average their question losses.',
            'split_policy':'Keep old 16 dev + 16 reserved; add 48 official-dev cases (16 per hop); remove all directly overlapping train paragraphs.',
            'hop_protocol':'H-1 gold-prior-answer-resolved local questions + original final question; per-answer token normalization, equal hop then question means. Question-specific frozen R512.'}}
    validate_partition(data);write(path,data)
    write(root/'data-audit.json',dict(data['provenance'],training_order_sha256=fingerprint(data['provenance']['training_order'])))
    print('FULL_DATA_PREPARED',len(records),len(candidates),'dev',len(data['splits']['dev']),flush=True)
    return data


def retrieval_path(root, source, question):
    return root/'retrieval'/(fingerprint([source,question])+'.json')


def retrieve(root, epoch, inspection=False):
    import gc
    import torch
    from transformers import AutoTokenizer
    from experiments.retrieval_memory import retrievers
    from experiments.retrieval_memory.core import lexical_order, rrf, pack
    from tools.hop_memory_pilot_v2 import chunk_text, retrieval_task
    data=prepare(root);cfg=read('configs/mised_qwen35_4b.json')
    tok=AutoTokenizer.from_pretrained(cfg['model'],revision=cfg['revision'],local_files_only=True)
    selected=(data['splits']['train'][:8]+data['splits']['dev'][:2]+data['splits']['dev'][16:18]) if inspection else \
        data['splits']['train'][epoch*250:(epoch+1)*250]+data['splits']['dev']
    specs=read('artifacts/retrieval-memory-models/models.json');pending=[]
    for rec in selected:
        for q in rec['qas']:
            for t in q['hop_targets']:
                path=retrieval_path(root,rec['source'],t['question'])
                if not path.exists(): pending.append((rec,t,path))
    # Keep the old final-question R512 byte-for-byte for retained evaluation cases.
    for rec,t,path in list(pending):
        if t.get('retrieved'):
            write(path,{'source_sha256':fingerprint(rec['source']),'question':t['question'],'context':t['retrieved'],'origin':'legacy-fixed-R512'})
    pending=list({str(p):(r,t,p) for r,t,p in pending if not p.exists()}.values())
    if not pending: return
    cache='artifacts/retrieval-memory-models/cache';dense=retrievers.Dense(specs['dense'],cache)
    by_source={}
    for rec,t,path in pending: by_source.setdefault(rec['id'],(rec,[]))[1].append((t,path))
    with retrieval_task():
        for rec, targets in by_source.values():
            chunks=chunk_text(rec['source'],tok); dv,_=dense.encode([c['paragraph_text'] for c in chunks])
            qv,_=dense.encode([t['question'] for t,_ in targets],queries=True)
            for j,(t,path) in enumerate(targets):
                dense_order=sorted(range(len(chunks)),key=lambda i:(-float((dv@qv[j])[i]),i))
                order=rrf(lexical_order(t['question'],chunks),dense_order)
                write(root/'dense'/path.name,{'chunks':chunks,'hybrid':order})
    del dense;gc.collect();torch.cuda.empty_cache()
    reranker=retrievers.Reranker(specs['reranked'],cache)
    with retrieval_task():
        for rec,t,path in pending:
            d=read(root/'dense'/path.name);cs=d['hybrid'][:20]
            scores,cost=reranker.scores(t['question'],[d['chunks'][i]['paragraph_text'] for i in cs])
            order=sorted(cs,key=lambda i:(-scores[cs.index(i)],cs.index(i)))+d['hybrid'][20:]
            packed=pack(d['chunks'],order,tok,512)
            write(path,{'source_sha256':fingerprint(rec['source']),'question':t['question'],'context':packed['context'],
                'origin':'hybrid-RRF60-Qwen-reranked-R512','ranking':order,'cost':cost,'model_specs':specs})
            print('FULL_RETRIEVED',t['id'],flush=True)
    del reranker;gc.collect();torch.cuda.empty_cache()


def attach_retrieval(record,root):
    rec=copy.deepcopy(record)
    for q in rec['qas']:
        for t in q['hop_targets']:
            saved=read(retrieval_path(root,rec['source'],t['question']))
            if saved['source_sha256']!=fingerprint(rec['source']) or saved['question']!=t['question']:
                raise ValueError('Stale retrieval')
            t['retrieved']=saved['context']
        q['retrieved']=q['hop_targets'][-1]['retrieved']
    return rec


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','retrieve']);p.add_argument('--epoch',type=int,default=0)
    p.add_argument('--inspection',action='store_true')
    a=p.parse_args()
    prepare() if a.stage=='prepare' else retrieve(ROOT,a.epoch,a.inspection)
