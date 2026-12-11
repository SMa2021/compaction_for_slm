"""Small balanced MuSiQue training pilot; question-blind notes and reference likelihood."""
import argparse
from collections import defaultdict, Counter
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path
import random
import re
import statistics

from experiments.retrieval_memory import retrievers
from experiments.retrieval_memory.core import lexical_order, pack, rrf
from slm_baselines.common import environment, extract_answer, fingerprint, public_input, render_context, sha256_file, write_json
from slm_baselines.evaluate import ANSWER_SYSTEM, read_results
from slm_baselines.modeling import chat_ids, generate, load_model
from tools.mised_reader_likelihood import conditional_inputs, likelihood

DATA = Path('/home/gpuworker2/slm-compaction-baselines/data/musique/musique_ans_v1.0_train.jsonl')
ROOT = Path('artifacts/hop-memory-pilot-v2/musique')
SEED, PER_HOP, BUDGET = 20261119, 12, 1024
CONDITIONS = ('question_only','full','gold_support','rag_r1024','rag_r2048',
              'ordinary_m1024','aware_m1024','ordinary_m1024_r1024','aware_m1024_r1024')
TASK = 'Given a question, retrieve document passages that provide evidence for answering it.'
BASE_MEMORY = (
    'Write compact factual notes from all the documents for unknown future questions. '
    'Preserve important named entities, dates, quantities, identities and relationships. '
    'Keep cross-document links explicit when supported, without inventing connections. '
    'Do not use outside knowledge. You cannot see future questions. '
    'Hard ceiling: 1,024 tokens; aim for about 800 tokens. Use terse factual bullets, '
    'without a heading, introduction or repeated facts. Output only the notes.')
AWARE_MEMORY = (
    ' The answerer will also retrieve from these original documents using BM25 plus '
    'Qwen dense embeddings, reciprocal rank fusion and Qwen reranking of up to 20 '
    'candidates. Chunks are contiguous and at most 350 reader tokens. '
    'The total evidence ceiling is 2,048 tokens: these notes at most 1,024 and '
    'query-aware retrieval at most 1,024. Retrieval can find distinctive local facts '
    'but can miss distributed links and bridge entities. Allocate notes to complement '
    'that bounded retrieval while retaining essential facts. Retrieval is not perfect. '
    'You cannot perform retrieval while writing, and these notes are also tested alone.')


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def source_text(example):
    return render_context(public_input(example)['paragraphs'])


def graph_depth(example):
    ds=[]
    for i,step in enumerate(example['question_decomposition']):
        parents=[int(s)-1 for s in re.findall(r'#(\d+)',step['question'])]
        if any(j<0 or j>=i for j in parents):
            raise ValueError('Invalid/non-topological decomposition reference')
        ds.append(1+max((ds[j] for j in parents),default=0))
    return max(ds)


def target_texts(example):
    primary=example['answer'].strip()
    aliases=sorted({s.strip() for s in example.get('answer_aliases',[]) if s.strip() and s.strip()!=primary},
                   key=lambda s:fingerprint([SEED,s]))[:2]
    return [('canonical',primary)]+[(f'alias_{i+1}',s) for i,s in enumerate(aliases)]


def memory_prompt(kind,source,attempt):
    system=BASE_MEMORY+(AWARE_MEMORY if kind=='aware' else '')
    system+=' Return at most eight bullets, each at most two short sentences. Select rather than enumerate everything.'
    user='Documents:\n'+source+'\n\nWrite only the factual notes.'
    if attempt==1:
        system+=' Be especially concise: aim for 600 tokens, within the 1,024-token ceiling.'
    elif attempt==2:
        system+=' Aim for 400 tokens; keep all eight bullets very short.'
    elif attempt==3:
        user+='\nHard length reminder: return one factual paragraph of at most 220 words, within 1,024 tokens. Finish completely.'
    return system,user


def reader_user(memory,evidence,question):
    return f'Context:\nPersistent memory:\n{memory}\n\nDocument evidence:\n{evidence}\n\nQuestion: {question}\n\nShort answer:'


def context(example,condition,retrieval,memories):
    if condition=='question_only': return '',''
    if condition=='full': return '',source_text(example)
    if condition=='gold_support':
        return '',render_context([{k:p[k] for k in ('idx','title','paragraph_text')}
                                 for p in example['paragraphs'] if p['is_supporting']])
    if condition.startswith('rag_'): return '',retrieval['packed'][condition.rsplit('r',1)[1]]['context']
    kind=condition.split('_')[0]
    return memories[kind]['memory'],retrieval['packed']['1024']['context'] if '_r1024' in condition else ''


def chunk_text(source,tok,size=350):
    offsets=tok(source,add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
    chunks=[]; start=0
    while start<len(source):
        remaining=[(a,b) for a,b in offsets if b>start]
        end=remaining[min(size,len(remaining))-1][1]
        while len(tok.encode(source[start:end],add_special_tokens=False))>size: end-=1
        if end<=start: raise ValueError('Empty chunk')
        chunks.append({'idx':len(chunks),'start':start,'end':end,'title':'','paragraph_text':source[start:end]})
        start=end
    if ''.join(c['paragraph_text'] for c in chunks)!=source: raise ValueError('Source reconstruction failed')
    return chunks


def support_coverage(example,packed):
    offset=0; overlaps=0; total=0; complete=0; supports=0
    for p in example['paragraphs']:
        text=render_context([{k:p[k] for k in ('idx','title','paragraph_text')}])
        a,b=offset,offset+len(text)
        if p['is_supporting']:
            count=sum(max(0,min(b,y)-max(a,x)) for x,y in packed['spans'])
            total+=b-a; overlaps+=count; complete+=count==b-a; supports+=1
        offset=b+2
    return {'support_character_recall':overlaps/total,'complete_support_paragraph_recall':complete/supports,
            'note':'Literal source coverage, not semantic evidence sufficiency.'}


def prepare(tok,root):
    path=root/'panel.json'
    if path.exists():
        panel=json.loads(path.read_text())
    else:
        data=rows(DATA); pools={}
        for hop in (2,3,4):
            candidates=sorted([e for e in data if len(e['question_decomposition'])==hop and e['answerable']],
                              key=lambda e:fingerprint([SEED,e['id']]))[:120]
            pools[hop]=[(len(tok.encode(source_text(e),add_special_tokens=False)),e) for e in candidates]
        lo=max(min(n for n,_ in xs) for xs in pools.values())
        hi=min(max(n for n,_ in xs) for xs in pools.values())
        common=sorted(n for xs in pools.values() for n,_ in xs if lo<=n<=hi)
        targets=[common[int((i+.5)*len(common)/PER_HOP)] for i in range(PER_HOP)]
        panel=[]
        for hop in (2,3,4):
            available=[(n,e) for n,e in pools[hop] if lo<=n<=hi]
            for target in targets:
                n,e=min(available,key=lambda x:(abs(x[0]-target),fingerprint([SEED,x[1]['id']])))
                available=[(m,r) for m,r in available if r['id']!=e['id']]
                panel.append(dict(e,pilot_source_tokens=n,pilot_hops=hop,pilot_depth=graph_depth(e)))
        write_json(path,panel)
    if len(panel)!=36 or Counter(e['pilot_hops'] for e in panel)!={2:12,3:12,4:12}:
        raise ValueError('Balanced panel changed')
    identity={'panel_sha256':sha256_file(path),'ids':[e['id'] for e in panel]}
    frozen=root/'panel-identity.json'
    if frozen.exists() and json.loads(frozen.read_text())!=identity:
        raise ValueError('Frozen panel content changed')
    write_json(frozen,identity)
    lengths=[]
    for e in panel:
        src=source_text(e)
        for kind in ('ordinary','aware'):
            for attempt in range(4):
                s,u=memory_prompt(kind,src,attempt)
                count=len(chat_ids(tok,s,u))
                if count+1152>32768: raise ValueError('Compressor overflow')
                lengths.append(count)
        for _,target in target_texts(e):
            prefix=chat_ids(tok,ANSWER_SYSTEM,reader_user('',src,e['question']))
            conditional_inputs(prefix,tok.encode(target,add_special_tokens=False),32768)
    plan={'questions':36,'split':'train','per_hop':12,'expected_memories':72,
          'conditions':CONDITIONS,'expected_canonical_scores':36*len(CONDITIONS),
          'expected_all_wording_scores':sum(len(target_texts(e)) for e in panel)*len(CONDITIONS),
          'max_memory_prompt_tokens':max(lengths),'memory_ceiling':BUDGET,
          'selection':'hash candidate pools and matched source-length quantiles; no performance selection',
          'by_hop':{str(h):{'n':12,'mean_source_tokens':statistics.mean(e['pilot_source_tokens'] for e in panel if e['pilot_hops']==h),
                    'depth_counts':dict(Counter(e['pilot_depth'] for e in panel if e['pilot_hops']==h))} for h in (2,3,4)},
          'scope':'Small exploratory training pilot; intended hops are not proof of model reasoning. Source-linked questions may share facts.'}
    write_json(root/'plan.json',plan)
    return panel,plan


@contextmanager
def retrieval_task():
    old=retrievers.TASK; retrievers.TASK=TASK
    try: yield
    finally: retrievers.TASK=old


def retrieve(panel,tok,root,specs):
    import torch
    cache='artifacts/retrieval-memory-models/cache'
    dense=retrievers.Dense(specs['dense'],cache)
    with retrieval_task():
        for e in panel:
            path=root/'retrieval'/f'{fingerprint(e["id"])}.json'
            if path.exists(): continue
            chunks=chunk_text(source_text(e),tok)
            dv,dc=dense.encode([c['paragraph_text'] for c in chunks])
            qv,qc=dense.encode([e['question']],queries=True)
            dense_order=sorted(range(len(chunks)),key=lambda i:(-float((dv@qv[0])[i]),i))
            hybrid=rrf(lexical_order(e['question'],chunks),dense_order)
            write_json(root/'dense'/f'{fingerprint(e["id"])}.json',
                       {'chunks':chunks,'hybrid':hybrid,'dense_cost':dc,'query_cost':qc})
    del dense; torch.cuda.empty_cache()
    reranker=retrievers.Reranker(specs['reranked'],cache)
    with retrieval_task():
        for e in panel:
            path=root/'retrieval'/f'{fingerprint(e["id"])}.json'
            if path.exists(): continue
            d=json.loads((root/'dense'/f'{fingerprint(e["id"])}.json').read_text())
            cs=d['hybrid'][:20]
            scores,cost=reranker.scores(e['question'],[d['chunks'][i]['paragraph_text'] for i in cs])
            order=sorted(cs,key=lambda i:(-scores[cs.index(i)],cs.index(i)))+d['hybrid'][20:]
            packed={str(b):pack(d['chunks'],order,tok,b) for b in (1024,2048)}
            # Attribution labels enter only after the ranking and packing are frozen.
            for v in packed.values(): v['support']=support_coverage(e,v)
            write_json(path,{'id':e['id'],'source_sha256':fingerprint(source_text(e)),
                            'ranking':order,'packed':packed,'reranker_cost':cost})
            print('RETRIEVED',e['id'],flush=True)


def get_memories(e,root):
    return {k:json.loads((root/'memories'/f'{fingerprint([e["id"],k])}.json').read_text()) for k in ('ordinary','aware')}


def make_memories(panel,model,tok,cfg,root):
    for e in panel:
        for kind in ('ordinary','aware'):
            path=root/'memories'/f'{fingerprint([e["id"],kind])}.json'
            if path.exists():
                old=json.loads(path.read_text())
                if old['source_sha256']!=fingerprint(source_text(e)) or old['tokens']>1024:
                    raise ValueError('Memory identity/ceiling changed')
                continue
            attempts=[]
            for i in range(4):
                s,u=memory_prompt(kind,source_text(e),i)
                g=generate(model,tok,s,u,1152,cfg['max_input_tokens'])
                text=extract_answer(g['text']); count=len(tok.encode(text,add_special_tokens=False))
                attempts.append({'attempt':i,'system':s,'user_tail':u[-400:], 'generation':g,'retained_tokens_if_accepted':count})
                write_json(root/'attempts'/f'{fingerprint([e["id"],kind])}.json',attempts)
                if text and count<=BUDGET and not g['hit_output_limit']:
                    write_json(path,{'id':e['id'],'kind':kind,'source_sha256':fingerprint(source_text(e)),
                        'memory':text,'tokens':count,'hard_clipped':False,'attempts':attempts})
                    print('MEMORY',e['id'],kind,count,'attempt',i,flush=True)
                    break
            else: raise ValueError(f'Memory ceiling failed: {e["id"]}/{kind}')


def score(panel,model,tok,cfg,root,canonical_only=False):
    old=read_results(root/'likelihoods.jsonl'); done={r['id'] for r in old}
    if len(done)!=len(old): raise ValueError('Duplicate scores')
    with (root/'likelihoods.jsonl').open('a',buffering=1) as stream:
        for e in panel:
            retrieval=json.loads((root/'retrieval'/f'{fingerprint(e["id"])}.json').read_text())
            if retrieval['source_sha256']!=fingerprint(source_text(e)):
                raise ValueError('Retrieval belongs to a different source')
            mem=get_memories(e,root)
            for c in CONDITIONS:
                memory,evidence=context(e,c,retrieval,mem)
                prefix=chat_ids(tok,ANSWER_SYSTEM,reader_user(memory,evidence,e['question']))
                for family,target in target_texts(e):
                    if canonical_only and family!='canonical': continue
                    key=e['id']+'/'+c+'/'+family
                    if key in done: continue
                    target_ids=tok.encode(target,add_special_tokens=False)
                    g=likelihood(model,prefix,target_ids,cfg['max_input_tokens'])
                    row={'id':key,'question_id':e['id'],'hops':e['pilot_hops'],'depth':e['pilot_depth'],
                         'condition':c,'target_family':family,'target_text':target,'prefix_sha256':fingerprint(prefix),
                         'prefix_tokens':len(prefix),'memory_tokens':len(tok.encode(memory,add_special_tokens=False)),
                         'evidence_tokens':len(tok.encode(evidence,add_special_tokens=False)),**g}
                    stream.write(json.dumps(row,ensure_ascii=False)+'\n'); done.add(key)
                    print('SCORED',len(done),key,flush=True)
                    write_json(root/'progress.json',{'scores':len(done),'last':key})


def bootstrap(ds):
    rng=random.Random(SEED)
    boot=sorted(statistics.mean(rng.choices(ds,k=len(ds))) for _ in range(2000))
    return {'mean_difference':statistics.mean(ds),'ci95':[boot[50],boot[1950]],
            'n':len(ds),'unit':'question','limitation':'Exploratory small sample; questions may share source facts; unadjusted intervals.'}


def report(root,panel,plan):
    raw=rows(root/'likelihoods.jsonl') if (root/'likelihoods.jsonl').exists() else []
    expected={(e['id'],c,f) for e in panel for c in CONDITIONS for f,_ in target_texts(e)}
    by={(r['question_id'],r['condition'],r['target_family']):r for r in raw}
    if len(by)!=len(raw) or not set(by)<=expected: raise ValueError('Unexpected/duplicate likelihood coverage')
    metrics={}; paired={}
    for h in (0,2,3,4):
        ids=[e['id'] for e in panel if h==0 or e['pilot_hops']==h]
        for c in CONDITIONS:
            rs=[by[i,c,'canonical'] for i in ids if (i,c,'canonical') in by]
            if not rs: continue
            n=statistics.mean(r['mean_nll'] for r in rs)
            metrics[f'{h}/{c}']={'n':len(rs),'mean_question_nll':n,'question_ppl':math.exp(n),
                'pooled_ppl':math.exp(sum(r['sum_nll'] for r in rs)/sum(r['target_tokens'] for r in rs))}
            if c!='rag_r2048':
                ds=[by[i,c,'canonical']['mean_nll']-by[i,'rag_r2048','canonical']['mean_nll']
                    for i in ids if (i,c,'canonical') in by and (i,'rag_r2048','canonical') in by]
                if ds: paired[f'{h}/{c} minus rag_r2048']=bootstrap(ds)
    alias_metrics={}
    for c in CONDITIONS:
        values=[]
        for e in panel:
            fs=[f for f,_ in target_texts(e)]
            if all((e['id'],c,f) in by for f in fs):
                values.append(statistics.mean(by[e['id'],c,f]['mean_nll'] for f in fs))
        if values: alias_metrics[c]={'n':len(values),'canonical_plus_alias_mean_nll':statistics.mean(values)}
    complete=set(by)==expected
    result={'complete':complete,'scores':len(raw),'expected':len(expected),'metrics':metrics,'paired':paired,
            'wording_sensitivity':alias_metrics,'plan':plan}
    write_json(root/'summary.json',result)
    lines=['# Balanced-hop MuSiQue training pilot','',f'Complete: {complete}; scores {len(raw)}/{len(expected)}.',
        '', 'Canonical reference answers; lower NLL/PPL is better. This is a small training pilot, not a powered hop-effect test.',
        '', '| Hops (0 = all) | Context | n | Mean NLL | Question PPL |','|---|---|---:|---:|---:|']
    for k,m in metrics.items():
        h,c=k.split('/')
        lines.append(f'| {h} | {c} | {m["n"]} | {m["mean_question_nll"]:.4f} | {m["question_ppl"]:.4f} |')
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    if complete:
        for e in panel:
            for m in get_memories(e,root).values():
                if m['hard_clipped'] or m['tokens']>1024 or not m['memory']: raise ValueError('Invalid retained memory')
        for r in raw:
            if len(r['token_nll'])!=r['target_tokens'] or not all(math.isfinite(x) and x>=0 for x in r['token_nll']):
                raise ValueError('Invalid scored losses')
            if not math.isclose(sum(r['token_nll']),r['sum_nll'],rel_tol=1e-12): raise ValueError('Loss aggregate mismatch')
        write_json(root/'validation.json',{'complete':True,'scores':len(raw),'canonical_scores':324,'memories':72,
                   'source_labels_excluded_from_memory':True,'no_clipping':True,'score_sha256':sha256_file(root/'likelihoods.jsonl')})
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('plan','retrieve','smoke','run','report'),default='run')
    a=p.parse_args(); root=ROOT; root.mkdir(parents=True,exist_ok=True)
    with (root/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=json.loads(Path('configs/mised_qwen35_4b.json').read_text())
        specs=json.loads(Path('artifacts/retrieval-memory-models/models.json').read_text())
        sources=[__file__,'slm_baselines/modeling.py','slm_baselines/common.py','slm_baselines/evaluate.py',
                 'tools/mised_reader_likelihood.py','experiments/retrieval_memory/core.py','experiments/retrieval_memory/retrievers.py']
        signature={'dataset_sha256':sha256_file(DATA),'config':cfg,'retrieval_models':specs,
                   'retrieval_task':TASK,'packages':environment()['packages'],'per_hop':PER_HOP,'seed':SEED,
                   'sources':{f:sha256_file(f) for f in sources},'reader_system':ANSWER_SYSTEM,
                   'reuse_provenance_sha256':sha256_file(root/'reuse-provenance.json'),
                   'amendment':'Use the original eight-bullet fallback as the shared first prompt, based on length failures only.'}
        manifest=root/'manifest.json'
        if manifest.exists() and json.loads(manifest.read_text())!=signature: raise ValueError('Pilot signature changed')
        write_json(manifest,signature)
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(cfg['model'],revision=cfg['revision'])
        panel,plan=prepare(tok,root)
        print('PLAN',json.dumps({k:v for k,v in plan.items() if k!='by_hop'}),flush=True)
        if a.stage=='plan': return
        if a.stage=='retrieve': retrieve(panel,tok,root,specs); return
        if a.stage=='report': print(json.dumps(report(root,panel,plan)['complete'])); return
        model,tok=load_model(cfg)
        check=likelihood(model,tok.encode('The year was',add_special_tokens=False),
                         tok.encode(' 1960.',add_special_tokens=False),cfg['max_input_tokens'],full_logits_check=True)
        write_json(root/'alignment-check.json',check)
        selected=([next(e for e in panel if e['pilot_hops']==h) for h in (2,4)] if a.stage=='smoke' else panel)
        make_memories(selected,model,tok,cfg,root)
        score(selected,model,tok,cfg,root,canonical_only=a.stage=='smoke')
        result=report(root,panel,plan)
        print('COMPLETE' if result['complete'] else 'SMOKE_COMPLETE',flush=True)


if __name__=='__main__': main()
