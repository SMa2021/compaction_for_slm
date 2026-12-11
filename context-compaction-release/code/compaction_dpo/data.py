"""Import MuSiQue with explicit fixed retrieval and paragraph-disjoint source splits."""
from collections import defaultdict,Counter
import json
from pathlib import Path
from .core import fingerprint,sha,write,validate_data


def load_examples(path):
    text=Path(path).read_text()
    return json.loads(text) if text.lstrip().startswith('[') else [json.loads(s) for s in text.splitlines() if s.strip()]


def paragraph_groups(records):
    parents=list(range(len(records))); owner={}
    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]; i=parents[i]
        return i
    for i,r in enumerate(records):
        for ph in r['paragraph_hashes']:
            if ph in owner:
                a,b=find(i),find(owner[ph]); parents[a]=b
            else: owner[ph]=i
    groups=defaultdict(list)
    for i,r in enumerate(records): groups[find(i)].append(r)
    return list(groups.values())


def group_passage_sets(records):
    """Same exact public passages, irrespective of order/idx, get one shared memory."""
    groups=defaultdict(list); seen=set()
    for r in records:
        if r['id'] in seen: raise ValueError('Duplicate input question ID')
        seen.add(r['id'])
        groups[fingerprint(sorted(r['paragraph_hashes']))].append(r)
    merged=[]
    for key,rows in sorted(groups.items()):
        rows=sorted(rows,key=lambda r:r['id']); first=rows[0]
        qas=[q for r in rows for q in r['qas']]
        merged.append(dict(first,id=first['id'] if len(rows)==1 else 'passages-'+key,qas=qas,
            metadata=dict(first.get('metadata',{}),input_question_ids=[r['id'] for r in rows],
                question_count=len(qas),hops_per_question={r['id']:r.get('metadata',{}).get('hops') for r in rows})))
    return merged


def split_records(records,counts,seed):
    groups=paragraph_groups(records)
    groups.sort(key=lambda rs:fingerprint([seed,sorted(r['id'] for r in rs)]))
    result={}; cursor=0
    for split,count in counts.items():
        result[split]=[]
        while len(result[split])<count:
            if cursor>=len(groups): raise ValueError('Insufficient paragraph-disjoint groups; do not silently relax the split')
            group=groups[cursor]; cursor+=1
            gid=fingerprint(sorted({p for r in group for p in r['paragraph_hashes']}))
            available=sorted(group,key=lambda r:fingerprint([seed,r['id']]))
            take=min(count-len(result[split]),len(available))
            result[split].extend(dict(r,group_id=gid) for r in available[:take])
    return result


def prepare_musique(input_path,output,tokenizer,counts,retrieval_root=None,retrieval_budget=512,
                    retrieval_method='cached',max_source_tokens=6000,seed=20261120,include_aliases=False):
    from slm_baselines.common import public_input,render_context,fingerprint as legacy_fingerprint
    from tools.hop_memory_pilot_v2 import chunk_text
    from experiments.retrieval_memory.core import lexical_order,pack
    records=[]
    for e in load_examples(input_path):
        if not e.get('answerable',False): continue
        public=public_input(e); source=render_context(public['paragraphs'])
        source_tokens=len(tokenizer.encode(source,add_special_tokens=False))
        if source_tokens>max_source_tokens: continue
        if retrieval_method=='cached':
            if not retrieval_root: raise ValueError('Cached retrieval requires a root')
            path=Path(retrieval_root)/'retrieval'/f'{legacy_fingerprint(e["id"])}.json'
            if not path.exists(): continue
            cache=json.loads(path.read_text())
            if cache['id']!=e['id'] or cache['source_sha256']!=legacy_fingerprint(source): raise ValueError('Retrieval source mismatch')
            retrieved=cache['packed'][str(retrieval_budget)]['context']
        elif retrieval_method=='bm25':
            chunks=chunk_text(source,tokenizer)
            retrieved=pack(chunks,lexical_order(e['question'],chunks),tokenizer,retrieval_budget)['context']
        else: raise ValueError('Retrieval method must be explicit: cached or bm25')
        if len(tokenizer.encode(retrieved,add_special_tokens=False))>retrieval_budget: raise ValueError('Retrieval ceiling violated')
        answers=[e['answer'].strip()]
        if include_aliases: answers+=sorted({s.strip() for s in e.get('answer_aliases',[]) if s.strip() and s.strip()!=answers[0]})[:2]
        records.append({'id':e['id'],'source':source,'source_tokens':source_tokens,
            'paragraph_hashes':[fingerprint([p['title'],p['paragraph_text']]) for p in public['paragraphs']],
            'qas':[{'id':e['id'],'question':e['question'],'answers':answers,'retrieved':retrieved}],
            'metadata':{'dataset':'MuSiQue-Ans','hops':len(e['question_decomposition'])}})
    records=group_passage_sets(records)
    splits=split_records(records,counts,seed)
    data={'version':1,'splits':splits,
        'provenance':{'input':str(input_path),'input_sha256':sha(input_path),'candidate_sources':len(records),
            'candidate_questions':sum(len(r['qas']) for r in records),
            'questions_per_source_histogram':{str(k):v for k,v in sorted(Counter(len(r['qas']) for r in records).items())},
            'selected_question_counts':{s:sum(len(r['qas']) for r in rs) for s,rs in splits.items()},
            'source_definition':'Identical multiset of public paragraph title/text hashes; all associated questions are averaged, regardless of original paragraph order or indices.',
            'split_counts':counts,'split_seed':seed,'retrieval_method':retrieval_method,'retrieval_budget':retrieval_budget,
            'retrieval_root':str(retrieval_root) if retrieval_root else None,'include_aliases':include_aliases,
            'grouping':'Connected components of exact public paragraph title/text hashes; no paragraph crosses selected splits.',
            'scope':'Source splits within the supplied training/exploratory corpus; not an official untouched benchmark test.'}}
    validate_data(data)
    if Path(output).exists() and json.loads(Path(output).read_text())!=data: raise ValueError('Dataset output is already frozen')
    write(output,data)
    return data
