"""Keep saved-parent baselines, frozen reader PPL, and generated-answer F1 aligned."""
import copy
import math
from pathlib import Path
import statistics as st

from compaction_dpo.core import ARMS,READER,read,write,fingerprint,reader_message
from slm_baselines.common import answer_scores,extract_answer


def answer(runtime,qa,memory,cache,aliases):
    prefix=runtime.ids(READER,reader_message(memory,qa))
    path=Path(cache)/(fingerprint([prefix,runtime.base_cfg['max_answer_tokens']])+'.json')
    if path.exists(): generation=read(path)
    else:
        with runtime.frozen(): generation=runtime._generate(READER,reader_message(memory,qa),runtime.base_cfg['max_answer_tokens'],runtime.cfg.seed,False)
        write(path,generation)
    if generation['prefix_sha256']!=fingerprint(prefix): raise ValueError('Answer prefix mismatch')
    prediction=extract_answer(generation['text'])
    return {'question_id':qa.get('id'),'question':qa['question'],'prediction':prediction,
        'canonical':answer_scores(prediction,qa['answers']),
        'aliases':answer_scores(prediction,aliases),'generation':generation}


def summarize(rows):
    return {a:{'sources':sum(r['arm']==a for r in rows),
        'mean_reader_nll':st.mean(r['reader_nll'] for r in rows if r['arm']==a),
        'ppl':math.exp(st.mean(r['reader_nll'] for r in rows if r['arm']==a)),
        'mean_retained_fraction':st.mean(r['retained_fraction'] for r in rows if r['arm']==a),
        'failures':sum(not r['generation']['valid'] for r in rows if r['arm']==a),
        'answer_f1':100*st.mean(st.mean(q['aliases']['answer_f1'] for q in r['answers']) for r in rows if r['arm']==a),
        'answer_em':100*st.mean(st.mean(q['aliases']['answer_em'] for q in r['answers']) for r in rows if r['arm']==a),
        'answer_cap_hits':sum(q['generation']['hit_limit'] for r in rows if r['arm']==a for q in r['answers'])} for a in ARMS}


def baseline(runtime,data,cfg,root):
    path=Path(root)/'initial-dev.json'
    policies={a:runtime.adapter_digest(a) for a in ARMS}
    if path.exists():
        result=read(path)
        if result['policies']!=policies: raise ValueError('Changed initial policies')
        return result
    saved_answers=read(cfg.answer_baseline_cache)['records'] if cfg.answer_baseline_cache else []
    rows=[]
    for arm in ARMS:
        parent=read(cfg.parents[arm]['dev'])
        if parent['policies'][arm]!=policies[arm]: raise ValueError('Starting cache has different arm policy')
        for rec in data['splits']['dev']:
            row=copy.deepcopy(next(r for r in parent['records'] if r['source_id']==rec['id'] and r['arm']==arm))
            memory=row['generation']['memory'] if row['generation']['valid'] else ''
            row['answers']=[]
            for qa in rec['qas']:
                previous=next((r for r in saved_answers if r['question_id']==qa.get('id') and
                    r['condition']==f'r{cfg.parents[arm]["round_offset"]}_{arm}_rag'),None)
                if previous:
                    if previous['generation']['prefix_sha256']!=fingerprint(runtime.ids(READER,reader_message(memory,qa))):
                        raise ValueError('Prior generated answer used different context')
                    row['answers'].append({k:previous[k] for k in ('question_id','question','prediction','canonical','aliases','generation')})
                else:
                    row['answers'].append(answer(runtime,qa,memory,Path(root)/'answer-cache',qa['answers']))
            rows.append(row)
    result={'policies':policies,'records':rows,'summary':summarize(rows),
        'meaning':'Per-arm policy-matched parent cache; cached answer prefixes verified. No writer generation.'}
    write(path,result);return result


def evaluate(runtime,data,cfg,phase,directory,aliases):
    directory=Path(directory); path=directory/'dev.json'
    policies={a:runtime.adapter_digest(a) for a in ARMS}
    if path.exists():
        result=read(path)
        if result['policies']!=policies: raise ValueError('Changed evaluation policies')
        return result
    rows=[]
    for rec in data['splits']['dev']:
        for arm in ARMS:
            cache=directory/'evaluation-cache'/arm/(fingerprint(rec['id'])+'.json')
            if cache.exists():
                row=read(cache)
                if row['generation']['policy_sha256']!=policies[arm]: raise ValueError('Stale dev note')
            else:
                generation=runtime.generate_memory(arm,rec,cfg.arm_index(arm,phase),0,evaluation=True)
                memory=generation['memory'] if generation['valid'] else ''
                row={'source_id':rec['id'],'arm':arm,'generation':generation,
                    'reader_nll':runtime.qa_nll(rec,memory),'retrieval_only_nll':runtime.qa_nll(rec,''),
                    'memory_tokens':generation['tokens'] if generation['valid'] else 0,
                    'retained_fraction':(generation['tokens'] if generation['valid'] else 0)/rec['source_tokens'],
                    'answers':[answer(runtime,q,memory,directory/'answer-cache',aliases[q['id']]) for q in rec['qas']]}
                write(cache,row)
            rows.append(row)
            print('BRANCH_DEV',phase,arm,rec['id'],row['reader_nll'],flush=True)
    result={'phase_round':phase+1,'global_rounds':{a:cfg.arm_index(a,phase)+1 for a in ARMS},
        'policies':policies,'summary':summarize(rows),'records':rows,
        'meaning':'Same exploratory dev sources, frozen reader, greedy answers, no abstention, identical R512. No reserved evaluation.'}
    write(path,result);return result
