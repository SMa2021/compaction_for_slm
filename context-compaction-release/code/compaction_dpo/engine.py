"""Resumable generate → shared labels → two DPO updates → fresh dev evaluation."""
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import statistics as st

from .core import (ARMS,Config,READER,fingerprint,sha,read,write,validate_data,writer_messages,
                   make_pairs,quality_preference,judge_label,frozen_json)


def config_from_file(path): return Config(**read(path)).validate()


def code_signature(cfg):
    from slm_baselines.common import environment
    files=list(Path('compaction_dpo').glob('*.py'))+[Path('slm_baselines/modeling.py'),Path('slm_baselines/common.py')]
    return {'version':3,'config':cfg.to_dict(),'dataset_sha256':sha(cfg.dataset),
            'model_config':read(cfg.model_config),'packages':environment()['packages'],
            'code':{str(p):sha(p) for p in sorted(files)},
            'reference':'Fixed adapter-disabled prepared NF4 base; same precision/recipe for all rounds and arms.',
            'feedback':'Frozen Qwen judge gives categorical quality preferences; frozen Qwen reader supplies mean reference NLL. Neither evaluator is trained.',
            'length_objective':'Quality-only labels. Loss = softplus(-(beta * preferred-minus-rejected policy/reference log-ratio + lambda * preferred-minus-rejected retained/source token ratio)). R-DPO ratio-cost adaptation; identical regularizer in both arms.',
            'length_policy':{'memory_ceiling':cfg.memory_budget,'shorter_prompt_retries':cfg.max_length_retries,
                'generation_safety_allowance':cfg.max_new_tokens,'fixed_lambda':True,'affects_preference_labels':False},
            'judge_output':'reason followed by preference: A, B, TIE or UNCERTAIN; exact winner consistency across swapped orders required.',
            'reward_or_preference_model_trained':False,
            'qa_aggregation':'Per-answer-token NLL, averaged across target variants within each question, then equally across questions in a passage set.',
            'training':'Final notes plus EOS only; no thought traces; source-only compactor input.'}


def verify_completion(directory):
    complete=read(Path(directory)/'COMPLETE.json')
    for path,digest in complete['files'].items():
        if sha(Path(directory)/path)!=digest: raise ValueError(f'Completed round artifact changed: {path}')
    return complete


def load_complete_rounds(root,count):
    result=[]
    for i in range(count):
        d=Path(root)/f'round-{i:03d}'
        if not (d/'COMPLETE.json').exists(): break
        result.append(verify_completion(d))
    if any((Path(root)/f'round-{i:03d}/COMPLETE.json').exists() for i in range(len(result)+1,count)):
        raise ValueError('Non-contiguous completed rounds')
    return result


def label_source(runtime,record,candidates,index,lambdas,cfg):
    valid=[c for c in candidates if c['valid']]
    qualities={}; references={}
    s,u=writer_messages(record['source'],cfg.memory_budget); prefix=runtime.ids(s,u)
    baseline=runtime.qa_nll(record,'')
    for c in valid:
        nll=runtime.qa_nll(record,c['memory'])
        qualities[c['id']]={'quality':-nll,'reader_nll':nll,'gain_vs_retrieval':baseline-nll}
        references[c['id']]=runtime.reference_logp(prefix,runtime.memory_tokens(c['memory']))
        print('SCORE_CANDIDATE',index,record['id'],c['origin'],c['sample'],nll,flush=True)
    accepted=[]; rejected=[]
    for a,b in make_pairs(candidates,record['id'],index,cfg.seed,cfg.max_pairs_per_source):
        judge=runtime.judge_pair(record,a,b)
        labels={'nll':quality_preference(a,b,qualities[a['id']]['quality'],qualities[b['id']]['quality'],cfg.preference_margin)}
        if judge['valid']:
            labels['judge']=judge_label(a,b,judge['preference'])
        pair={'feedback_schema':'ordinal-v1','id':fingerprint([index,record['id'],a['id'],b['id']]),'source_id':record['id'],
              'round_created':index,'a':a,'b':b,'judge':judge,'qa_qualities':qualities,
              'references':{c['id']:references[c['id']] for c in (a,b)},'labels':labels,'lambdas':dict(lambdas)}
        if judge['valid'] and all(labels[arm]['winner'] is not None for arm in ARMS): accepted.append(pair)
        else: rejected.append(pair)
        print('LABEL_PAIR',index,record['id'],judge['valid'],{a:labels.get(a,{}).get('winner') for a in ARMS},flush=True)
    return {'source_id':record['id'],'candidate_ids':[c['id'] for c in candidates],
            'reference_baseline_nll':baseline,'accepted':accepted,'rejected':rejected,
            'valid_candidates':len(valid)}


def relabel_replay(pair,record,lambdas,cfg):
    """Refresh loss coefficients only: ordinal quality labels never change with length price."""
    if pair.get('feedback_schema')!='ordinal-v1': raise ValueError('Replay requires new ordinal labels; do not convert historical numerical scores')
    if any(pair['labels'][a]['winner'] is None for a in ARMS): return None
    return dict(pair,lambdas=dict(lambdas),replay_from_round=pair['round_created'])


def evaluate(runtime,records,index,path):
    policies={a:runtime.adapter_digest(a) for a in ARMS}
    if Path(path).exists():
        cached=read(path)
        if cached['policies']!=policies: raise ValueError('Stale evaluation cache')
        return cached
    results=[]
    for record in records:
        baseline=runtime.qa_nll(record,'')
        for arm in ARMS:
            c=runtime.generate_memory(arm,record,index,0,evaluation=True)
            memory=c['memory'] if c['valid'] else ''
            results.append({'source_id':record['id'],'arm':arm,'generation':c,
                'reader_nll':runtime.qa_nll(record,memory),'retrieval_only_nll':baseline,'memory_tokens':c['tokens'] if c['valid'] else 0,
                'retained_fraction':(c['tokens'] if c['valid'] else 0)/record['source_tokens']})
    summary={a:{'sources':sum(r['arm']==a for r in results),
        'mean_reader_nll':st.mean(r['reader_nll'] for r in results if r['arm']==a),
        'ppl':math.exp(st.mean(r['reader_nll'] for r in results if r['arm']==a)),
        'mean_retained_fraction':st.mean(r['retained_fraction'] for r in results if r['arm']==a),
        'failures':sum(not r['generation']['valid'] for r in results if r['arm']==a)} for a in ARMS}
    report={'round':index,'policies':policies,'summary':summary,'records':results,
            'meaning':'Fresh deterministic dev generations; QA NLL is a training-related diagnostic, not independent factuality.'}
    write(path,report); return report


def preflight(runtime,data,cfg):
    counts=validate_data(data)
    for split,records in data['splits'].items():
        for r in records:
            n=len(runtime.tok.encode(r['source'],add_special_tokens=False))
            if n!=r['source_tokens']: raise ValueError('Stored source token count differs from pinned tokenizer')
            s,u=writer_messages(r['source'],cfg.memory_budget)
            if len(runtime.ids(s,u))+max(cfg.max_new_tokens,cfg.eval_max_new_tokens)>cfg.max_sequence_tokens:
                raise ValueError('Full-source writer prompt overflows; no truncation permitted')
    return counts


def final_report(root,cfg,initial,completed):
    rounds=[read(Path(root)/f'round-{i:03d}/summary.json') for i in range(len(completed))]
    report={'complete':len(completed)==cfg.rounds,'rounds':len(completed),'configured_rounds':cfg.rounds,
            'config':cfg.to_dict(),'initial_adapters_sha256':initial,'round_summaries':rounds,
            'final_checkpoint':str(Path(root)/f'round-{len(completed)-1:03d}/checkpoint'),
            'test_evaluated':False,'purpose':'Implementation smoke/training artifacts; no claim of quality improvement from a small run.',
            'manifest_sha256':sha(Path(root)/'manifest.json')}
    write(Path(root)/'run-report.json',report); return report


def run(cfg,stop_after_round=None):
    import torch
    from .modeling import Runtime
    root=Path(cfg.output); root.mkdir(parents=True,exist_ok=True)
    data=read(cfg.dataset); validate_data(data)
    frozen_json(root/'manifest.json',code_signature(cfg))
    complete=load_complete_rounds(root,cfg.rounds)
    if len(complete)==cfg.rounds:
        report=read(root/'run-report.json') if (root/'run-report.json').exists() else final_report(root,cfg,read(root/'initial.json'),complete)
        print('ALREADY_COMPLETE',len(complete),flush=True); return report
    runtime=Runtime(cfg); counts=preflight(runtime,data,cfg)
    initial={'adapter_sha256':runtime.initial_digest,'trainable_parameters':runtime.trainable_parameters,'split_sources':counts}
    frozen_json(root/'initial.json',initial)
    lambdas=dict(cfg.lambdas)
    if complete: lambdas=runtime.restore(root/f'round-{len(complete)-1:03d}/checkpoint/training.pt')
    records={r['id']:r for r in data['splits']['train']}
    # Adapter-disabled reference check is independent of data labels and never includes a test source.
    probe_prefix=runtime.ids('Return a brief factual note.','Notes:')
    probe_target=runtime.tok.encode(' A factual note.',add_special_tokens=False)
    reference_value=runtime.reference_logp(probe_prefix,probe_target)
    frozen_json(root/'frozen-reference.json',{'prefix_ids':probe_prefix,'target_ids':probe_target,'logp':reference_value})
    evaluate(runtime,data['splits']['dev'],-1,root/'initial-dev.json') if not complete else None
    end=cfg.rounds if stop_after_round is None else min(cfg.rounds,stop_after_round)
    if end<=len(complete): raise ValueError('Requested stopping round has already completed')
    for index in range(len(complete),end):
        directory=root/f'round-{index:03d}'; directory.mkdir(parents=True,exist_ok=True)
        policies={a:runtime.adapter_digest(a) for a in ARMS}
        frozen_json(directory/'start.json',{'round':index,'policies':policies,'lambdas':lambdas,
            'training_source_ids':sorted(records),'manifest_sha256':sha(root/'manifest.json')})
        candidates=[]; labels=[]
        for record in records.values():
            path=directory/'candidates'/f'{fingerprint(record["id"])}.json'
            if path.exists():
                saved=read(path)
                if saved['policies']!=policies or saved['source_sha256']!=fingerprint(record['source']): raise ValueError('Stale rollout cache')
                cs=saved['candidates']
            else:
                cs=[runtime.generate_memory(a,record,index,k) for a in ARMS for k in range(cfg.samples_per_arm)]
                write(path,{'source_id':record['id'],'source_sha256':fingerprint(record['source']),
                            'policies':policies,'candidates':cs})
            candidates.extend(cs)
            print('ROLLOUT',index,record['id'],sum(c['valid'] for c in cs),'/',len(cs),flush=True)
        for record in records.values():
            cs=[c for c in candidates if c['source_id']==record['id']]
            path=directory/'labels'/f'{fingerprint(record["id"])}.json'
            if path.exists():
                result=read(path)
                if result['candidate_ids']!=[c['id'] for c in cs]: raise ValueError('Stale label cache')
            else:
                result=label_source(runtime,record,cs,index,lambdas,cfg); write(path,result)
            labels.append(result)
        fresh=[p for result in labels for p in result['accepted']]
        if not fresh:
            write(directory/'blocked.json',{'reason':'No common non-tied, order-consistent preference pairs',
                'sources':len(labels),'valid_candidates':sum(r['valid_candidates'] for r in labels),
                'note':'No fabricated labels or fallback winner. Inspect raw judgments and candidate completion.'})
            raise RuntimeError('No eligible shared pairs; inspect preserved labels')
        old=[]
        for earlier in range(index):
            for p in read(root/f'round-{earlier:03d}/fresh-pairs.json'):
                relabeled=relabel_replay(p,records[p['source_id']],lambdas,cfg)
                if relabeled is not None: old.append(relabeled)
        old.sort(key=lambda p:fingerprint([cfg.seed,index,'replay',p['id']]))
        n_replay=min(len(old),int(len(fresh)*cfg.replay_fraction/(1-cfg.replay_fraction)))
        pairs=fresh+old[:n_replay]
        frozen_json(directory/'fresh-pairs.json',fresh); frozen_json(directory/'train-pairs.json',pairs)
        trained={a:runtime.train_pairs(a,pairs,records,index) for a in ARMS}
        write(directory/'training.json',trained)
        dev=evaluate(runtime,data['splits']['dev'],index,directory/'dev.json')
        new_lambdas=dict(lambdas)
        after_ref=runtime.reference_logp(probe_prefix,probe_target)
        if not math.isclose(reference_value,after_ref,abs_tol=1e-5): raise RuntimeError('Frozen evaluator/reference changed')
        hashes=runtime.save(directory/'checkpoint',new_lambdas)
        summary={'round':index,'fresh_pairs':len(fresh),'replay_pairs':n_replay,'common_training_pair_ids':[p['id'] for p in pairs],
            'label_disagreements':sum(p['labels']['judge']['winner']!=p['labels']['nll']['winner'] for p in fresh),
            'rejected_pairs':sum(len(r['rejected']) for r in labels),
            'judge_verdict_counts':dict(Counter(p['judge']['preference'] if p['judge']['valid'] else 'INVALID' for r in labels for p in r['accepted']+r['rejected'])),
            'valid_candidates':sum(c['valid'] for c in candidates),'candidates':len(candidates),
            'origin_policies':policies,'updated_policies':hashes,'lambdas_before':lambdas,'lambdas_after':new_lambdas,
            'dev':dev['summary'],'frozen_reference_unchanged':True,
            'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
            'judge_calibration':'Unvalidated frozen categorical teacher; order consistency is not factuality calibration.'}
        write(directory/'summary.json',summary)
        files={str(p.relative_to(directory)):sha(p) for p in directory.rglob('*') if p.is_file() and p.name!='COMPLETE.json'}
        write(directory/'COMPLETE.json',{'round':index,'files':files,'checkpoint_adapters':hashes})
        complete.append(read(directory/'COMPLETE.json')); lambdas=new_lambdas
        print('ROUND_COMPLETE',index,json.dumps({'pairs':len(pairs),'policies':hashes}),flush=True)
    return final_report(root,cfg,initial,complete)


def validate_run(cfg):
    root=Path(cfg.output)
    if read(root/'manifest.json')!=code_signature(cfg): raise ValueError('Run signature changed')
    data=read(cfg.dataset); counts=validate_data(data); rounds=load_complete_rounds(root,cfg.rounds)
    if len(rounds)!=cfg.rounds: raise ValueError('Run incomplete')
    train_ids={r['id'] for r in data['splits']['train']}; dev_ids={r['id'] for r in data['splits']['dev']}
    previous=None
    for i in range(cfg.rounds):
        directory=root/f'round-{i:03d}'; start=read(directory/'start.json'); training=read(directory/'training.json')
        pairs=read(directory/'train-pairs.json'); candidates=list(itertools.chain.from_iterable(
            read(p)['candidates'] for p in (directory/'candidates').glob('*.json')))
        if previous is not None and start['policies']!=previous: raise ValueError('Rollouts did not use previous updated adapters')
        for c in candidates:
            if c['source_id'] not in train_ids or c['round']!=i or c['policy_sha256']!=start['policies'][c['origin']]:
                raise ValueError('Rollout source/round/policy mismatch')
            if c['valid'] and (not c['memory'] or c['hard_clipped'] or c['attempts'][-1]['hit_limit']): raise ValueError('Invalid retained memory')
            if c['valid'] and cfg.memory_budget is not None and c['tokens']>cfg.memory_budget: raise ValueError('Legacy memory ceiling exceeded')
        for a in ARMS:
            if [x['pair_id'] for x in training[a]['losses']]!=[x['pair_id'] for x in training[ARMS[0]]['losses']]:
                raise ValueError('Training arms did not see identical pairs/order')
            if training[a]['before_sha256']==training[a]['after_sha256']: raise ValueError('Adapter did not update')
            if not training[a]['inactive_adapter_unchanged']: raise ValueError('Cross-adapter update')
        if any(p['source_id'] not in train_ids for p in pairs): raise ValueError('Evaluation source entered training')
        if any(r['source_id'] not in dev_ids for r in read(directory/'dev.json')['records']): raise ValueError('Unexpected evaluation source')
        previous=read(directory/'summary.json')['updated_policies']
    result={'passed':True,'rounds':len(rounds),'split_sources':counts,'same_pair_sets':True,
        'fresh_current_policy_rollouts':True,'only_lora_updated':True,'checkpoint_integrity':True,
        'test_evaluated':False,'manifest_sha256':sha(root/'manifest.json'),
        'judge_validated':False,'meaning':'Engineering validation only; judge preferences and quality gains are not certified.'}
    write(root/'validation.json',result); return result
