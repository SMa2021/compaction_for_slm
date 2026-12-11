"""Resumable small-batch online training with independent feedback arms."""
from pathlib import Path
import itertools
import math
import statistics as st

from compaction_dpo.core import ARMS,read,write,sha,fingerprint,frozen_json,validate_data
from compaction_dpo.engine import code_signature as legacy_signature,load_complete_rounds,verify_completion,preflight,evaluate
from compaction_dpo.modeling import Runtime
from .core import Config,select_records
from .labels import label_arm,check_replay


def config_from_file(path): return Config(**read(path)).validate()


def signature(cfg):
    result=legacy_signature(cfg)
    result['version']=4
    result['code'].update({str(p):sha(p) for p in sorted(Path('compaction_dpo_independent').glob('*.py'))})
    result.update(protocol='independent-v1',
        feedback='Each arm samples two own-policy summaries and has independent labels, pair eligibility, replay and updates.',
        length_objective='Judge: R-DPO with arm coefficient. NLL: prefer lower mean answer NLL + nll_length_price * memory/source ratio, then ordinary DPO with zero length margin.',
        batching='Generate/label own candidate pools for a source batch before updating either adapter; then refresh for the next source batch.',
        empty_policy='No explicit empty candidate. Empty/incomplete generations remain invalid; retrieval-only is a diagnostic baseline.',
        resume_checkpoint_sha256=sha(cfg.resume_checkpoint) if cfg.resume_checkpoint else None,
        initial_dev_cache_sha256=sha(cfg.initial_dev_cache) if cfg.initial_dev_cache else None)
    result['length_policy']['affects_preference_labels']={'judge':False,'nll':True}
    return result


def seal(directory):
    files={str(p.relative_to(directory)):sha(p) for p in directory.rglob('*') if p.is_file() and p!=directory/'COMPLETE.json'}
    write(directory/'COMPLETE.json',{'files':files})


def batch_completions(directory,total):
    completed=[]
    for i in range(total):
        p=directory/f'batch-{i:03d}'
        if not (p/'COMPLETE.json').exists(): break
        completed.append(verify_completion(p))
    if any((directory/f'batch-{i:03d}/COMPLETE.json').exists() for i in range(len(completed)+1,total)):
        raise ValueError('Non-contiguous completed batches')
    return completed


def initialize_dev_cache(cfg,initial,data,root):
    if not cfg.initial_dev_cache or (root/'initial-dev.json').exists(): return
    parent=read(cfg.initial_dev_cache)
    if parent['policies']!=initial['policies']: raise ValueError('Starting dev cache has different adapters')
    parent_manifest=read(Path(cfg.initial_dev_cache).parent.parent/'manifest.json')
    if parent_manifest['dataset_sha256']!=sha(cfg.dataset): raise ValueError('Starting cache has different data')
    if parent_manifest['model_config']!=read(cfg.model_config): raise ValueError('Starting cache has different frozen model')
    if any(sha(p)!=h for p,h in parent_manifest['code'].items()):
        raise ValueError('Starting dev cache requires unchanged legacy writer/reader runtime')
    ids={r['id'] for r in data['splits']['dev']}
    rows=[r for r in parent['records'] if r['source_id'] in ids]
    if {(r['source_id'],r['arm']) for r in rows}!={(sid,a) for sid in ids for a in ARMS}:
        raise ValueError('Missing starting dev cache sources')
    summary={a:{'sources':sum(r['arm']==a for r in rows),
        'mean_reader_nll':st.mean(r['reader_nll'] for r in rows if r['arm']==a),
        'ppl':math.exp(st.mean(r['reader_nll'] for r in rows if r['arm']==a)),
        'mean_retained_fraction':st.mean(r['retained_fraction'] for r in rows if r['arm']==a),
        'failures':sum(not r['generation']['valid'] for r in rows if r['arm']==a)} for a in ARMS}
    write(root/'initial-dev.json',{'policies':initial['policies'],'records':rows,'summary':summary,
        'round':cfg.round_offset-1,'parent_cache_sha256':sha(cfg.initial_dev_cache),
        'meaning':'Exact policy-matched starting baseline reused; subsets reaggregated, no new generations.'})


def finish_report(cfg):
    root=Path(cfg.output); completed=load_complete_rounds(root,cfg.rounds)
    report={'protocol':'independent-v1','complete':len(completed)==cfg.rounds,
        'completed_phase_rounds':len(completed),'configured_phase_rounds':cfg.rounds,
        'global_round_offset':cfg.round_offset,'config':cfg.to_dict(),
        'round_summaries':[read(root/f'round-{i:03d}/summary.json') for i in range(len(completed))],
        'manifest_sha256':sha(root/'manifest.json'),'test_evaluated':False}
    write(root/'run-report.json',report); return report


def run(cfg,stop_after_batches=None):
    import torch
    root=Path(cfg.output); root.mkdir(parents=True,exist_ok=True)
    data=select_records(read(cfg.dataset),cfg); validate_data(data)
    frozen_json(root/'manifest.json',signature(cfg))
    completed=load_complete_rounds(root,cfg.rounds)
    if len(completed)==cfg.rounds: return finish_report(cfg)
    runtime=Runtime(cfg); preflight(runtime,data,cfg)
    if cfg.resume_checkpoint:
        runtime.restore(cfg.resume_checkpoint)
        if any(group['lr']!=cfg.learning_rate for opt in runtime.optimizers.values() for group in opt.param_groups):
            raise ValueError('Restored optimizer learning rate differs from declared config')
    initial={'policies':{a:runtime.adapter_digest(a) for a in ARMS},
        'optimizer_steps':{a:sorted({int(s['step']) for s in opt.state.values()}) for a,opt in runtime.optimizers.items()},
        'selected_source_ids':{s:[r['id'] for r in rows] for s,rows in data['splits'].items()}}
    frozen_json(root/'initial.json',initial)
    probe=runtime.ids('Return a brief factual note.','Notes:'); target=runtime.tok.encode(' A factual note.',add_special_tokens=False)
    baseline=runtime.reference_logp(probe,target)
    frozen_json(root/'frozen-reference.json',{'prefix':probe,'target':target,'logp':baseline})
    initialize_dev_cache(cfg,initial,data,root)
    evaluate(runtime,data['splits']['dev'],cfg.round_offset-1,root/'initial-dev.json') if not completed else None
    if completed: runtime.restore(root/f'round-{len(completed)-1:03d}/checkpoint/training.pt')
    records={r['id']:r for r in data['splits']['train']}; order=list(records)
    batches=[order[i:i+cfg.rollout_sources_per_batch] for i in range(0,len(order),cfg.rollout_sources_per_batch)]
    processed=0
    for index in range(len(completed),cfg.rounds):
        global_index=cfg.round_offset+index; directory=root/f'round-{index:03d}'; directory.mkdir(parents=True,exist_ok=True)
        frozen_json(directory/'start.json',{'global_round_index':global_index,'policies':{a:runtime.adapter_digest(a) for a in ARMS},
            'sources':order,'batches':batches,'manifest_sha256':sha(root/'manifest.json')})
        done=batch_completions(directory,len(batches))
        if done: runtime.restore(directory/f'batch-{len(done)-1:03d}/checkpoint/training.pt')
        history={a:[] for a in ARMS}
        for earlier in range(index):
            for a in ARMS:
                history[a].extend(check_replay(p,a,cfg) for p in read(root/f'round-{earlier:03d}/fresh-{a}.json'))
        for a in ARMS: history[a].sort(key=lambda p:fingerprint([cfg.seed,global_index,a,'replay',p['id']]))
        fresh_counts={a:0 for a in ARMS}; replay_used={a:0 for a in ARMS}
        for j in range(len(done)):
            summary=read(directory/f'batch-{j:03d}/summary.json')
            for a in ARMS:
                fresh_counts[a]+=summary['arms'][a]['fresh_pairs']; replay_used[a]+=summary['arms'][a]['replay_pairs']
        for batch_index in range(len(done),len(batches)):
            d=directory/f'batch-{batch_index:03d}'; d.mkdir(parents=True,exist_ok=True)
            policies={a:runtime.adapter_digest(a) for a in ARMS}
            frozen_json(d/'start.json',{'policies':policies,'sources':batches[batch_index]})
            labels={a:[] for a in ARMS}
            # Finish sampling both pools before either adapter is updated.
            for a in ARMS:
                for sid in batches[batch_index]:
                    rec=records[sid]; p=d/'candidates'/a/(fingerprint(sid)+'.json')
                    if p.exists():
                        saved=read(p)
                        if saved['policy']!=policies[a] or saved['source_sha256']!=fingerprint(rec['source']): raise ValueError('Stale own-policy generation cache')
                    else:
                        cs=[]
                        for k in range(cfg.samples_per_arm):
                            print('INDEPENDENT_GENERATE_START',index,batch_index,a,sid,k,flush=True)
                            c=runtime.generate_memory(a,rec,global_index,k); cs.append(c)
                            print('INDEPENDENT_GENERATED',index,batch_index,a,sid,k,c['tokens'],c['valid'],flush=True)
                        saved={'policy':policies[a],'source_id':sid,'source_sha256':fingerprint(rec['source']),'candidates':cs}; write(p,saved)
                    lp=d/'labels'/a/(fingerprint(sid)+'.json')
                    if lp.exists():
                        labeled=read(lp)
                        if labeled['candidate_ids']!=[c['id'] for c in saved['candidates']]: raise ValueError('Stale independent labels')
                    else:
                        labeled=label_arm(runtime,rec,saved['candidates'],a,global_index,cfg); write(lp,labeled)
                    labels[a].append(labeled)
                    print('INDEPENDENT_LABEL',index,batch_index,a,sid,len(labeled['accepted']),flush=True)
            trained={}; arm_stats={}
            for a in ARMS:
                fresh=[p for label in labels[a] for p in label['accepted']]
                fresh_counts[a]+=len(fresh)
                desired=int(fresh_counts[a]*cfg.replay_fraction/(1-cfg.replay_fraction))
                replay=history[a][replay_used[a]:desired]; replay_used[a]+=len(replay)
                pairs=fresh+replay
                frozen_json(d/f'fresh-{a}.json',fresh); frozen_json(d/f'pairs-{a}.json',pairs)
                if pairs: trained[a]=runtime.train_pairs(a,pairs,records,global_index)
                else: trained[a]={'arm':a,'pairs':0,'updates':0,'losses':[],'reason':'No usable independent pairs; other arm continues.'}
                arm_stats[a]={'fresh_pairs':len(fresh),'replay_pairs':len(replay),'rejected_pairs':sum(len(l['rejected']) for l in labels[a]),
                    'empty_baseline_would_win':sum(l['empty_baseline_would_win'] for l in labels[a]),'updates':trained[a]['updates']}
            write(d/'training.json',trained)
            after=runtime.reference_logp(probe,target)
            if not math.isclose(baseline,after,abs_tol=1e-5): raise RuntimeError('Frozen reference changed')
            hashes=runtime.save(d/'checkpoint',cfg.lambdas)
            write(d/'summary.json',{'phase_round':index+1,'global_round':global_index+1,'batch':batch_index,
                'arms':arm_stats,'origin_policies':policies,'updated_policies':hashes,
                'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'frozen_reference_unchanged':True})
            seal(d); processed+=1
            print('INDEPENDENT_BATCH_COMPLETE',index,batch_index,arm_stats,flush=True)
            if stop_after_batches is not None and processed>=stop_after_batches: return finish_report(cfg)
        for a in ARMS:
            fresh=[p for j in range(len(batches)) for p in read(directory/f'batch-{j:03d}/fresh-{a}.json')]
            frozen_json(directory/f'fresh-{a}.json',fresh)
        dev=evaluate(runtime,data['splits']['dev'],global_index,directory/'dev.json')
        hashes=runtime.save(directory/'checkpoint',cfg.lambdas)
        summaries=[read(directory/f'batch-{j:03d}/summary.json') for j in range(len(batches))]
        write(directory/'summary.json',{'phase_round':index+1,'global_round':global_index+1,'dev':dev['summary'],
            'arms':{a:{'fresh_pairs':fresh_counts[a],'replay_pairs':replay_used[a],
                'updates':sum(s['arms'][a]['updates'] for s in summaries)} for a in ARMS},
            'updated_policies':hashes,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
            'frozen_reference_unchanged':True})
        seal(directory); print('INDEPENDENT_ROUND_COMPLETE',index,flush=True)
    return finish_report(cfg)


def validate_run(cfg):
    root=Path(cfg.output)
    if read(root/'manifest.json')!=signature(cfg): raise ValueError('Independent run signature changed')
    completed=load_complete_rounds(root,cfg.rounds)
    if len(completed)!=cfg.rounds: raise ValueError('Independent run incomplete')
    data=select_records(read(cfg.dataset),cfg); validate_data(data)
    expected=read(root/'initial.json')['policies']; train_ids={r['id'] for r in data['splits']['train']}
    for i in range(cfg.rounds):
        directory=root/f'round-{i:03d}'
        if read(directory/'start.json')['policies']!=expected: raise ValueError('Wrong policy at round start')
        for d in sorted(directory.glob('batch-*')):
            start=read(d/'start.json'); summary=read(d/'summary.json')
            if start['policies']!=expected: raise ValueError('Batch generations not refreshed after previous updates')
            for a in ARMS:
                candidates=[c for p in (d/'candidates'/a).glob('*.json') for c in read(p)['candidates']]
                if any(c['origin']!=a or c['source_id'] not in set(start['sources']) or c['policy_sha256']!=expected[a]
                       or c['round']!=cfg.round_offset+i for c in candidates):
                    raise ValueError('Cross-arm, evaluation-source or stale-policy candidate')
                for p in read(d/f'pairs-{a}.json'): check_replay(p,a,cfg)
            expected=summary['updated_policies']
        if expected!=read(directory/'summary.json')['updated_policies']: raise ValueError('Round policy mismatch')
    result={'passed':True,'phase_rounds':len(completed),'independent_pools':True,'independent_eligibility':True,
        'fresh_batch_policies':True,'test_evaluated':False,'judge_calibrated':False}
    write(root/'validation.json',result); return result
