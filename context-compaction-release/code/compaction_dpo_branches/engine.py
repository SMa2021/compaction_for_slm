"""Separate parent states, per-arm round identities, and immutable batch resumes."""
from pathlib import Path
import copy
import math

from compaction_dpo.core import ARMS,read,write,sha,fingerprint,frozen_json,validate_data
from compaction_dpo.engine import load_complete_rounds,preflight
from compaction_dpo.modeling import Runtime
from compaction_dpo.data import load_examples
from compaction_dpo_independent.core import select_records
from compaction_dpo_independent.engine import signature as independent_signature,seal,batch_completions
from compaction_dpo_independent.labels import label_arm,check_replay
from .core import Config,parent_evidence,parent_replay
from .evaluation import baseline,evaluate


def config_from_file(path): return Config(**read(path)).validate()


def signature(cfg):
    result=independent_signature(cfg)
    result.update(version=5,protocol='independent-branches-v1',parents=parent_evidence(cfg),
        parent_replay='Import only pre-checkpoint own-arm independent pairs; recompute NLL cost labels at current price, skip ties.',
        round_identity='Each arm continues its own parent round offset for generation seeds and training order.',
        evaluation='Per-round canonical-answer PPL and greedy generated-answer EM/F1 on same dev sources; frozen reader and fixed R512.',
        answer_baseline_sha256=sha(cfg.answer_baseline_cache) if cfg.answer_baseline_cache else None)
    result['code'].update({str(p):sha(p) for p in sorted(Path('compaction_dpo_branches').glob('*.py'))})
    return result


def restore_parents(runtime,cfg):
    import torch
    from peft import set_peft_model_state_dict
    result={}
    for arm in ARMS:
        state=torch.load(cfg.parents[arm]['checkpoint'],map_location='cpu',weights_only=False)
        set_peft_model_state_dict(runtime.model,state['adapters'][arm],adapter_name=arm)
        runtime.optimizers[arm].load_state_dict(state['optimizers'][arm])
        result[arm]={'policy':runtime.adapter_digest(arm),
            'optimizer_steps':sorted({int(s['step']) for s in runtime.optimizers[arm].state.values()})}
        if any(g['lr']!=cfg.learning_rate for g in runtime.optimizers[arm].param_groups):
            raise ValueError('Parent optimizer learning rate differs from declared config')
        if arm=='judge':
            torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        del state
    return result


def answer_aliases(data):
    if sha(data['provenance']['input'])!=data['provenance']['input_sha256']: raise ValueError('Original panel changed')
    examples={e['id']:e for e in load_examples(data['provenance']['input'])}
    result={}
    for rec in data['splits']['dev']:
        for q in rec['qas']:
            example=examples[q['id']]
            if q['question']!=example['question'] or q['answers'][0]!=example['answer'].strip(): raise ValueError('QA identity mismatch')
            result[q['id']]=list(dict.fromkeys([example['answer'].strip()]+[a.strip() for a in example.get('answer_aliases',[]) if a.strip()]))
    return result


def finish_report(cfg):
    root=Path(cfg.output); completed=load_complete_rounds(root,cfg.rounds)
    report={'protocol':'independent-branches-v1','complete':len(completed)==cfg.rounds,
        'completed_phase_rounds':len(completed),'configured_phase_rounds':cfg.rounds,'config':cfg.to_dict(),
        'round_summaries':[read(root/f'round-{i:03d}/summary.json') for i in range(len(completed))],
        'manifest_sha256':sha(root/'manifest.json'),'test_evaluated':False}
    write(root/'run-report.json',report); return report


def run(cfg,stop_after_batches=None):
    import torch
    cfg.validate(); root=Path(cfg.output); root.mkdir(parents=True,exist_ok=True)
    data=select_records(read(cfg.dataset),cfg); validate_data(data)
    manifest=signature(cfg); frozen_json(root/'manifest.json',manifest)
    completed=load_complete_rounds(root,cfg.rounds)
    if len(completed)==cfg.rounds: return finish_report(cfg)
    runtime=Runtime(cfg);preflight(runtime,data,cfg)
    restored=restore_parents(runtime,cfg)
    if any(restored[a]['policy']!=manifest['parents'][a]['policy'] for a in ARMS): raise ValueError('Wrong restored parent adapter')
    initial={'policies':{a:restored[a]['policy'] for a in ARMS},
        'optimizer_steps':{a:restored[a]['optimizer_steps'] for a in ARMS},
        'selected_source_ids':{s:[r['id'] for r in rows] for s,rows in data['splits'].items()}}
    frozen_json(root/'initial.json',initial)
    records={r['id']:r for r in data['splits']['train']}; order=list(records)
    imported,replay_report=parent_replay(cfg,records)
    frozen_json(root/'parent-replay.json',imported);frozen_json(root/'parent-replay-report.json',replay_report)
    baseline(runtime,data,cfg,root); aliases=answer_aliases(data)
    probe=runtime.ids('Return a brief factual note.','Notes:'); target=runtime.tok.encode(' A factual note.',add_special_tokens=False)
    base_logp=runtime.reference_logp(probe,target)
    frozen_json(root/'frozen-reference.json',{'prefix':probe,'target':target,'logp':base_logp})
    # Verify the unchanged prepared frozen reader against each exact parent cache.
    for arm in ARMS:
        rec=data['splits']['dev'][0]
        row=next(r for r in read(root/'initial-dev.json')['records'] if r['source_id']==rec['id'] and r['arm']==arm)
        memory=row['generation']['memory'] if row['generation']['valid'] else ''
        if not math.isclose(runtime.qa_nll(rec,memory),row['reader_nll'],abs_tol=1e-5): raise ValueError('Parent reader NLL did not reproduce')
    frozen_json(root/'preflight.json',{'passed':True,'parent_reader_nll_reproduced':True,
        'per_arm_parent_states':restored,'replay':replay_report})
    print('BRANCH_PREFLIGHT_PASSED',restored,replay_report,flush=True)
    if completed:runtime.restore(root/f'round-{len(completed)-1:03d}/checkpoint/training.pt')
    batches=[order[i:i+cfg.rollout_sources_per_batch] for i in range(0,len(order),cfg.rollout_sources_per_batch)]
    processed=0
    for index in range(len(completed),cfg.rounds):
        indices={a:cfg.arm_index(a,index) for a in ARMS}; dround=root/f'round-{index:03d}';dround.mkdir(parents=True,exist_ok=True)
        frozen_json(dround/'start.json',{'global_round_indices':indices,'policies':{a:runtime.adapter_digest(a) for a in ARMS},
            'sources':order,'batches':batches,'manifest_sha256':sha(root/'manifest.json')})
        done=batch_completions(dround,len(batches))
        if done:runtime.restore(dround/f'batch-{len(done)-1:03d}/checkpoint/training.pt')
        history=copy.deepcopy(imported)
        for earlier in range(index):
            for a in ARMS:history[a].extend(check_replay(p,a,cfg) for p in read(root/f'round-{earlier:03d}/fresh-{a}.json'))
        for a in ARMS:
            # Repricing changes stored IDs, not the original replay selection key.
            history[a].sort(key=lambda p:fingerprint([cfg.seed,indices[a],a,'replay',p.get('replay_origin',{}).get('pair_id',p['id'])]))
        fresh_counts={a:0 for a in ARMS}; replay_used={a:0 for a in ARMS}
        for j in range(len(done)):
            summary=read(dround/f'batch-{j:03d}/summary.json')
            for a in ARMS:
                fresh_counts[a]+=summary['arms'][a]['fresh_pairs'];replay_used[a]+=summary['arms'][a]['replay_pairs']
        for bi in range(len(done),len(batches)):
            d=dround/f'batch-{bi:03d}'; d.mkdir(parents=True,exist_ok=True)
            policies={a:runtime.adapter_digest(a) for a in ARMS}
            frozen_json(d/'start.json',{'policies':policies,'sources':batches[bi],'global_round_indices':indices})
            labels={a:[] for a in ARMS}
            for a in ARMS:
                for sid in batches[bi]:
                    rec=records[sid]; path=d/'candidates'/a/(fingerprint(sid)+'.json')
                    if path.exists():
                        saved=read(path)
                        if saved['policy']!=policies[a] or saved['source_sha256']!=fingerprint(rec['source']):raise ValueError('Stale own-policy cache')
                    else:
                        cs=[]
                        for k in range(cfg.samples_per_arm):
                            print('BRANCH_GENERATE_START',index,bi,a,sid,k,flush=True)
                            c=runtime.generate_memory(a,rec,indices[a],k);cs.append(c)
                            print('BRANCH_GENERATED',index,bi,a,sid,k,c['tokens'],c['valid'],flush=True)
                        saved={'policy':policies[a],'source_id':sid,'source_sha256':fingerprint(rec['source']),'candidates':cs};write(path,saved)
                    lp=d/'labels'/a/(fingerprint(sid)+'.json')
                    if lp.exists():
                        labeled=read(lp)
                        if labeled['candidate_ids']!=[c['id'] for c in saved['candidates']]:raise ValueError('Stale labels')
                    else:
                        labeled=label_arm(runtime,rec,saved['candidates'],a,indices[a],cfg);write(lp,labeled)
                    labels[a].append(labeled)
                    print('BRANCH_LABEL',index,bi,a,sid,len(labeled['accepted']),flush=True)
            trained={}; arm_stats={}
            for a in ARMS:
                fresh=[p for label in labels[a] for p in label['accepted']];fresh_counts[a]+=len(fresh)
                desired=int(fresh_counts[a]*cfg.replay_fraction/(1-cfg.replay_fraction))
                replay=history[a][replay_used[a]:desired];replay_used[a]+=len(replay)
                pairs=fresh+replay
                frozen_json(d/f'fresh-{a}.json',fresh);frozen_json(d/f'pairs-{a}.json',pairs)
                trained[a]=runtime.train_pairs(a,pairs,records,indices[a]) if pairs else {'arm':a,'pairs':0,'updates':0,'losses':[]}
                arm_stats[a]={'fresh_pairs':len(fresh),'replay_pairs':len(replay),
                    'rejected_pairs':sum(len(l['rejected']) for l in labels[a]),'updates':trained[a]['updates']}
            write(d/'training.json',trained)
            if not math.isclose(runtime.reference_logp(probe,target),base_logp,abs_tol=1e-5):raise RuntimeError('Frozen reference changed')
            hashes=runtime.save(d/'checkpoint',cfg.lambdas)
            write(d/'summary.json',{'phase_round':index+1,'global_rounds':{a:indices[a]+1 for a in ARMS},'batch':bi,
                'arms':arm_stats,'origin_policies':policies,'updated_policies':hashes,
                'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'frozen_reference_unchanged':True})
            seal(d);processed+=1;print('BRANCH_BATCH_COMPLETE',index,bi,arm_stats,flush=True)
            if stop_after_batches is not None and processed>=stop_after_batches:return finish_report(cfg)
        for a in ARMS:frozen_json(dround/f'fresh-{a}.json',[p for bi in range(len(batches)) for p in read(dround/f'batch-{bi:03d}/fresh-{a}.json')])
        dev=evaluate(runtime,data,cfg,index,dround,aliases);hashes=runtime.save(dround/'checkpoint',cfg.lambdas)
        summaries=[read(dround/f'batch-{bi:03d}/summary.json') for bi in range(len(batches))]
        write(dround/'summary.json',{'phase_round':index+1,'global_rounds':{a:indices[a]+1 for a in ARMS},'dev':dev['summary'],
            'arms':{a:{'fresh_pairs':fresh_counts[a],'replay_pairs':replay_used[a],
                'updates':sum(s['arms'][a]['updates'] for s in summaries)} for a in ARMS},
            'updated_policies':hashes,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'frozen_reference_unchanged':True})
        seal(dround);print('BRANCH_ROUND_COMPLETE',index,flush=True)
    return finish_report(cfg)


def validate_run(cfg):
    root=Path(cfg.output)
    if read(root/'manifest.json')!=signature(cfg):raise ValueError('Branch signature changed')
    completed=load_complete_rounds(root,cfg.rounds)
    if len(completed)!=cfg.rounds:raise ValueError('Branch run incomplete')
    data=select_records(read(cfg.dataset),cfg);validate_data(data)
    records={r['id']:r for r in data['splits']['train']}
    expected_replay,replay_report=parent_replay(cfg,records)
    if read(root/'parent-replay.json')!=expected_replay or read(root/'parent-replay-report.json')!=replay_report:
        raise ValueError('Changed imported replay labels')
    expected=read(root/'initial.json')['policies'];allowed={a:{p['id'] for p in expected_replay[a]} for a in ARMS}
    for index in range(cfg.rounds):
        dround=root/f'round-{index:03d}'
        if read(dround/'start.json')['policies']!=expected:raise ValueError('Wrong round starting weights')
        for d in sorted(dround.glob('batch-*')):
            start=read(d/'start.json');summary=read(d/'summary.json')
            if start['policies']!=expected:raise ValueError('Wrong batch starting weights')
            for a in ARMS:
                candidates=[c for p in (d/'candidates'/a).glob('*.json') for c in read(p)['candidates']]
                if any(c['origin']!=a or c['source_id'] not in start['sources'] or c['policy_sha256']!=expected[a]
                    or c['round']!=cfg.arm_index(a,index) for c in candidates):raise ValueError('Wrong generation origin/round')
                fresh=read(d/f'fresh-{a}.json');fresh_ids={p['id'] for p in fresh}
                for p in read(d/f'pairs-{a}.json'):
                    check_replay(p,a,cfg)
                    if p['id'] not in fresh_ids|allowed[a]:raise ValueError('Unknown/future replay pair')
            expected=summary['updated_policies']
        for a in ARMS:allowed[a].update(p['id'] for p in read(dround/f'fresh-{a}.json'))
        if read(dround/'summary.json')['updated_policies']!=expected:raise ValueError('Wrong final policy')
    result={'passed':True,'phase_rounds':cfg.rounds,'independent_pools':True,'independent_eligibility':True,
        'fresh_batch_policies':True,'separate_parent_states':True,'repriced_parent_replay':True,'test_evaluated':False}
    write(root/'validation.json',result);return result
