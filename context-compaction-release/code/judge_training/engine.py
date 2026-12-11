"""A single active writer, independent teacher feedback, and resumable online batches."""
from pathlib import Path
import math

from compaction_dpo.core import read,write,sha,fingerprint,frozen_json,validate_data
from compaction_dpo.engine import code_signature,load_complete_rounds,preflight
from compaction_dpo.modeling import Runtime
from compaction_dpo_independent.core import select_records
from compaction_dpo_independent.engine import seal,batch_completions
from compaction_dpo_branches.engine import answer_aliases
from .core import Config,parent_metadata,parent_dev_rows,parent_dev_summary
from .labels import label_arm,check_replay,TIE_POLICY
from . import state
from .evaluation import evaluate
from .api import APIJudge


def config_from_file(path):return Config(**read(path)).validate()


def signature(cfg):
    result=code_signature(cfg)
    files=list(Path('judge_training').glob('*.py'))+list(Path('compaction_dpo_independent').glob('*.py'))+list(Path('compaction_dpo_branches').glob('*.py'))
    files+=[Path('tools/ablate_nll_source_headings.py'),Path('compaction_dpo/data.py')]
    result['code'].update({str(p):sha(p) for p in sorted(files)})
    result.update(version=6,protocol='single-judge-online-v1',parent=parent_metadata(cfg),
        active_adapter='judge',nll_training='Paused; no trained NLL state is loaded, updated or exported.',
        feedback={'provider':cfg.provider,'model':cfg.api_model if cfg.provider!='local' else 'frozen adapter-disabled Qwen3.5-4B',
            'reasoning_effort':cfg.api_reasoning_effort if cfg.provider!='local' else 'disabled',
            'output':'Categorical A/B/TIE/UNCERTAIN with source-grounded reason; require swapped-order agreement.'},
        length_objective='Quality-only labels; fixed ratio-cost R-DPO coefficient inside the sigmoid.',
        replay='Fresh buffer per teacher branch; no imported parent labels. Later rounds replay only this branch.',
        evaluation='Same 16 exploratory dev sources, separately with and without source headings; frozen reader, fixed R512, final-answer PPL and greedy EM/F1.',
        evaluation_caution='Repeatedly used exploratory dev set; not an untouched generalization estimate.')
    result['tie_policy']=TIE_POLICY if cfg.prefer_shorter_on_tie else 'Discard ties'
    result['candidate_proposal']='Two independent own-policy samples with the unchanged synopsis prompt.'
    result['prior_api_ledgers']={p:sha(p) for p in cfg.api_prior_ledgers}
    return result


def finish_report(cfg):
    root=Path(cfg.output);complete=load_complete_rounds(root,cfg.rounds)
    report={'protocol':'single-judge-online-v1','complete':len(complete)==cfg.rounds,
        'completed_phase_rounds':len(complete),'configured_phase_rounds':cfg.rounds,'config':cfg.to_dict(),
        'round_summaries':[read(root/f'round-{i:03d}/summary.json') for i in range(len(complete))],
        'manifest_sha256':sha(root/'manifest.json'),'test_evaluated':False,'nll_training_paused':True}
    write(root/'run-report.json',report);return report


def run(cfg,stop_after_batches=None,api_budget_usd=None):
    import torch
    cfg.validate();root=Path(cfg.output);root.mkdir(parents=True,exist_ok=True)
    data=select_records(read(cfg.dataset),cfg);validate_data(data)
    manifest=signature(cfg);frozen_json(root/'manifest.json',manifest)
    completed=load_complete_rounds(root,cfg.rounds)
    if len(completed)==cfg.rounds:return finish_report(cfg)
    api=None
    if cfg.provider!='local':
        api=APIJudge(cfg,root,api_budget_usd);api.models()
    runtime=Runtime(cfg);preflight(runtime,data,cfg)
    restored=state.restore(runtime,cfg.parent_checkpoint)
    if restored['policy']!=manifest['parent']['policy_digest']:raise ValueError('Restored wrong judge parent')
    initial={'policy':restored['policy'],'optimizer_steps':restored['optimizer_steps'],
        'selected_source_ids':{s:[r['id'] for r in rows] for s,rows in data['splits'].items()}}
    frozen_json(root/'initial.json',initial)
    # Reproduce one exact cached parent score before any update; avoid re-generating the baseline.
    parent=read(cfg.parent_dev);rec=data['splits']['dev'][0]
    row=next(r for r in parent_dev_rows(parent) if r['source_id']==rec['id'])
    memory=row['generation']['memory'] if row['generation']['valid'] else ''
    if not math.isclose(runtime.qa_nll(rec,memory),row['reader_nll'],abs_tol=1e-5):raise ValueError('Parent reader NLL did not reproduce')
    frozen_json(root/'initial-dev.json',{'policy':restored['policy'],'parent_sha256':sha(cfg.parent_dev),
        'summary':parent_dev_summary(parent),'records':parent_dev_rows(parent)})
    probe=runtime.ids('Return a brief factual note.','Notes:');target=runtime.tok.encode(' A factual note.',add_special_tokens=False)
    base_logp=runtime.reference_logp(probe,target)
    frozen_json(root/'frozen-reference.json',{'prefix':probe,'target':target,'logp':base_logp})
    frozen_json(root/'preflight.json',{'passed':True,'parent_reader_nll_reproduced':True,'state':restored,
        'fresh_replay_buffer':True,'active_training_arm':'judge'})
    print('JUDGE_ONLY_PREFLIGHT_PASSED',restored,flush=True)
    if api:runtime.judge_pair=api.judge_pair
    if completed:state.restore(runtime,root/f'round-{len(completed)-1:03d}/checkpoint/training.pt')
    aliases=answer_aliases(data);records={r['id']:r for r in data['splits']['train']};order=list(records)
    batches=[order[i:i+cfg.rollout_sources_per_batch] for i in range(0,len(order),cfg.rollout_sources_per_batch)]
    processed=0
    for index in range(len(completed),cfg.rounds):
        global_index=cfg.round_offset+index;directory=root/f'round-{index:03d}';directory.mkdir(parents=True,exist_ok=True)
        frozen_json(directory/'start.json',{'global_round_index':global_index,'policy':runtime.adapter_digest('judge'),
            'sources':order,'batches':batches,'manifest_sha256':sha(root/'manifest.json')})
        done=batch_completions(directory,len(batches))
        if done:state.restore(runtime,directory/f'batch-{len(done)-1:03d}/checkpoint/training.pt')
        history=[check_replay(p,'judge',cfg) for i in range(index) for p in read(root/f'round-{i:03d}/fresh-judge.json')]
        history.sort(key=lambda p:fingerprint([cfg.seed,global_index,'judge','replay',p['id']]))
        fresh_count=sum(read(directory/f'batch-{j:03d}/summary.json')['fresh_pairs'] for j in range(len(done)))
        replay_used=sum(read(directory/f'batch-{j:03d}/summary.json')['replay_pairs'] for j in range(len(done)))
        for bi in range(len(done),len(batches)):
            d=directory/f'batch-{bi:03d}';d.mkdir(parents=True,exist_ok=True);policy=runtime.adapter_digest('judge')
            frozen_json(d/'start.json',{'policy':policy,'sources':batches[bi],'global_round_index':global_index})
            labels=[]
            for sid in batches[bi]:
                rec=records[sid];path=d/'candidates/judge'/(fingerprint(sid)+'.json')
                if path.exists():
                    saved=read(path)
                    if saved['policy']!=policy or saved['source_sha256']!=fingerprint(rec['source']):raise ValueError('Stale candidate cache')
                else:
                    cs=[]
                    for k in range(cfg.samples_per_arm):
                        print('JUDGE_ONLY_GENERATE_START',index,bi,sid,k,flush=True)
                        c=runtime.generate_memory('judge',rec,global_index,k);cs.append(c)
                        print('JUDGE_ONLY_GENERATED',index,bi,sid,k,c['tokens'],c['valid'],flush=True)
                    saved={'policy':policy,'source_id':sid,'source_sha256':fingerprint(rec['source']),'candidates':cs};write(path,saved)
                lp=d/'labels/judge'/(fingerprint(sid)+'.json')
                if lp.exists():
                    labeled=read(lp)
                    if labeled['candidate_ids']!=[c['id'] for c in saved['candidates']]:raise ValueError('Stale labels')
                else:
                    labeled=label_arm(runtime,rec,saved['candidates'],'judge',global_index,cfg);write(lp,labeled)
                labels.append(labeled);print('JUDGE_ONLY_LABEL',index,bi,sid,len(labeled['accepted']),flush=True)
            fresh=[p for label in labels for p in label['accepted']];fresh_count+=len(fresh)
            desired=int(fresh_count*cfg.replay_fraction/(1-cfg.replay_fraction))
            replay=history[replay_used:desired];replay_used+=len(replay);pairs=fresh+replay
            frozen_json(d/'fresh-judge.json',fresh);frozen_json(d/'pairs-judge.json',pairs)
            trained=runtime.train_pairs('judge',pairs,records,global_index) if pairs else {'arm':'judge','pairs':0,'updates':0,'losses':[]}
            write(d/'training.json',trained)
            if not math.isclose(runtime.reference_logp(probe,target),base_logp,abs_tol=1e-5):raise RuntimeError('Frozen reader/reference changed')
            updated=state.save(runtime,d/'checkpoint')
            write(d/'summary.json',{'phase_round':index+1,'global_round':global_index+1,'batch':bi,
                'fresh_pairs':len(fresh),'replay_pairs':len(replay),'rejected_pairs':sum(len(l['rejected']) for l in labels),
                'tie_shorter_pairs':sum(l.get('tie_shorter_accepted',0) for l in labels),
                'invalid_candidates':sum(cfg.samples_per_arm-l['valid_candidates'] for l in labels),
                'updates':trained['updates'],'origin_policy':policy,'updated_policy':updated,
                'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'frozen_reference_unchanged':True})
            seal(d);processed+=1;print('JUDGE_ONLY_BATCH_COMPLETE',index,bi,trained['updates'],flush=True)
            if stop_after_batches is not None and processed>=stop_after_batches:return finish_report(cfg)
        frozen_json(directory/'fresh-judge.json',[p for bi in range(len(batches)) for p in read(directory/f'batch-{bi:03d}/fresh-judge.json')])
        dev=evaluate(runtime,data['splits']['dev'],aliases,global_index,directory)
        updated=state.save(runtime,directory/'checkpoint')
        summaries=[read(directory/f'batch-{bi:03d}/summary.json') for bi in range(len(batches))]
        write(directory/'summary.json',{'phase_round':index+1,'global_round':global_index+1,'dev':dev['summary'],
            'fresh_pairs':fresh_count,'replay_pairs':replay_used,'updates':sum(s['updates'] for s in summaries),
            'tie_shorter_pairs':sum(s.get('tie_shorter_pairs',0) for s in summaries),
            'updated_policy':updated,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
            'frozen_reference_unchanged':True})
        seal(directory);print('JUDGE_ONLY_ROUND_COMPLETE',index,flush=True)
    return finish_report(cfg)


def validate_run(cfg):
    root=Path(cfg.output)
    if read(root/'manifest.json')!=signature(cfg):raise ValueError('Run signature changed')
    completed=load_complete_rounds(root,cfg.rounds)
    if len(completed)!=cfg.rounds:raise ValueError('Run incomplete')
    expected=read(root/'initial.json')['policy'];data=select_records(read(cfg.dataset),cfg);validate_data(data)
    train={r['id'] for r in data['splits']['train']}
    expected_order=[r['id'] for r in data['splits']['train']]
    for i in range(cfg.rounds):
        directory=root/f'round-{i:03d}';start=read(directory/'start.json')
        if start['policy']!=expected or start['sources']!=expected_order:raise ValueError('Wrong round origin or sources')
        for d in sorted(directory.glob('batch-*')):
            start=read(d/'start.json');summary=read(d/'summary.json')
            if start['policy']!=expected or not set(start['sources'])<=train:raise ValueError('Stale batch policy or evaluation-source leakage')
            candidates=[c for p in (d/'candidates/judge').glob('*.json') for c in read(p)['candidates']]
            if len(candidates)!=len(start['sources'])*cfg.samples_per_arm:raise ValueError('Incomplete source batch')
            if any(c['origin']!='judge' or c['source_id'] not in start['sources'] or c['policy_sha256']!=expected or
                   c['round']!=cfg.round_offset+i for c in candidates):raise ValueError('Foreign or stale candidates')
            for pair in read(d/'pairs-judge.json'):check_replay(pair,'judge',cfg)
            expected=summary['updated_policy']
        result=read(directory/'dev.json')
        if result['policy']!=expected or set(result['summary'])!={'with_headings','without_headings'}:raise ValueError('Wrong dev policy or missing ablation')
        if expected!=read(directory/'summary.json')['updated_policy']:raise ValueError('Wrong round checkpoint policy')
    report={'passed':True,'single_active_writer':True,'nll_training_paused':True,'fresh_batch_policies':True,
        'separate_teacher_replay':True,'phase_rounds':len(completed),'test_evaluated':False,'judge_calibrated':False}
    write(root/'validation.json',report);return report
