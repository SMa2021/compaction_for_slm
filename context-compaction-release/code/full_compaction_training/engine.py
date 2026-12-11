"""One active fresh writer per run; checkpointed eight-source online updates."""
from pathlib import Path
import math
import statistics as st
import time

from compaction_dpo.core import (read, write, sha, fingerprint, frozen_json, writer_messages,
    make_pairs, quality_preference)
from compaction_dpo.modeling import Runtime
from compaction_dpo_branches.evaluation import answer
from judge_training import state
from judge_training.api import APIJudge
from .protocol import Config, blocks, judge_preference, mean_hop_nll, validate_partition
from .data import attach_retrieval


def label(runtime, record, candidates, cfg, index):
    selected=make_pairs(candidates,record['id'],index,cfg.seed,1)
    result={'source_id':record['id'],'candidates':[c['id'] for c in candidates],
        'valid_candidates':sum(c['valid'] for c in candidates),'accepted':[],'rejected':[]}
    for a,b in selected:
        if cfg.arm=='nll':
            scores={c['id']:mean_hop_nll(runtime,record,c['memory']) for c in (a,b)}
            costs={c['id']:scores[c['id']]['mean_nll']+cfg.nll_length_price*c['tokens']/record['source_tokens'] for c in (a,b)}
            verdict=quality_preference(a,b,-costs[a['id']],-costs[b['id']],cfg.preference_margin)
            verdict.update(signal='negative_mean_hop_nll_minus_ratio_price',costs=costs,hop_scores=scores,
                nll_length_price=cfg.nll_length_price)
            judgment=None
        else:
            judgment=runtime.judge_pair(record,a,b);verdict=judge_preference(judgment,a,b)
        prefix=runtime.ids(*writer_messages(record['source']))
        refs={c['id']:runtime.reference_logp(prefix,runtime.memory_tokens(c['memory'])) for c in (a,b)}
        pair={'id':fingerprint(['full-single-pass',cfg.arm,index,record['id'],a['id'],b['id']]),
            'source_id':record['id'],'a':a,'b':b,'labels':{'judge':verdict},'judge':judgment,
            'references':refs,'lambdas':cfg.lambdas,'feedback_arm':cfg.arm}
        result['accepted' if verdict['winner'] is not None else 'rejected'].append(pair)
    return result


def summarize(rows):
    def metrics(xs):
        if not xs:return {'sources':0}
        return {'sources':len(xs),'final_answer_ppl':math.exp(st.mean(r['final_answer_nll'] for r in xs)),
            'hop_average_ppl':math.exp(st.mean(r['hop_nll']['mean_nll'] for r in xs)),
            'f1':100*st.mean(st.mean(a['aliases']['answer_f1'] for a in r['answers']) for r in xs),
            'em':100*st.mean(st.mean(a['aliases']['answer_em'] for a in r['answers']) for r in xs),
            'mean_memory_tokens':st.mean(r['memory_tokens'] for r in xs),
            'mean_memory_source_ratio':st.mean(r['memory_tokens']/r['source_tokens'] for r in xs),
            'failures':sum(not r['generation']['valid'] for r in xs)}
    return {'all':metrics(rows),'by_panel':{p:metrics([r for r in rows if r['panel']==p]) for p in ('legacy16','fresh48')},
        'by_hop':{str(h):metrics([r for r in rows if r['hops']==h]) for h in (2,3,4)}}


def evaluate(runtime, data, root, shared, epoch, probe=False, available_seconds=None):
    directory=root/f'epoch-{epoch:03d}';name='inspection-dev' if probe else 'dev'
    policy=runtime.adapter_digest('judge');path=directory/(name+'.json')
    if path.exists():
        saved=read(path)
        if saved['policy']!=policy:raise ValueError('Stale evaluation')
        return saved
    legacy=set(data['provenance']['legacy_dev_ids']);records=data['splits']['dev']
    if probe:records=records[:2]+records[16:18]
    rows=[];started=time.monotonic()
    for rec in records:
        cached=directory/(name+'-cache')/(fingerprint(rec['id'])+'.json')
        if cached.exists():
            row=read(cached)
            if row['generation']['policy_sha256']!=policy:raise ValueError('Stale dev note')
        else:
            if available_seconds is not None and rows:
                elapsed=time.monotonic()-started
                projected=elapsed/len(rows)*(len(records)-len(rows))
                if elapsed+projected>available_seconds:
                    write(directory/'needs-evaluation-budget.json',{'allowed_seconds':available_seconds,
                        'projected_total_seconds':elapsed+projected,'completed_sources':len(rows),'required_sources':len(records)})
                    raise RuntimeError('Projected validation time exceeds 1:5; preserve partial evaluation for inspection')
            rec=attach_retrieval(rec,shared)
            generation=runtime.generate_memory('judge',rec,epoch,0,evaluation=True)
            memory=generation['memory'] if generation['valid'] else ''
            baseline_path=shared/'reader-baselines'/(fingerprint(rec)+'.json')
            if baseline_path.exists():baseline=read(baseline_path)
            else:
                baseline={'final_answer_nll':runtime.qa_nll(rec,''),'hop_nll':mean_hop_nll(runtime,rec,''),
                    'answers':[answer(runtime,q,'',shared/'baseline-answer-cache',q['aliases']) for q in rec['qas']]}
                write(baseline_path,baseline)
            row={'source_id':rec['id'],'panel':'legacy16' if rec['id'] in legacy else 'fresh48',
                'hops':rec['qas'][0]['hops'],'generation':generation,'source_tokens':rec['source_tokens'],
                'memory_tokens':generation['tokens'] if generation['valid'] else 0,
                'final_answer_nll':runtime.qa_nll(rec,memory),'hop_nll':mean_hop_nll(runtime,rec,memory),
                'answers':[answer(runtime,q,memory,directory/'answer-cache',q['aliases']) for q in rec['qas']],
                'retrieval_only':baseline}
            write(cached,row)
        rows.append(row);print('FULL_DEV',root.name,epoch,rec['id'],row['final_answer_nll'],flush=True)
    result={'policy':policy,'summary':summarize(rows),'records':rows,'seconds':time.monotonic()-started,
        'scope':'Four-case smoke diagnostic; not a 64-case evaluation' if probe else '64-source mixed panel; legacy16 repeatedly inspected, fresh48 separately reported',
        'writer_input':'Original full passages including titles, no question/answer/decomposition',
        'hop_metric_caution':'Oracle-conditioned local-hop PPL; distinct from final-answer-only PPL'}
    write(path,result);return result


def code_manifest(cfg):
    files=[]
    for folder in ('full_compaction_training','compaction_dpo','compaction_dpo_independent',
        'compaction_dpo_branches','judge_training','slm_baselines','experiments/retrieval_memory'):
        files+=list(Path(folder).glob('*.py'))
    files += [Path('tools/hop_memory_pilot_v2.py'),Path('tools/with_gpu_openai_key.py')]
    return {'protocol':'fresh-full-corpus-single-pass-v1','config':cfg.to_dict(),'dataset_sha256':sha(cfg.dataset),
        'model_config':read(cfg.model_config),'code':{str(p):sha(p) for p in sorted(files)},
        'initialization':'Fresh identical LoRA and empty Adam state. No old weights or replay loaded.',
        'training':'One visit per common ordered source; two own-policy samples, generate-label-train every eight sources; 250 sources per epoch.',
        'judge_ties':'Valid TIE, UNCERTAIN or disagreement between swapped orders prefers strictly shorter. Malformed/capped/transport failures supply no preference.',
        'nll':'Equal questions, equal H answer-token-normalized local/final NLLs plus 0.1 memory/source ratio; no second DPO length margin.',
        'validation':'16 legacy + 48 official-dev; old reserved16 never evaluated; all paragraph-disjoint from train.',
        'checkpoint_retention':'Atomic latest two batch checkpoints plus one checkpoint per completed epoch.'}


def run(cfg, through_epoch=0, inspection=False, api_budget=10.):
    import shutil
    cfg.validate();root=Path(cfg.output);root.mkdir(parents=True,exist_ok=True);shared=Path(cfg.dataset).parent
    data=read(cfg.dataset);validate_partition(data);frozen_json(root/'manifest.json',code_manifest(cfg))
    order=[r['id'] for r in data['splits']['train']];epochs=blocks(order,cfg.epoch_sources)
    records={r['id']:r for r in data['splits']['train']};runtime=Runtime(cfg)
    initial={'policy':runtime.adapter_digest('judge'),'initial_digest':runtime.initial_digest,
        'optimizer_state_entries':len(runtime.optimizers['judge'].state),'training_order_sha256':fingerprint(order)}
    if initial['optimizer_state_entries']:raise RuntimeError('Fresh Adam state required')
    frozen_json(root/'initial.json',initial)
    common=shared/'common-initialization.json'
    frozen_json(common,initial)
    api=APIJudge(cfg,root,api_budget) if cfg.arm=='gpt' else None
    if api:api.models();runtime.judge_pair=api.judge_pair
    probe=runtime.ids('Return a brief factual note.','Notes:');target=runtime.tok.encode(' A factual note.',add_special_tokens=False)
    reference=runtime.reference_logp(probe,target)
    frozen_json(shared/'frozen-reference.json',{'prefix':probe,'target':target,'logp':reference})
    progress=read(root/'progress.json') if (root/'progress.json').exists() else {'completed_batches':0,'completed_epochs':0,'training_seconds':0.,'validation_seconds':0.}
    checkpoints=sorted(p for p in (root/'checkpoints').glob('batch-*') if (p/'commit.json').exists())
    if checkpoints:
        # A checkpoint is the atomic commit point. Recover even if progress writing was interrupted.
        latest=checkpoints[-1];meta=read(latest/'commit.json')
        if sha(latest/'training.pt')!=meta['training_pt_sha256']:raise ValueError('Checkpoint integrity mismatch')
        state.restore(runtime,latest/'training.pt')
        progress=meta['progress'];write(root/'progress.json',progress)
    if inspection and progress['completed_batches']>=1:
        # A restart after committing the inspection update must not consume another batch.
        ei=(progress['last_source_index']-1)//cfg.epoch_sources
        dev=evaluate(runtime,data,root,shared,ei,probe=True)
        summary=read(root/'epoch-000/batch-000/summary.json')
        write(root/'INSPECTION_READY.json',{'progress':progress,'summary':summary,'dev_summary':dev['summary'],
            'scope':'First eight sources only. Stopped for inspection before the rest of the first 250-source epoch.'})
        return
    processed=0;global_batch=0
    for ei,ids in enumerate(epochs):
        if ei>through_epoch:break
        epoch_dir=root/f'epoch-{ei:03d}';epoch_dir.mkdir(parents=True,exist_ok=True)
        batches=blocks(ids,cfg.rollout_sources_per_batch)
        for bi,sids in enumerate(batches):
            global_batch+=1
            if global_batch<=progress['completed_batches']:continue
            start=time.monotonic();directory=epoch_dir/f'batch-{bi:03d}';policy=runtime.adapter_digest('judge')
            frozen_json(directory/'start.json',{'policy':policy,'sources':sids,'global_batch':global_batch})
            pairs=[];label_rows=[]
            for sid in sids:
                rec=attach_retrieval(records[sid],shared);cp=directory/'candidates'/(fingerprint(sid)+'.json')
                if cp.exists():
                    saved=read(cp)
                    if saved['policy']!=policy or saved['source_sha256']!=fingerprint(rec['source']):raise ValueError('Stale candidates')
                else:
                    cs=[]
                    for k in range(2):
                        print('FULL_GENERATE_START',cfg.arm,ei,bi,sid,k,flush=True)
                        cs.append(runtime.generate_memory('judge',rec,ei,k))
                        print('FULL_GENERATED',cfg.arm,ei,bi,sid,k,cs[-1]['tokens'],cs[-1]['valid'],flush=True)
                    saved={'policy':policy,'source_sha256':fingerprint(rec['source']),'candidates':cs};write(cp,saved)
                lp=directory/'labels'/(fingerprint(sid)+'.json')
                if lp.exists():labeled=read(lp)
                else:labeled=label(runtime,rec,saved['candidates'],cfg,ei);write(lp,labeled)
                label_rows.append(labeled);pairs+=labeled['accepted']
                print('FULL_LABELED',cfg.arm,ei,bi,sid,len(labeled['accepted']),flush=True)
            trained=runtime.train_pairs('judge',pairs,records,ei) if pairs else {'pairs':0,'updates':0,'losses':[]}
            write(directory/'training.json',trained)
            if not math.isclose(runtime.reference_logp(probe,target),reference,abs_tol=1e-5):raise RuntimeError('Frozen reference changed')
            seconds=time.monotonic()-start
            summary={'sources':sids,'fresh_pairs':len(pairs),'updates':trained['updates'],'training_seconds':seconds,
                'invalid_candidates':sum(2-l['valid_candidates'] for l in label_rows),
                'shorter_heuristic_pairs':sum(p['labels']['judge']['signal']=='shorter_on_indecision_or_order_disagreement' for p in pairs)}
            write(directory/'summary.json',summary)
            next_progress=dict(progress,completed_batches=global_batch,training_seconds=progress['training_seconds']+seconds,
                last_source_index=ei*cfg.epoch_sources+sum(len(b) for b in batches[:bi+1]),arm=cfg.arm)
            checkpoint=root/'checkpoints'/f'batch-{global_batch:06d}'
            state.save(runtime,checkpoint)
            write(checkpoint/'commit.json',{'progress':next_progress,'policy':runtime.adapter_digest('judge'),
                'training_pt_sha256':sha(checkpoint/'training.pt')})
            progress=next_progress;write(root/'progress.json',progress)
            for obsolete in sorted((root/'checkpoints').glob('batch-*'))[:-2]:shutil.rmtree(obsolete)
            write(directory/'COMPLETE.json',{'policy':runtime.adapter_digest('judge'),'summary_sha256':sha(directory/'summary.json')})
            processed+=1;print('FULL_BATCH_COMPLETE',cfg.arm,ei,bi,summary,flush=True)
            if inspection and processed>=1:
                dev=evaluate(runtime,data,root,shared,ei,probe=True)
                write(root/'INSPECTION_READY.json',{'progress':progress,'summary':summary,'dev_summary':dev['summary'],
                    'scope':'First eight sources only. Stopped for inspection before the rest of the first 250-source epoch.'})
                return
        if progress['completed_epochs']<=ei:
            spent=sum(read(p)['training_seconds'] for p in epoch_dir.glob('batch-*/summary.json'))
            dev=evaluate(runtime,data,root,shared,ei,available_seconds=spent*cfg.evaluation_time_ratio)
            state.save(runtime,epoch_dir/'checkpoint')
            progress.update(completed_epochs=ei+1,validation_seconds=progress['validation_seconds']+dev['seconds'])
            # Carry epoch completion into the latest recoverable commit as well.
            latest=sorted((root/'checkpoints').glob('batch-*'))[-1]
            commit=read(latest/'commit.json');commit['progress']=progress;write(latest/'commit.json',commit)
            write(root/'progress.json',progress)
            write(epoch_dir/'COMPLETE.json',{'sources':ids,'training_seconds':spent,'validation_seconds':dev['seconds'],
                'validation_training_ratio':dev['seconds']/spent,'summary':dev['summary']})
    write(root/'STOPPED_AT_INSPECTION_BOUNDARY.json',{'through_epoch':through_epoch,'progress':progress,
        'full_pass_complete':progress['completed_epochs']==len(epochs)})
