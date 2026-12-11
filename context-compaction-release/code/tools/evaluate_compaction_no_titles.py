"""Matched inference-only heading ablation for the fresh 250/500-source writers."""
import argparse
import copy
import math
from pathlib import Path
import sys


def run(arm, sources, output):
    # Import the unchanged training/reader runtime from the archived working directory.
    sys.path.insert(0,str(Path.cwd()))
    from compaction_dpo.core import read, write, sha, fingerprint, frozen_json, writer_messages
    from compaction_dpo.modeling import Runtime
    from compaction_dpo.data import paragraph_groups
    from compaction_dpo_branches.evaluation import answer
    from full_compaction_training.protocol import Config, mean_hop_nll
    from full_compaction_training.data import attach_retrieval
    from full_compaction_training.engine import summarize
    from judge_training import state
    from tools.ablate_nll_source_headings import strip_source_headings
    # The comparison helper belongs to this phase, not the old archived trainer.
    import importlib.util
    helper_path=Path(__file__).with_name('rotate_compaction_blocks.py')
    spec=importlib.util.spec_from_file_location('comparison_helper',helper_path)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)

    if arm not in ('qwen','gpt','nll') or sources not in (250,500):raise ValueError('Explicit saved checkpoint required')
    root=Path('artifacts/full-compaction-20261125');directory=Path(output);directory.mkdir(parents=True,exist_ok=True)
    epoch=sources//250-1;parent=root/arm/f'epoch-{epoch:03d}'
    cfg=Config(**read(f'configs/full_compaction_{arm}_20261125.json')).validate()
    data=read(root/'data.json');baseline=read(parent/'dev.json');originals={r['source_id']:r for r in baseline['records']}
    checkpoint=parent/'checkpoint/training.pt'
    manifest={'protocol':'fresh-writer-no-titles-v1','arm':arm,'training_sources':sources,
        'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'baseline_sha256':sha(parent/'dev.json'),
        'policy':baseline['policy'],'dataset_sha256':sha(root/'data.json'),'config':cfg.to_dict(),
        'evaluator_sha256':sha(__file__),'heading_remover_sha256':sha('tools/ablate_nll_source_headings.py'),
        'comparison_helper_sha256':sha(helper_path),'sources':[r['id'] for r in data['splits']['dev']],
        'intervention':'Remove all 20 complete [number] title lines from writer input, preserving passage bodies and blank lines exactly. Retain no paragraph numbers.',
        'fixed':'Same checkpoint, synopsis prompt, greedy decoding, thinking off, seed, original R512 and answer/hop scoring as the titled run.',
        'retention_denominator':'Original titled source tokens, with a separate stripped-input denominator also reported.',
        'training':'None. Load checkpoint for inference only; never save adapter or optimizer.'}
    frozen_json(directory/'manifest.json',manifest)
    if (directory/'COMPLETE.json').exists():return read(directory/'results.json')
    runtime=Runtime(cfg);restored=state.restore(runtime,checkpoint)
    if restored['policy']!=baseline['policy']:raise ValueError('Wrong ablation checkpoint')
    first=attach_retrieval(data['splits']['dev'][0],root);existing=originals[first['id']]
    notes=existing['generation']['memory'] if existing['generation']['valid'] else ''
    if not math.isclose(runtime.qa_nll(first,notes),existing['final_answer_nll'],abs_tol=1e-5):raise ValueError('Frozen reader score did not reproduce')
    frozen_json(directory/'preflight.json',{'passed':True,'policy':restored['policy'],'frozen_reader_reproduced':True})
    rows=[]
    for rec in data['splits']['dev']:
        rec=attach_retrieval(rec,root);path=directory/'cases'/fingerprint(rec['id']);result_path=path/'result.json'
        if result_path.exists():
            row=read(result_path)
            if row['generation']['policy_sha256']!=baseline['policy']:raise ValueError('Stale no-title cache')
        else:
            stripped,removed=strip_source_headings(rec['source']);writer_rec=copy.deepcopy(rec)
            writer_rec['source']=stripped;writer_rec['source_tokens']=len(runtime.tok.encode(stripped,add_special_tokens=False))
            path.mkdir(parents=True,exist_ok=True);(path/'writer-input.txt').write_text(stripped)
            write(path/'removed-headings.json',removed)
            generation_path=path/'generation.json'
            if generation_path.exists():
                generation=read(generation_path)
                if generation['policy_sha256']!=baseline['policy'] or generation['attempts'][0]['prefix_sha256']!=fingerprint(runtime.ids(*writer_messages(stripped))):
                    raise ValueError('Wrong no-title generation prefix')
            else:
                print('NO_TITLES_START',arm,sources,rec['id'],flush=True)
                generation=runtime.generate_memory('judge',writer_rec,epoch,0,evaluation=True)
                write(generation_path,generation)
            memory=generation['memory'] if generation['valid'] else ''
            base=originals[rec['id']]
            row={'source_id':rec['id'],'panel':base['panel'],'hops':base['hops'],
                'generation':generation,'source_tokens':rec['source_tokens'],'writer_input_tokens':writer_rec['source_tokens'],
                'memory_tokens':generation['tokens'] if generation['valid'] else 0,
                'final_answer_nll':runtime.qa_nll(rec,memory),'hop_nll':mean_hop_nll(runtime,rec,memory),
                'retrieval_only':base['retrieval_only'],
                'answers':[answer(runtime,q,memory,directory/'answer-cache',q['aliases']) for q in rec['qas']],
                'writer_input_sha256':fingerprint(stripped)}
            write(result_path,row)
        (path/'generated-summary.txt').write_text(row['generation']['memory'])
        (path/'summary-used-by-reader.txt').write_text(row['generation']['memory'] if row['generation']['valid'] else '')
        rows.append(row)
        write(directory/'progress.json',{'arm':arm,'training_sources':sources,'completed':len(rows),'total':64,
            'failures':sum(not r['generation']['valid'] for r in rows)})
        print('NO_TITLES_CASE_COMPLETE',arm,sources,len(rows),rec['id'],row['generation']['valid'],row['final_answer_nll'],flush=True)
    if runtime.adapter_digest('judge')!=baseline['policy']:raise ValueError('Inference altered writer weights')
    current={r['source_id']:r for r in rows};records={r['id']:r for r in data['splits']['dev']};comparisons={}
    for panel,ids in (('all',list(records)),('legacy16',data['provenance']['legacy_dev_ids']),('fresh48',data['provenance']['fresh_dev_ids'])):
        groups=[[r['id'] for r in group] for group in paragraph_groups([records[s] for s in ids])]
        comparisons[panel]=helper.paired_comparison({s:current[s] for s in ids},{s:originals[s] for s in ids},groups,20261127)
    report={'arm':arm,'training_sources':sources,'policy':baseline['policy'],
        'with_titles':baseline['summary'],'without_titles':summarize(rows),'paired_without_minus_with':comparisons,
        'records':rows,'weights_unchanged':True,'no_training':True}
    write(directory/'results.json',report)
    write(directory/'COMPLETE.json',{'sources':64,'results_sha256':sha(directory/'results.json'),
        'checkpoint_unchanged':sha(checkpoint)==manifest['checkpoint_sha256'],'no_training':True})
    print('NO_TITLES_COMPLETE',arm,sources,report['without_titles'],flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=('qwen','gpt','nll'),required=True)
    parser.add_argument('--sources',type=int,choices=(250,500),required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();run(args.arm,args.sources,args.output)
