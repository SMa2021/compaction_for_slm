"""Score existing LoRA checkpoint trajectories on the protected development49."""
import argparse
import math
import os
from pathlib import Path
import statistics as st
import sys
import subprocess
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
SNAPSHOT = PROJECT/'artifacts/full-compaction-20261125/source-snapshot'
if SNAPSHOT.is_dir():
    sys.path.insert(0, str(SNAPSHOT))

from compaction_dpo.core import read, write, sha, fingerprint, frozen_json, READER, reader_message, writer_messages

ROOT = PROJECT/'artifacts/full-compaction-20261125'
NAME = 'clean-dev49-loras-20261204'


def definitions():
    rows = [('qwen', 1500, 'qwen-1500-20261202/qwen-strict/epoch-005'),
        ('gpt', 1000, 'feedback-1000-20261129/gpt-strict/epoch-003'),
        ('nll', 1000, 'feedback-1000-20261129/nll-weighted/epoch-003'),
        ('gpt', 750, 'feedback-revision-20261128/gpt-strict/epoch-002'),
        ('nll', 750, 'feedback-revision-20261128/nll-weighted/epoch-002'),
        ('qwen', 1250, 'qwen-1250-20261201/qwen-strict/epoch-004'),
        ('qwen', 1000, 'feedback-1000-20261129/qwen-strict/epoch-003'),
        ('qwen', 750, 'feedback-revision-20261128/qwen-strict/epoch-002')]
    rows += [(a, n, f'{a}/epoch-{epoch:03d}') for n, epoch in ((500, 1), (250, 0)) for a in ('gpt', 'nll', 'qwen')]
    return [{'name': a+str(n), 'method': a, 'training_sources': n, 'epoch_directory': p} for a, n, p in rows]


def check_baseline(root):
    baseline = root/'clean-dev49-20261204'
    if read(baseline/'COMPLETE.json')['results_sha256'] != sha(baseline/'results.json'):
        raise ValueError('Baseline evaluation is not verified complete')
    if sha(baseline/'data.json') != read(baseline/'manifest.json')['data_sha256']:
        raise ValueError('Protected dev49 data changed')
    return baseline


def prepare(root):
    root = Path(root).resolve()
    baseline = check_baseline(root)
    output = root/NAME
    output.mkdir(parents=True, exist_ok=True)
    protected = dict(read(baseline/'manifest.json')['scientific_runtime_hashes'])
    protected.update({str((baseline/f).resolve()): sha(baseline/f) for f in
        ('data.json', 'results.json', 'COMPLETE.json', 'manifest.json', 'SPLIT_COMPLETE.json')})
    methods = []
    for definition in definitions():
        path = root/definition['epoch_directory']
        policy = read(path/'dev.json')['policy']
        checkpoint = path/'checkpoint/training.pt'
        protected[str(checkpoint)] = sha(checkpoint)
        protected[str(path/'dev.json')] = sha(path/'dev.json')
        methods.append(dict(definition, checkpoint=str(checkpoint), policy=policy))
    protected[str(Path(__file__).resolve())] = sha(__file__)
    protected[str((PROJECT/'scripts/run_dev49_loras.sh').resolve())] = sha(PROJECT/'scripts/run_dev49_loras.sh')
    protected[str((PROJECT/'tools/plot_dev49_lora_frontier.py').resolve())] = sha(PROJECT/'tools/plot_dev49_lora_frontier.py')
    protected.update(read(baseline/'manifest.json')['source_hashes'])
    manifest = {'protocol': 'matched-development49-lora-trajectories-v1', 'role': 'development',
        'baseline': str(baseline), 'data_sha256': sha(baseline/'data.json'), 'methods': methods,
        'protected_files': protected, 'inference_only': True, 'training_updates': 0, 'api_calls': 0,
        'reader': 'Same frozen adapter-disabled Qwen3.5-4B and canonical final/hop targets as dev49 baselines.',
        'writer': 'Existing titled source and grammatical synopsis prompt; no questions/answers; greedy, thinking disabled, natural length.',
        'conditions': ['memory_rag512', 'matched_rag'],
        'comparison': 'Same frozen ranking and packed R512 across every writer. Add retrieval-only at each writer-specific memory+R512 token budget.',
        'order': 'Most recent checkpoints first, then older checkpoints for connected frontier curves. No checkpoint is chosen using final-test outcomes.',
        'panel_caution': '46 two-hop and 3 three-hop examples; no four-hop estimates. Development results, not final-test results.'}
    frozen_json(output/'manifest.json', manifest)
    return output, manifest


def protect(manifest):
    for p, expected in manifest['protected_files'].items():
        if sha(p) != expected:
            raise ValueError('Frozen checkpoint/evaluator/input changed: '+p)


def score_case(runtime, record, memory, condition, policy, baseline, output):
    from clean_test_baselines.protocol import context_for
    from clean_test_baselines.retrieval import query_key
    from clean_test_baselines.inference import score_target
    from compaction_dpo_branches.evaluation import answer
    mode = 'base_memory_rag512' if condition == 'memory_rag512' else 'rag_matched_to_base_memory'
    hops = []
    final = None
    for target in record['qas'][0]['hop_targets']:
        ranking = read(baseline/'retrieval'/(query_key(record, target)+'.json'))
        if ranking['source_sha256'] != fingerprint(record['source']) or ranking['question'] != target['question']:
            raise ValueError('Wrong frozen retrieval ranking')
        notes, evidence, budget = context_for(mode, record, target, ranking, memory, runtime.tok)
        scored = score_target(runtime, target, notes, evidence, output)
        hops.append({'id': target['id'], 'kind': target['kind'], 'nll': scored['mean_nll'], 'nll_cache': scored['cache_key']})
        if target['kind'] == 'original_final':
            final = notes, evidence, budget, scored
    if final is None:
        raise ValueError('Missing original final-question score')
    notes, evidence, budget, scored = final
    qa = dict(record['qas'][0], retrieved=evidence)
    prediction = answer(runtime, qa, notes, output/'answer-cache', qa['aliases'])
    memory_count = len(runtime.tok.encode(notes, add_special_tokens=False))
    retrieval_count = len(runtime.tok.encode(evidence, add_special_tokens=False))
    return {'id': record['id'], 'condition': condition, 'hops': record['metadata']['hops'], 'policy': policy,
        'final_nll': scored['mean_nll'], 'hop_nll': st.mean(h['nll'] for h in hops), 'hop_scores': hops,
        'answer': prediction, 'memory': notes, 'retrieved_evidence': evidence,
        'memory_tokens': memory_count, 'retrieval_tokens': retrieval_count, 'evidence_tokens': memory_count+retrieval_count,
        'source_tokens': record['source_tokens'], 'retrieval_budget': budget,
        'writer_generation_tokens': sum(a['input_tokens']+a['output_tokens'] for a in memory['attempts']) if condition == 'memory_rag512' else 0,
        'memory_failed': condition == 'memory_rag512' and not memory['valid'],
        'length_control_writer_failed': not memory['valid']}


def report(output, manifest, methods):
    from clean_test_baselines.inference import summary
    points = []
    for method in methods:
        if not (output/method['name']/'results.json').exists():
            continue
        saved = read(output/method['name']/'results.json')
        points.append(dict(method, summary=saved['summaries']['memory_rag512']['all']))
    result = {'role': 'development', 'data_sha256': manifest['data_sha256'], 'completed_checkpoints': len(points),
              'planned_checkpoints': len(methods), 'points': points, 'inference_only': True}
    write(output/'results.json', result)
    if points:
        env = dict(os.environ)
        env['PYTHONPATH'] = str(PROJECT/'artifacts/plot-packages-20261204')+os.pathsep+str(PROJECT)
        env['MPLCONFIGDIR'] = str(PROJECT/'artifacts/lora-reduction-frontiers-20261204/mpl-cache')
        subprocess.run([sys.executable, str(PROJECT/'tools/plot_dev49_lora_frontier.py'), '--root', str(output)], env=env, check=True)
    return result


def run(root):
    from compaction_dpo.modeling import Runtime
    from judge_training.state import restore
    from full_compaction_training.protocol import Config
    from clean_test_baselines.inference import summary
    from clean_test_baselines.report import paired
    from compaction_dpo.data import paragraph_groups
    output, manifest = prepare(root)
    protect(manifest)
    if (output/'COMPLETE.json').exists():
        if read(output/'COMPLETE.json')['results_sha256'] != sha(output/'results.json'):
            raise ValueError('Completed LoRA report changed')
        return
    baseline = Path(manifest['baseline'])
    data = read(baseline/'data.json')
    records = data['records']
    base_rows = read(baseline/'results.json')['records']
    reference = {r['id']: r for r in base_rows if r['condition'] == 'rag512'}
    def status(**fields):
        write(output/'status.json', fields)
        write(Path(root)/'active-phase.json', dict(phase=NAME, status_file=str(output/'status.json'), **fields))
    started = time.monotonic()
    try:
        status(state='loading_frozen_reader', total_checkpoints=len(manifest['methods']))
        cfg = Config(**dict(read('configs/full_compaction_qwen_20261125.json'), output=str(output), dataset=str(baseline/'data.json'))).validate()
        runtime = Runtime(cfg)
        for method in manifest['methods']:
            directory = output/method['name']
            if (directory/'COMPLETE.json').exists():
                if read(directory/'COMPLETE.json')['results_sha256'] != sha(directory/'results.json'):
                    raise ValueError('Checkpoint evaluation hash changed')
                continue
            protect(manifest)
            status(state='loading_checkpoint', checkpoint=method['name'], training_sources=method['training_sources'])
            restored = restore(runtime, method['checkpoint'], restore_rng=False)
            if restored['policy'] != method['policy']:
                raise ValueError('Wrong loaded adapter')
            # Recompute directly so a cached NLL cannot hide a changed reader.
            qa = dict(records[0]['qas'][0], retrieved=reference[records[0]['id']]['retrieved_evidence'])
            prefix = runtime.ids(READER, reader_message('', qa))
            target = runtime.tok.encode(qa['answers'][0], add_special_tokens=False)
            check = -runtime.reference_logp(prefix, target)/len(target)
            if not math.isclose(check, reference[records[0]['id']]['final_nll'], abs_tol=1e-5):
                raise ValueError('Frozen reader failed to reproduce dev49 R512 baseline')
            frozen_json(directory/'reader-preflight.json', {'passed': True, 'reader_nll': check, 'policy': restored['policy']})
            rows = []
            method_started = time.monotonic()
            for index, record in enumerate(records):
                cache = directory/'cases'/record['id']
                generation_path = cache/'generation.json'
                expected_prefix = fingerprint(runtime.ids(*writer_messages(record['source'])))
                if generation_path.exists():
                    memory = read(generation_path)
                else:
                    status(state='generating_summary', checkpoint=method['name'], completed=index, total=len(records))
                    memory = runtime.generate_memory('judge', {k: record[k] for k in ('id', 'source', 'source_tokens')}, 0, 0, evaluation=True)
                    write(generation_path, memory)
                if memory['policy_sha256'] != method['policy'] or memory['attempts'][0]['prefix_sha256'] != expected_prefix:
                    raise ValueError('Wrong adapter or question-blind writer input')
                for condition in manifest['conditions']:
                    path = cache/(condition+'.json')
                    if path.exists():
                        row = read(path)
                    else:
                        row = score_case(runtime, record, memory, condition, method['policy'], baseline, output)
                        row['data_sha256'] = manifest['data_sha256']
                        write(path, row)
                    if row['policy'] != method['policy'] or row['data_sha256'] != manifest['data_sha256'] or row['id'] != record['id'] or row['condition'] != condition:
                        raise ValueError('Stale checkpoint case cache')
                    if condition == 'memory_rag512' and row['retrieved_evidence'] != reference[record['id']]['retrieved_evidence']:
                        raise ValueError('R512 passages differ between LoRA and baseline')
                    rows.append(row)
                elapsed = time.monotonic()-method_started
                status(state='evaluating', checkpoint=method['name'], completed=index+1, total=len(records), seconds_this_invocation=elapsed,
                       mean_seconds_per_case=elapsed/(index+1))
                print('DEV49_LORA_CASE', method['name'], index+1, record['id'], memory['tokens'], memory['valid'], flush=True)
            if runtime.adapter_digest('judge') != method['policy']:
                raise ValueError('Inference modified writer weights')
            summary_data = {c: {'all': summary([r for r in rows if r['condition'] == c]),
                'by_hop': {str(h): summary([r for r in rows if r['condition'] == c and r['hops'] == h]) for h in (2, 3, 4)}} for c in manifest['conditions']}
            groups = [[r['id'] for r in group] for group in paragraph_groups(records)]
            left = {r['id']: r for r in rows if r['condition'] == 'memory_rag512'}
            comparisons = {}
            for condition in ('full_context', 'rag512', 'base_memory_rag512', 'matched_rag'):
                right = {r['id']: r for r in (rows if condition == 'matched_rag' else base_rows) if r['condition'] == condition}
                comparisons['minus_'+condition] = paired(left, right, groups, 20261204)
            write(directory/'results.json', {'method': method, 'records': rows, 'summaries': summary_data, 'paired': comparisons})
            write(directory/'COMPLETE.json', {'questions': len(records), 'results_sha256': sha(directory/'results.json'), 'policy_unchanged': True})
            protect(manifest)
            report(output, manifest, manifest['methods'])
            print('DEV49_LORA_CHECKPOINT_COMPLETE', method['name'], flush=True)
        result = report(output, manifest, manifest['methods'])
        if result['completed_checkpoints'] != len(manifest['methods']):
            raise ValueError('Missing planned checkpoint')
        protect(manifest)
        write(output/'COMPLETE.json', {'results_sha256': sha(output/'results.json'), 'seconds_this_invocation': time.monotonic()-started})
        status(state='complete', checkpoints=result['completed_checkpoints'], questions=len(records))
    except Exception as error:
        status(state='needs_attention', error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('prepare', 'run'))
    parser.add_argument('--root', type=Path, default=ROOT); args = parser.parse_args()
    (prepare if args.action == 'prepare' else run)(args.root)
