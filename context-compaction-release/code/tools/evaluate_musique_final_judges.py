"""Add the two frozen judge checkpoints to the matched MuSiQue panel."""
import argparse
import math
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT/'artifacts/full-compaction-20261125'
SNAPSHOT = ROOT/'source-snapshot'
sys.path[:0] = [str(SNAPSHOT), str(PROJECT)]

from clean_test_baselines.inference import summary
from clean_test_baselines.report import paired
from compaction_dpo.core import READER, fingerprint, frozen_json, read, reader_message, sha, write, writer_messages
from compaction_dpo.data import paragraph_groups
from tools.evaluate_dev49_loras import score_case
from tools.run_musique_final_matched import OUTPUT as MATCHED, verified_results

OUTPUT = ROOT/'musique-final-judges-20261209'
CHECKPOINTS = {
    'gpt1000': ROOT/'feedback-1000-20261129/gpt-strict/epoch-003',
    'qwen1500': ROOT/'qwen-1500-20261202/qwen-strict/epoch-005',
}
CONTROLS = ('full_context', 'rag512', 'rag1024', 'prompted_memory_rag512', 'nll1250_memory_rag512')
CONDITIONS = ('memory_rag512', 'matched_rag')


def prepare():
    original = verified_results(MATCHED)
    original_manifest = read(MATCHED/'manifest.json')
    data_sha = sha(MATCHED/'data.json')
    if original['data_sha256'] != data_sha or original_manifest['data_sha256'] != data_sha:
        raise ValueError('The frozen final comparison panel changed')
    if original['panel']['questions'] != 146:
        raise ValueError('Expected the same 146-question panel')
    history_dir = ROOT/'clean-dev49-loras-20261204'
    dev49 = verified_results(history_dir)
    checkpoints = {}
    for label, directory in CHECKPOINTS.items():
        dev_record = next(r for r in dev49['points'] if r['name'] == label)
        # Compare the highest observed development F1 per judge arm, without using the final panel.
        if dev_record != max((r for r in dev49['points'] if r['method'] == dev_record['method']),
                             key=lambda r: r['summary']['f1']):
            raise ValueError('Selected judge checkpoint is not its highest-F1 dev49 point')
        policy = read(directory/'dev.json')['policy']
        if dev_record['policy'] != policy:
            raise ValueError('Judge checkpoint differs from the evaluated development policy')
        checkpoints[label] = {'file': str(directory/'checkpoint/training.pt'), 'policy': policy,
                              'dev49': dev_record['summary']}
    deps = [MATCHED/'data.json', MATCHED/'results.json', MATCHED/'COMPLETE.json', MATCHED/'manifest.json',
            history_dir/'results.json', Path(__file__), PROJECT/'scripts/run_musique_final_judges.sh',
            PROJECT/'tools/evaluate_dev49_loras.py']
    deps.extend(Path(v['file']) for v in checkpoints.values())
    protected = dict(original_manifest['protected_files'])
    protected.update({str(path): sha(path) for path in deps})
    manifest = {'data_sha256': data_sha, 'panel': original['panel'], 'checkpoints': checkpoints,
        'selection': 'Highest observed F1 checkpoint within each judge arm on dev49. No final comparison scores used for selection.',
        'conditions': list(CONDITIONS), 'controls': list(CONTROLS), 'protected_files': protected,
        'protocol': 'Same frozen reader, writer instructions, cached R512 passages, token accounting, and paired uncertainty as the NLL final comparison.'}
    frozen_json(OUTPUT/'manifest.json', manifest)
    print('JUDGE_FINAL_FROZEN', list(checkpoints), original['panel']['questions'], flush=True)


def run():
    from compaction_dpo.modeling import Runtime
    from full_compaction_training.protocol import Config
    from judge_training.state import restore

    manifest = read(OUTPUT/'manifest.json')
    def protect():
        for path, expected in manifest['protected_files'].items():
            if sha(path) != expected:
                raise ValueError('A frozen experiment input changed: '+path)
    def status(**state):
        write(OUTPUT/'status.json', state)
        write(ROOT/'active-phase.json', dict(phase=OUTPUT.name, status_file=str(OUTPUT/'status.json'), **state))

    try:
        protect()
        if (OUTPUT/'COMPLETE.json').exists():
            verified_results(OUTPUT)
            return
        original = verified_results(MATCHED)
        records = read(MATCHED/'data.json')['records']
        groups = [[r['id'] for r in g] for g in paragraph_groups(records)]
        controls = {name: {r['id']: read(MATCHED/'cases'/r['id']/(name+'.json')) for r in records} for name in CONTROLS}
        for name, mapping in controls.items():
            if any((row['id'], row['condition'], row['data_sha256']) != (sid, name, manifest['data_sha256']) for sid, row in mapping.items()):
                raise ValueError('A saved control used a different condition or panel')
            if summary(list(mapping.values())) != original['summaries'][name]['all']:
                raise ValueError('Saved control scores fail to reproduce the completed report')
        status(state='initializing_reader', completed=0, total=2*len(records))
        path = SNAPSHOT/'configs/full_compaction_qwen_20261125.json'
        config = Config(**dict(read(path), output=str(OUTPUT))).validate()
        runtime = Runtime(config)
        start = time.monotonic()
        results = {}
        for m, (label, checkpoint) in enumerate(manifest['checkpoints'].items()):
            policy = restore(runtime, checkpoint['file'], restore_rng=False)['policy']
            if policy != checkpoint['policy']:
                raise ValueError('Loaded judge checkpoint differs from the frozen policy')
            probe = records[0]
            baseline = controls['rag512'][probe['id']]
            qa = probe['qas'][0]
            prefix = runtime.ids(READER, reader_message('', dict(qa, retrieved=baseline['retrieved_evidence'])))
            target = runtime.tok.encode(qa['answers'][0], add_special_tokens=False)
            nll = -runtime.reference_logp(prefix, target)/len(target)
            if not math.isclose(nll, baseline['final_nll'], abs_tol=1e-5):
                raise ValueError('The frozen reader failed to reproduce the matched baseline')
            frozen_json(OUTPUT/label/'reader-preflight.json', {'policy': policy, 'reader_nll': nll})
            scored = {c: {} for c in CONDITIONS}
            for i, record in enumerate(records):
                sid = record['id']
                directory = OUTPUT/label/'cases'/sid
                status(state='scoring', checkpoint=label, checkpoint_completed=i, checkpoint_total=len(records),
                       completed=m*len(records)+i, total=2*len(records), active_id=sid)
                path = directory/'writer.json'
                if path.exists():
                    memory = read(path)
                else:
                    source = {k: record[k] for k in ('id', 'source', 'source_tokens')}
                    memory = runtime.generate_memory('judge', source, 0, 0, evaluation=True)
                    write(path, memory)
                if memory['policy_sha256'] != policy or memory['attempts'][0]['prefix_sha256'] != fingerprint(runtime.ids(*writer_messages(record['source']))):
                    raise ValueError('Saved memory uses an unexpected writer or source')
                for condition in CONDITIONS:
                    path = directory/(condition+'.json')
                    if path.exists():
                        row = read(path)
                    else:
                        row = score_case(runtime, record, memory, condition, policy, MATCHED, OUTPUT)
                        row['data_sha256'] = manifest['data_sha256']
                        write(path, row)
                    if (row['id'], row['condition'], row['policy'], row['data_sha256']) != (sid, condition, policy, manifest['data_sha256']):
                        raise ValueError('Stale judge case output')
                    if condition == 'memory_rag512' and row['retrieved_evidence'] != controls['rag512'][sid]['retrieved_evidence']:
                        raise ValueError('Judge writer received different R512 passages')
                    scored[condition][sid] = row
                print('MUSIQUE_JUDGE_CASE', label, i+1, len(records), sid, flush=True)
            if runtime.adapter_digest('judge') != policy:
                raise ValueError('Evaluation modified the judge-trained writer')
            comparisons = dict(controls, matched_rag=scored['matched_rag'])
            stats = {condition: {'all': summary(list(rows.values())), 'by_hop': {str(h): summary([r for r in rows.values() if r['hops'] == h])
                     for h in (2, 3, 4)}} for condition, rows in scored.items()}
            result = {'policy': policy, 'summaries': stats, 'paired': {name: paired(scored['memory_rag512'], rows, groups, 20261208)
                      for name, rows in comparisons.items()}}
            write(OUTPUT/label/'results.json', result)
            write(OUTPUT/label/'COMPLETE.json', {'results_sha256': sha(OUTPUT/label/'results.json'), 'questions': len(records)})
            results[label] = result
        protect()
        write(OUTPUT/'results.json', {'panel': manifest['panel'], 'data_sha256': manifest['data_sha256'], 'judges': results,
              'controls': original['summaries'], 'seconds': time.monotonic()-start, 'api_calls': 0})
        write(OUTPUT/'COMPLETE.json', {'results_sha256': sha(OUTPUT/'results.json'), 'questions': len(records), 'checkpoints': len(results)})
        status(state='complete', completed=2*len(records), total=2*len(records))
    except Exception as error:
        status(state='needs_attention', error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'run'))
    (prepare if parser.parse_args().action == 'prepare' else run)()
