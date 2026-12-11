"""Resume the saved gap-weighted NLL writer for one protected block."""
import argparse
from collections import Counter
import math
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT/'artifacts/full-compaction-20261125'
SNAPSHOT = ROOT/'source-snapshot'
sys.path.insert(0, str(PROJECT))
if SNAPSHOT.is_dir():
    sys.path.insert(0, str(SNAPSHOT))

from compaction_dpo.core import READER, fingerprint, frozen_json, read, reader_message, sha, write, writer_messages
from feedback_revision.core import gap_weight, revised_label
from feedback_revision.modeling import WeightedTrainingMixin

NAME = 'nll-1250-20261205'
VARIANT = 'nll-weighted'
PARENT = 'feedback-1000-20261129'
DEV49 = 'clean-dev49-20261204'
EVAL_HISTORY = 'clean-dev49-loras-20261204'


def prepare(root):
    from full_compaction_training.protocol import validate_partition
    from tools.continue_qwen_1500 import copy_frozen
    from qwen_continuation.data import link_cache
    from tools.evaluate_dev49_loras import check_baseline

    phase, parent = root/NAME, root/PARENT
    parent_branch = parent/VARIANT
    parent_epoch = parent_branch/'epoch-003'
    progress = read(parent_branch/'progress.json')
    if (progress['last_source_index'], progress['completed_epochs'], progress['completed_batches'], progress['arm']) != (1000, 4, 128, 'nll'):
        raise ValueError('Expected a completed 1,000-source NLL parent')
    if read(parent/'COMPLETE.json')['results_sha256'] != sha(parent/'results.json'):
        raise ValueError('Parent result integrity check failed')
    checkpoint = parent_epoch/'checkpoint/training.pt'
    checkpoint_hash = sha(checkpoint)
    policy = read(parent_epoch/'dev.json')['policy']
    if read(parent_branch/'COMPLETE.json')['dev_sha256'] != sha(parent_epoch/'dev.json'):
        raise ValueError('Parent checkpoint evaluation integrity check failed')

    registry_path = root/'active-data-split.json'
    registry = read(registry_path)
    protected_data_path = Path(registry['training_data'])
    baseline = check_baseline(root)
    if (sha(protected_data_path) != registry['training_sha256'] or
            sha(baseline/'data.json') != registry['development_sha256']):
        raise ValueError('The active protected dataset changed')
    dataset = read(protected_data_path)
    validate_partition(dataset)
    cfg = read(parent_branch/'manifest.json')['config']
    original = read(cfg['dataset'])
    train = dataset['splits']['train']
    if train[:1000] != original['splits']['train'][:1000]:
        raise ValueError('Protected dataset changes the NLL parent training prefix')
    selected = train[1000:1250]
    if len(selected) != 250 or len({r['id'] for r in train[:1250]}) != 1250:
        raise ValueError('Expected 250 new sources after the NLL parent prefix')
    protected = set(dataset['provenance']['dev49_protected_paragraph_hashes'])
    if any(protected.intersection(r['paragraph_hashes']) for r in train[:1250]):
        raise ValueError('A training source overlaps the protected dev49 passages')
    records = read(baseline/'data.json')['records']
    if len(records) != 49 or records != dataset['splits']['dev']:
        raise ValueError('The training split reserves a different development set')

    # Only the first five blocks can be consumed by this branch.
    provenance = dict(dataset['provenance'], training_order=[r['id'] for r in train[:1250]],
                      training_sources=1250, eligible_training_questions=sum(len(r['qas']) for r in train[:1250]))
    training_data = dict(dataset, provenance=provenance, splits=dict(dataset['splits'], train=train[:1250]))
    frozen_json(phase/'data.json', training_data)
    frozen_json(phase/'gap-rule.json', read(parent/'gap-rule.json'))
    # Reuse the established training retrieval cache. Dev49 scoring uses its separately frozen rankings.
    for name in ('retrieval', 'dense'):
        link_cache(phase, name, root/name)
    cfg = dict(cfg, output=str(phase/VARIANT), dataset=str(phase/'data.json'))
    frozen_json(phase/'config.json', cfg)

    protected_files = [checkpoint, parent_epoch/'dev.json', parent_branch/'progress.json', parent_branch/'manifest.json',
                       parent/'gap-rule.json', protected_data_path, registry_path, baseline/'data.json', baseline/'results.json',
                       phase/'data.json', phase/'gap-rule.json', phase/'config.json', Path(__file__).resolve(),
                       PROJECT/'scripts/run_nll_1250.sh', PROJECT/'tools/evaluate_dev49_loras.py',
                       PROJECT/'qwen_continuation/runner.py', PROJECT/'feedback_revision/core.py',
                       PROJECT/'feedback_revision/modeling.py']
    for name in ('nll750', 'nll1000'):
        saved = root/EVAL_HISTORY/name
        if read(saved/'COMPLETE.json')['results_sha256'] != sha(saved/'results.json'):
            raise ValueError('Historical dev49 comparison integrity check failed')
        protected_files.append(saved/'results.json')
    runtime_hashes = read(parent_branch/'manifest.json')['code']
    for name, expected in runtime_hashes.items():
        if sha(SNAPSHOT/name) != expected:
            raise ValueError('Archived training implementation differs from the parent: '+name)
    plan = {'protocol': 'gap-weighted-nll-1000-to-1250-protected-dev49', 'parent': {'progress': progress, 'policy': policy,
            'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_hash},
            'new_training_sources': [r['id'] for r in selected], 'training_sources': 1250,
            'training_block_unchanged_after_quarantine': selected == original['splits']['train'][1000:1250],
            'protected_files': {str(p): sha(p) for p in protected_files},
            'validation': 'Dev49 compared with saved NLL-750 and NLL-1000, plus matched-budget retrieval and the existing fixed preference probe.',
            'length_price': cfg['nll_length_price'], 'api_calls': 0}
    frozen_json(phase/'plan.json', plan)
    branch = phase/VARIANT
    if not (branch/'PARENT_IMPORTED.json').exists():
        if (branch/'manifest.json').exists():
            raise ValueError('Refusing to seed over an existing training branch')
        imported = branch/'checkpoints/batch-000128'
        copy_frozen(checkpoint, imported/'training.pt')
        frozen_json(imported/'commit.json', {'policy': policy, 'progress': progress, 'training_pt_sha256': checkpoint_hash})
        write(branch/'progress.json', progress)
        frozen_json(branch/'PARENT_IMPORTED.json', plan['parent'])
    elif read(branch/'PARENT_IMPORTED.json') != plan['parent']:
        raise ValueError('Imported parent differs from the protected continuation plan')
    return phase, plan


def inspect_batch(branch, plan, rule):
    batch = branch/'epoch-004/batch-000'
    start = read(batch/'start.json')
    if start['sources'] != plan['new_training_sources'][:8] or start['policy'] != plan['parent']['policy']:
        raise ValueError('The first batch did not start from the planned sources and adapter')
    labels = [read(p) for p in (batch/'labels').glob('*.json')]
    if len(labels) != 8:
        raise ValueError('Missing first-batch preferences')
    pairs = [pair for row in labels for pair in row['accepted']]
    for pair in pairs:
        label = pair['labels']['judge']
        if not math.isclose(pair['training_weight'], gap_weight(abs(label['gap']), rule)):
            raise ValueError('The NLL gap weights differ from the prior rule')
    trained = read(batch/'training.json')
    if len(trained['losses']) != len(pairs):
        raise ValueError('First-batch update did not use every accepted pair')
    if pairs and (not trained['updates'] or trained['before_sha256'] == trained['after_sha256'] or
                  any(not math.isfinite(s['gradient_norm_before_clipping']) or s['gradient_norm_before_clipping'] <= 0
                      for s in trained['steps'])):
        raise ValueError('First-batch gradients did not update the adapter')
    frozen_json(branch/'inspection-audit.json', {'passed': True, 'sources': 8, 'pairs': len(pairs), 'updates': trained['updates']})
    print('NLL1250_FIRST_BATCH_VALIDATED', len(pairs), trained['updates'], flush=True)


def evaluate(runtime, root, directory, records, epoch, status):
    from compaction_dpo.data import paragraph_groups
    from clean_test_baselines.inference import summary
    from clean_test_baselines.report import paired
    from tools.evaluate_dev49_loras import score_case

    started = time.monotonic()
    baseline = root/DEV49
    history = root/EVAL_HISTORY
    baselines = read(baseline/'results.json')['records']
    refs = {r['id']: r for r in baselines if r['condition'] == 'rag512'}
    policy = runtime.adapter_digest('judge')
    qa = dict(records[0]['qas'][0], retrieved=refs[records[0]['id']]['retrieved_evidence'])
    target = runtime.tok.encode(qa['answers'][0], add_special_tokens=False)
    nll = -runtime.reference_logp(runtime.ids(READER, reader_message('', qa)), target)/len(target)
    if not math.isclose(nll, refs[records[0]['id']]['final_nll'], abs_tol=1e-5):
        raise ValueError('Frozen reader failed to reproduce the dev49 retrieval baseline')

    rows = []
    for i, rec in enumerate(records):
        case = directory/'cases'/rec['id']
        memory_path = case/'generation.json'
        if memory_path.exists():
            memory = read(memory_path)
        else:
            memory = runtime.generate_memory('judge', {k: rec[k] for k in ('id', 'source', 'source_tokens')}, epoch, 0, evaluation=True)
            write(memory_path, memory)
        if memory['policy_sha256'] != policy or memory['attempts'][0]['prefix_sha256'] != fingerprint(runtime.ids(*writer_messages(rec['source']))):
            raise ValueError('The saved memory does not match the writer checkpoint or source')
        for condition in ('memory_rag512', 'matched_rag'):
            path = case/(condition+'.json')
            if path.exists():
                row = read(path)
            else:
                row = score_case(runtime, rec, memory, condition, policy, baseline, directory)
                write(path, row)
            if row['policy'] != policy or row['id'] != rec['id'] or row['condition'] != condition:
                raise ValueError('Mismatched dev49 evaluation cache')
            if condition == 'memory_rag512' and row['retrieved_evidence'] != refs[rec['id']]['retrieved_evidence']:
                raise ValueError('Dev49 R512 evidence changed')
            rows.append(row)
        status(state='dev49_evaluation', completed=i+1, total=len(records))
        print('NLL1250_DEV49_CASE', i+1, rec['id'], flush=True)
    if runtime.adapter_digest('judge') != policy:
        raise ValueError('Dev49 evaluation changed writer weights')

    measurements = {condition: {r['id']: r for r in rows if r['condition'] == condition}
                    for condition in ('memory_rag512', 'matched_rag')}
    comparisons = {'matched_rag': measurements['matched_rag']}
    for name in ('nll750', 'nll1000'):
        comparisons[name] = {r['id']: r for r in read(history/name/'results.json')['records'] if r['condition'] == 'memory_rag512'}
    comparisons.update({c: {r['id']: r for r in baselines if r['condition'] == c} for c in ('full_context', 'rag1024', 'rag512')})
    groups = [[r['id'] for r in g] for g in paragraph_groups(records)]
    result = {'policy': policy, 'seconds': time.monotonic()-started, 'records': rows,
              'summary': {c: {'all': summary(list(rs.values())), 'by_hop': {str(h): summary([r for r in rs.values() if r['hops'] == h])
                            for h in (2, 3)}} for c, rs in measurements.items()},
              'paired': {'minus_'+k: paired(measurements['memory_rag512'], v, groups, 20261205) for k, v in comparisons.items()}}
    write(directory/'dev.json', result)
    return result


def run(root):
    from full_compaction_training import engine
    from full_compaction_training.data import retrieve
    from full_compaction_training.protocol import Config
    from qwen_continuation.runner import fixed_probe

    phase, plan = prepare(root)
    branch = phase/VARIANT
    def protect():
        for path, expected in plan['protected_files'].items():
            if sha(path) != expected:
                raise ValueError('Continuation input changed: '+path)
    def status(**fields):
        write(phase/'status.json', fields)
        write(root/'active-phase.json', dict(phase=NAME, status_file=str(phase/'status.json'), **fields))
    protect()
    if (phase/'COMPLETE.json').exists():
        if read(phase/'COMPLETE.json')['results_sha256'] != sha(phase/'results.json'):
            raise ValueError('Completed results checksum mismatch')
        return

    config = Config(**read(phase/'config.json')).validate()
    rule = read(phase/'gap-rule.json')
    runtimes = []
    class Runtime(WeightedTrainingMixin, engine.Runtime):
        def __init__(self, cfg):
            super().__init__(cfg)
            runtimes.append(self)

    original_label, original_manifest = engine.label, engine.code_manifest
    original_write, original_restore = engine.write, engine.state.restore
    first_commit = branch/'epoch-004/batch-000/COMPLETE.json'
    def manifest(cfg):
        return dict(original_manifest(cfg), protocol=plan['protocol'], parent=plan['parent'],
                    plan_sha256=sha(phase/'plan.json'), nll_weighting=rule, validation=plan['validation'],
                    initialization='Resume NLL-1000 adapter, Adam state and RNG from a copied checkpoint.')
    def restore(runtime, path, restore_rng=True):
        restored = original_restore(runtime, path, restore_rng=restore_rng)
        if restored['policy'] != read(Path(path).parent/'commit.json')['policy']:
            raise ValueError('Restored policy differs from the saved training commit')
        return restored
    def track_write(path, value):
        original_write(path, value)
        path = Path(path)
        if path == first_commit:
            inspect_batch(branch, plan, rule)
        if path == branch/'progress.json':
            status(state='training', sources=value['last_source_index'], total=1250, batches=value['completed_batches'])

    engine.Runtime = Runtime
    engine.label = lambda rt, rec, candidates, cfg, index: revised_label(original_label, rt, rec, candidates, cfg, index, VARIANT, rule)
    engine.evaluate = lambda rt, data, directory, shared, epoch, **kwargs: evaluate(
        rt, root, directory/f'epoch-{epoch:03d}', data['splits']['dev'], epoch, status)
    engine.code_manifest = manifest
    engine.state.restore = restore
    engine.write = track_write
    try:
        status(state='retrieval', total=1250)
        retrieve(phase, 4)
        if read(branch/'progress.json')['completed_batches'] >= 129 and not (branch/'inspection-audit.json').exists():
            inspect_batch(branch, plan, rule)
        engine.run(config, through_epoch=4)
        progress = read(branch/'progress.json')
        if (progress['last_source_index'], progress['completed_batches'], progress['completed_epochs']) != (1250, 160, 5):
            raise ValueError('Continuation did not finish exactly one 250-source block')
        epoch = branch/'epoch-004'
        trained = [read(p) for p in sorted(epoch.glob('batch-*/summary.json'))]
        if [sid for row in trained for sid in row['sources']] != plan['new_training_sources']:
            raise ValueError('Completed source order differs from the filtered training plan')
        labels = [read(p) for p in epoch.glob('batch-*/labels/*.json')]
        if len(labels) != 250:
            raise ValueError('Training did not label each planned source once')
        status(state='fixed_preference_evaluation', sources=1250)
        fixed_probe(runtimes[-1], root, branch, VARIANT, rule)
        dev = read(epoch/'dev.json')
        result = {'sources': 1250, 'policy': dev['policy'], 'dev49': dev['summary'], 'paired_dev49': dev['paired'],
                  'fixed_probe': read(branch/'fixed-probe/results.json'), 'training': {'sources': 250,
                  'pairs': sum(row['fresh_pairs'] for row in trained), 'updates': sum(row['updates'] for row in trained),
                  'seconds': sum(row['training_seconds'] for row in trained), 'invalid_candidates': sum(row['invalid_candidates'] for row in trained),
                  'accepted_labels': dict(Counter(pair['labels']['judge']['signal'] for row in labels for pair in row['accepted']))},
                  'api_calls': 0}
        protect()
        write(phase/'results.json', result)
        write(phase/'COMPLETE.json', {'results_sha256': sha(phase/'results.json'), 'sources': 1250})
        status(state='complete', sources=1250, evaluation_questions=49)
    except Exception as error:
        status(state='needs_attention', error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'run'))
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else run)(args.root.resolve())
