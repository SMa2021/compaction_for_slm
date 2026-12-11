"""Continue NLL-1250 on the protected source order and score each 250-source block."""
import argparse
import math
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT/'artifacts/full-compaction-20261125'
SNAPSHOT = ROOT/'source-snapshot'
sys.path[:0] = [str(SNAPSHOT), str(PROJECT)]

from compaction_dpo.core import frozen_json, read, sha, write
from compaction_dpo.data import paragraph_groups
from clean_test_baselines.report import paired
from feedback_revision.core import gap_weight, revised_label
from feedback_revision.modeling import WeightedTrainingMixin
from full_compaction_training.protocol import Config, validate_partition
from qwen_continuation.data import link_cache
from qwen_continuation.runner import fixed_probe
from tools.continue_nll_1250 import DEV49, VARIANT, evaluate
from tools.continue_qwen_1500 import copy_frozen
from tools.evaluate_dev49_loras import check_baseline

NAME = 'nll-1750-20261206'
PARENT = 'nll-1250-20261205'
START = 1250
EPOCHS = (5, 6)
BLOCK_SIZE = 250
TARGET = (EPOCHS[-1]+1)*BLOCK_SIZE


def prepare(root):
    parent = root/PARENT
    phase = root/NAME
    parent_branch = parent/VARIANT
    final = read(parent/'COMPLETE.json')
    if final['sources'] != START or final['results_sha256'] != sha(parent/'results.json'):
        raise ValueError('The parent is not a verified NLL-1250 run')
    progress = read(parent_branch/'progress.json')
    if (progress['last_source_index'], progress['completed_epochs'], progress['completed_batches'], progress['arm']) != (1250, 5, 160, 'nll'):
        raise ValueError('Parent progress does not match the 1,250-source checkpoint')
    parent_epoch = parent_branch/'epoch-004'
    checkpoint = parent_epoch/'checkpoint/training.pt'
    parent_commit = parent_branch/'checkpoints/batch-000160/commit.json'
    commit = read(parent_commit)
    checkpoint_hash = sha(checkpoint)
    policy = read(parent/'results.json')['policy']
    if commit['progress'] != progress or commit['policy'] != policy:
        raise ValueError('The completed epoch and batch metadata disagree')
    if commit['training_pt_sha256'] != sha(parent_commit.with_name('training.pt')):
        raise ValueError('The final parent batch checkpoint failed its integrity check')

    registry_path = root/'active-data-split.json'
    registry = read(registry_path)
    protected_path = Path(registry['training_data'])
    baseline = check_baseline(root)
    if sha(protected_path) != registry['training_sha256'] or sha(baseline/'data.json') != registry['development_sha256']:
        raise ValueError('The active protected dataset changed')
    data = read(protected_path)
    parent_data = read(parent/'data.json')
    train = data['splits']['train'][:TARGET]
    if len(train) != TARGET or train[:START] != parent_data['splits']['train']:
        raise ValueError('The protected order does not preserve all 1,250 completed training sources')
    records = read(baseline/'data.json')['records']
    if data['splits']['dev'] != records or parent_data['splits']['dev'] != records or len(records) != 49:
        raise ValueError('The saved development panel changed')
    additional = set(data['provenance']['additional_validation_paragraph_hashes'])
    if any(additional.intersection(r['paragraph_hashes']) for r in train):
        raise ValueError('Training overlaps the protected additional validation panel')
    data['splits']['train'] = train
    data['provenance'].update(training_order=[r['id'] for r in train], training_sources=len(train),
                              eligible_training_questions=sum(len(r['qas']) for r in train))
    validate_partition(data)
    frozen_json(phase/'data.json', data)
    frozen_json(phase/'gap-rule.json', read(parent/'gap-rule.json'))
    for name in ('dense', 'retrieval'):
        link_cache(phase, name, root/name)
    branch = phase/VARIANT
    parent_manifest_path = parent_branch/'manifest.json'
    parent_manifest = read(parent_manifest_path)
    for name, expected in parent_manifest['code'].items():
        if sha(SNAPSHOT/name) != expected:
            raise ValueError('Archived training code differs from the parent: '+name)
    cfg = dict(parent_manifest['config'], output=str(branch), dataset=str(phase/'data.json'))
    Config(**cfg).validate()
    frozen_json(phase/'config.json', cfg)

    previous_eval = parent_epoch/'dev.json'
    if read(previous_eval)['policy'] != policy:
        raise ValueError('The saved NLL-1250 QA evaluation used a different checkpoint')
    files = [checkpoint, parent_commit, parent_manifest_path, parent/'COMPLETE.json', parent/'results.json',
             previous_eval, protected_path, registry_path, baseline/'data.json', baseline/'results.json',
             phase/'data.json', phase/'config.json', phase/'gap-rule.json', Path(__file__).resolve(),
             PROJECT/'tools/continue_nll_1250.py', PROJECT/'tools/evaluate_dev49_loras.py',
             PROJECT/'feedback_revision/core.py', PROJECT/'feedback_revision/modeling.py',
             PROJECT/'qwen_continuation/runner.py', PROJECT/'scripts/run_nll_blocks.sh']
    plan = {'protocol': 'gap-weighted-nll-protected-blocks-v1', 'parent': START, 'parent_policy': policy,
            'epochs': list(EPOCHS), 'block_size': BLOCK_SIZE, 'target_sources': TARGET,
            'new_training_sources': [r['id'] for r in train[START:]],
            'protected_files': {str(p): sha(p) for p in files},
            'eval_every_sources': BLOCK_SIZE, 'dev49_sha256': sha(baseline/'data.json'),
            'validation': 'Same dev49, matched-budget retrieval and fixed 64-pair probe at each checkpoint.', 'api_calls': 0}
    frozen_json(phase/'plan.json', plan)
    imported = branch/'PARENT_IMPORTED.json'
    metadata = {'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_hash, 'policy': policy}
    if not imported.exists():
        if (branch/'manifest.json').exists():
            raise ValueError('Refusing to replace an existing continuation branch')
        directory = branch/'checkpoints/batch-000160'
        copy_frozen(checkpoint, directory/'training.pt')
        frozen_json(directory/'commit.json', dict(commit, training_pt_sha256=checkpoint_hash))
        write(branch/'progress.json', progress)
        frozen_json(imported, metadata)
    elif read(imported) != metadata:
        raise ValueError('The imported checkpoint differs from the planned parent')
    print('NLL_BLOCKS_PREPARED', START, TARGET, flush=True)
    return phase, plan


def verify_batch(directory, sources, rule, expected_policy=None):
    start = read(directory/'start.json')
    if start['sources'] != sources or expected_policy is not None and start['policy'] != expected_policy:
        raise ValueError('The first batch used a different source order or starting checkpoint')
    labels = [read(path) for path in (directory/'labels').glob('*.json')]
    pairs = [pair for row in labels for pair in row['accepted']]
    training = read(directory/'training.json')
    if len(labels) != len(sources) or len(training['losses']) != len(pairs):
        raise ValueError('The first batch did not score and train the planned pairs')
    if any(not math.isclose(pair['training_weight'], gap_weight(abs(pair['labels']['judge']['gap']), rule)) for pair in pairs):
        raise ValueError('The first batch changed the inherited NLL gap-weighting rule')
    if pairs and (training['updates'] <= 0 or training['before_sha256'] == training['after_sha256']):
        raise ValueError('The first batch failed to update on accepted labels')
    frozen_json(directory/'audit.json', {'verified': True, 'sources': sources, 'pairs': len(pairs), 'updates': training['updates']})


def evaluate_block(runtime, root, branch, records, epoch, rule, status):
    directory = branch/f'epoch-{epoch:03d}'
    sources = (epoch+1)*BLOCK_SIZE
    policy = runtime.adapter_digest('judge')
    previous = root/PARENT/VARIANT/'epoch-004/dev.json' if epoch == EPOCHS[0] else branch/f'epoch-{epoch-1:03d}/dev.json'
    status(state='dev49_evaluation', sources=sources, completed=0, total=len(records))
    report_file = directory/'dev.json'
    if report_file.exists():
        dev = read(report_file)
        if dev['policy'] != policy:
            raise ValueError('Cached dev49 scores use a different checkpoint')
    else:
        dev = evaluate(runtime, root, directory, records, epoch,
                       lambda **state: status(sources=sources, **state))
    def memory_rows(result):
        return {r['id']: r for r in result['records'] if r['condition'] == 'memory_rag512'}
    groups = [[r['id'] for r in group] for group in paragraph_groups(records)]
    comparison = paired(memory_rows(dev), memory_rows(read(previous)), groups, 20261206)
    probe_file = directory/'fixed-probe/results.json'
    probe_done = directory/'fixed-probe/COMPLETE.json'
    if not probe_done.exists():
        status(state='fixed_preference_evaluation', sources=sources, pairs=64)
        fixed_probe(runtime, root, directory, VARIANT, rule)
    probe = read(probe_file)
    if probe['policy'] != policy or read(probe_done)['results_sha256'] != sha(probe_file):
        raise ValueError('The fixed-pair evaluation is incomplete or uses a different checkpoint')
    # The archived probe calls its active writer current1250. Label it with the actual training count here.
    probe_stats = probe['summaries']['revised']['current1250']['all']
    result = {'sources': sources, 'policy': policy, 'dev49': dev['summary'], 'paired_dev49': dev['paired'],
              'paired_vs_previous': comparison, 'previous_sources': sources-BLOCK_SIZE,
              'fixed_probe': probe_stats, 'dev49_sha256': sha(report_file), 'fixed_probe_sha256': sha(probe_file)}
    frozen_json(directory/'evaluation.json', result)
    return dev


def run(root):
    from full_compaction_training import engine
    from full_compaction_training.data import retrieve

    phase, plan = prepare(root)
    branch = phase/VARIANT
    if (phase/'COMPLETE.json').exists():
        if read(phase/'COMPLETE.json')['results_sha256'] != sha(phase/'results.json'):
            raise ValueError('Completed results checksum mismatch')
        return
    def protect():
        for path, expected in plan['protected_files'].items():
            if sha(path) != expected:
                raise ValueError('Protected continuation input changed: '+path)
    def status(**fields):
        write(phase/'status.json', fields)
        write(root/'active-phase.json', dict(phase=NAME, status_file=str(phase/'status.json'), **fields))

    config = Config(**read(phase/'config.json')).validate()
    rule = read(phase/'gap-rule.json')
    original_label, original_manifest = engine.label, engine.code_manifest
    original_write, original_restore = engine.write, engine.state.restore
    first = {branch/f'epoch-{epoch:03d}/batch-000/COMPLETE.json': epoch for epoch in EPOCHS}
    def audit(epoch, directory):
        offset = epoch*BLOCK_SIZE-START
        expected_policy = plan['parent_policy'] if epoch == EPOCHS[0] else read(branch/f'epoch-{epoch-1:03d}/evaluation.json')['policy']
        verify_batch(directory, plan['new_training_sources'][offset:offset+config.rollout_sources_per_batch], rule, expected_policy)
    def track_write(path, value):
        original_write(path, value)
        path = Path(path)
        if path in first:
            audit(first[path], path.parent)
        if path == branch/'progress.json':
            status(state='training', sources=value['last_source_index'], total=TARGET, batches=value['completed_batches'])
        if path.name == 'COMPLETE.json' and path.parent.parent == branch and path.parent.name.startswith('epoch-'):
            print('NLL_BLOCK_EVALUATED', path.parent.name, flush=True)
    def restore(runtime, path, restore_rng=True):
        result = original_restore(runtime, path, restore_rng=restore_rng)
        if result['policy'] != read(Path(path).parent/'commit.json')['policy']:
            raise ValueError('The restored adapter does not match its checkpoint')
        return result
    class Runtime(WeightedTrainingMixin, engine.Runtime):
        pass

    engine.Runtime = Runtime
    engine.label = lambda rt, rec, candidates, cfg, epoch: revised_label(original_label, rt, rec, candidates, cfg, epoch, VARIANT, rule)
    engine.evaluate = lambda rt, data, directory, shared, epoch, **kwargs: evaluate_block(
        rt, root, directory, data['splits']['dev'], epoch, rule, status)
    engine.code_manifest = lambda cfg: dict(original_manifest(cfg), protocol=plan['protocol'], parent=START,
        plan_sha256=sha(phase/'plan.json'), nll_weighting=rule, validation=plan['validation'],
        initialization='Restore the NLL-1250 adapter, Adam state, and RNG from the saved checkpoint.')
    engine.state.restore = restore
    engine.write = track_write
    try:
        protect()
        status(state='retrieval', sources=START, total=TARGET)
        for epoch in EPOCHS:
            retrieve(phase, epoch)
            first_commit = branch/f'epoch-{epoch:03d}/batch-000/COMPLETE.json'
            if (first_commit.exists() or read(branch/'progress.json')['completed_batches'] >= epoch*32+1) and not (first_commit.parent/'audit.json').exists():
                audit(epoch, first_commit.parent)
        engine.run(config, through_epoch=EPOCHS[-1])
        progress = read(branch/'progress.json')
        if progress['last_source_index'] != TARGET or progress['completed_epochs'] != EPOCHS[-1]+1:
            raise ValueError('Training stopped before the planned checkpoint')
        reports = []
        for epoch in EPOCHS:
            directory = branch/f'epoch-{epoch:03d}'
            report = read(directory/'evaluation.json')
            training = read(directory/'COMPLETE.json')
            offset = epoch*BLOCK_SIZE-START
            if training['sources'] != plan['new_training_sources'][offset:offset+BLOCK_SIZE]:
                raise ValueError('Completed training sources differ from the protected order')
            batches = [read(path) for path in directory.glob('batch-*/summary.json')]
            reports.append(dict(report, training={'seconds': training['training_seconds'],
                'pairs': sum(b['fresh_pairs'] for b in batches), 'updates': sum(b['updates'] for b in batches)}))
        protect()
        write(phase/'results.json', {'sources': TARGET, 'evaluations': reports, 'api_calls': 0})
        write(phase/'COMPLETE.json', {'results_sha256': sha(phase/'results.json'), 'sources': TARGET})
        status(state='complete', sources=TARGET, evaluated_checkpoints=[r['sources'] for r in reports])
    except Exception as error:
        status(state='needs_attention', error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'run'))
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else run)(ROOT)
