"""Evaluate protected additional96 with existing local writer checkpoints only."""
import argparse
from pathlib import Path

from compaction_dpo.core import read, write, sha


def relabel_additional(result):
    for row in result['records']:
        row['panel'] = 'additional96'
    result['summary']['by_panel'] = {'additional96': dict(result['summary']['all'])}
    result['scope'] = 'Additional96 official-dev panel; unequal hop counts and clustered overlapping passages. No training or preference-label API calls.'
    return result


def run(root, phase):
    from compaction_dpo.modeling import Runtime
    from compaction_dpo.data import paragraph_groups
    from full_compaction_training.protocol import Config
    from full_compaction_training import engine
    from judge_training import state
    from tools.rotate_compaction_blocks import paired_comparison
    output = phase/'additional-validation'
    panel = read(output/'data.json')
    cfg = Config(**read(phase/'configs/qwen-strict.json')).validate()
    runtime = Runtime(cfg)
    checkpoints = {
        'qwen750': root/'feedback-revision-20261128/qwen-strict/epoch-002',
        'qwen1000': root/'feedback-1000-20261129/qwen-strict/epoch-003',
        'qwen1250': phase/'qwen-strict/epoch-004',
        'gpt750_anchor': root/'feedback-revision-20261128/gpt-strict/epoch-002'}
    frozen = {str(p/'checkpoint/training.pt'): sha(p/'checkpoint/training.pt') for p in checkpoints.values()}
    original_write = engine.write
    def write_panel(path, value):
        if Path(path).parent.name == 'dev-cache' and 'generation' in value:
            value['panel'] = 'additional96'
        if Path(path).name == 'dev.json' and 'records' in value:
            relabel_additional(value)
        original_write(path, value)
    engine.write = write_panel
    reports = {}
    for name, checkpoint in checkpoints.items():
        expected = read(checkpoint/'dev.json')['policy']
        restored = state.restore(runtime, checkpoint/'checkpoint/training.pt', restore_rng=False)
        if restored['policy'] != expected:
            raise ValueError('Additional validation loaded the wrong checkpoint')
        write(output/'status.json', {'state': 'evaluating', 'checkpoint': name, 'sources': 96})
        result = engine.evaluate(runtime, panel, output/name, output, 0, available_seconds=None)
        if result['policy'] != expected or len(result['records']) != 96:
            raise ValueError('Incomplete additional validation')
        reports[name] = result
    if any(sha(path) != expected for path, expected in frozen.items()):
        raise ValueError('Inference modified a training checkpoint')
    records = {r['id']: r for r in panel['splits']['dev']}
    rows = {name: {r['source_id']: r for r in value['records']} for name, value in reports.items()}
    comparisons = {}
    for subset, ids in [('all96', list(records))]+[
        ('hop'+str(h), [sid for sid, rec in records.items() if rec['metadata']['hops'] == h]) for h in (2, 3, 4)]:
        groups = [[r['id'] for r in group] for group in paragraph_groups([records[s] for s in ids])]
        pairs = [('qwen1250', 'qwen1000'), ('qwen1250', 'qwen750'), ('qwen1000', 'qwen750'),
                 ('qwen1250', 'gpt750_anchor')]
        comparisons[subset] = {a+'_minus_'+b: paired_comparison(
            {s: rows[a][s] for s in ids}, {s: rows[b][s] for s in ids}, groups, 20261201)
            for a, b in pairs}
    write(output/'results.json', {'qa': {name: value['summary'] for name, value in reports.items()},
        'paired_comparisons': comparisons, 'selection': read(output/'selection.json'),
        'inference_only': True, 'api_calls': 0,
        'caution': 'Additional development panel. Few independently novel four-hop clusters; show hop-specific intervals and do not claim representative balanced coverage.'})
    write(output/'COMPLETE.json', {'results_sha256': sha(output/'results.json'), 'training_checkpoints_unchanged': True})
    write(output/'status.json', {'state': 'complete', 'checkpoints': list(checkpoints)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--phase', required=True)
    args = parser.parse_args()
    run(Path(args.root), Path(args.phase))
