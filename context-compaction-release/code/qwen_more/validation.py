"""Evaluate only the new writer on the unchanged additional96 panel."""
from pathlib import Path

from compaction_dpo.core import read, write, sha, fingerprint
from qwen_continuation.validation import relabel_additional


def run(root, phase):
    from compaction_dpo.modeling import Runtime
    from compaction_dpo.data import paragraph_groups
    from full_compaction_training.protocol import Config
    from full_compaction_training import engine
    from judge_training import state
    from tools.rotate_compaction_blocks import paired_comparison
    output = phase/'additional-validation'
    old = root/'qwen-1250-20261201/additional-validation'
    panel = read(output/'data.json')
    cfg = Config(**read(phase/'configs/qwen-strict.json')).validate()
    runtime = Runtime(cfg)
    checkpoint = phase/'qwen-strict/epoch-005'
    checkpoint_hash = sha(checkpoint/'checkpoint/training.pt')
    expected = read(checkpoint/'dev.json')['policy']
    if state.restore(runtime, checkpoint/'checkpoint/training.pt', restore_rng=False)['policy'] != expected:
        raise ValueError('Loaded the wrong 1500-source policy')
    original_write = engine.write
    def write_panel(path, value):
        if Path(path).parent.name == 'dev-cache' and 'generation' in value:
            value['panel'] = 'additional96'
        if Path(path).name == 'dev.json' and 'records' in value:
            relabel_additional(value)
            value['scope'] = 'Reused additional96 development panel; unchanged inputs/retrieval, no optimizer steps or API calls.'
        original_write(path, value)
    engine.write = write_panel
    write(output/'status.json', {'state': 'evaluating', 'checkpoint': 'qwen1500', 'sources': 96})
    current = engine.evaluate(runtime, panel, output/'qwen1500', output, 0, available_seconds=None)
    if len(current['records']) != 96 or current['policy'] != expected:
        raise ValueError('Incomplete new-policy evaluation')
    if sha(checkpoint/'checkpoint/training.pt') != checkpoint_hash:
        raise ValueError('Inference modified the new checkpoint')
    reports = {n: read(old/n/'epoch-000/dev.json') for n in ('qwen750', 'qwen1000', 'qwen1250', 'gpt750_anchor')}
    reports['qwen1500'] = current
    records = {r['id']: r for r in panel['splits']['dev']}
    rows = {n: {r['source_id']: r for r in d['records']} for n, d in reports.items()}
    for name, values in rows.items():
        if set(values) != set(records):
            raise ValueError('Additional validation source IDs differ')
        if any(fingerprint(values[s]['retrieval_only']) != fingerprint(rows['qwen1250'][s]['retrieval_only']) for s in records):
            raise ValueError('Frozen retrieval/reader baseline changed')
    comparisons = {}
    for subset, ids in [('all96', list(records))]+[
        ('hop'+str(h), [s for s, rec in records.items() if rec['metadata']['hops'] == h]) for h in (2, 3, 4)]:
        groups = [[r['id'] for r in g] for g in paragraph_groups([records[s] for s in ids])]
        comparisons[subset] = {'qwen1500_minus_'+name: paired_comparison(
            {s: rows['qwen1500'][s] for s in ids}, {s: rows[name][s] for s in ids}, groups, 20261202)
            for name in ('qwen1250', 'qwen1000', 'qwen750', 'gpt750_anchor')}
    write(output/'results.json', {'qa': {n: d['summary'] for n, d in reports.items()},
        'paired_comparisons': comparisons, 'selection': read(output/'selection.json'),
        'only_new_generations': 'qwen1500', 'reused_prior_evaluations': list(reports)[:-1],
        'api_calls': 0, 'inference_only': True,
        'caution': 'The same development panel is reused. Four-hop coverage is limited and paragraphs form 44 clusters; this is not a final untouched test.'})
    write(output/'COMPLETE.json', {'results_sha256': sha(output/'results.json')})
    write(output/'status.json', {'state': 'complete', 'checkpoint': 'qwen1500'})
