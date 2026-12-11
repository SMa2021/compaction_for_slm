"""Prepare and gate four isolated, matched parent-500 continuations."""
import argparse
from collections import Counter
import math
from pathlib import Path
import shutil
import statistics as st
import subprocess
import sys

from compaction_dpo.core import read, write, sha, fingerprint, frozen_json
from feedback_revision.core import calibrate_gaps, gap_weight, strict_judge_preference


NAME = 'feedback-revision-20261128'
VARIANTS = ('qwen-strict', 'gpt-strict', 'nll-control', 'nll-weighted')
INSPECT_ORDER = ('nll-weighted', 'nll-control', 'qwen-strict', 'gpt-strict')


def source_hashes():
    return {str(p): sha(p) for p in sorted(list(Path('feedback_revision').glob('*.py')) +
            [Path('tools/run_feedback_revision.py'), Path(__file__), Path('scripts/run_feedback_revision.sh')])}


def prepare(root):
    root = Path(root).resolve()
    phase = root/NAME
    phase.mkdir(parents=True, exist_ok=True)
    inputs, gaps = {}, []
    for path in sorted((root/'nll').glob('epoch-00[01]/batch-*/labels/*.json')):
        inputs[str(path)] = sha(path)
        gaps += [abs(p['labels']['judge']['gap']) for p in read(path)['accepted']]
    rule = dict(calibrate_gaps(gaps), calibration_scope='Accepted NLL training pairs from sources 1..500 only; no validation outcomes.',
                input_labels_sha256=fingerprint(inputs))
    frozen_json(phase/'gap-rule.json', rule)
    dataset = read(root/'data.json')
    ids = dataset['provenance']['training_order'][500:750]
    if len(ids) != 250:
        raise ValueError('Need 250 matched new training sources')
    parents, protected = {}, {}
    for arm in ('qwen', 'gpt', 'nll'):
        parent = root/arm/'epoch-001'
        parents[arm] = {'checkpoint': str(parent/'checkpoint/training.pt'),
                        'checkpoint_sha256': sha(parent/'checkpoint/training.pt'),
                        'policy': read(parent/'dev.json')['policy'], 'training_sources': 500}
        paths = [root/arm/'progress.json', root/arm/'manifest.json']
        for epoch in (0, 1, 2):
            paths += [root/arm/('epoch-%03d'%epoch)/suffix
                      for suffix in ('checkpoint/training.pt', 'dev.json', 'COMPLETE.json')]
        protected.update({str(p): sha(p) for p in paths if p.exists()})
    ledger_paths = [Path('artifacts/judge-openai-gpt6luna-lambda75-20261124/run/api-ledger.json').resolve(),
                    Path('artifacts/judge-openai-tieshorter-20261124/run/api-ledger.json').resolve(),
                    root/'gpt/api-ledger.json', root/'learning-diagnostics-20261127/gpt-labels/api-ledger.json']
    protected.update({str(p): sha(p) for p in ledger_paths})
    plan = {'protocol': 'feedback-revision-matched-parent500-v1', 'parents': parents,
            'variants': list(VARIANTS), 'inspection_order': list(INSPECT_ORDER),
            'new_training_sources': ids, 'new_sources_per_branch': 250,
            'dataset_sha256': sha(root/'data.json'), 'gap_rule_sha256': sha(phase/'gap-rule.json'),
            'protected_files': protected, 'revision_source_hashes': source_hashes(),
            'runtime_snapshot': str(root/'source-snapshot'),
            'judge_rule': 'Keep consistent A/B. Shorter only on two explicit TIE judgments. Drop uncertainty, disagreements and malformed judgments.',
            'nll_rule': 'Same intermediate+final NLL plus 0.1 ratio cost. Bounded globally normalized gap weights; no extra filtering beyond original 0.001 margin.',
            'optimizer': 'Restore parent500 Adam and RNG; same rank4 alpha8, learning rate, frozen reader/reference and eight-source batches.',
            'validation': 'Same 64 source-disjoint cases, fresh48 primary and legacy16 separate. Same frozen 64 preference pairs, relabel judge probes from cached raw judgments only.',
            'inspection': 'Commit one eight-source batch per branch, audit labels/weights/gradients/checkpoint, then proceed automatically if all four pass.',
            'api_total_cap_usd': 10, 'api_prior_ledgers': [str(p) for p in ledger_paths],
            'order': list(VARIANTS), 'no_title_evaluation': False,
            'interpretation': 'Continuation ablation from 500, not a clean from-zero comparison. Unweighted NLL control isolates weighting from additional training.'}
    frozen_json(phase/'plan.json', plan)
    for variant in VARIANTS:
        arm = variant.split('-')[0]
        branch = phase/variant
        cfg = dict(read(root/arm/'manifest.json')['config'], output=str(branch), dataset=str(root/'data.json'))
        if arm == 'gpt':
            cfg['api_prior_ledgers'] = plan['api_prior_ledgers']
        frozen_json(phase/'configs'/(variant+'.json'), cfg)
        if (branch/'PARENT_IMPORTED.json').exists():
            imported = read(branch/'PARENT_IMPORTED.json')
            if imported['parent'] != parents[arm]:
                raise ValueError('Different imported parent')
            continue
        if (branch/'manifest.json').exists():
            raise ValueError('Refuse to seed an existing branch without provenance')
        completions = [read(root/arm/('epoch-%03d'%e)/'COMPLETE.json') for e in (0, 1)]
        progress = {'completed_batches': 64, 'completed_epochs': 2,
                    'training_seconds': sum(v['training_seconds'] for v in completions),
                    'validation_seconds': sum(v['validation_seconds'] for v in completions),
                    'last_source_index': 500, 'arm': arm}
        checkpoint = branch/'checkpoints/batch-000064'
        checkpoint.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint/'training.pt.writing'
        shutil.copyfile(parents[arm]['checkpoint'], temporary)
        temporary.replace(checkpoint/'training.pt')
        if sha(checkpoint/'training.pt') != parents[arm]['checkpoint_sha256']:
            raise ValueError('Parent checkpoint copy differs')
        write(checkpoint/'commit.json', {'progress': progress, 'policy': parents[arm]['policy'],
                                        'training_pt_sha256': parents[arm]['checkpoint_sha256']})
        write(branch/'progress.json', progress)
        write(branch/'PARENT_IMPORTED.json', {'parent': parents[arm], 'progress': progress,
                                             'isolated_copy': True, 'original_training_artifacts_modified': False})
    print('FEEDBACK_REVISION_PREPARED', str(phase), 'max_weight', rule['maximum_weight'], flush=True)
    return phase, plan, rule


def audit_inspection(phase, variant, plan, rule):
    branch = phase/variant
    directory = branch/'epoch-002/batch-000'
    start = read(directory/'start.json')
    arm = variant.split('-')[0]
    if start['sources'] != plan['new_training_sources'][:8] or start['policy'] != plan['parents'][arm]['policy']:
        raise ValueError('First batch is not matched to the parent and common order')
    labels = [read(p) for p in sorted((directory/'labels').glob('*.json'))]
    if len(labels) != 8:
        raise ValueError('Inspection did not process eight sources')
    pairs = [p for l in labels for p in l['accepted']]
    for labeled in labels:
        for pair in labeled['accepted']+labeled['rejected']:
            verdict = pair['labels']['judge']
            if variant.endswith('-strict'):
                if verdict != strict_judge_preference(pair['judge'], pair['a'], pair['b']):
                    raise ValueError('Revised judge label is inconsistent with raw outputs')
            elif verdict['winner'] is not None:
                expected = gap_weight(abs(verdict['gap']), rule) if variant == 'nll-weighted' else 1.
                if not math.isclose(pair['training_weight'], expected):
                    raise ValueError('Wrong NLL pair weight')
    training = read(directory/'training.json')
    if not pairs or not training['updates'] or training['before_sha256'] == training['after_sha256']:
        raise ValueError('Inspection needs a real finite adapter update')
    if len(training['losses']) != len(pairs):
        raise ValueError('Each accepted pair must be trained exactly once')
    for loss in training['losses']:
        if not math.isfinite(loss['loss']) or not math.isclose(loss['loss'], loss['unweighted_loss']*loss['training_weight'], rel_tol=2e-6, abs_tol=2e-7):
            raise ValueError('Weighted loss or its audit is incorrect')
    if not training['steps'] or any(not math.isfinite(s['gradient_norm_before_clipping']) or s['gradient_norm_before_clipping'] <= 0 for s in training['steps']):
        raise ValueError('Missing finite nonzero gradients')
    report = {'passed': True, 'sources': start['sources'], 'pairs': len(pairs), 'updates': training['updates'],
              'mean_pair_weight': st.mean(p['training_weight'] for p in pairs),
              'signals': dict(Counter(p['labels']['judge']['signal'] for p in pairs)),
              'scope': 'Eight training sources; label, weight, gradient and isolated checkpoint checks. Not evidence of QA gains.'}
    write(branch/'inspection-audit.json', report)
    return report


def final_report(root, phase, plan):
    from compaction_dpo.data import paragraph_groups
    from tools.rotate_compaction_blocks import paired_comparison
    data = read(root/'data.json')
    recs = {r['id']: r for r in data['splits']['dev']}
    devs = {v: read(phase/v/'epoch-002/dev.json') for v in VARIANTS}
    devs.update({a+'500': read(root/a/'epoch-001/dev.json') for a in ('qwen', 'gpt', 'nll')})
    devs.update({a+'750': read(root/a/'epoch-002/dev.json') for a in ('qwen', 'gpt')})
    rows = {name: {r['source_id']: r for r in d['records']} for name, d in devs.items()}
    pairs = [(v, v.split('-')[0]+'500') for v in VARIANTS]+[
        ('qwen-strict', 'qwen750'), ('gpt-strict', 'gpt750'), ('nll-weighted', 'nll-control')]
    comparisons = {}
    for panel, ids in [('fresh48', data['provenance']['fresh_dev_ids']),
                       ('legacy16', data['provenance']['legacy_dev_ids']), ('all64', list(recs))]:
        groups = [[r['id'] for r in group] for group in paragraph_groups([recs[s] for s in ids])]
        comparisons[panel] = {a+'_minus_'+b: paired_comparison(
            {s: rows[a][s] for s in ids}, {s: rows[b][s] for s in ids}, groups, 20261128)
            for a, b in pairs}
    result = {'qa': {name: d['summary'] for name, d in devs.items()}, 'paired_comparisons': comparisons,
              'fixed_probes': {v: read(phase/v/'fixed-probe/results.json') for v in VARIANTS},
              'training': {v: training_summary(phase/v) for v in VARIANTS},
              'scope': 'Matched continuations from 500 through 750; same ordered next250 sources and protected dev64. All original artifacts preserved.'}
    write(phase/'results.json', result)
    write(phase/'COMPLETE.json', {'results_sha256': sha(phase/'results.json'), 'original_training_files_unchanged': True})


def training_summary(branch):
    labels = [read(p) for p in sorted((branch/'epoch-002').glob('batch-*/labels/*.json'))]
    pairs = [p for l in labels for p in l['accepted']]
    training = [read(p) for p in sorted((branch/'epoch-002').glob('batch-*/training.json'))]
    return {'sources': len(labels), 'pairs': len(pairs), 'new_updates': sum(t['updates'] for t in training),
            'mean_weight': st.mean(p['training_weight'] for p in pairs),
            'accepted_signals': dict(Counter(p['labels']['judge']['signal'] for p in pairs)),
            'rejected_signals': dict(Counter(p['labels']['judge']['signal'] for l in labels for p in l['rejected']))}


def execute(root):
    root = Path(root).resolve()
    phase, plan, rule = prepare(root)
    def protect():
        if any(sha(path) != expected for path, expected in plan['protected_files'].items()):
            raise ValueError('Original protected artifact changed')
        if source_hashes() != plan['revision_source_hashes']:
            raise ValueError('Revision code changed after freezing')
    def status(**fields):
        write(phase/'status.json', fields)
        write(root/'active-phase.json', dict(phase=NAME, status_file=str(phase/'status.json'), **fields))
    script = Path('tools/run_feedback_revision.py').resolve()
    def stage(variant, inspect=False):
        args = [sys.executable, str(script), '--phase', str(phase), '--variant', variant]
        if inspect:
            args.append('--inspect')
        if variant == 'gpt-strict':
            args = [sys.executable, '-m', 'tools.with_gpu_openai_key']+args
        subprocess.run(args, cwd=root/'source-snapshot', check=True)
    try:
        protect()
        if (phase/'COMPLETE.json').exists():
            return
        for variant in INSPECT_ORDER:
            status(state='inspection', variant=variant, target_sources=508)
            if not (phase/variant/'inspection-audit.json').exists():
                stage(variant, inspect=True)
                audit_inspection(phase, variant, plan, rule)
            protect()
        write(phase/'ALL_INSPECTIONS_PASSED.json', {v: read(phase/v/'inspection-audit.json') for v in VARIANTS})
        for variant in VARIANTS:
            status(state='training_validation_and_probe', variant=variant, target_sources=750)
            if not (phase/variant/'COMPLETE.json').exists():
                stage(variant)
            protect()
        final_report(root, phase, plan)
        status(state='complete', sources_per_branch=750)
    except Exception as error:
        status(state='needs_attention', error_type=type(error).__name__)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--root', default='artifacts/full-compaction-20261125')
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else execute)(Path(args.root))
