"""Continue Qwen from 1000 to 1250 and check an additional validation panel."""
import argparse
from collections import Counter
import math
from pathlib import Path
import shutil
import statistics as st
import subprocess
import sys

from compaction_dpo.core import read, write, sha, frozen_json
from feedback_revision.core import gap_weight, strict_judge_preference

NAME = 'qwen-1250-20261201'
PRIOR = 'feedback-1000-20261129'
VARIANTS = ('qwen-strict',)


def next_sources(order):
    ids = order[1000:1250]
    if len(ids) != 250 or len(set(order[:1250])) != 1250:
        raise ValueError('Need the next 250 distinct ordered sources, without replay')
    return ids


def validate_parent_progress(progress):
    if (progress['last_source_index'], progress['completed_epochs'], progress['completed_batches']) != (1000, 4, 128):
        raise ValueError('Parent must have completed exactly 1000 sources, four blocks and 128 batches')
    return dict(progress)


def source_hashes():
    paths = list(Path('qwen_continuation').glob('*.py')) + [Path('tools/run_qwen_1250.py'),
        Path(__file__), Path('scripts/run_qwen_1250.sh'), Path('tools/run_additional_validation.py'),
        Path('feedback_revision/core.py'), Path('feedback_revision/modeling.py')]
    return {str(p): sha(p) for p in sorted(paths)}


def prepare(root):
    root = Path(root).resolve()
    prior, phase = root/PRIOR, root/NAME
    phase.mkdir(parents=True, exist_ok=True)
    if read(prior/'COMPLETE.json')['results_sha256'] != sha(prior/'results.json'):
        raise ValueError('Prior completed results failed integrity check')
    prior_plan = read(prior/'plan.json')
    protected = dict(prior_plan['protected_files'])
    parents = {}
    for variant in ('qwen-strict', 'gpt-strict', 'nll-weighted'):
        branch = prior/variant
        for suffix in ('progress.json', 'manifest.json', 'COMPLETE.json', 'epoch-003/dev.json',
                       'epoch-003/COMPLETE.json', 'epoch-003/checkpoint/training.pt', 'fixed-probe/results.json'):
            path = branch/suffix
            protected[str(path)] = sha(path)
        if variant in VARIANTS:
            progress = validate_parent_progress(read(branch/'progress.json'))
            parents[variant.split('-')[0]] = {'checkpoint': str(branch/'epoch-003/checkpoint/training.pt'),
                'checkpoint_sha256': sha(branch/'epoch-003/checkpoint/training.pt'),
                'policy': read(branch/'epoch-003/dev.json')['policy'], 'training_sources': 1000,
                'progress': progress, 'prior_branch': str(branch)}
    rule = read(prior/'gap-rule.json')
    frozen_json(phase/'gap-rule.json', rule)
    ledgers = prior_plan['api_prior_ledgers']+[str(prior/'gpt-strict/api-ledger.json')]
    protected.update({str(p): sha(p) for p in map(Path, ledgers)})
    protected.update({str(prior/f): sha(prior/f) for f in ('results.json', 'COMPLETE.json', 'plan.json', 'gap-rule.json')})
    from qwen_continuation.data import prepare_additional
    panel_audit = prepare_additional(root, phase)
    dataset = read(phase/'data.json')
    plan = {'protocol': 'unchanged-feedback-qwen-parent1000-to1250-v1', 'parents': parents,
        'variants': list(VARIANTS), 'new_training_sources': next_sources(dataset['provenance']['training_order']),
        'new_sources_per_branch': 250, 'target_sources': 1250, 'through_epoch': 4,
        'dataset_sha256': sha(phase/'data.json'), 'original_dataset_sha256': sha(root/'data.json'),
        'gap_rule_sha256': sha(phase/'gap-rule.json'),
        'revision_source_hashes': source_hashes(), 'protected_files': protected,
        'runtime_snapshot': str(root/'source-snapshot'), 'api_prior_ledgers': ledgers, 'api_total_cap_usd': 10,
        'unchanged': ['writer and judge prompts', 'strict explicit-tie rule', 'NLL gap calibration and length price',
                      'LoRA structure', 'Adam state and learning rate', 'source order and eight-source schedule',
                      'R512 frozen retrieval', 'reader and reference', 'thinking disabled'],
        'validation': 'Same 64 QA cases and fixed 64 preference pairs; fresh48 primary, legacy16 separate. No new preference judgments for the probe.',
        'inspection': 'Audit the first committed eight-source batch in each branch before the full blocks.',
        'paused_arms': 'Keep all GPT and NLL checkpoints unchanged; protected by hashes.',
        'additional_validation': panel_audit,
        'additional_validation_data_sha256': sha(phase/'additional-validation/data.json'),
        'additional_checkpoints': ['Qwen750', 'Qwen1000', 'Qwen1250', 'GPT750 anchor'],
        'future_training_quarantine': 'Use this phase/data.json; future overlaps were removed and the first1250 are unchanged.',
        'no_title_evaluation': False, 'evaluation_time_limit': None}
    frozen_json(phase/'plan.json', plan)
    for variant in VARIANTS:
        arm = variant.split('-')[0]
        parent = parents[arm]
        branch = phase/variant
        cfg = dict(read(prior/variant/'manifest.json')['config'], dataset=str(phase/'data.json'), output=str(branch))
        if arm == 'gpt':
            cfg['api_prior_ledgers'] = ledgers
        frozen_json(phase/'configs'/(variant+'.json'), cfg)
        if (branch/'PARENT_IMPORTED.json').exists():
            if read(branch/'PARENT_IMPORTED.json')['parent'] != parent:
                raise ValueError('Imported parent differs')
            continue
        if (branch/'manifest.json').exists():
            raise ValueError('Refuse to replace existing branch state')
        checkpoint = branch/'checkpoints/batch-000128'
        checkpoint.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint/'training.pt.writing'
        shutil.copyfile(parent['checkpoint'], temporary)
        temporary.replace(checkpoint/'training.pt')
        if sha(checkpoint/'training.pt') != parent['checkpoint_sha256']:
            raise ValueError('Checkpoint copy differs from completed parent1000')
        write(checkpoint/'commit.json', {'policy': parent['policy'], 'progress': parent['progress'],
                                       'training_pt_sha256': parent['checkpoint_sha256']})
        write(branch/'progress.json', parent['progress'])
        write(branch/'PARENT_IMPORTED.json', {'parent': parent, 'isolated_copy': True})
    print('QWEN_1250_PREPARED', str(phase), flush=True)
    return phase, plan, rule


def audit_inspection(phase, variant, plan, rule):
    branch = phase/variant
    directory = branch/'epoch-004/batch-000'
    start = read(directory/'start.json')
    arm = variant.split('-')[0]
    if start['sources'] != plan['new_training_sources'][:8] or start['policy'] != plan['parents'][arm]['policy']:
        raise ValueError('Inspection source order or parent policy differs')
    labels = [read(p) for p in sorted((directory/'labels').glob('*.json'))]
    if len(labels) != 8:
        raise ValueError('Need all eight inspection sources')
    for labeled in labels:
        for pair in labeled['accepted']+labeled['rejected']:
            label = pair['labels']['judge']
            if variant.endswith('-strict'):
                if label != strict_judge_preference(pair['judge'], pair['a'], pair['b']):
                    raise ValueError('Strict judge rule changed')
            elif label['winner'] is not None and not math.isclose(pair['training_weight'], gap_weight(abs(label['gap']), rule)):
                raise ValueError('NLL gap weighting changed')
    pairs = [p for l in labels for p in l['accepted']]
    training = read(directory/'training.json')
    if len(training['losses']) != len(pairs):
        raise ValueError('Each accepted pair must be trained exactly once')
    if pairs:
        if not training['updates'] or training['before_sha256'] == training['after_sha256']:
            raise ValueError('Accepted inspection pairs did not update the adapter')
        if not training['steps'] or any(not math.isfinite(s['gradient_norm_before_clipping']) or s['gradient_norm_before_clipping'] <= 0 for s in training['steps']):
            raise ValueError('Inspection has invalid gradients')
    for loss in training['losses']:
        if not math.isfinite(loss['loss']) or not math.isclose(loss['loss'], loss['unweighted_loss']*loss['training_weight'], rel_tol=2e-6, abs_tol=2e-7):
            raise ValueError('Inspection weighted loss is inconsistent')
    report = {'passed': True, 'sources': start['sources'], 'pairs': len(pairs), 'updates': training['updates'],
              'mean_weight': st.mean(p['training_weight'] for p in pairs) if pairs else None,
              'scope': 'Operational inspection; not a validation result.'}
    write(branch/'inspection-audit.json', report)
    return report


def summarize_training(branch):
    labels = [read(p) for p in (branch/'epoch-004').glob('batch-*/labels/*.json')]
    pairs = [p for l in labels for p in l['accepted']]
    training = [read(p) for p in (branch/'epoch-004').glob('batch-*/training.json')]
    return {'sources': len(labels), 'accepted_pairs': len(pairs), 'new_updates': sum(t['updates'] for t in training),
            'mean_weight': st.mean(p['training_weight'] for p in pairs) if pairs else None,
            'accepted_signals': dict(Counter(p['labels']['judge']['signal'] for p in pairs)),
            'rejected_signals': dict(Counter(p['labels']['judge']['signal'] for l in labels for p in l['rejected']))}


def final_report(root, phase):
    from compaction_dpo.data import paragraph_groups
    from tools.rotate_compaction_blocks import paired_comparison
    dataset = read(root/'data.json')
    records = {r['id']: r for r in dataset['splits']['dev']}
    qa = {v+'1250': read(phase/v/'epoch-004/dev.json') for v in VARIANTS}
    qa.update({v+'1000': read(root/PRIOR/v/'epoch-003/dev.json') for v in VARIANTS})
    rows = {name: {r['source_id']: r for r in d['records']} for name, d in qa.items()}
    for name, rs in rows.items():
        if set(rs) != set(records):
            raise ValueError('Evaluation panels are not matched')
    comparisons = {}
    for panel, ids in [('fresh48', dataset['provenance']['fresh_dev_ids']),
                       ('legacy16', dataset['provenance']['legacy_dev_ids']), ('all64', list(records))]:
        groups = [[r['id'] for r in g] for g in paragraph_groups([records[s] for s in ids])]
        comparisons[panel] = {v: paired_comparison({s: rows[v+'1250'][s] for s in ids},
            {s: rows[v+'1000'][s] for s in ids}, groups, 20261201) for v in VARIANTS}
    report = {'qa': {name: d['summary'] for name, d in qa.items()}, 'paired_1250_minus_1000': comparisons,
              'fixed_probes': {v: read(phase/v/'fixed-probe/results.json') for v in VARIANTS},
              'training': {v: summarize_training(phase/v) for v in VARIANTS},
              'additional_validation': read(phase/'additional-validation/results.json'),
              'scope': 'Same prompt and feedback rules; one isolated single-pass continuation, 1001..1250. No control-arm continuation.'}
    write(phase/'results.json', report)
    write(phase/'COMPLETE.json', {'results_sha256': sha(phase/'results.json'), 'prior_artifacts_unchanged': True})


def execute(root):
    root = Path(root).resolve()
    phase, plan, rule = prepare(root)
    def protect():
        if any(sha(path) != expected for path, expected in plan['protected_files'].items()):
            raise ValueError('A protected prior artifact changed')
        if source_hashes() != plan['revision_source_hashes']:
            raise ValueError('Continuation code changed after freezing')
        if sha(phase/'data.json') != plan['dataset_sha256'] or sha(phase/'additional-validation/data.json') != plan['additional_validation_data_sha256']:
            raise ValueError('Frozen training or additional-validation dataset changed')
    def status(**fields):
        write(phase/'status.json', fields)
        write(root/'active-phase.json', dict(phase=NAME, status_file=str(phase/'status.json'), **fields))
    script = Path('tools/run_qwen_1250.py').resolve()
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
        status(state='retrieval', target_sources=1250)
        subprocess.run([sys.executable, '-m', 'full_compaction_training.data', 'retrieve', '--epoch', '4'],
                       cwd=root/'source-snapshot', check=True)
        for variant in VARIANTS:
            status(state='inspection', variant=variant, target_sources=1008)
            if not (phase/variant/'inspection-audit.json').exists():
                stage(variant, inspect=True)
                audit_inspection(phase, variant, plan, rule)
            protect()
        for variant in VARIANTS:
            status(state='training_validation_and_probe', variant=variant, target_sources=1250)
            if not (phase/variant/'COMPLETE.json').exists():
                stage(variant)
            protect()
        if not (phase/'additional-validation/COMPLETE.json').exists():
            status(state='additional_validation_retrieval', sources=96)
            subprocess.run([sys.executable, '-c',
                'from pathlib import Path; import sys; from full_compaction_training.data import retrieve; retrieve(Path(sys.argv[1]), 0)',
                str(phase/'additional-validation')], cwd=root/'source-snapshot', check=True)
            status(state='additional_validation', sources=96, checkpoints=4)
            subprocess.run([sys.executable, str(Path('tools/run_additional_validation.py').resolve()),
                '--root', str(root), '--phase', str(phase)], cwd=root/'source-snapshot', check=True)
            protect()
        final_report(root, phase)
        status(state='complete', sources_per_branch=1250)
    except Exception as error:
        status(state='needs_attention', error_type=type(error).__name__)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--root', default='artifacts/full-compaction-20261125')
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else execute)(Path(args.root))
