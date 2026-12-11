"""One additional Qwen block on the already protected source order."""
import argparse
from collections import Counter
import math
from pathlib import Path
import shutil
import subprocess
import sys

from compaction_dpo.core import read, write, sha, frozen_json
from feedback_revision.core import strict_judge_preference
from qwen_continuation.data import link_cache

NAME = 'qwen-1500-20261202'
PRIOR = 'qwen-1250-20261201'


def next_sources(data):
    order = data['provenance']['training_order']
    if len(order) < 1500 or len(set(order[:1500])) != 1500:
        raise ValueError('Need the next 250 distinct protected training sources')
    blocked = set(data['provenance']['quarantined_future_training_sources'])
    if blocked.intersection(order):
        raise ValueError('A quarantined source was reintroduced into training')
    return order[1250:1500]


def validate_parent(progress):
    if (progress['last_source_index'], progress['completed_epochs'], progress['completed_batches']) != (1250, 5, 160):
        raise ValueError('Parent must have completed exactly 1250 sources')
    return dict(progress)


def validate_panel_protection(data, panel):
    protected = {p for r in panel['splits']['dev'] for p in r['paragraph_hashes']}
    if any(protected.intersection(r['paragraph_hashes']) for r in data['splits']['train']):
        raise ValueError('Training overlaps the additional96 passages')


def copy_frozen(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        if sha(source) != sha(destination):
            raise ValueError('A frozen copied artifact differs')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name+'.writing')
    shutil.copyfile(source, tmp)
    tmp.replace(destination)


def source_hashes():
    paths = list(Path('qwen_more').glob('*.py'))+[
        Path(__file__), Path('tools/run_qwen_1500.py'), Path('tools/run_qwen_1500_validation.py'),
        Path('scripts/run_qwen_1500.sh'), Path('feedback_revision/core.py'), Path('feedback_revision/modeling.py'),
        Path('qwen_continuation/data.py'), Path('qwen_continuation/validation.py')]
    return {str(p): sha(p) for p in sorted(paths)}


def prepare(root):
    root = Path(root).resolve()
    prior, phase = root/PRIOR, root/NAME
    phase.mkdir(parents=True, exist_ok=True)
    if read(prior/'COMPLETE.json')['results_sha256'] != sha(prior/'results.json'):
        raise ValueError('Previous phase is not verified complete')
    previous = read(prior/'plan.json')
    protected = dict(previous['protected_files'])
    suffixes = ['data.json', 'plan.json', 'results.json', 'COMPLETE.json', 'gap-rule.json',
        'qwen-strict/progress.json', 'qwen-strict/manifest.json', 'qwen-strict/COMPLETE.json',
        'qwen-strict/epoch-004/checkpoint/training.pt', 'qwen-strict/epoch-004/dev.json',
        'qwen-strict/fixed-probe/results.json', 'additional-validation/data.json',
        'additional-validation/selection.json', 'additional-validation/results.json', 'additional-validation/COMPLETE.json']
    suffixes += ['additional-validation/'+n+'/epoch-000/dev.json' for n in ('qwen750', 'qwen1000', 'qwen1250', 'gpt750_anchor')]
    protected.update({str(prior/s): sha(prior/s) for s in suffixes})
    data, panel = read(prior/'data.json'), read(prior/'additional-validation/data.json')
    validate_panel_protection(data, panel)
    ids = next_sources(data)
    copy_frozen(prior/'data.json', phase/'data.json')
    copy_frozen(prior/'gap-rule.json', phase/'gap-rule.json')
    for name in ('data.json', 'selection.json'):
        copy_frozen(prior/'additional-validation'/name, phase/'additional-validation'/name)
    for directory in (phase, phase/'additional-validation'):
        for name in ('retrieval', 'dense', 'reader-baselines', 'baseline-answer-cache'):
            link_cache(directory, name, root/name)
    progress = validate_parent(read(prior/'qwen-strict/progress.json'))
    parent = {'checkpoint': str(prior/'qwen-strict/epoch-004/checkpoint/training.pt'),
              'checkpoint_sha256': sha(prior/'qwen-strict/epoch-004/checkpoint/training.pt'),
              'policy': read(prior/'qwen-strict/epoch-004/dev.json')['policy'],
              'training_sources': 1250, 'progress': progress}
    plan = {'protocol': 'unchanged-qwen1250-to1500-v1', 'parents': {'qwen': parent},
        'new_training_sources': ids, 'new_sources': 250, 'target_sources': 1500, 'through_epoch': 5,
        'protected_files': protected, 'revision_source_hashes': source_hashes(),
        'dataset_sha256': sha(phase/'data.json'), 'additional_data_sha256': sha(phase/'additional-validation/data.json'),
        'runtime_snapshot': str(root/'source-snapshot'), 'training_order': 'Inherit prior protected dataset, never the original unfiltered order.',
        'paused_arms': ['GPT', 'NLL'], 'new_api_calls_expected': 0,
        'unchanged': ['prompts', 'strict explicit ties', 'rank4 alpha8', 'Adam state and learning rate',
                      'eight-source schedule', 'R512 retrieval', 'frozen reader/reference', 'thinking disabled'],
        'evaluation': 'Existing QA64 and fixed preference64, plus the same additional96. Generate only the new additional-panel policy and reuse old checkpoint outputs.',
        'additional_panel_role': 'Reused development panel, not a new untouched test.'}
    frozen_json(phase/'plan.json', plan)
    branch = phase/'qwen-strict'
    cfg = dict(read(prior/'qwen-strict/manifest.json')['config'], dataset=str(phase/'data.json'), output=str(branch))
    frozen_json(phase/'configs/qwen-strict.json', cfg)
    if not (branch/'PARENT_IMPORTED.json').exists():
        if (branch/'manifest.json').exists():
            raise ValueError('Refuse to seed an existing training branch')
        checkpoint = branch/'checkpoints/batch-000160'
        copy_frozen(parent['checkpoint'], checkpoint/'training.pt')
        write(checkpoint/'commit.json', {'policy': parent['policy'], 'progress': progress,
                                       'training_pt_sha256': parent['checkpoint_sha256']})
        write(branch/'progress.json', progress)
        write(branch/'PARENT_IMPORTED.json', {'parent': parent, 'isolated_copy': True})
    elif read(branch/'PARENT_IMPORTED.json')['parent'] != parent:
        raise ValueError('Different imported parent')
    print('QWEN_1500_PREPARED', str(phase), flush=True)
    return phase, plan


def audit_inspection(phase, plan):
    branch = phase/'qwen-strict'
    batch = branch/'epoch-005/batch-000'
    start = read(batch/'start.json')
    if start['sources'] != plan['new_training_sources'][:8] or start['policy'] != plan['parents']['qwen']['policy']:
        raise ValueError('Inspection differs from the parent or intended source order')
    labels = [read(p) for p in (batch/'labels').glob('*.json')]
    if len(labels) != 8:
        raise ValueError('Incomplete eight-source inspection')
    accepted = [p for l in labels for p in l['accepted']]
    for labeled in labels:
        for pair in labeled['accepted']+labeled['rejected']:
            if pair['labels']['judge'] != strict_judge_preference(pair['judge'], pair['a'], pair['b']) or pair['training_weight'] != 1.:
                raise ValueError('Judge rule or unit weights changed')
    training = read(batch/'training.json')
    if len(training['losses']) != len(accepted):
        raise ValueError('Accepted pairs not trained exactly once')
    if accepted:
        if not training['updates'] or training['before_sha256'] == training['after_sha256']:
            raise ValueError('Accepted pairs did not update the adapter')
        if any(not math.isfinite(s['gradient_norm_before_clipping']) or s['gradient_norm_before_clipping'] <= 0 for s in training['steps']):
            raise ValueError('Invalid gradient norm')
    if any(not math.isfinite(r['loss']) for r in training['losses']):
        raise ValueError('Nonfinite loss')
    write(branch/'inspection-audit.json', {'passed': True, 'sources': 8, 'accepted_pairs': len(accepted),
                                         'updates': training['updates'], 'not_validation': True})


def final_report(root, phase):
    from compaction_dpo.data import paragraph_groups
    from tools.rotate_compaction_blocks import paired_comparison
    data = read(phase/'data.json')
    cur = read(phase/'qwen-strict/epoch-005/dev.json')
    old = read(root/PRIOR/'qwen-strict/epoch-004/dev.json')
    records = {r['id']: r for r in data['splits']['dev']}
    rows = [{r['source_id']: r for r in d['records']} for d in (cur, old)]
    if any(set(rs) != set(records) for rs in rows):
        raise ValueError('Unmatched primary QA panels')
    paired = {}
    for name, ids in [('fresh48', data['provenance']['fresh_dev_ids']), ('legacy16', data['provenance']['legacy_dev_ids']), ('all64', list(records))]:
        groups = [[r['id'] for r in g] for g in paragraph_groups([records[s] for s in ids])]
        paired[name] = paired_comparison({s: rows[0][s] for s in ids}, {s: rows[1][s] for s in ids}, groups, 20261202)
    labels = [read(p) for p in (phase/'qwen-strict/epoch-005').glob('batch-*/labels/*.json')]
    training = [read(p) for p in (phase/'qwen-strict/epoch-005').glob('batch-*/training.json')]
    accepted = [p for l in labels for p in l['accepted']]
    write(phase/'results.json', {'qa': {'qwen1500': cur['summary'], 'qwen1250': old['summary']},
        'paired_1500_minus_1250': paired, 'fixed_probe': read(phase/'qwen-strict/fixed-probe/results.json'),
        'training': {'sources': len(labels), 'accepted_pairs': len(accepted), 'updates': sum(t['updates'] for t in training),
                     'signals': dict(Counter(p['labels']['judge']['signal'] for p in accepted))},
        'additional_validation': read(phase/'additional-validation/results.json')})
    write(phase/'COMPLETE.json', {'results_sha256': sha(phase/'results.json'), 'prior_files_unchanged': True})


def execute(root):
    root = Path(root).resolve()
    phase, plan = prepare(root)
    def protect():
        if any(sha(p) != h for p, h in plan['protected_files'].items()):
            raise ValueError('A previous artifact changed')
        if source_hashes() != plan['revision_source_hashes'] or sha(phase/'data.json') != plan['dataset_sha256'] or sha(phase/'additional-validation/data.json') != plan['additional_data_sha256']:
            raise ValueError('Frozen continuation code or inputs changed')
    def status(**fields):
        write(phase/'status.json', fields)
        write(root/'active-phase.json', dict(phase=NAME, status_file=str(phase/'status.json'), **fields))
    script = Path('tools/run_qwen_1500.py').resolve()
    def stage(inspect=False):
        args = [sys.executable, str(script), '--phase', str(phase), '--variant', 'qwen-strict']
        subprocess.run(args+(['--inspect'] if inspect else []), cwd=root/'source-snapshot', check=True)
    try:
        protect()
        if (phase/'COMPLETE.json').exists():
            return
        status(state='retrieval', target_sources=1500)
        # The original full-corpus order would reintroduce quarantined passages here.
        subprocess.run([sys.executable, '-c',
            'from pathlib import Path; import sys; from full_compaction_training.data import retrieve; retrieve(Path(sys.argv[1]), 5)',
            str(phase)], cwd=root/'source-snapshot', check=True)
        status(state='inspection', target_sources=1258)
        if not (phase/'qwen-strict/inspection-audit.json').exists():
            stage(inspect=True)
            audit_inspection(phase, plan)
        protect()
        status(state='training_validation_and_probe', target_sources=1500)
        if not (phase/'qwen-strict/COMPLETE.json').exists():
            stage()
        protect()
        status(state='additional_validation', checkpoint='qwen1500', sources=96)
        if not (phase/'additional-validation/COMPLETE.json').exists():
            subprocess.run([sys.executable, str(Path('tools/run_qwen_1500_validation.py').resolve()),
                '--root', str(root), '--phase', str(phase)], cwd=root/'source-snapshot', check=True)
        protect()
        final_report(root, phase)
        status(state='complete', sources=1500)
    except Exception as error:
        status(state='needs_attention', error_type=type(error).__name__)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--root', default='artifacts/full-compaction-20261125')
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else execute)(Path(args.root))
