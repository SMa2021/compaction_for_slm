"""Freeze additional development questions without consulting reader outcomes."""
import copy
from collections import Counter
from pathlib import Path

from compaction_dpo.core import fingerprint, read, write, sha, frozen_json
from compaction_dpo.data import load_examples, paragraph_groups


def select_additional(examples, original, prior_question_ids=(), size=96):
    from full_compaction_training.data import hashes
    protected = original['splits']['dev']+original['splits']['test']+original['splits']['train'][:1250]
    seen_paragraphs = {p for r in protected for p in r['paragraph_hashes']}
    seen_questions = set(prior_question_ids)|{q['id'] for r in protected for q in r['qas']}
    candidates = {h: [] for h in (2, 3, 4)}
    for e in sorted(examples, key=lambda e: fingerprint([20261201, 'additional-validation', e['id']])):
        h = len(e['question_decomposition'])
        if h not in candidates or e['id'] in seen_questions or not e.get('answerable', True):
            continue
        if not seen_paragraphs.intersection(hashes(e)):
            candidates[h].append(e)
    counts = {4: min(10, len(candidates[4])), 3: min(38, len(candidates[3]))}
    counts[2] = size-counts[3]-counts[4]
    if counts[2] < 0 or len(candidates[2]) < counts[2]:
        raise ValueError('Insufficient unseen official-dev questions for the specified panel')
    selected = [e for h in (2, 3, 4) for e in candidates[h][:counts[h]]]
    return selected, {'candidate_counts': {str(h): len(v) for h, v in candidates.items()},
                      'selected_counts': {str(h): n for h, n in counts.items()},
                      'selection': 'Deterministic hash order, within hop strata. No model outputs or answer likelihoods used.',
                      'constraint': 'All passages disjoint from training through 1250, existing dev64 and reserved16; within-panel overlap allowed and clustered.'}


def quarantine_training(original, panel_records):
    protected = {p for r in panel_records for p in r['paragraph_hashes']}
    removed = [r['id'] for r in original['splits']['train'] if protected.intersection(r['paragraph_hashes'])]
    if set(removed).intersection(r['id'] for r in original['splits']['train'][:1250]):
        raise ValueError('Additional validation would overlap training through 1250')
    result = copy.deepcopy(original)
    removed_set = set(removed)
    result['splits']['train'] = [r for r in result['splits']['train'] if r['id'] not in removed_set]
    result['provenance'].update(
        training_order=[r['id'] for r in result['splits']['train']],
        training_sources=len(result['splits']['train']),
        eligible_training_questions=sum(len(r['qas']) for r in result['splits']['train']),
        additional_validation_ids=[q['id'] for r in panel_records for q in r['qas']],
        additional_validation_paragraph_hashes=sorted(protected),
        quarantined_future_training_sources=removed,
        original_training_order_sha256=fingerprint(original['provenance']['training_order']))
    result['provenance']['protected_question_ids'] = sorted(set(result['provenance']['protected_question_ids'])|
        {q['id'] for r in panel_records for q in r['qas']})
    if fingerprint(result['splits']['train'][:1250]) != fingerprint(original['splits']['train'][:1250]):
        raise ValueError('Current training prefix changed while reserving future validation')
    return result, removed


def link_cache(directory, name, target):
    path = directory/name
    if path.is_symlink():
        if path.resolve() != target.resolve():
            raise ValueError('Different shared cache target')
    elif path.exists():
        raise ValueError('Refuse to replace a non-link shared cache')
    else:
        path.symlink_to(target.resolve(), target_is_directory=True)


def prepare_additional(root, phase):
    from transformers import AutoTokenizer
    from full_compaction_training.data import make_record
    from full_compaction_training.protocol import validate_partition
    output = phase/'additional-validation'
    output.mkdir(parents=True, exist_ok=True)
    original = read(root/'data.json')
    prior_ids, prior_inputs = set(), {}
    for path in [Path('artifacts/hop-memory-pilot-v1/musique/panel.json'),
                 Path('artifacts/hop-memory-pilot-v2/musique/panel.json')]:
        if path.exists():
            prior_ids.update(e['id'] for e in read(path))
            prior_inputs[str(path.resolve())] = sha(path)
    path = Path('artifacts/hop-memory-expanded-20261119-v1/selection.json')
    if path.exists():
        prior_ids.update(s for t in read(path)['triplets'] for s in t['ids'])
        prior_inputs[str(path.resolve())] = sha(path)
    raw_path = Path('/home/gpuworker2/slm-compaction-baselines/data/musique/musique_ans_v1.0_dev.jsonl')
    examples, audit = select_additional(load_examples(raw_path), original, prior_ids)
    cfg = read('configs/mised_qwen35_4b.json')
    tok = AutoTokenizer.from_pretrained(cfg['model'], revision=cfg['revision'], local_files_only=True)
    records = [make_record(e, tok) for e in examples]
    if any(r['source_tokens']+8192+2048 > 32768 for r in records):
        raise ValueError('Additional validation exceeds sequence guard; do not silently truncate')
    protected_data, removed = quarantine_training(original, records)
    validate_partition(protected_data)
    # A small disjoint training prefix satisfies the existing retrieval-loader schema.
    # This file is used only for retrieval and inference, never for model training.
    panel_data = {'version': 1, 'splits': {'train': protected_data['splits']['train'][:8], 'dev': records, 'test': []},
        'provenance': {'legacy_dev_ids': [], 'fresh_dev_ids': [r['id'] for r in records],
                       'training_order': [r['id'] for r in protected_data['splits']['train'][:8]],
                       'protected_question_ids': [q['id'] for r in records for q in r['qas']],
                       'scope': 'Retrieval/inference-only additional96; the eight train rows are schema placeholders.'}}
    validate_partition(panel_data)
    groups = paragraph_groups(records)
    audit.update(sources=len(records), independent_paragraph_clusters=len(groups),
        source_token_range=[min(r['source_tokens'] for r in records), max(r['source_tokens'] for r in records)],
        cluster_sizes=sorted([len(g) for g in groups], reverse=True),
        by_hop_clusters={str(h): len(paragraph_groups([r for r in records if r['metadata']['hops'] == h])) for h in (2, 3, 4)},
        ids=[r['id'] for r in records], input_official_dev_sha256=sha(raw_path), prior_panels=prior_inputs,
        main_input_sha256=sha(root/'data.json'), quarantined_future_sources=removed,
        training_prefix_1250_unchanged=True,
        inference_only=True, dataset_role='Additional development panel, not a final held-out test.',
        future_training='Use the protected dataset carried in the new checkpoint manifest; removed future sources must not be reintroduced.')
    frozen_json(phase/'data.json', protected_data)
    frozen_json(output/'data.json', panel_data)
    frozen_json(output/'selection.json', audit)
    for directory in (phase, output):
        for name in ('retrieval', 'dense', 'reader-baselines', 'baseline-answer-cache'):
            (root/name).mkdir(parents=True, exist_ok=True)
            link_cache(directory, name, root/name)
    return audit
