"""Reserve every one of the 49 untouched passage-disjoint candidates."""
from collections import Counter
import copy
from pathlib import Path

from compaction_dpo.core import fingerprint, frozen_json, read, sha, write
from clean_test_baselines.data import DATA, FULL, prior_use, load_jsonl, freeze_manifest
from clean_test_baselines.protocol import passage_hashes


def quarantine(current, dev, consumed=1500):
    protected = {p for r in dev for p in r['paragraph_hashes']}
    ids = {q['id'] for r in dev for q in r['qas']}
    before = current['splits']['train']
    removed = [r for r in before if protected.intersection(r['paragraph_hashes']) or ids.intersection(q['id'] for q in r['qas'])]
    removed_ids = {r['id'] for r in removed}
    if removed_ids.intersection(r['id'] for r in before[:consumed]):
        raise ValueError('New development passages overlap already consumed training sources')
    future = copy.deepcopy(current)
    future['splits'] = {'train': [r for r in before if r['id'] not in removed_ids], 'dev': copy.deepcopy(dev), 'test': []}
    if future['splits']['train'][:consumed] != before[:consumed]:
        raise ValueError('Completed training prefix or surviving order changed')
    p = future['provenance']
    removed_qids = {q['id'] for r in removed for q in r['qas']}
    p.update(training_order=[r['id'] for r in future['splits']['train']], training_sources=len(future['splits']['train']),
        eligible_training_questions=sum(len(r['qas']) for r in future['splits']['train']),
        protected_question_ids=sorted(set(p['protected_question_ids'])|ids|removed_qids),
        quarantined_future_training_sources=sorted(set(p.get('quarantined_future_training_sources', []))|removed_ids),
        dev49_protected_paragraph_hashes=sorted(protected), dev49_question_ids=sorted(ids),
        dev49_removed_training_sources=sorted(removed_ids),
        dev49_removed_training_question_ids=sorted(removed_qids),
        dev_hops=dict(Counter(q['hops'] for r in dev for q in r['qas'])),
        train_hops=dict(Counter(q['hops'] for r in future['splits']['train'] for q in r['qas'])),
        split_policy='New dev49: all exact title+text passages protected irrespective of support/distractor role. Old panels remain archived and excluded. No final test selected.')
    # These IDs describe superseded panels, not the new primary development panel.
    p['archived_legacy_dev_ids'] = p.pop('legacy_dev_ids', [])
    p['archived_fresh_dev_ids'] = p.pop('fresh_dev_ids', [])
    if any(protected.intersection(r['paragraph_hashes']) for r in future['splits']['train']):
        raise ValueError('Development passage leaked into the revised training pool')
    return future, removed


def prepare(output):
    from transformers import AutoTokenizer
    from full_compaction_training.data import make_record
    from full_compaction_training.protocol import validate_partition
    from slm_baselines.common import public_input, render_context
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    current, excluded, seen, trained, bundles, inputs = prior_use()
    audit_path = FULL/'clean-test150-20261204/availability-audit.json'
    original_audit = read(audit_path)
    if original_audit['prior_use_inputs'] != inputs:
        raise ValueError('Prior-use inputs changed since the 49-question audit')
    raw_path = DATA/'musique_ans_v1.0_train.jsonl'
    raw = load_jsonl(raw_path)
    selected = [e for e in raw if e['id'] not in excluded and not seen.intersection(passage_hashes(e))
                and fingerprint(sorted(passage_hashes(e))) not in bundles]
    selected.sort(key=lambda e: e['id'])
    counts = Counter(len(e['question_decomposition']) for e in selected)
    if len(selected) != 49 or dict(counts) != {2: 46, 3: 3}:
        raise ValueError('The original 49-question candidate set changed: '+str(counts))
    cfg = read('configs/mised_qwen35_4b.json')
    tok = AutoTokenizer.from_pretrained(cfg['model'], revision=cfg['revision'], local_files_only=True)
    records = []
    for e in selected:
        rec = make_record(e, tok)
        support_ids = {p['idx'] for p in e['paragraphs'] if p.get('is_supporting')}
        rec['gold_support_source'] = render_context([p for p in public_input(e)['paragraphs'] if p['idx'] in support_ids])
        if not rec['gold_support_source'] or rec['source_tokens']+8192+2048 > 32768:
            raise ValueError('Oversized/invalid source; never silently replace selected questions')
        records.append(rec)
    future, removed = quarantine(current, records)
    validate_partition(future)
    protected = {p for r in records for p in r['paragraph_hashes']}
    raw_removed = [e for e in raw if protected.intersection(passage_hashes(e))]
    selection = {'questions': 49, 'hop_counts': {str(h): counts[h] for h in (2, 3, 4)},
        'selection': 'All 49 candidates in the saved availability audit; no sampling, length matching, performance filtering or hop balancing.',
        'overlap_policy': 'All passages protected equally, including distractors and supports; exact title+paragraph-text hash.',
        'prior_used_passage_overlap': len(protected&seen), 'completed_training_passage_overlap': len(protected&trained),
        'original_training_sources': len(current['splits']['train']),
        'remaining_training_sources': len(future['splits']['train']),
        'removed_training_sources': len(removed), 'removed_training_questions': sum(len(r['qas']) for r in removed),
        'remaining_training_questions': sum(len(r['qas']) for r in future['splits']['train']),
        'raw_train_questions_touching_dev_passages': len(raw_removed),
        'protected_unique_passages': len(protected), 'consumed_first1500_preserved': True,
        'raw_dataset_sha256': sha(raw_path), 'prior_use_inputs': inputs,
        'availability_audit_sha256': sha(audit_path), 'role': 'development',
        'caution': '46 two-hop, 3 three-hop, zero four-hop. This panel cannot assess four-hop performance or a balanced hop mixture.'}
    future['provenance']['active_development_path'] = str(output/'data.json')
    frozen_json(output/'data.json', {'version': 1, 'role': 'development', 'records': records, 'provenance': selection})
    frozen_json(output/'training-data.json', future)
    frozen_json(output/'selection.json', selection)
    frozen_json(output/'quarantine.json', {'removed_sources': [{'id': r['id'], 'question_ids': [q['id'] for q in r['qas']],
        'overlapping_paragraph_hashes': sorted(protected.intersection(r['paragraph_hashes']))} for r in removed],
        'raw_train_question_ids': [e['id'] for e in raw_removed], 'protected_paragraph_hashes': sorted(protected)})
    (output/'question-ids.txt').write_text('\n'.join(r['id'] for r in records)+'\n')
    freeze_manifest(output, selection, role='development', protocol='full-passage-disjoint-development49-v1')
    # This registry is the current entry point for future runs, while historical inputs stay immutable.
    registry = {'role': 'development', 'development_data': str(output/'data.json'),
        'development_sha256': sha(output/'data.json'), 'training_data': str(output/'training-data.json'),
        'training_sha256': sha(output/'training-data.json'), 'selection': str(output/'selection.json'),
        'completed_sources': 1500, 'next_source_index': 1500,
        'instruction': 'Use this training-data.json for future continuations, preserving surviving order. Do not resume from the original unfiltered pool. The old dev64/additional96 remain historical development panels; old reserved16 is not an untouched final test.'}
    write(FULL/'active-data-split.json', registry)
    frozen_json(output/'SPLIT_COMPLETE.json', dict(registry, selection=selection, prior_artifacts_unchanged=all(sha(p)==h for p, h in inputs.items())))
    print('DEV49_RESERVED', selection, flush=True)
    return selection
