"""Validate completed artifacts, quantify paired uncertainty, and freeze train choices."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics

from mised_baselines.data import history, load_partition, select_meetings, transcript
from slm_baselines.common import fingerprint, sha256_file, write_json
from slm_baselines.evaluate import read_results, token_count
from .core import BUDGETS, MEMORY_BUDGETS, HYBRID_MEMORY_BUDGETS, METHODS, conditions
from .run import artifact, grouped, question_key, retrieval_map, summarize


def clustered_interval(pairs, repetitions=2000):
    """Question-weighted difference; resample meetings, keeping all their questions."""
    groups = defaultdict(list)
    for meeting, delta in pairs:
        groups[meeting].append(delta)
    mids = sorted(groups)
    rng, boot = random.Random(42), []
    for _ in range(repetitions):
        sample = [rng.choice(mids) for _ in mids]
        numerator = sum(sum(groups[m]) for m in sample)
        denominator = sum(len(groups[m]) for m in sample)
        boot.append(numerator/denominator)
    boot.sort()
    return {'mean_difference': statistics.mean(delta for _, delta in pairs),
            'ci95': [boot[int(.025*repetitions)], boot[min(repetitions-1, int(.975*repetitions))]],
            'meetings': len(mids), 'questions': len(pairs), 'bootstrap_repetitions': repetitions,
            'limitation': 'Descriptive in-sample intervals; no correction for retrieval/configuration selection or multiple comparisons.'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--meetings', type=int, default=30)
    p.add_argument('--data', default='data/MISeD/mised/train.jsonl')
    a = p.parse_args()
    root = Path(a.output)
    manifest = json.loads((root / 'manifest.json').read_text())
    config = manifest['signature']['config']
    records = select_meetings(load_partition(a.data), a.meetings, config['seed'])
    if [r['dialogId'] for r in records] != manifest['signature']['dialogs'] or sha256_file(a.data) != manifest['signature']['dataset']:
        raise ValueError('Data or selected dialogues changed')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'])
    items = {question_key(r, t): (r, t) for r in records for t in range(len(r['dialog']['dialogTurns']))}
    rows = read_results(root / 'predictions.jsonl')
    expected = {(k, c[0]) for k in items for c in conditions()}
    keys = {(r['key'], r['condition']) for r in rows}
    if len(keys) != len(rows) or keys != expected:
        raise ValueError(f'Comparison coverage mismatch: {len(keys)} vs {len(expected)} expected')
    selected_rows = read_results(root / 'selection-predictions.jsonl')
    skeys = {(r['key'], r['condition']) for r in selected_rows}
    if len(skeys) != len(selected_rows) or skeys != {(k, m) for k in items for m in METHODS}:
        raise ValueError('Selection coverage mismatch')
    frozen = json.loads((root / 'frozen-retriever.json').read_text())
    if sha256_file(root / 'selection-predictions.jsonl') != frozen['selection_predictions_sha256']:
        raise ValueError('Selection predictions changed after freeze')
    chosen = frozen['retriever']
    retrieval = retrieval_map(root, records)
    costs = []
    for mid, rs in grouped(records).items():
        for kind in ('ordinary', 'aware'):
            for budget in MEMORY_BUDGETS:
                m = json.loads((root / 'memories' / f'{fingerprint([mid, kind, budget])}.json').read_text())
                if m['source_sha256'] != fingerprint(transcript(rs[0])) or not m['memory'] or m['tokens'] != token_count(tokenizer, m['memory']) or m['tokens'] > budget or m['hard_clipped']:
                    raise ValueError('Memory source/content/budget mismatch')
                costs.append(m)
    for row in rows:
        record, t = items[row['key']]
        if row['history'] != history(record, t) or row['question'] != record['dialog']['dialogTurns'][t]['query']:
            raise ValueError('Question/history boundary mismatch')
        if row['memory_tokens'] != token_count(tokenizer, row['memory']) or row['retrieval_tokens'] != token_count(tokenizer, row['retrieved']):
            raise ValueError('Recorded token count mismatch')
        if row['evidence_tokens'] != row['memory_tokens'] + row['retrieval_tokens']:
            raise ValueError('Combined token accounting mismatch')
        if row['condition'] != 'full' and (row['evidence_tokens'] > 2048 or row['memory_tokens'] > row['memory_budget'] or row['retrieval_tokens'] > row['retrieval_budget']):
            raise ValueError('Budget violation')
        if row['condition'] == 'full' and row['retrieved'] != transcript(record):
            raise ValueError('Full-context transcript mismatch')
        if row['memory_key']:
            memory = json.loads((root / 'memories' / (row['memory_key']+'.json')).read_text())
            if row['memory'] != memory['memory']:
                raise ValueError('Reader memory differs from frozen memory')
        if row['retrieval_budget']:
            packed = retrieval[row['key']]['packed'][chosen][str(row['retrieval_budget'])]
            if row['retrieved'] != packed['context'] or row['support'] != packed['support']:
                raise ValueError('Reader retrieval differs from frozen ranked evidence')
    metrics = summarize(rows)
    write_json(root / 'metrics.json', {'complete': True, 'rows': len(rows), 'expected': len(expected), 'metrics': metrics})
    by = {(r['key'], r['condition']): r for r in rows}
    paired = {}
    contrasts = [(f'aware_m{b}', f'ordinary_m{b}') for b in MEMORY_BUDGETS]
    contrasts += [(f'aware_m{b}_r{2048-b}', f'ordinary_m{b}_r{2048-b}') for b in HYBRID_MEMORY_BUDGETS]
    contrasts += [(f'{kind}_m{b}_r{2048-b}', 'rag_r2048') for kind in ('ordinary', 'aware') for b in HYBRID_MEMORY_BUDGETS]
    for left, right in contrasts:
        pairs = [(items[k][0]['meeting']['meetingId'], by[k, left]['answer_f1'] - by[k, right]['answer_f1']) for k in items]
        signs = [v for _, v in pairs]
        paired[left+' minus '+right] = dict(clustered_interval(pairs), improved=sum(x > 0 for x in signs),
                                           worsened=sum(x < 0 for x in signs), tied=sum(x == 0 for x in signs))
    interactions = {}
    for b in HYBRID_MEMORY_BUDGETS:
        vals = []
        for k in items:
            hybrid_gap = by[k, f'aware_m{b}_r{2048-b}']['answer_f1']-by[k, f'ordinary_m{b}_r{2048-b}']['answer_f1']
            solo_gap = by[k, f'aware_m{b}']['answer_f1']-by[k, f'ordinary_m{b}']['answer_f1']
            vals.append((items[k][0]['meeting']['meetingId'], hybrid_gap-solo_gap))
        interactions[str(b)] = clustered_interval(vals)
    recall = {}
    for method in METHODS:
        recall[method] = {}
        for budget in BUDGETS:
            packets = [retrieval[k]['packed'][method][str(budget)] for k in items]
            supports = [v['support'] for v in packets if v['support'] and v['support']['character_recall'] is not None]
            recall[method][str(budget)] = {
                'mean_actual_tokens': statistics.mean(v['tokens'] for v in packets), 'attributed_questions': len(supports),
                'character_recall': statistics.mean(v['character_recall'] for v in supports) if supports else None,
                'complete_segment_recall': statistics.mean(v['complete_segment_recall'] for v in supports) if supports else None,
                'all_segments_complete_fraction': statistics.mean(v['all_segments_complete'] for v in supports) if supports else None}
    memory_costs = {}
    for kind in ('ordinary', 'aware'):
        for budget in MEMORY_BUDGETS:
            ms = [m for m in costs if m['kind'] == kind and m['budget'] == budget]
            attempts = [attempt for m in ms for attempt in m['attempts']]
            memory_costs[f'{kind}_{budget}'] = {'memories': len(ms), 'generations': len(attempts),
                'retries': sum(len(m['attempts']) > 1 for m in ms),
                'format_fallbacks': sum(len(m['attempts']) > 5 for m in ms),
                'tail_reminders': sum(len(m['attempts']) > 6 for m in ms),
                'word_targets': sum(len(m['attempts']) > 7 for m in ms),
                'mean_actual_tokens': statistics.mean(m['tokens'] for m in ms),
                'generation_seconds': sum(x['generation']['generation_seconds'] for x in attempts),
                'input_tokens': sum(x['generation']['input_tokens'] for x in attempts),
                'output_tokens': sum(x['generation']['output_tokens'] for x in attempts),
                'output_limit_hits': sum(x['generation']['hit_output_limit'] for x in attempts)}
    dense_costs = [json.loads(artifact(root, 'dense', mid).read_text()) for mid in grouped(records)]
    retrieval_costs = {'embedding_document_seconds': sum(v['document_cost']['seconds'] for v in dense_costs),
                       'embedding_query_seconds': sum(v['query_cost']['seconds'] for v in dense_costs),
                       'embedding_document_tokens': sum(v['document_cost']['input_tokens'] for v in dense_costs),
                       'embedding_query_tokens': sum(v['query_cost']['input_tokens'] for v in dense_costs),
                       'reranker_seconds': sum(retrieval[k]['reranker_cost']['seconds'] for k in items),
                       'reranker_input_tokens': sum(retrieval[k]['reranker_cost']['input_tokens'] for k in items),
                       'reranker_pairs': sum(retrieval[k]['reranker_cost']['pairs'] for k in items)}
    payload = {'validation': 'passed', 'paired_f1': paired, 'complementarity_interaction_f1': interactions,
               'retrieval_attribution_recall': recall, 'memory_costs': memory_costs,
               'retrieval_costs': retrieval_costs, 'manifest_sha256': sha256_file(root/'manifest.json')}
    write_json(root / 'analysis.json', payload)
    eligible = ['rag_r2048', 'ordinary_m2048', 'aware_m2048'] + [f'{kind}_m{b}_r{2048-b}' for kind in ('ordinary', 'aware') for b in HYBRID_MEMORY_BUDGETS]
    best = max(eligible, key=lambda c: (metrics[c]['reference_f1'], -eligible.index(c)))
    choices = {'retriever': chosen, 'selected_total_budget_configuration': best,
               'best_hybrid_by_prompt': {kind: max([f'{kind}_m{b}_r{2048-b}' for b in HYBRID_MEMORY_BUDGETS], key=lambda c: metrics[c]['reference_f1']) for kind in ('ordinary', 'aware')},
               'selection_criterion': 'In-sample all-question lexical F1; fixed condition order breaks ties.',
               'manifest_sha256': sha256_file(root/'manifest.json'),
               'predictions_sha256': sha256_file(root/'predictions.jsonl'),
               'validation_or_test_evaluated': False,
               'caution': 'Exploratory training selection. Unseen validation remains unrun; no grounded correctness claim.'}
    write_json(root/'frozen-configurations.json', choices)
    review_keys = sorted(items, key=lambda k: fingerprint([42, k]))[:12]
    with (root/'grounded-review.jsonl').open('w') as stream:
        for k in review_keys:
            record, t = items[k]
            turn = record['dialog']['dialogTurns'][t]
            packet = {'key': k, 'meeting_id': record['meeting']['meetingId'],
                      'question': turn['query'], 'reference': turn['response'],
                      'transcript': transcript(record), 'history': history(record, t),
                      'attribution': turn.get('responseAttribution'),
                      'conditions': [{**by[k, c[0]], 'grounded_correctness': None,
                                      'memory_contains_attributed_fact': None,
                                      'relationship_or_fact': None, 'review_notes': None} for c in conditions()]}
            stream.write(json.dumps(packet, ensure_ascii=False)+'\n')
    lines = ['# MISeD retrieval and memory allocation results', '',
             f'Validated {len(rows)} comparison predictions, {len(selected_rows)} retrieval-selection predictions, and {len(costs)} unique meeting memories.', '',
             f'Frozen retriever: **{chosen}**. Selected total-budget configuration: **{best}**.', '',
             f'All {len(grouped(records))} selected training meetings ({len(items)} questions) were used for retrieval selection and memory comparison. These are exploratory in-sample lexical-overlap results; validation/test remain unrun. Source-attribution recall measures retained transcript characters, not semantic correctness. Incomplete or invalid attribution ranges are recorded in attribution-audit.json and excluded only from this diagnostic; all QA questions remain. The hash-selected grounded-review packets have blank judgments until reviewed.', '',
             '| Condition | n | F1 (%) | EM (%) | Mean memory tokens | Mean retrieval tokens | Answer cap hits |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for c in conditions():
        name = c[0]
        m = metrics[name]
        lines.append(f'| {name} | {m["n"]} | {100*m["reference_f1"]:.2f} | {100*m["reference_em"]:.2f} | {m["mean_memory_tokens"]:.1f} | {m["mean_retrieval_tokens"]:.1f} | {m["answer_limit_hits"]} |')
    lines += ['', '## Retrieval selection at 2,048 tokens', '', '| Method | F1 (%) | Source character recall (%) |', '|---|---:|---:|']
    for m in METHODS:
        s = frozen['scores'][m]
        rec = s['retrieval_character_recall']
        lines.append(f'| {m} | {100*s["reference_f1"]:.2f} | {100*rec:.2f} |' if rec is not None else f'| {m} | {100*s["reference_f1"]:.2f} | unavailable |')
    lines += ['', '## Paired prompt effects', '', 'Question-weighted aware minus ordinary F1, with 95% intervals from 2,000 meeting-cluster bootstrap samples. Intervals are descriptive and do not correct for selection or multiple comparisons.', '', '| Contrast | F1 difference (points) | 95% interval | Improved / worsened / tied |', '|---|---:|---:|---:|']
    for name, x in paired.items():
        if 'minus ordinary' in name:
            lo, hi = x['ci95']
            lines.append(f'| {name} | {100*x["mean_difference"]:.2f} | [{100*lo:.2f}, {100*hi:.2f}] | {x["improved"]} / {x["worsened"]} / {x["tied"]} |')
    lines += ['', '## Costs and diagnostics', '',
              'See `analysis.json` for per-budget source-attribution recall, memory lengths and retry costs, embedding/reranking costs, paired retrieval controls, and the hybrid-versus-memory-only prompt interaction. Reader generation totals are in `metrics.json`; selected retrieval-only predictions are reused rather than executed twice. Model load/warmup and CPU packing time are not included in model-generation latency. Cache and execution order mean these are execution costs, not production latency estimates.', '',
              'The aware prompt changes retention guidance; retries can also change length guidance. Compare actual lengths and retry rates before attributing differences to complementary retention. Gold previous answers are shared across all conditions and may supply redundant facts. References may be imperfect, missing attribution is not an answerability label, and lexical F1 is secondary to source-grounded correctness.', '',
              f'Manifest SHA-256: `{payload["manifest_sha256"]}`. Frozen choices and prediction hash: `frozen-configurations.json`.', '']
    (root/'report.md').write_text('\n'.join(lines))
    write_json(root/'validation.json', {'passed': True, 'questions': len(items), 'meetings': len(grouped(records)),
                                       'comparison_predictions': len(rows), 'selection_predictions': len(selected_rows),
                                       'memories': len(costs), 'all_budgets_validated': True})
    print('VALIDATED_COMPLETE', len(rows), 'best', best, flush=True)


if __name__ == '__main__':
    main()
