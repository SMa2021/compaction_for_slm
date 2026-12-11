"""Integrity checks, paired uncertainty, readable tables and inspectable examples."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slm_baselines.common import normalize, write_json, render_context, public_input, sha256_file
from slm_baselines.evaluate import read_results


def summary(rows):
    if not rows:
        return {'n': 0}
    result = {'n': len(rows), 'em': 100 * np.mean([r['answer_em'] for r in rows]),
              'f1': 100 * np.mean([r['answer_f1'] for r in rows]),
              'unknown_pct': 100 * np.mean([normalize(r['prediction']) == 'unknown' for r in rows])}
    if 'context_tokens' in rows[0]:
        result['mean_retained_tokens'] = float(np.mean([r['context_tokens'] for r in rows]))
    if 'total_model_tokens' in rows[0]:
        result['mean_total_model_tokens'] = float(np.mean([r['total_model_tokens'] for r in rows]))
    if 'compactor_stages' in rows[0]:
        result['mean_generation_seconds'] = float(np.mean([r['modeled_generation_seconds'] for r in rows]))
        result['final_compactor_cap_pct'] = 100 * np.mean([r['compactor_stages'][-1]['hit_output_limit'] for r in rows])
        result['mean_compactor_output_tokens'] = float(np.mean([sum(s['output_tokens'] for s in r['compactor_stages']) for r in rows]))
        result['incremental_total_tokens'] = int(sum(r['incremental_model_tokens'] for r in rows))
        result['mean_memory_whitespace_words'] = float(np.mean([len(r['context'].split()) for r in rows]))
        result['memory_over_350_words_pct'] = float(100 * np.mean([len(r['context'].split()) > 350 for r in rows]))
        if len(rows[0]['compactor_stages']) == 3:
            result['audit_cap_pct'] = float(100 * np.mean([r['compactor_stages'][1]['hit_output_limit'] for r in rows]))
    elif 'input_tokens' in rows[0]:
        result['mean_reader_tokens'] = float(np.mean([r['input_tokens'] + r['output_tokens'] for r in rows]))
        result['mean_reader_output_tokens'] = float(np.mean([r['output_tokens'] for r in rows]))
        result['mean_reader_seconds'] = float(np.mean([r['generation_seconds'] for r in rows]))
        result['reader_cap_pct'] = 100 * np.mean([r['hit_output_limit'] for r in rows])
    result['predictions_over_16_words_pct'] = float(100 * np.mean([len(r['prediction'].split()) > 16 for r in rows]))
    peaks = []
    for r in rows:
        stages = [r] + r.get('compactor_stages', []) + [r.get('reader_cost', {}), r.get('compactor_cost', {})]
        peaks.extend(s['peak_allocated_gib'] for s in stages if s.get('peak_allocated_gib') is not None)
    if peaks:
        result['peak_recorded_allocated_gib'] = max(peaks)
    return {key: value.item() if isinstance(value, np.generic) else value for key, value in result.items()}


def paired(left, right):
    left = {r['id']: r for r in left}
    right = {r['id']: r for r in right}
    assert left.keys() == right.keys()
    ids = sorted(left)
    rng = np.random.default_rng(20261110)
    result = {'n': len(ids), 'em_gained': sum(left[q]['answer_em'] == 0 and right[q]['answer_em'] == 1 for q in ids),
              'em_lost': sum(left[q]['answer_em'] == 1 and right[q]['answer_em'] == 0 for q in ids)}
    for key in ['answer_em', 'answer_f1']:
        delta = np.array([right[q][key] - left[q][key] for q in ids]) * 100
        samples = []
        for _ in range(10):
            samples.extend(delta[rng.integers(0, len(ids), size=(500, len(ids)))].mean(axis=1).tolist())
        result[key + '_delta_pp'] = float(delta.mean())
        result[key + '_95ci_pp'] = np.quantile(samples, [.025, .975]).tolist()
    return result


def table(groups, extra=()):
    keys = [('em', 'EM %'), ('f1', 'F1 %')] + list(extra)
    lines = ['| Condition | N | ' + ' | '.join(label for _, label in keys) + ' |',
             '| --- | ---: | ' + ' | '.join('---:' for _ in keys) + ' |']
    for name, group in groups.items():
        metrics = summary(group)
        lines.append('| ' + name + ' | ' + str(metrics['n']) + ' | ' +
                     ' | '.join(f'{metrics.get(key, float("nan")):.2f}' for key, _ in keys) + ' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-repo', required=True)
    parser.add_argument('--root', default='artifacts')
    parser.add_argument('--output', default='results/memory-experiments-20261110')
    parser.add_argument('--a-only', action='store_true')
    args = parser.parse_args()
    root, output, repo = Path(args.root), Path(args.output), Path(args.baseline_repo)
    output.mkdir(parents=True, exist_ok=True)
    a_rows = read_results(root / 'experiment-a/predictions.jsonl')
    selected_a = json.loads((root / 'experiment-a/manifest.json').read_text())['selected_ids']
    assert len(a_rows) == len(selected_a) * 3
    a = {v: [r for r in a_rows if r['variant'] == v] for v in ['A1', 'A2', 'A3']}
    indexed_a = {(r['id'], r['variant']): r for r in a_rows}
    assert len(indexed_a) == len(a_rows)
    for qid in selected_a:
        assert len({indexed_a[qid, v]['context_sha256'] for v in a}) == 1
    baseline = read_results(repo / 'artifacts/qwen35-4b-dev-all-fla/predictions.jsonl')
    baseline_manifest = json.loads((repo / 'artifacts/qwen35-4b-dev-all-fla/manifest.json').read_text())
    dev_sha = sha256_file(repo / 'data/musique/musique_ans_v1.0_dev.jsonl')
    assert dev_sha == baseline_manifest['signature']['dataset_sha256']
    base = {(r['id'], r['method']): r for r in baseline}
    for r in a['A1']:
        original = base[r['id'], 'summary']
        assert r['prediction'] == original['prediction']
        assert r['context_sha256'] == hashlib.sha256(original['context'].encode()).hexdigest()
    checks = json.loads((root / 'experiment-a/reproduction.json').read_text())
    assert len(checks) == 24 and all(c['exactly_matches'] for c in checks)
    result = {'A': {name: summary(rows) for name, rows in a.items()},
              'A_paired': {v + '-A1': paired(a['A1'], a[v]) for v in ['A2', 'A3']},
              'A_by_hops': {str(h): {v: summary([r for r in rows if r['hops'] == h]) for v, rows in a.items()}
                            for h in sorted({r['hops'] for r in a_rows})},
              'integrity': {'A_expected_rows': len(selected_a) * 3, 'A_actual_rows': len(a_rows),
                            'A_same_context_hashes': True, 'A1_exact_reproduction_count': len(checks),
                            'dataset_sha256_matches_original_manifest': dev_sha},
              'artifact_sha256': {'A': sha256_file(root / 'experiment-a/predictions.jsonl')}}
    report = ['# Reader instructions and memory repair: measured development experiments',
              '', 'Frozen Qwen3.5-4B NF4/BF16; greedy decoding; native thinking disabled. '
              'This is exploratory labeled-development evaluation, including an earlier nested pilot. '
              'Intervals below are paired question bootstrap intervals (5,000 resamples, fixed seed); '
              'they describe sensitivity to sampled questions, not a preregistered final-test claim. '
              'Deployment compaction is query-blind within each MuSiQue question-specific passage bundle; '
              'the dataset already supplies that bundle. This is not general memory over arbitrary future tasks.',
              '', '## A: identical original summary bytes', '', table(a, [('mean_reader_tokens', 'Reader tokens'), ('mean_reader_seconds', 'Reader seconds'), ('unknown_pct', 'UNKNOWN %')])]
    for name, comparison in result['A_paired'].items():
        low, high = comparison['answer_f1_95ci_pp']
        report.append(f'\n{name}: F1 change {comparison["answer_f1_delta_pp"]:+.2f} points '
                      f'(paired 95% interval {low:+.2f} to {high:+.2f}); '
                      f'EM gains/losses {comparison["em_gained"]}/{comparison["em_lost"]}.')
    report += ['', 'A requests silent evidence checks under the same answer-only output format and 64-token limit. '
               'It does not measure whether internal checks occurred, and it does not test native thinking. '
               'Reader costs above exclude the shared, cached compaction cost.']
    if args.a_only:
        write_json(output / 'experiment-a.json', result)
        (output / 'experiment-a.md').write_text('\n'.join(report) + '\n')
        print(json.dumps(result['A']), flush=True)
        return
    b_rows = read_results(root / 'experiment-b/predictions.jsonl')
    selected = json.loads((root / 'experiment-b/selected-ids.json').read_text())
    n = len(selected)
    assert n == 128 and len(b_rows) == n * 4
    b = {v: [r for r in b_rows if r['condition'] == v] for v in ['B1', 'B2', 'B3', 'B4']}
    b_index = {(r['id'], r['condition']): r for r in b_rows}
    assert len(b_index) == len(b_rows)
    for qid in selected:
        assert b_index[qid, 'B1']['context_sha256'] == indexed_a[qid, 'A1']['context_sha256']
        assert b_index[qid, 'B1']['prediction'] == indexed_a[qid, 'A1']['prediction']
        for condition in b:
            assert b_index[qid, condition]['context_tokens'] <= 1024
    result['B'] = {v: summary(rows) for v, rows in b.items()}
    result['B_paired'] = {v + '-B1': paired(b['B1'], b[v]) for v in ['B2', 'B3', 'B4']}
    result['B_paired']['B3-B2'] = paired(b['B2'], b['B3'])
    unchanged = [q for q in selected if b_index[q, 'B1']['context_sha256'] == b_index[q, 'B3']['context_sha256']]
    result['B3_diagnostics'] = {
        'exactly_unchanged_memories': len(unchanged), 'n': n,
        'unchanged_memory_changed_reader_predictions': [q for q in unchanged if b_index[q, 'B1']['prediction'] != b_index[q, 'B3']['prediction']],
        'audit_exact_NONE': sum(normalize(b_index[q, 'B3']['audit']) == 'none' for q in selected),
    }
    search = root / 'b4-prompt-search'
    search_scores = json.loads((search / 'candidate-scores.json').read_text())
    chosen = json.loads((search / 'selected-prompt.json').read_text())
    search_manifest = json.loads((search / 'manifest.json').read_text())
    calibration_manifest = json.loads((root / 'b4-token-target-calibration/manifest.json').read_text())
    for key in ['optimization_ids', 'selection_ids', 'dataset_sha256', 'config']:
        assert search_manifest[key] == calibration_manifest[key]
    assert not set(search_manifest['optimization_ids'] + search_manifest['selection_ids']).intersection(selected_a)
    unique_training, full_training, optimization_stages = {}, {}, []
    for directory in [root / 'b4-token-target-calibration', search]:
        for r in read_results(directory / 'training-evaluations.jsonl'):
            unique_training[r['id'], r['prompt_sha256']] = r
        controls_path = directory / 'full-context-controls.json'
        if controls_path.exists():
            full_training.update(json.loads(controls_path.read_text()))
        for path in directory.glob('candidate-*.json'):
            if path.stem in ['candidate-1', 'candidate-2']:
                optimization_stages.append(json.loads(path.read_text())['cost'])
    all_search_costs = optimization_stages + [r['cost'] for r in full_training.values()]
    all_search_costs += [r[key] for r in unique_training.values() for key in ['compactor_cost', 'reader_cost']]
    result['B4_prompt_search'] = {
        'selected': chosen, 'candidate_scores': search_scores,
        'unique_training_evaluations_including_calibration': len(unique_training),
        'tracked_tokens_including_calibration': sum(s['input_tokens'] + s['output_tokens'] for s in all_search_costs),
        'tracked_generation_seconds_including_calibration': sum(s['generation_seconds'] for s in all_search_costs),
        'cost_note': 'Deduplicates reused unchanged original-prompt and full-context controls. Includes archived token-target calibration and four optimizer proposals. Excludes unrecorded warmups and interrupted generation.'}
    result['B_by_hops'] = {str(h): {v: summary([r for r in rows if r['hops'] == h]) for v, rows in b.items()}
                           for h in sorted({r['hops'] for r in b_rows})}
    report += ['', f'## B: frozen A1 reader, {n} matched questions', '',
               table(b, [('mean_retained_tokens', 'Retained tokens'), ('mean_total_model_tokens', 'Total model tokens'),
                         ('mean_generation_seconds', 'Generation seconds'), ('final_compactor_cap_pct', 'Final cap %')]),
               '', 'B1 = original; B2 = structured single pass; B3 = original → source audit → repair; '
               'B4 = training-only failure-optimized prompt. Total cost includes every compactor/verifier/repair '
               'and reader input/output, including the original cached first pass for B1/B3. '
               'B2 changes structure, coverage instructions and explicit length targeting together, so it does not isolate formatting alone. '
               'B3 adds source rereading, different repair instructions and compute; a gain over B1 alone cannot attribute the gain specifically to verification. '
               'The cap flag means generated length reached the configured ceiling without ending in an end token; '
               'it does not assess semantic completeness. UNKNOWN rates count the normalized literal response. '
               'Generation seconds sum stage generation time; cached original compaction uses its recorded wall time. '
               'This is not a fresh end-to-end latency benchmark.']
    report += ['', f'B4 selected `{chosen["name"]}` using 16 separate training-selection questions. '
               f'Tracked training/optimizer overhead, including the archived token-target calibration, is '
               f'{result["B4_prompt_search"]["tracked_tokens_including_calibration"]:,} model tokens and '
               f'{result["B4_prompt_search"]["tracked_generation_seconds_including_calibration"] / 60:.1f} generation minutes. '
               'Reused controls are counted once; warmups and the interrupted calibration generation are excluded. '
               'All deployed new compaction prompts include a 350-word target as well as the hard 1,024-token retained ceiling.']
    report += ['', f'B3 leaves {len(unchanged)}/{n} memories byte-identical to B1. '
               'The first three cases in run order were also exported for manual audit checks. '
               'Several audit claims in those cases falsely label already-retained facts as missing; '
               'one successful repair restores a late chain link that its audit did not identify. '
               'See `docs/verifier-observations-2026-11-10.md` and the first-case gallery. '
               'This manual sample is not a corpus-wide verifier-precision estimate.']
    for name, comparison in result['B_paired'].items():
        low, high = comparison['answer_f1_95ci_pp']
        report.append(f'\n{name}: F1 {comparison["answer_f1_delta_pp"]:+.2f} points '
                      f'(95% interval {low:+.2f} to {high:+.2f}); EM gains/losses '
                      f'{comparison["em_gained"]}/{comparison["em_lost"]}.')
    controls = {method: [base[qid, method] for qid in selected] for method in ['full', 'truncate', 'bm25']}
    result['B_original_controls'] = {v: summary(rows) for v, rows in controls.items()}
    report += ['', f'Original controls on the same {n} IDs:', '', table(controls)]
    bounded_log = root / 'plain-bounded-summary/queue-run.log'
    bounded_index = {}
    if bounded_log.exists() and f'COMPLETE {n}' in bounded_log.read_text().splitlines():
        bounded_rows = read_results(root / 'plain-bounded-summary/predictions.jsonl')
        bounded_index = {r['id']: r for r in bounded_rows}
        assert len(bounded_rows) == n and {r['id'] for r in bounded_rows} == set(selected)
        bounded_manifest = json.loads((root / 'plain-bounded-summary/manifest.json').read_text())['signature']
        result['plain_bounded_control'] = summary(bounded_rows)
        result['plain_bounded_vs_original'] = paired(b['B1'], bounded_rows)
        result['artifact_sha256']['plain_bounded_control'] = sha256_file(root / 'plain-bounded-summary/predictions.jsonl')
        delta = result['plain_bounded_vs_original']
        low, high = delta['answer_f1_95ci_pp']
        report += ['', '## Additional exact bounded-plain control', '',
                   'This tests the exact simple 350-word/coverage/flat-note prompt from the earlier six-case '
                   'diagnostic. It was added after the A/B study to close a missing baseline control; '
                   'it does not redefine B1–B4. Model, reader, hard ceilings and the 128 IDs are unchanged. '
                   'The 350-word target is a length-control ablation, not an agreed default or model requirement. '
                   f'Overlap with the six selected diagnostic cases: {len(bounded_manifest["diagnostic_case_overlap"])}.', '',
                   table({'original summary': b['B1'], 'plain bounded summary': bounded_rows},
                         [('mean_retained_tokens', 'Retained tokens'), ('mean_total_model_tokens', 'Total model tokens'),
                          ('mean_generation_seconds', 'Generation seconds'), ('final_compactor_cap_pct', 'Cap %')]), '',
                   f'Bounded minus original F1: {delta["answer_f1_delta_pp"]:+.2f} points '
                   f'(paired 95% interval {low:+.2f} to {high:+.2f}); EM gains/losses '
                   f'{delta["em_gained"]}/{delta["em_lost"]}. Word/coverage/format guidance change together; '
                   'output completion alone is not a fidelity guarantee.']
        bounded_metrics = result['plain_bounded_control']
        baseline_brief = [
            '# Bounded-summary baseline: matched 128-question development comparison', '',
            'The original prompt commonly exhausts its 1,024-token generation budget. '
            'The same RTX 4080 can finish longer generations, and the bounded prompt can emit normal '
            'end-of-turn tokens. This rules out GPU capacity or a universally broken stopping token '
            'as the explanation for these capped outputs. It does not establish summary fidelity.', '',
            'All rows below use the same 128 questions, frozen 4B model, greedy non-thinking decoding, '
            '1,024 generated/retained summary-token ceilings and standard reader. '
            'The plain bounded control was added after A/B; it does not redefine B1 or replace '
            'the original saved summaries in Experiment A. The 350-word target is a length-control '
            'ablation, not an agreed general default. Neither this word target nor the existing '
            '1,024-token ceiling was established as optimal or required by the GPU.', '',
            table({'original summary (B1)': b['B1'], 'plain bounded summary': bounded_rows,
                   'structured summary (B2)': b['B2'], 'audit and repair (B3)': b['B3'],
                   'failure-optimized prompt (B4)': b['B4']},
                  [('mean_retained_tokens', 'Retained tokens'),
                   ('mean_total_model_tokens', 'Total model tokens'),
                   ('mean_generation_seconds', 'Generation seconds'),
                   ('final_compactor_cap_pct', 'Final cap %')]), '',
            f'Plain bounded minus original F1: {delta["answer_f1_delta_pp"]:+.2f} percentage points '
            f'(paired 95% bootstrap interval {low:+.2f} to {high:+.2f}); '
            f'EM gains/losses: {delta["em_gained"]}/{delta["em_lost"]}. '
            'This is exploratory labeled-development evidence, not an untouched final test.', '',
            f'For reference on these same IDs, full-context F1 is {result["B_original_controls"]["full"]["f1"]:.2f}; '
            f'question-aware BM25 F1 is {result["B_original_controls"]["bm25"]["f1"]:.2f}. '
            'The summarizers do not receive the question. Their inputs are question-specific MuSiQue '
            'passage bundles, so this is query-blind compaction within those bundles.', '',
            'Token cost counts compressor and reader inputs and outputs. Generation seconds sum '
            'recorded model stages, including cached original stages where reused; these are not '
            'a fresh end-to-end latency benchmark. B3 has three model stages before the reader, '
            'and its cap column refers to the final repair stage.', '',
            '## Exact plain bounded system instruction', '', '```text',
            bounded_manifest['compressor_prompt'], '```', '',
            'The user message is `Passages:` followed by every supplied paragraph index, title and text. '
            'No question, answers, decomposition or supporting-passage labels reach the compressor. '
            'This is a project-authored prompt. B4 was generated during our train-only prompt search; '
            'neither prompt is an official Qwen MuSiQue recipe.', '',
            f'The 350-word target is a soft instruction: mean retained length is '
            f'{bounded_metrics["mean_memory_whitespace_words"]:.1f} whitespace-separated words; '
            f'{bounded_metrics["memory_over_350_words_pct"]:.2f}% exceed 350 words. '
            'The hard token cap remains enforced. Length, coverage and formatting changed together, '
            'so this study does not isolate their individual effects.', '',
            f'Prediction SHA-256: `{result["artifact_sha256"]["plain_bounded_control"]}`. '
            f'Overlap with the six selected diagnostic cases: '
            f'{len(bounded_manifest["diagnostic_case_overlap"])}.', '',
            '[Original prompt, hardware checks and cap diagnosis](../../docs/summary-diagnosis-2026-11-10.md). '
            '[Prompt provenance](../../docs/compaction-prompts-and-thinking-2026-11-10.md). '
            '[Original passages and side-by-side memories](../../artifacts/memory-experiments-review/README.md).',
        ]
        (output / 'summary-baseline.md').write_text('\n'.join(baseline_brief) + '\n')
        (output / 'bounded-summary-prompt.txt').write_text(bounded_manifest['compressor_prompt'] + '\n')
    larger = {name: read_results(root / name / 'predictions.jsonl') for name in
              ['reader-4b-oracle', 'reader-9b-summary', 'reader-9b-full', 'reader-9b-oracle', 'reader-9b-new-memories']}
    for name, rows in larger.items():
        expected = n * (3 if name == 'reader-9b-summary' else 4 if name == 'reader-9b-new-memories' else 1)
        assert len(rows) == expected and {r['id'] for r in rows} == set(selected), name
        key_name = 'condition' if name == 'reader-9b-new-memories' else 'variant'
        assert len({(r['id'], r[key_name]) for r in rows}) == expected, name
    matrix = {f'4B summary {v}': [indexed_a[qid, v] for qid in selected] for v in a}
    matrix.update({f'9B summary {v}': [r for r in larger['reader-9b-summary'] if r['variant'] == v] for v in a})
    matrix.update({'4B full A1': controls['full'], '9B full A1': larger['reader-9b-full'],
                   '4B oracle support A1': larger['reader-4b-oracle'], '9B oracle support A1': larger['reader-9b-oracle']})
    oracle4 = {r['id']: r for r in larger['reader-4b-oracle']}
    oracle9 = {r['id']: r for r in larger['reader-9b-oracle']}
    qualified = {qid for qid in selected if oracle4[qid]['answer_em'] == oracle9[qid]['answer_em'] == 1}
    result['larger_reader'] = {v: summary(rows) for v, rows in matrix.items()}
    result['both_oracle_correct'] = {v: summary([r for r in rows if r['id'] in qualified]) for v, rows in matrix.items()}
    result['larger_reader_paired'] = {'9B-4B-summary-A1': paired(matrix['4B summary A1'], matrix['9B summary A1'])}
    result['9B_instruction_paired'] = {v + '-A1': paired(matrix['9B summary A1'], matrix[f'9B summary {v}']) for v in ['A2', 'A3']}
    for subset_name, ids in [('all', set(selected)), ('both_oracle_correct', qualified)]:
        four = {r['id']: r for r in matrix['4B summary A1']}
        nine = {r['id']: r for r in matrix['9B summary A1']}
        result['larger_reader_paired'][subset_name + '_em_patterns'] = {
            'both_correct': sum(four[q]['answer_em'] == nine[q]['answer_em'] == 1 for q in ids),
            'both_fail': sum(four[q]['answer_em'] == nine[q]['answer_em'] == 0 for q in ids),
            '9B_only_correct': sum(four[q]['answer_em'] == 0 and nine[q]['answer_em'] == 1 for q in ids),
            '4B_only_correct': sum(four[q]['answer_em'] == 1 and nine[q]['answer_em'] == 0 for q in ids),
        }
    larger_b = {v: [r for r in larger['reader-9b-new-memories'] if r['condition'] == v] for v in b}
    nine_index = {(r['id'], r['condition']): r for r in larger['reader-9b-new-memories']}
    for v, rows in larger_b.items():
        for r in rows:
            assert r['context_sha256'] == b_index[r['id'], v]['context_sha256']
    result['B_9B_reader'] = {v: summary(rows) for v, rows in larger_b.items()}
    result['B_9B_paired'] = {v + '-B1': paired(larger_b['B1'], larger_b[v]) for v in ['B2', 'B3', 'B4']}
    qualified_memories = {f'4B {v}': [r for r in rows if r['id'] in qualified] for v, rows in b.items()}
    qualified_memories.update({f'9B {v}': [r for r in rows if r['id'] in qualified] for v, rows in larger_b.items()})
    result['B_both_oracle_correct'] = {v: summary(rows) for v, rows in qualified_memories.items()}
    result['B_both_oracle_correct_9B_minus_4B'] = {
        v: paired(qualified_memories[f'4B {v}'], qualified_memories[f'9B {v}']) for v in b}
    report += ['', '## Same memory, 4B versus 9B', '', table(matrix), '',
               f'Both models answer the oracle supporting-passage control correctly on {len(qualified)}/{n} questions. '
               'The following table is restricted to that labeled ability-control subset:', '',
               table({v: [r for r in rows if r['id'] in qualified] for v, rows in matrix.items()}),
               '', '9B A1 reading each B memory:', '', table(larger_b), '',
               f'Both-reader clean-evidence subset ({len(qualified)} questions), across all four memories:', '',
               table(qualified_memories), '',
               'Oracle support selection is a labeled diagnostic control, not an eligible compactor. '
               'The models share a family and serving settings, but differ in training/capability as well as size. '
               'This comparison cannot establish a scaling law or uniquely identify information loss.']
    bounded_readers = {}
    for size in ['4b', '9b']:
        directory = root / f'reader-{size}-plain-bounded'
        log = directory / 'queue-run.log'
        if log.exists() and f'COMPLETE {n * 3}' in log.read_text().splitlines():
            rows = read_results(directory / 'predictions.jsonl')
            assert len(rows) == n * 3 and len({(r['id'], r['variant']) for r in rows}) == len(rows)
            for r in rows:
                assert r['context_sha256'] == bounded_index[r['id']]['context_sha256']
            bounded_readers.update({f'{size.upper()} {v}': [r for r in rows if r['variant'] == v]
                                    for v in ['A1', 'A2', 'A3']})
            result['artifact_sha256'][f'reader-{size}-plain-bounded'] = sha256_file(directory / 'predictions.jsonl')
    if len(bounded_readers) == 6:
        result['plain_bounded_readers'] = {v: summary(rows) for v, rows in bounded_readers.items()}
        result['plain_bounded_reader_instructions_paired'] = {
            f'{size} {v}-A1': paired(bounded_readers[f'{size} A1'], bounded_readers[f'{size} {v}'])
            for size in ['4B', '9B'] for v in ['A2', 'A3']}
        result['plain_bounded_both_oracle_correct'] = {
            v: summary([r for r in rows if r['id'] in qualified]) for v, rows in bounded_readers.items()}
        bounded_comparisons = {
            '9B minus 4B, same bounded memory': paired(bounded_readers['4B A1'], bounded_readers['9B A1']),
            '9B bounded minus original memory': paired(matrix['9B summary A1'], bounded_readers['9B A1']),
            '9B minus 4B, both-oracle-correct subset': paired(
                [r for r in bounded_readers['4B A1'] if r['id'] in qualified],
                [r for r in bounded_readers['9B A1'] if r['id'] in qualified]),
        }
        result['plain_bounded_model_and_memory_paired'] = bounded_comparisons
        report += ['', '## Frozen reader prompts on the bounded-plain memory', '',
                   'No recompaction occurs here. Each reader instruction gets byte-identical saved bounded memories. '
                   'A1/A2/A3 are the unchanged prompts from A; these are additional 128-question controls, '
                   'not a replacement of the full-development A result.', '', table(bounded_readers), '',
                   f'Restricted to the same {len(qualified)} questions where both clean-evidence controls are correct:', '',
                   table({v: [r for r in rows if r['id'] in qualified] for v, rows in bounded_readers.items()})]
        for label, comparison in bounded_comparisons.items():
            lo, hi = comparison['answer_f1_95ci_pp']
            report += ['', f'{label}: F1 {comparison["answer_f1_delta_pp"]:+.2f} points '
                       f'(paired 95% interval {lo:+.2f} to {hi:+.2f}); '
                       f'EM gains/losses {comparison["em_gained"]}/{comparison["em_lost"]}.']
    probe_path = root / 'evidence-probes/predictions.jsonl'
    if probe_path.exists():
        probes = read_results(probe_path)
        clean_source = {(r['id'], r['hop']) for r in probes if r['condition'] == 'clean-hop-source' and r['answer_em'] == 1}
        no_memory_correct = {(r['id'], r['hop']) for r in probes if r['condition'] == 'no-memory' and r['answer_em'] == 1}
        clean = clean_source - no_memory_correct
        expected_hops = sum(base[qid, 'summary']['hops'] for qid in selected)
        assert len(probes) == expected_hops * 6
        assert {(r['id'], r['hop'], r['condition']) for r in probes} == {
            (qid, i, v) for qid in selected for i in range(base[qid, 'summary']['hops'])
            for v in ['clean-hop-source', 'no-memory', 'B1', 'B2', 'B3', 'B4']}
        assert len({(r['id'], r['hop'], r['condition']) for r in probes}) == len(probes)
        probe_groups = {v: [r for r in probes if r['condition'] == v] for v in ['clean-hop-source', 'no-memory', 'B1', 'B2', 'B3', 'B4']}
        result['evidence_probes'] = {v: summary(rows) for v, rows in probe_groups.items()}
        result['evidence_probes_clean_extractable'] = {v: summary([r for r in rows if (r['id'], r['hop']) in clean]) for v, rows in probe_groups.items()}
        probe_index = {(r['id'], r['hop'], r['condition']): r for r in probes}
        clean_questions = {q for q in selected if all((q, i) in clean for i in range(base[q, 'summary']['hops']))}
        patterns = {}
        for v in b:
            all_recoverable = {q for q in clean_questions
                               if all(probe_index[q, i, v]['answer_em'] == 1 for i in range(base[q, 'summary']['hops']))}
            patterns[v] = {
                'clean_extractable_questions': len(clean_questions),
                'all_subfacts_recoverable': len(all_recoverable),
                'all_subfacts_recoverable_final_correct': sum(b_index[q, v]['answer_em'] == 1 for q in all_recoverable),
                'all_subfacts_recoverable_final_wrong': sum(b_index[q, v]['answer_em'] == 0 for q in all_recoverable),
                'final_correct_despite_missed_probe': sum(b_index[q, v]['answer_em'] == 1 for q in clean_questions - all_recoverable),
            }
        result['evidence_probes_question_patterns'] = patterns
        report += ['', '## Post-hoc fact recoverability', '', table(probe_groups), '',
                   f'Of {expected_hops} gold decomposition subquestions, {len(clean_source)} were exactly extractable by '
                   f'the 4B reader from their clean annotated source passage, and {len(no_memory_correct)} were '
                   f'correct with empty memory. The following restricts to {len(clean)} probes answered correctly '
                   'from clean source but incorrectly without memory:', '',
                   table({v: [r for r in rows if (r['id'], r['hop']) in clean] for v, rows in probe_groups.items()}),
                   '', 'These are oracle-assisted evaluation questions: references to preceding hops are resolved '
                   'using gold preceding-hop answers. This isolates individual fact access but remains reader-dependent. '
                   'It is not a semantic entailment recall score, and none of these labels entered compaction/verification.']
        report += ['', f'All source subfacts meet both control criteria on {len(clean_questions)} questions. '
                   'Within this subset, the following counts distinguish recovering the oracle-resolved subfacts '
                   'from answering the original composed question:', '',
                   '| Memory | All subfacts recovered | Final correct among these | Final wrong among these |',
                   '| --- | ---: | ---: | ---: |']
        for v, p in patterns.items():
            report.append(f'| {v} | {p["all_subfacts_recoverable"]} | '
                          f'{p["all_subfacts_recoverable_final_correct"]} | {p["all_subfacts_recoverable_final_wrong"]} |')
        report += ['', 'A failed composed answer despite recovered subfacts is a useful composition diagnostic, '
                   'not proof that the entire chain was preserved: the probe questions supply intermediate '
                   'entities, and model knowledge or answer-format effects can still matter.']
    native_path = root / 'native-thinking-pilot/predictions.jsonl'
    native_log = root / 'native-thinking-pilot/queue-run.log'
    native_complete = native_log.exists() and 'COMPLETE 128' in native_log.read_text().splitlines()
    if native_path.exists() and native_complete:
        native = read_results(native_path)
        if len(native) == 128:
            cells = {v: [r for r in native if r['condition'] == v] for v in ['C0R0', 'C0R1', 'C1R0', 'C1R1']}
            assert all(len(rows) == 32 for rows in cells.values())
            native_index = {(r['id'], r['condition']): r for r in native}
            assert len(native_index) == len(native)
            for qid in {r['id'] for r in native}:
                assert native_index[qid, 'C0R0']['context_sha256'] == native_index[qid, 'C0R1']['context_sha256']
                assert native_index[qid, 'C1R0']['context_sha256'] == native_index[qid, 'C1R1']['context_sha256']
            result['native_thinking_pilot'] = {v: summary(rows) for v, rows in cells.items()}
            result['native_thinking_paired'] = {v + '-C0R0': paired(cells['C0R0'], cells[v]) for v in ['C0R1', 'C1R0', 'C1R1']}
            for v, rows in cells.items():
                metrics = result['native_thinking_pilot'][v]
                metrics['compressor_cap_pct'] = float(100 * np.mean([r['compactor_cost']['hit_output_limit'] for r in rows]))
                metrics['reader_cap_pct'] = float(100 * np.mean([r['reader_cost']['hit_output_limit'] for r in rows]))
                metrics['compressor_no_final_pct'] = float(100 * np.mean([not r['compactor_cost'].get('thinking_closed', True) for r in rows]))
                metrics['reader_no_final_pct'] = float(100 * np.mean([not r['reader_cost'].get('thinking_closed', True) for r in rows]))
            report += ['', '## Separate native-thinking pilot: 32 matched questions', '',
                       table(cells, [('mean_retained_tokens', 'Retained tokens'), ('mean_total_model_tokens', 'Total model tokens')]),
                       '', 'C/R flags denote compressor/reader native thinking (0 off, 1 on). '
                       'C0 memory is B2; C1 uses the identical structured compressor prompt with native thinking. '
                       'Thinking generations allow 4,096 compactor and 2,048 reader tokens, while the saved memory '
                       'still fits 1,024 tokens. Every generated reasoning token is counted. '
                       'Greedy decoding stays fixed, so this is neither an equal-compute comparison nor the official sampling recipe. '
                       'Unfinished thinking is scored as no final answer, never as an answer extracted from deliberation. '
                       'The small nested pilot is diagnostic. The following censoring rates must be read alongside accuracy:', '',
                       '| Cell | Compactor cap % | Missing final memory % | Reader cap % | Missing final answer % |',
                       '| --- | ---: | ---: | ---: | ---: |']
            for v, metrics in result['native_thinking_pilot'].items():
                report.append(f'| {v} | {metrics["compressor_cap_pct"]:.2f} | '
                              f'{metrics["compressor_no_final_pct"]:.2f} | {metrics["reader_cap_pct"]:.2f} | '
                              f'{metrics["reader_no_final_pct"]:.2f} |')
            report += ['', 'A missing final memory means the native generation did not close its thinking block '
                       'before stopping; no unfinished deliberation was passed to the reader. Poor scores with '
                       'high censoring characterize this fixed decoding/budget configuration, not the model\'s '
                       'best native-thinking capability. A larger or forced reasoning budget and the official '
                       'sampling recipe remain separate comparisons. Paired intervals are in the JSON report.']
            result['artifact_sha256']['native_thinking_pilot'] = sha256_file(native_path)
    elif native_path.exists():
        report += ['', '## Native-thinking pilot status', '',
                   'The separate 32-question pilot is in progress. Partial predictions are excluded from this report. '
                   'A tokenizer return-type failure before any thinking prediction was corrected, preflighted with '
                   'the installed tokenizer, and preserved in the failed-attempt artifact directory.']
    report += ['', '## Scope and next validation', '',
               'No parameter updates are made in A/B. B4 is a small two-round prompt search, using 16 training '
               'examples for failure analysis and a disjoint 16 training examples for selection; development '
               'questions/answers never enter that optimizer. B2 is measured as a selection-set control but '
               'B4 is chosen only between the two actual failure-optimized candidates. '
               'Raw summaries, audits and predictions remain in ignored artifacts; source, prompts, selected '
               'IDs, manifests, analysis and reports are tracked in Git. '
               'TACO, debugging histories, repeated compaction and changing state are not evaluated here. '
               'Any promising setting still needs an independent held-out evaluation and decoding/thinking '
               'controls before broad claims about memory quality or reasoning capability.']
    result['integrity'].update(B_actual_rows=len(b_rows), B_retained_budget_pass=True, B1_matches_A1=True)
    result['artifact_sha256']['B'] = sha256_file(root / 'experiment-b/predictions.jsonl')
    for name in larger:
        result['artifact_sha256'][name] = sha256_file(root / name / 'predictions.jsonl')
    write_json(output / 'analysis.json', result)
    (output / 'report.md').write_text('\n'.join(report) + '\n')

    # Purposefully selected examples illustrate transitions, not population accuracy.
    examples = {e['id']: e for e in map(json.loads, (repo / 'data/musique/musique_ans_v1.0_dev.jsonl').open())}
    choices, used = [], set()
    predicates = [
        ('reader guidance helps', lambda q: indexed_a[q, 'A1']['answer_em'] == 0 and indexed_a[q, 'A2']['answer_em'] == 1),
        ('reader guidance harms', lambda q: indexed_a[q, 'A1']['answer_em'] == 1 and indexed_a[q, 'A3']['answer_em'] == 0),
        ('repair gains a reference-answer match', lambda q: b_index[q, 'B1']['answer_em'] == 0 and b_index[q, 'B3']['answer_em'] == 1),
        ('repair loses a reference-answer match', lambda q: b_index[q, 'B1']['answer_em'] == 1 and b_index[q, 'B3']['answer_em'] == 0),
        ('structured memory helps', lambda q: b_index[q, 'B1']['answer_em'] == 0 and b_index[q, 'B2']['answer_em'] == 1),
        ('optimized instructions help', lambda q: b_index[q, 'B1']['answer_em'] == 0 and b_index[q, 'B4']['answer_em'] == 1),
        ('9B correct and 4B wrong, both clean-evidence controls correct',
         lambda q: q in qualified and b_index[q, 'B1']['answer_em'] == 0 and nine_index[q, 'B1']['answer_em'] == 1),
    ]
    gallery = root / 'memory-experiments-review'
    gallery.mkdir(exist_ok=True)
    links = ['# Selected examples for inspection', '', 'These illustrate measured outcome changes; they are not a random sample.']
    for label, predicate in predicates:
        matches = [q for q in selected if q not in used and predicate(q)]
        if not matches:
            continue
        qid = matches[0]
        used.add(qid)
        number = len(used)
        example = examples[qid]
        contents = [f'# Example {number}: {label}', '', f'ID: `{qid}`', '', 'Question: ' + example['question'],
                    '', 'Reference answer: ' + example['answer'], '', '## Supporting source passages', '',
                    render_context([p for p in public_input(example)['paragraphs'] if next(x for x in example['paragraphs'] if x['idx'] == p['idx'])['is_supporting']]),
                    '', '## A: same original memory, changed reader', '',
                    '\n'.join(f'- {v}: {indexed_a[qid, v]["prediction"]}' for v in a)]
        contents += ['', '## Annotated dependency chain (evaluation only)', '',
                     '\n'.join(f'- Step {i + 1}: {hop["question"]} → {hop["answer"]}; source [{hop["paragraph_support_idx"]}]'
                               for i, hop in enumerate(example['question_decomposition']))]
        for condition in b:
            row = b_index[qid, condition]
            contents += ['', f'## {condition}: 4B prediction = {row["prediction"]}', '',
                         '9B A1 prediction: ' + nine_index[qid, condition]['prediction'], '', row['context']]
            if 'audit' in row:
                contents += ['', '### Audit preceding repair', '', row['audit']]
        if qid in bounded_index:
            row = bounded_index[qid]
            contents += ['', '## Additional plain bounded control: 4B prediction = ' + row['prediction'],
                         '', row['context']]
        contents += ['', '## Complete original passages', '', render_context(public_input(example)['paragraphs'])]
        filename = f'example-{number:02d}.md'
        (gallery / filename).write_text('\n'.join(contents) + '\n')
        links.append(f'\n- [{label}]({filename}) — {example["question"]}')
        choices.append({'id': qid, 'label': label, 'file': filename})
    (gallery / 'README.md').write_text('\n'.join(links) + '\n')
    write_json(output / 'selected-examples.json', choices)
    print('ANALYSIS_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
