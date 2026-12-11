"""Validate all 100 requested examples and compare official and ratio memories."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.analyze_experiments import paired
from experiments.compaction_methods import passage_input
from experiments.official_ratio import official_prompt, parse_memory, ratio_prompt, ratio_target
from slm_baselines.common import answer_scores, environment, public_input, render_context, sha256_file, write_json
from slm_baselines.evaluate import cap_context, token_count


def read(path):
    return [json.loads(line) for line in Path(path).open()]


def metrics(rows):
    mean = lambda key: float(np.mean([r[key] for r in rows]))
    result = {'n': len(rows), 'em': 100 * mean('answer_em'), 'f1': 100 * mean('answer_f1'),
              'mean_retained_tokens': mean('context_tokens'), 'mean_total_model_tokens': mean('total_model_tokens')}
    if 'source_tokens' in rows[0]:
        result.update(
            mean_source_tokens=mean('source_tokens'),
            aggregate_retained_source_ratio=sum(r['context_tokens'] for r in rows) / sum(r['source_tokens'] for r in rows),
            mean_retained_source_ratio=float(np.mean([r['context_tokens'] / r['source_tokens'] for r in rows])),
            mean_compactor_generated_tokens=float(np.mean([r['compactor_stages'][0]['output_tokens'] for r in rows])),
            compactor_cap_pct=100 * float(np.mean([r['compactor_stages'][0]['hit_output_limit'] for r in rows])),
            missing_final_memory_pct=100 * mean('missing_final_memory'),
            closed_snapshot_pct=100 * mean('has_closed_snapshot'),
            xml_well_formed_pct=100 * mean('xml_well_formed'),
            hard_clipped_pct=100 * mean('hard_clipped'),
            mean_generation_seconds=mean('modeled_generation_seconds'),
            valid_and_target_met_pct=100 * float(np.mean([r['accepted_memory'] and r['unclipped_memory_tokens'] <= r['target_tokens'] for r in rows])),
            reader_cap_pct=100 * float(np.mean([r['reader_cost']['hit_output_limit'] for r in rows])),
            peak_allocated_gib=max(s['peak_allocated_gib'] for r in rows for s in r['compactor_stages'] + [r['reader_cost']]),
        )
        accepted = [r for r in rows if r['accepted_memory']]
        result['accepted_n'] = len(accepted)
        result['expanded_memory_pct'] = 100 * float(np.mean([
            r['accepted_memory'] and r['unclipped_memory_tokens'] > r['source_tokens'] for r in rows]))
        result['accepted_aggregate_retained_source_ratio'] = (
            sum(r['context_tokens'] for r in accepted) / sum(r['source_tokens'] for r in accepted)
            if accepted else None)
        result['target_met_among_accepted_pct'] = 100 * float(np.mean([
            r['unclipped_memory_tokens'] <= r['target_tokens'] for r in accepted])) if accepted else None
    return result


def format_diagnostics(caches):
    result = {'n': len(caches), 'unclosed_analysis': 0, 'empty_after_analysis_strip': 0,
              'raw_has_closed_snapshot': 0, 'raw_snapshot_lost_to_unclosed_analysis': 0}
    for cache in caches:
        raw = cache['generation']['text']
        without_closed_analysis = re.sub(r'<analysis>[\s\S]*?</analysis>\s*', '', raw)
        unclosed = '<analysis>' in without_closed_analysis
        start = raw.find('<state_snapshot>')
        end = raw.find('</state_snapshot>', start + len('<state_snapshot>')) if start >= 0 else -1
        raw_closed = start >= 0 and end > start
        result['unclosed_analysis'] += unclosed
        result['empty_after_analysis_strip'] += not bool(cache['candidate_memory'])
        result['raw_has_closed_snapshot'] += raw_closed
        result['raw_snapshot_lost_to_unclosed_analysis'] += raw_closed and unclosed and not cache['accepted_memory']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-repo', required=True)
    parser.add_argument('--root', default='artifacts/official-ratio-dev100-20261110')
    parser.add_argument('--output', default='results/official-ratio-dev100-20261110')
    args = parser.parse_args()
    repo, root, output = Path(args.baseline_repo), Path(args.root), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / 'manifest.json').read_text())
    signature = manifest['signature']
    selected = signature['selected_ids']
    rows = read(root / 'predictions.jsonl')
    names = ['official', 'ratio40_soft', 'ratio40_hard']
    expected = {(qid, name) for qid in selected for name in names}
    assert len(selected) == 100 and len(rows) == 300
    index = {(r['id'], r['condition']): r for r in rows}
    assert len(index) == len(rows) and set(index) == expected
    assert sha256_file('experiments/official_ratio.py') == signature['script_sha256']
    for path, digest in signature['source_hashes'].items():
        assert sha256_file(path) == digest, path
    assert environment()['packages'] == manifest['environment']['packages']
    dataset = repo / 'data/musique/musique_ans_v1.0_dev.jsonl'
    assert sha256_file(dataset) == signature['dataset_sha256']
    examples = {e['id']: e for e in read(dataset)}
    from transformers import AutoTokenizer
    config = signature['config']
    tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'])
    prompt, reference = official_prompt()
    assert prompt == signature['official_prompt'] and reference == signature['official_source_manifest']
    reference_root = Path('artifacts/qwen-code-official-reference-20261110')
    assert sha256_file(reference_root / 'chatCompressionService.ts') == reference['files']['chatCompressionService.ts']['sha256']
    assert sha256_file(reference_root / 'postCompactAttachments.ts') == signature['postprocessing_source_sha256']
    caches = {}
    for qid in selected:
        raw = passage_input(examples[qid])
        nsource = token_count(tokenizer, raw)
        budget = ratio_target(nsource, signature['retained_source_ratio_target'])
        for stage in ['official', 'ratio40']:
            path = root / 'generations' / (hashlib.sha256(qid.encode()).hexdigest() + '-' + stage + '.json')
            cache = json.loads(path.read_text())
            caches[qid, stage] = cache
            system = prompt if stage == 'official' else ratio_prompt(prompt, nsource, .4)
            assert cache['source_sha256'] == hashlib.sha256(raw.encode()).hexdigest()
            assert cache['system_prompt_sha256'] == hashlib.sha256(system.encode()).hexdigest()
            parsed = parse_memory(cache['generation']['text'], cache['generation']['hit_output_limit'])
            assert all(cache[key] == value for key, value in parsed.items())
        for name in names:
            row = index[qid, name]
            cache = caches[qid, 'official' if name == 'official' else 'ratio40']
            context = cap_context(tokenizer, cache['memory'], budget) if name == 'ratio40_hard' else cache['memory']
            assert row['context'] == context
            assert row['context_sha256'] == hashlib.sha256(context.encode()).hexdigest()
            assert row['context_tokens'] == token_count(tokenizer, context)
            assert row['source_tokens'] == nsource and row['target_tokens'] == budget
            scores = answer_scores(row['prediction'], [examples[qid]['answer']] + examples[qid].get('answer_aliases', []))
            assert all(row[key] == value for key, value in scores.items())
            assert name != 'ratio40_hard' or row['context_tokens'] <= budget
        soft, hard = index[qid, 'ratio40_soft'], index[qid, 'ratio40_hard']
        if soft['context_sha256'] == hard['context_sha256']:
            assert soft['prediction'] == hard['prediction']
    groups = {name: [index[qid, name] for qid in selected] for name in names}
    baseline_path = repo / 'artifacts/qwen35-4b-dev-all-fla/predictions.jsonl'
    assert sha256_file(baseline_path) == '795d97ed87e7886e1a37b8fbbd396994670c86d641336cd377d5d04214e46bf3'
    controls = {name: [r for r in read(baseline_path) if r['method'] == name and r['id'] in selected]
                for name in ['full', 'truncate', 'bm25', 'summary']}
    controls['bounded_350_words'] = [r for r in read('artifacts/plain-bounded-summary/predictions.jsonl') if r['id'] in selected]
    assert all(len(group) == 100 and {r['id'] for r in group} == set(selected) for group in controls.values())
    result = {'conditions': {name: metrics(group) for name, group in groups.items()},
              'format_diagnostics': {stage: format_diagnostics([caches[qid, stage] for qid in selected])
                                     for stage in ['official', 'ratio40']},
              'saved_controls_same_100': {name: metrics(group) for name, group in controls.items()},
              'paired': {label: paired(left, right) for label, left, right in [
                  ('ratio_soft_minus_official', groups['official'], groups['ratio40_soft']),
                  ('ratio_hard_minus_ratio_soft', groups['ratio40_soft'], groups['ratio40_hard']),
                  ('official_minus_original_summary', controls['summary'], groups['official']),
                  ('ratio_hard_minus_original_summary', controls['summary'], groups['ratio40_hard'])]},
              'prediction_sha256': sha256_file(root / 'predictions.jsonl'),
              'integrity': {'exact_100_ids_all_3_conditions': True, 'row_count': len(rows),
                            '200_generation_caches_verified': len(caches) == 200,
                            'prompts_sources_packages_data_scores_and_token_counts_verified': True,
                            'analyzer_sha256': sha256_file(__file__)},
              'actual_run_model_tokens': sum(c['generation']['input_tokens'] + c['generation']['output_tokens'] for c in caches.values()) +
                  sum(r['reader_cost']['input_tokens'] + r['reader_cost']['output_tokens'] for r in rows if not r['reader_cost'].get('reused'))}
    capped_diagnostics = []
    for (qid, stage), cache in caches.items():
        if cache['generation']['hit_output_limit']:
            words = cache['generation']['text'].lower().split()
            spans = [tuple(words[i:i + 8]) for i in range(max(0, len(words) - 7))]
            capped_diagnostics.append({'id': qid, 'stage': stage, 'source_tokens': cache['source_tokens'],
                                       'target_tokens': cache['target_tokens'],
                                       'generated_tokens': cache['generation']['output_tokens'],
                                       'duplicated_whitespace_8gram_fraction': 1 - len(set(spans)) / max(1, len(spans))})
    result['capped_generation_diagnostics'] = capped_diagnostics
    write_json(output / 'analysis.json', result)
    write_json(output / 'manifest.json', manifest)
    write_json(output / 'selected-ids.json', selected)
    write_json(output / 'exact-prompts.json', {'official_prompt': prompt, 'ratio_suffix_template': signature['ratio_suffix_template']})
    report = ['# Official Qwen prompt and 40% memory target: 100 MuSiQue development examples', '',
              'The official prompt is unchanged at the pinned Qwen Code revision. Ratio-40 appends only a '
              'source-relative token-length instruction. Both use the same 4B NF4/BF16, greedy, native-thinking-off '
              'configuration and 20,000-token generation ceiling. Prompt-requested analysis counts toward cost '
              'and is removed before answering. This is the official prompt in our harness, not a full Qwen Code run.', '',
              'No 350-word instruction or 1,024-token memory ceiling is used. Target ratio means retained/source '
              'tokens: 40% retained, approximately 60% removed. Ratio-soft retains the actual completed memory; '
              'ratio-hard prefix-clips that same generation to its per-example target. XML markup counts toward memory. '
              'Capped or unclosed outputs yield empty memory and remain in every denominator.', '',
              '| Condition | EM % | F1 % | Mean memory tokens | Retained/source % | Total model tokens | Generated compactor tokens | Cap % | Missing memory % |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, m in result['conditions'].items():
        report.append(f'| {name} | {m["em"]:.2f} | {m["f1"]:.2f} | {m["mean_retained_tokens"]:.1f} | '
                      f'{100 * m["aggregate_retained_source_ratio"]:.2f} | {m["mean_total_model_tokens"]:.1f} | '
                      f'{m["mean_compactor_generated_tokens"]:.1f} | {m["compactor_cap_pct"]:.2f} | {m["missing_final_memory_pct"]:.2f} |')
    m = result['conditions']['ratio40_soft']
    report += ['', f'Ratio target compliance: {m["valid_and_target_met_pct"]:.2f}% of all 100 cases produce an '
               f'accepted final memory within target; {m["accepted_n"]}/100 have an accepted final memory. '
               f'Hard clipping occurs on {result["conditions"]["ratio40_hard"]["hard_clipped_pct"]:.2f}% of cases. '
               'Empty failed memories are not counted as successful budget adherence. The strict condition may cut XML mid-field.']
    for stage, fmt in result['format_diagnostics'].items():
        report += ['', f'{stage}: {fmt["unclosed_analysis"]}/100 outputs leave an analysis block unclosed; '
                   f'{fmt["raw_snapshot_lost_to_unclosed_analysis"]}/100 contain a closed snapshot in the raw output '
                   'but lose it under the pinned app\'s rule that removes an unclosed analysis block through end of output. '
                   'This is a formatting/postprocessing failure, distinct from hitting the generation ceiling.']
    if capped_diagnostics:
        report += ['', 'Capped generations are listed with repeated-eight-word-span diagnostics in analysis.json. '
                   'That lexical measure distinguishes obvious repetition from a useful long output; it is not semantic fidelity recall.']
    report += ['',
               '## Saved controls on these exact 100 IDs', '',
               '| Condition | EM % | F1 % | Mean memory tokens | Total model tokens |',
               '| --- | ---: | ---: | ---: | ---: |']
    for name, m in result['saved_controls_same_100'].items():
        report.append(f'| {name} | {m["em"]:.2f} | {m["f1"]:.2f} | {m["mean_retained_tokens"]:.1f} | {m["mean_total_model_tokens"]:.1f} |')
    report += ['', 'Full context has no compactor. BM25 uses the question, while both new compressors are query-blind '
               'within a question-specific passage bundle. These controls are reused, with no new generation cost.']
    for name, comparison in result['paired'].items():
        low, high = comparison['answer_f1_95ci_pp']
        report += ['', f'{name}: F1 {comparison["answer_f1_delta_pp"]:+.2f} points '
                   f'(paired 95% interval {low:+.2f} to {high:+.2f}); EM gains/losses '
                   f'{comparison["em_gained"]}/{comparison["em_lost"]}.']
    report += ['', 'Total model-token costs include compactor inputs, drafting analysis, final outputs and reader inputs/outputs. '
               'The two ratio readouts share one generation; their per-method costs are hypothetical standalone costs. '
               f'Tracked actual run cost is {result["actual_run_model_tokens"]:,} model tokens, excluding warmup. '
               'Generation seconds and GPU memory are in analysis.json; timings can include first-use shape compilation.', '',
               'This is a small, exploratory development pilot nested in earlier runs. It does not identify an optimal '
               'ratio, isolate model size, or measure Qwen-recommended sampling. No failures are dropped from accuracy. '
               'The coding/conversation schema may be a poor fit for passage compaction; that mismatch is intentional in this test.', '',
               '[Exact protocol](../../docs/official-ratio-pilot-2026-11-10.md). '
               '[Examples with original passages](../../artifacts/official-ratio-dev100-20261110/review/README.md).', '',
               f'Prediction SHA-256: `{result["prediction_sha256"]}`.']
    (output / 'report.md').write_text('\n'.join(report) + '\n')
    review = root / 'review'
    review.mkdir(exist_ok=True)
    chosen = [(qid, 'first fixed-order example') for qid in selected[:3]]
    for label, criterion in [
        ('ratio gains a reference match', lambda q: not index[q, 'official']['answer_em'] and index[q, 'ratio40_soft']['answer_em']),
        ('ratio loses a reference match', lambda q: index[q, 'official']['answer_em'] and not index[q, 'ratio40_soft']['answer_em']),
        ('first rejected official-format output', lambda q: not index[q, 'official']['accepted_memory']),
        ('first capped generation', lambda q: any(index[q, name]['compactor_stages'][0]['hit_output_limit']
                                                 for name in ['official', 'ratio40_soft'])),
    ]:
        eligible = [q for q in selected if criterion(q) and q not in {item[0] for item in chosen}]
        if eligible:
            chosen.append((eligible[0], label))
    lines = ['# Official and ratio-targeted memory examples', '',
             'The first three fixed-order examples plus the first eligible gain/loss, format-failure and capped examples are shown. '
             'This is an illustrative selection, not a random sample. Drafting analysis is excluded from displayed memories; '
             'full raw outputs remain in the generation cache.']
    for i, (qid, label) in enumerate(chosen, 1):
        text = [f'# {label}', '', f'ID: `{qid}`', '', '**Question:** ' + examples[qid]['question'], '',
                '**Reference:** ' + examples[qid]['answer'], '',
                '**Accepted aliases:** ' + json.dumps(examples[qid].get('answer_aliases', []), ensure_ascii=False)]
        for name in names:
            row = index[qid, name]
            stage = 'official' if name == 'official' else 'ratio40'
            raw_path = '../generations/' + hashlib.sha256(qid.encode()).hexdigest() + '-' + stage + '.json'
            text += ['', f'## {name}: {row["prediction"]}', '',
                     f'Retained tokens: {row["context_tokens"]}; source tokens: {row["source_tokens"]}; '
                     f'target: {row["target_tokens"]}; generation capped: {row["compactor_stages"][0]["hit_output_limit"]}; '
                     f'accepted generation: {row["accepted_memory"]}; clipped: {row["hard_clipped"]}; '
                     f'EM: {row["answer_em"]:.0f}; F1: {row["answer_f1"]:.3f}.', '',
                     '```xml', row['context'], '```', '', f'[Raw generation and formatting flags]({raw_path}).']
        text += ['', '## Complete original passages', '', render_context(public_input(examples[qid])['paragraphs'])]
        name = f'example-{i:02d}.md'
        (review / name).write_text('\n'.join(text) + '\n')
        lines += ['', f'- [{label}]({name}): {examples[qid]["question"]}']
    (review / 'README.md').write_text('\n'.join(lines) + '\n')
    write_json(output / 'selected-examples.json', [{'id': q, 'selection': label} for q, label in chosen])
    print('ANALYSIS_COMPLETE; all 300 rows and 200 generation caches verified', flush=True)


if __name__ == '__main__':
    main()
