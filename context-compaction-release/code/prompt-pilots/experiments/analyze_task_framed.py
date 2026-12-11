"""Validate the withheld-question pilot and export matched results/examples."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.task_framed import ROOT, BASE, prepare, notes_from
from experiments.analyze_experiments import paired
from slm_baselines.common import answer_scores, environment, render_context, public_input, sha256_file, write_json
from slm_baselines.evaluate import cap_context, token_count

def read(p):
    return [json.loads(line) for line in Path(p).open()]

def stats(rows):
    avg = lambda key: float(np.mean([r[key] for r in rows]))
    return {'n': len(rows), 'em': 100 * avg('answer_em'), 'f1': 100 * avg('answer_f1'),
            'memory_tokens': avg('context_tokens'), 'total_model_tokens': avg('total_model_tokens'),
            'retained_source_pct': 100 * sum(r['context_tokens'] for r in rows) / sum(r['source_tokens'] for r in rows),
            'cap_pct': 100 * float(np.mean([r['compactor_stages'][0]['hit_output_limit'] for r in rows])),
            'missing_pct': 100 * avg('missing_final_memory'), 'clipped_pct': 100 * avg('hard_clipped'),
            'valid_within_target_pct': 100 * float(np.mean([not r['missing_final_memory'] and r['unclipped_memory_tokens'] <= r['target_tokens'] for r in rows]))}

manifest = json.loads((ROOT / 'manifest.json').read_text())
sig = manifest['signature']
assert sha256_file('experiments/task_framed.py') == sig['script_sha256']
assert environment()['packages'] == manifest['environment']['packages']
for p, digest in sig['sources'].items():
    assert sha256_file(p) == digest
dataset = BASE / 'data/musique/musique_ans_v1.0_dev.jsonl'
assert sha256_file(dataset) == sig['dataset_sha256']
examples = {e['id']: e for e in read(dataset)}
rows = read(ROOT / 'predictions.jsonl')
names = ['qa_natural', 'qa_ratio_soft', 'qa_ratio_hard']
index = {(r['id'], r['condition']): r for r in rows}
assert len(rows) == len(index) == 300
assert set(index) == {(q, c) for q in sig['selected_ids'] for c in names}
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained(sig['config']['model'], revision=sig['config']['revision'])
for q in sig['selected_ids']:
    for ratio, conditions in [(False, names[:1]), (True, names[1:])]:
        system, user, source, budget = prepare(examples[q], t, ratio)
        path = ROOT / 'generations' / (hashlib.sha256(q.encode()).hexdigest() + ('-ratio' if ratio else '-natural') + '.json')
        cache = json.loads(path.read_text())
        assert cache['input_sha256'] == hashlib.sha256((system + '\0' + user).encode()).hexdigest()
        memory = notes_from(cache['generation']['text'], cache['generation']['hit_output_limit'])
        assert memory == cache['memory']
        for c in conditions:
            r = index[q, c]
            expected = cap_context(t, memory, budget) if c.endswith('hard') else memory
            assert r['context'] == expected
            assert r['context_sha256'] == hashlib.sha256(expected.encode()).hexdigest()
            assert r['context_tokens'] == token_count(t, expected)
            assert r['source_tokens'] == source and r['target_tokens'] == budget
            assert all(r[k] == v for k, v in answer_scores(r['prediction'], [examples[q]['answer']] + examples[q].get('answer_aliases', [])).items())
    soft, hard = index[q, names[1]], index[q, names[2]]
    if soft['context_sha256'] == hard['context_sha256']:
        assert soft['prediction'] == hard['prediction']
prior = read('artifacts/official-ratio-dev100-20261110/predictions.jsonl')
assert {r['id'] for r in prior} == set(sig['selected_ids'])
groups = {c: [index[q, c] for q in sig['selected_ids']] for c in names}
controls = {c: [r for r in prior if r['condition'] == c] for c in ['official', 'ratio40_soft', 'ratio40_hard']}
comparisons = {'QA natural minus official': paired(controls['official'], groups['qa_natural']),
               'QA ratio minus official ratio': paired(controls['ratio40_soft'], groups['qa_ratio_soft']),
               'QA ratio minus QA natural': paired(groups['qa_natural'], groups['qa_ratio_soft']),
               'Strict clipping minus QA ratio': paired(groups['qa_ratio_soft'], groups['qa_ratio_hard'])}
out = Path('results/task-framed-dev100-20261110')
out.mkdir(parents=True, exist_ok=True)
result = {'conditions': {c: stats(g) for c, g in {**controls, **groups}.items()}, 'paired': comparisons,
          'integrity': {'rows_verified': 300, 'generation_caches_verified': 200, 'sources_packages_data_inputs_tokens_scores_verified': True},
          'predictions_sha256': sha256_file(ROOT / 'predictions.jsonl'), 'analyzer_sha256': sha256_file(__file__)}
write_json(out / 'analysis.json', result)
write_json(out / 'manifest.json', manifest)
report = ['# Question-withheld QA preparation: 100-example development pilot', '',
          'The compressor is told it is reading passages to prepare for a later comprehension question. '
          'It never receives that question or annotations. The fixed reader receives the question only after notes are saved. '
          'Same 100 IDs, 4B NF4/BF16, greedy/non-thinking serving and 20,000-token generation ceiling as the official-prompt pilot. '
          'No word target, XML schema or explicit drafting request. Ratio target is at most 40% of each source token length. '
          'Natural/soft outputs are not clipped; hard uses the same ratio generation clipped to its budget. '
          'Capped or unfinished outputs give empty memory and remain in scores.', '',
          '| Condition | EM % | F1 % | Memory tokens | Retained/source % | Total model tokens | Cap % | Missing % |',
          '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
for c, m in result['conditions'].items():
    report.append(f'| {c} | {m["em"]:.2f} | {m["f1"]:.2f} | {m["memory_tokens"]:.1f} | {m["retained_source_pct"]:.2f} | {m["total_model_tokens"]:.1f} | {m["cap_pct"]:.2f} | {m["missing_pct"]:.2f} |')
for label, p in comparisons.items():
    lo, hi = p['answer_f1_95ci_pp']
    report += ['', f'{label}: F1 {p["answer_f1_delta_pp"]:+.2f} pp (paired 95% interval {lo:+.2f} to {hi:+.2f}); EM gains/losses {p["em_gained"]}/{p["em_lost"]}.']
report += ['', f'QA ratio: {result["conditions"]["qa_ratio_soft"]["valid_within_target_pct"]:.0f}/100 accepted notes are within target; '
           f'{result["conditions"]["qa_ratio_hard"]["clipped_pct"]:.0f}/100 need clipping.', '',
           'This changes the task framing, content instructions and output format together, so it cannot isolate framing alone. '
           'It remains exploratory development evaluation, not an untouched test. All compressor/reader inputs and outputs count toward tokens. '
           'Per-method ratio costs include the shared compactor as hypothetical standalone cost.', '',
           '## Exact compressor system prompt', '', '```text', sig['prompt'], '```', '',
           'Ratio suffix template:', '', '```text', sig['ratio_suffix'], '```', '',
           '[Examples and source passages](../../artifacts/task-framed-dev100-20261110/review/README.md).']
(out / 'report.md').write_text('\n'.join(report) + '\n')
review = ROOT / 'review'
review.mkdir(exist_ok=True)
links = ['# First three fixed-order examples', '', 'Not an outcome-selected sample.']
for i, q in enumerate(sig['selected_ids'][:3], 1):
    e = examples[q]
    text = ['# Withheld-question QA preparation', '', e['question'], '', 'Reference: ' + e['answer'],
            'Aliases: ' + json.dumps(e.get('answer_aliases', []))]
    for c in names:
        r = index[q, c]
        text += ['', f'## {c}: {r["prediction"]}', '', f'Tokens: {r["context_tokens"]}; target: {r["target_tokens"]}; EM: {r["answer_em"]}; F1: {r["answer_f1"]}.', '', r['context']]
    text += ['', '## Original passages', '', render_context(public_input(e)['paragraphs'])]
    filename = f'example-{i:02d}.md'
    (review / filename).write_text('\n'.join(text) + '\n')
    links += ['', f'- [Example {i}]({filename}): {e["question"]}']
(review / 'README.md').write_text('\n'.join(links) + '\n')
print('ANALYSIS_COMPLETE; 300 rows and 200 generation caches verified', flush=True)
