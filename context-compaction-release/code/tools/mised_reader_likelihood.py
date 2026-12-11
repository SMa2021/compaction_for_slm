"""Frozen-memory reader prompt control and answer-only conditional likelihood."""
import argparse
from collections import Counter
import fcntl
import json
import math
from pathlib import Path
import statistics
import time

from mised_baselines.data import history, load_partition, transcript
from mised_baselines.run import ANSWER, reader_user
from slm_baselines.common import answer_scores, extract_answer, fingerprint, sha256_file, write_json
from slm_baselines.modeling import chat_ids, generate, load_model


REVISED_ANSWER = (
    'Answer the current question using the meeting evidence. Use the preceding discussion '
    'to resolve references, prior topics and follow-up intent; do not treat previous answers '
    'as independent meeting evidence.\n\n'
    'Give a direct, self-contained answer, normally in one to three complete sentences. '
    'For questions requesting several items or a broad summary, use enough sentences or '
    'short bullets to cover the relevant points. Include essential names, quantities, '
    'reasons and qualifications supported by the evidence.\n\n'
    'For yes/no questions, state the answer and briefly explain the supporting evidence. '
    'Distinguish between something not being discussed, being discussed without a decision, '
    'and being explicitly rejected.\n\n'
    'If the available evidence is insufficient, explain briefly what cannot be determined. '
    'If only part of the question is answerable, provide that part and identify the uncertainty.\n\n'
    'Do not invent details or describe your internal reasoning.'
)
CONDITIONS = ('full', 'B_t2048', 'C_h512', 'D_t2048_h512', 'question_only', 'history_only')
SMOKE_CASES = (1, 31, 23)


def context_pair(packet, condition):
    if condition == 'question_only':
        return '', ''
    if condition == 'history_only':
        return '', packet['full_preceding_discussion']
    row = packet['conditions'][condition]
    return row['retained_evidence'], row['retained_history']


def generation_arguments(job):
    # Targets, references and diagnostic annotations are intentionally not accepted here.
    return job['system'], reader_user(job['source'], job['history'], job['question'])


def conditional_inputs(prefix_ids, target_ids, max_tokens):
    if not prefix_ids or not target_ids:
        raise ValueError('Empty prompt or scored answer')
    # Last prompt position predicts first answer token; subsequent positions receive gold prefixes.
    inputs = list(prefix_ids) + list(target_ids[:-1])
    if len(prefix_ids) + len(target_ids) > max_tokens:
        raise ValueError('Prompt plus target exceeds guard; refusing truncation')
    return inputs, len(target_ids)


def likelihood(model, prefix_ids, target_ids, max_tokens, full_logits_check=False):
    import torch
    import torch.nn.functional as F
    inputs, n = conditional_inputs(prefix_ids, target_ids, max_tokens)
    x = torch.tensor([inputs], dtype=torch.long, device='cuda:0')
    y = torch.tensor(target_ids, dtype=torch.long, device='cuda:0')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        # Keep answer-prediction positions only: never materialize context_length x vocabulary logits.
        result = model(input_ids=x, attention_mask=torch.ones_like(x),
                       use_cache=False, logits_to_keep=n)
        logits = result.logits[0]
        if logits.shape[0] != n:
            raise ValueError('Model did not honor logits_to_keep')
        losses = F.cross_entropy(logits.float(), y, reduction='none')
        values = losses.cpu().tolist()
        alignment_error = None
        if full_logits_check:
            full = model(input_ids=x, attention_mask=torch.ones_like(x),
                         use_cache=False, logits_to_keep=0).logits[0]
            start = len(prefix_ids) - 1
            direct = F.cross_entropy(full[start:start+n].float(), y, reduction='none')
            alignment_error = (losses-direct).abs().max().item()
            if alignment_error > 1e-5:
                raise ValueError(f'Suffix/full logit alignment failed: {alignment_error}')
    torch.cuda.synchronize()
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError('Invalid token likelihood')
    mean = statistics.mean(values)
    return {'target_tokens': n, 'target_ids': target_ids, 'token_nll': values,
            'mean_nll': mean, 'sum_nll': sum(values), 'perplexity': math.exp(mean),
            'scoring_seconds': time.perf_counter()-started,
            'peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30,
            'full_logits_max_abs_error': alignment_error}


def read_rows(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if len({r['key'] for r in rows}) != len(rows):
        raise ValueError(f'Duplicate result keys: {path}')
    return rows


def prepare(args, tokenizer):
    run = Path(args.original_run)
    spec = json.loads(Path(args.targets).read_text())
    reviews = json.loads(Path(args.reviews).read_text())['reviews']
    strict = {r['case'] for r in reviews if r['strict_cohort']}
    targets = {t['case']: t for t in spec['targets']}
    if set(targets) != strict or len(targets) != 12:
        raise ValueError('Target panel differs from frozen reviewed cohort')
    numbers = list(dict.fromkeys([*SMOKE_CASES, *sorted(strict), *spec['abstention_cases']]))
    packets = {n: json.loads((Path(args.packets)/f'case-{n:02d}.json').read_text()) for n in numbers}
    records = {r['dialogId']: r for r in load_partition(args.data)}
    wanted = {(p['dialog_id'], p['turn']) for p in packets.values()}
    originals = {}
    with (run/'predictions.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if (row['dialog_id'], row['turn']) in wanted:
                originals[(row['dialog_id'], row['turn'], row['condition'])] = row
    immutable = [run/'predictions.jsonl', run/'manifest.json', Path(args.data),
                 Path(args.targets), Path(args.reviews), Path(args.config)]
    generated, scored = [], []
    case_plan = []
    for n in numbers:
        p = packets[n]
        record = records[p['dialog_id']]
        current = record['dialog']['dialogTurns'][p['turn']]
        if (p['meeting_transcript'] != transcript(record) or
                p['full_preceding_discussion'] != history(record, p['turn']) or
                p['question'] != current['query'] or p['reference'] != current['response']):
            raise ValueError(f'Packet/source boundary mismatch R{n:02d}')
        immutable.append(Path(args.packets)/f'case-{n:02d}.json')
        for c in CONDITIONS[:4]:
            old = originals[(p['dialog_id'], p['turn'], c)]
            packaged = p['conditions'][c]
            if (old['context'] != packaged['retained_evidence'] or
                    old['history'] != packaged['retained_history'] or
                    old['prediction'] != packaged['prediction']):
                raise ValueError('Packet differs from original inputs/output')
            for key in old['memory_keys']:
                path = run/'memories'/f'{key}.json'
                immutable.append(path)
                memory = json.loads(path.read_text())
                if memory['memory'] not in (old['context'], old['history']):
                    raise ValueError('Memory cache differs from retained input')
        t = targets.get(n)
        if t:
            segments = record['meeting']['transcriptSegments']
            if not all(0 <= i < len(segments) for i in t['source_indices']):
                raise ValueError('Target evidence index outside source')
        case_plan.append({'case': n, 'dialog_id': p['dialog_id'], 'turn': p['turn'],
                          'meeting_id': p['meeting_id'], 'question': p['question'],
                          'panel': 'source_checked' if t else 'reference_consistent_abstention',
                          'reference': p['reference'], 'target': t,
                          'source_segments': ([{'index': i, **record['meeting']['transcriptSegments'][i]}
                                              for i in t['source_indices']] if t else []),
                          'originals': {c: {'prediction': p['conditions'][c]['prediction'],
                                            'answer_f1': p['conditions'][c]['answer_f1'],
                                            'reader': p['conditions'][c]['reader']} for c in CONDITIONS[:4]}})
        for c in CONDITIONS:
            source, past = context_pair(p, c)
            common = {'case': n, 'condition': c, 'dialog_id': p['dialog_id'], 'turn': p['turn'],
                      'meeting_id': p['meeting_id'], 'panel': case_plan[-1]['panel'],
                      'source': source, 'history': past, 'question': p['question']}
            generated.append(dict(common, key=f'R{n:02d}/{c}/revised/generate',
                                  prompt='revised', system=REVISED_ANSWER))
            for name, system in (('original', ANSWER), ('revised', REVISED_ANSWER)):
                prefix = chat_ids(tokenizer, system, reader_user(source, past, p['question']))
                candidates = [('reference', p['reference'])]
                if t:
                    candidates.append(('verified', t['target']))
                    if name == 'revised':
                        candidates.append(('foil', t['foil']))
                for kind, text in candidates:
                    ids = tokenizer.encode(text, add_special_tokens=False)
                    conditional_inputs(prefix, ids, args.config_data['max_input_tokens'])
                    scored.append(dict(common, key=f'R{n:02d}/{c}/{name}/{kind}',
                                       prompt=name, system=system, target_kind=kind,
                                       target_text=text, target_ids=ids, prompt_tokens=len(prefix)))
                if len(prefix)+args.config_data['max_answer_tokens'] > args.config_data['max_input_tokens']:
                    raise ValueError('Prompt plus generation allowance exceeds guard')
    hashes = {str(path): sha256_file(path) for path in sorted(set(immutable))}
    code_paths = [Path(__file__), Path('slm_baselines/modeling.py'), Path('mised_baselines/run.py'),
                  Path('mised_baselines/data.py'), Path('slm_baselines/common.py')]
    from importlib.metadata import version
    packages = {p: version(p) for p in ('torch', 'transformers', 'bitsandbytes', 'tokenizers', 'flash-linear-attention')}
    old_manifest = json.loads((run/'manifest.json').read_text())
    for name, value in packages.items():
        if old_manifest['signature']['packages'][name] != value:
            raise ValueError(f'Serving package changed: {name}')
    if old_manifest['signature']['config'] != args.config_data:
        raise ValueError('Model/serving configuration changed')
    signature = {'config': args.config_data, 'input_sha256': hashes,
                 'code_sha256': {str(p): sha256_file(p) for p in code_paths},
                 'packages': packages, 'prompts': {'original': ANSWER, 'revised': REVISED_ANSWER},
                 'conditions': CONDITIONS, 'score_eos': False, 'score_prompt_tokens': False,
                 'teacher_forced': True, 'target_tokenization': 'encode(add_special_tokens=False)',
                 'target_input': 'chat generation prefix + answer tokens except final answer token',
                 'score_logits': 'last N positions; positions predict the N target tokens'}
    plan = {'split': 'train', 'cases': case_plan, 'expected_generations': len(generated),
            'expected_likelihoods': len(scored), 'smoke_cases': SMOKE_CASES,
            'max_scored_prompt_tokens': max(s['prompt_tokens'] for s in scored),
            'max_prompt_plus_target': max(s['prompt_tokens']+len(s['target_ids']) for s in scored),
            'frozen_memories': True, 'compressor_calls': 0,
            'limits': ['Selected assistant-reviewed cohort, not independent population accuracy.',
                       'Abstention panel only reference/annotation-consistent; negative evidence not exhaustively verified.',
                       'Teacher forcing reveals earlier target facts; probability is wording- and reader-dependent.',
                       'Gold history can duplicate facts and contains reference answers, not model outputs.',
                       'Foils are diagnostic alternatives, not a complete answer distribution.']}
    return signature, plan, generated, scored


def summarize(root, plan, complete):
    rows = read_rows(root/'likelihoods.jsonl')
    generations = read_rows(root/'generations.jsonl')
    bykey = {r['key']: r for r in rows}
    result = {'complete': complete, 'generations': len(generations), 'likelihoods': len(rows),
              'paired': {}, 'conditions': {}, 'controls': {}, 'foil_preferences': {},
              'limits': plan['limits']}
    for prompt in ('original', 'revised'):
        for kind in ('reference', 'verified'):
            panel = [p for p in plan['cases'] if kind == 'reference' or p['panel'] == 'source_checked']
            for c in CONDITIONS:
                selected = [bykey[f'R{p["case"]:02d}/{c}/{prompt}/{kind}'] for p in panel
                            if f'R{p["case"]:02d}/{c}/{prompt}/{kind}' in bykey]
                if selected:
                    result['conditions'][f'{prompt}/{kind}/{c}'] = {
                        'n': len(selected), 'mean_question_nll': statistics.mean(s['mean_nll'] for s in selected),
                        'pooled_token_perplexity': math.exp(sum(s['sum_nll'] for s in selected)/
                                                          sum(s['target_tokens'] for s in selected)),
                        'mean_target_tokens': statistics.mean(s['target_tokens'] for s in selected)}
                pairs = []
                for p in panel:
                    k1, k2 = f'R{p["case"]:02d}/{c}/{prompt}/{kind}', f'R{p["case"]:02d}/full/{prompt}/{kind}'
                    if k1 in bykey and k2 in bykey:
                        a, b = bykey[k1], bykey[k2]
                        if a['target_ids'] != b['target_ids']:
                            raise ValueError('Paired targets/tokenization changed across contexts')
                        delta = a['mean_nll']-b['mean_nll']
                        pairs.append({'case': p['case'], 'meeting_id': p['meeting_id'], 'delta_nll': delta,
                                      'perplexity_ratio': math.exp(delta)})
                if pairs:
                    ds = [p['delta_nll'] for p in pairs]
                    result['paired'][f'{prompt}/{kind}/{c}'] = {
                        'n': len(ds), 'mean_delta_nll': statistics.mean(ds), 'median_delta_nll': statistics.median(ds),
                        'geometric_mean_perplexity_ratio': math.exp(statistics.mean(ds)),
                        'higher_nll': sum(d > 1e-6 for d in ds), 'lower_nll': sum(d < -1e-6 for d in ds),
                        'tied': sum(abs(d) <= 1e-6 for d in ds), 'cases': pairs}
    for c in CONDITIONS:
        preferences = []
        for p in plan['cases']:
            good, bad = f'R{p["case"]:02d}/{c}/revised/verified', f'R{p["case"]:02d}/{c}/revised/foil'
            if good in bykey and bad in bykey:
                a, b = bykey[good], bykey[bad]
                preferences.append({'case': p['case'], 'correct_tokens': a['target_tokens'], 'foil_tokens': b['target_tokens'],
                                    'mean_nll_margin': b['mean_nll']-a['mean_nll'],
                                    'total_log_probability_margin': b['sum_nll']-a['sum_nll']})
        result['foil_preferences'][c] = preferences
    for panel in ('source_checked', 'reference_consistent_abstention'):
        for c in CONDITIONS:
            gs = [g for g in generations if g['panel'] == panel and g['condition'] == c]
            if gs:
                result['controls'][f'{panel}/{c}'] = {'n': len(gs),
                    'literal_UNKNOWN': sum(g['prediction'] == 'UNKNOWN' for g in gs),
                    'mean_output_tokens': statistics.mean(g['reader']['output_tokens'] for g in gs),
                    'output_limit_hits': sum(g['reader']['hit_output_limit'] for g in gs)}
    write_json(root/'summary.json', result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/mised_qwen35_4b.json')
    p.add_argument('--targets', default='configs/mised_likelihood_targets_v1.json')
    p.add_argument('--reviews', default='results/mised-reader-analysis-20261114/review-annotations.json')
    p.add_argument('--packets', default='artifacts/mised-reader-analysis-20261114')
    p.add_argument('--original-run', default='artifacts/mised-pilot-v1')
    p.add_argument('--data', default='data/MISeD/mised/train.jsonl')
    p.add_argument('--output', default='artifacts/mised-reader-likelihood-v1-20261114')
    p.add_argument('--stage', choices=('plan', 'smoke', 'run'), default='run')
    args = p.parse_args()
    args.config_data = json.loads(Path(args.config).read_text())
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root/'writer.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.config_data['model'], revision=args.config_data['revision'])
    signature, plan, generated, scored = prepare(args, tokenizer)
    manifest = root/'manifest.json'
    # JSON round trip normalizes tuples before comparing persisted identities.
    signature = json.loads(json.dumps(signature))
    if manifest.exists() and json.loads(manifest.read_text())['signature'] != signature:
        raise ValueError('Run signature changed; use a new output directory')
    write_json(manifest, {'signature': signature})
    write_json(root/'plan.json', plan)
    print('PREFLIGHT', json.dumps({k: v for k, v in plan.items() if k != 'cases'}), flush=True)
    expected_g, expected_s = {j['key'] for j in generated}, {j['key'] for j in scored}
    done_g = {r['key'] for r in read_rows(root/'generations.jsonl')}
    done_s = {r['key'] for r in read_rows(root/'likelihoods.jsonl')}
    if done_g-expected_g or done_s-expected_s:
        raise ValueError('Unexpected result rows')
    if args.stage == 'plan':
        return
    if done_g == expected_g and done_s == expected_s:
        summarize(root, plan, True)
        print('ALREADY COMPLETE', flush=True)
        return
    model, tokenizer = load_model(args.config_data)
    sanity = likelihood(model, tokenizer.encode('The project budget is', add_special_tokens=False),
                        tokenizer.encode(' twenty-five euros.', add_special_tokens=False),
                        args.config_data['max_input_tokens'], full_logits_check=True)
    write_json(root/'alignment-check.json', sanity)
    print('ALIGNMENT_CHECK', sanity['full_logits_max_abs_error'], flush=True)
    cases = [c['case'] for c in plan['cases']]
    stages = [('smoke', list(SMOKE_CASES))]
    if args.stage == 'run':
        stages.append(('pilot', [n for n in cases if n not in SMOKE_CASES]))
    for stage, numbers in stages:
        for number in numbers:
            jobs_g = [j for j in generated if j['case'] == number]
            for job in jobs_g:
                if job['key'] in done_g:
                    continue
                system, user = generation_arguments(job)
                reader = generate(model, tokenizer, system, user, args.config_data['max_answer_tokens'],
                                  args.config_data['max_input_tokens'])
                prediction = extract_answer(reader['text'])
                case = next(c for c in plan['cases'] if c['case'] == number)
                row = {k: v for k, v in job.items() if k not in ('system', 'source', 'history')}
                row.update(prediction=prediction, reader=reader,
                           scores_diagnostic=answer_scores(prediction, [case['reference']]))
                with (root/'generations.jsonl').open('a') as f:
                    f.write(json.dumps(row)+'\n')
                done_g.add(job['key'])
                print('GEN', job['key'], len(done_g), '/', len(expected_g), flush=True)
            for job in (j for j in scored if j['case'] == number):
                if job['key'] in done_s:
                    continue
                system, user = generation_arguments(job)
                prefix = chat_ids(tokenizer, system, user)
                score = likelihood(model, prefix, job['target_ids'], args.config_data['max_input_tokens'])
                row = {k: v for k, v in job.items() if k not in ('system', 'source', 'history')}
                row.update(score)
                with (root/'likelihoods.jsonl').open('a') as f:
                    f.write(json.dumps(row)+'\n')
                done_s.add(job['key'])
                print('NLL', job['key'], f'{score["mean_nll"]:.6f}', len(done_s), '/', len(expected_s), flush=True)
            write_json(root/'progress.json', {'stage': stage, 'last_case': number,
                       'generations': len(done_g), 'likelihoods': len(done_s), 'complete': False})
        stage_g = {j['key'] for j in generated if j['case'] in numbers}
        stage_s = {j['key'] for j in scored if j['case'] in numbers}
        if not stage_g <= done_g or not stage_s <= done_s:
            raise ValueError('Incomplete stage coverage')
        write_json(root/f'{stage}-validation.json', {'complete': True, 'cases': numbers,
                   'generations': len(stage_g), 'likelihoods': len(stage_s), 'alignment_check': True})
        print('STAGE_VALIDATED', stage, flush=True)
    complete = done_g == expected_g and done_s == expected_s
    for path, digest in signature['input_sha256'].items():
        if sha256_file(path) != digest:
            raise ValueError(f'Frozen input changed: {path}')
    summary = summarize(root, plan, complete)
    write_json(root/'validation.json', {'complete': complete, 'generations': len(done_g),
               'likelihoods': len(done_s), 'original_inputs_unchanged': True,
               'paired_target_ids_identical': True, 'all_scores_finite': True})
    write_json(root/'progress.json', {'stage': 'complete' if complete else 'smoke_complete',
               'generations': len(done_g), 'likelihoods': len(done_s), 'complete': complete})
    print('COMPLETE' if complete else 'SMOKE COMPLETE', json.dumps({
        'generations': summary['generations'], 'likelihoods': summary['likelihoods']}), flush=True)


if __name__ == '__main__':
    main()
