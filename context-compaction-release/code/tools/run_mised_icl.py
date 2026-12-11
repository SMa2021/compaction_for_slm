"""Frozen, resumable MISeD transcript ICL; F1 and teacher-forced answer NLL.

No API judge is invoked. Compressor prompts never receive downstream questions.
"""
import argparse
from collections import defaultdict
import fcntl
import json
import math
from pathlib import Path
import statistics
import time

from mised_baselines.data import history, load_partition, transcript
from mised_baselines.run import MEETING, reader_user
from slm_baselines.common import answer_scores, extract_answer, fingerprint, sha256_file, write_json
from slm_baselines.evaluate import cap_context
from slm_baselines.modeling import chat_ids, generate, load_model
from tools.mised_reader_likelihood import REVISED_ANSWER, conditional_inputs, likelihood

OUT = Path('artifacts/mised-icl-es2012d-is1005a-v1')
RESULTS = Path('results/mised-icl-es2012d-is1005a-v1')
PREVIEW = Path('results/mised-icl-examples-20261115')
DATA = Path('data/MISeD/mised/train.jsonl')
GUARD = 40960
BUDGET = 2048
DEMOS = ('IS1005a', 'ES2012d')


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def conditions():
    rows = [{'name': 'zero_shot_matched', 'examples': []}]
    for kinds in (('Q', 'Q'), ('T', 'T'), ('Q', 'T'), ('T', 'Q'), ('QT', 'QT')):
        for reverse in (False, True):
            examples = list(zip(DEMOS, kinds))
            if reverse:
                examples.reverse()
            rows.append({'name': '_'.join(kinds) + ('_bad_first' if reverse else '_stronger_first'),
                         'examples': examples})
    return rows


def demo_contents():
    comments = json.loads((PREVIEW / 'training-comments.json').read_text())
    items = {}
    for mid, folder, label in (('IS1005a', 'example-1-IS1005a', 'meeting-c'),
                               ('ES2012d', 'example-2-ES2012d', 'meeting-b')):
        base = PREVIEW / folder
        items[mid] = {k: (base / filename).read_text().rstrip('\n') for k, filename in (
            ('source', 'full-transcript.txt'), ('qwen', 'qwen-summary.md'), ('teacher', 'teacher-summary.md'))}
        if label in comments:
            items[mid]['qwen_comment'] = comments[label]['qwen']
            items[mid]['teacher_comment'] = comments[label]['teacher']
        else:
            # Frozen transcript-only audit, condensed without downstream questions.
            items[mid]['qwen_comment'] = (
                'Preserves prototype controls, covers and budget tradeoffs, but needs corrections. '
                'The cost is 12.5 with no stated currency; a standard chip still needs to be found. '
                'Do not claim production readiness. Attribute the plant analogy to Marketing and '
                'base reshaping to the designer. Preserve the speech-based finding function, '
                'television-only management scope and ergonomics rationale. The reported average '
                'is one, but negative questions complicate interpreting the True/False scale.')
            items[mid]['teacher_comment'] = (
                'Desired source-grounded style: preserves controls, covers, budget qualifications, '
                'speaker attribution, management scope and evaluation-scale ambiguity. '
                'Distinguishes proposed changes from completed decisions and does not invent '
                'a currency or claim production readiness.')
    return items


def compressor_prompt(condition, source, items):
    system = MEETING.format(budget=BUDGET) + (
        '\nThe training examples may show a candidate summary, source-grounded feedback, and a reference summary. '
        'Candidate summaries can contain errors; use the feedback rather than imitating those errors. '
        'A reference summary is the desired source-grounded compression style. '
        'For the final meeting output only the summary, with no critique or commentary. '
        'The future follow-up questions are not available.')
    blocks = []
    for mid, kind in condition['examples']:
        c = items[mid]
        block = f'\n\nTraining example — {mid}\nFull meeting transcript:\n{c["source"]}\n'
        if kind in ('Q', 'QT'):
            block += '\nCandidate Qwen summary (not necessarily correct):\n' + c['qwen']
            block += '\n\nSource-grounded feedback:\n' + c['qwen_comment'] + '\n'
        if kind in ('T', 'QT'):
            block += '\nReference summary (desired output):\n' + c['teacher']
            block += '\n\nReference-summary feedback:\n' + c['teacher_comment'] + '\n'
        blocks.append(block + '\nEnd training example\n')
    return system, ''.join(blocks) + '\n\nNew meeting to compress:\n' + source + '\n\nOutput only its summary.'


def prepare(tokenizer):
    all_records = load_partition(DATA)
    sources = {r['meeting']['meetingId']: transcript(r) for r in all_records}
    old = json.loads((PREVIEW / 'review-plan.json').read_text())
    panel = ['IS1004a' if m == 'ES2012d' else m for m in old['evaluation_24']]
    assert len(panel) == len(set(panel)) == 24 and not set(panel) & set(DEMOS)
    records = sorted([r for r in all_records if r['meeting']['meetingId'] in panel],
                     key=lambda r: (panel.index(r['meeting']['meetingId']), r['dialogId']))
    items = demo_contents()
    for mid in DEMOS:
        assert items[mid]['source'] == sources[mid]
        assert len(tokenizer.encode(items[mid]['teacher'], add_special_tokens=False)) <= BUDGET
    variants = conditions()
    lengths = []
    for c in variants:
        for mid in panel:
            system, user = compressor_prompt(c, sources[mid], items)
            count = len(chat_ids(tokenizer, system, user))
            if count > GUARD:
                raise ValueError(f'Compressor overflow: {c["name"]}, {mid}, {count}')
            lengths.append({'condition': c['name'], 'meeting_id': mid, 'input_tokens': count})
    for r in records:
        for t, turn in enumerate(r['dialog']['dialogTurns']):
            prefix = chat_ids(tokenizer, REVISED_ANSWER, reader_user(transcript(r), history(r, t), turn['query']))
            conditional_inputs(prefix, tokenizer.encode(turn['response'], add_special_tokens=False), GUARD)
            if len(prefix) + 512 > GUARD:
                raise ValueError('Full reader overflow')
    # Only originally source-checked targets and paraphrases, frozen before this run.
    verified = {}
    targets = json.loads(Path('configs/mised_likelihood_targets_v1.json').read_text())['targets']
    rewrites = json.loads(Path('results/mised-paraphrase-likelihood-20261114/accepted-paraphrases.json').read_text())
    for target in targets:
        packet = json.loads(Path(f'artifacts/mised-reader-analysis-20261114/case-{target["case"]:02d}.json').read_text())
        if packet['meeting_id'] in panel:
            texts = [target['target']] + [p['text'] for p in rewrites if p['case'] == target['case'] and p['family'] == 'verified']
            assert len(texts) == 4
            verified[(packet['dialog_id'], packet['turn'])] = {'case': target['case'], 'texts': texts}
    files = [Path(__file__), DATA, Path('configs/mised_qwen35_4b.json'),
             PREVIEW / 'review-plan.json', PREVIEW / 'training-comments.json',
             Path('configs/mised_likelihood_targets_v1.json'),
             Path('results/mised-paraphrase-likelihood-20261114/accepted-paraphrases.json'),
             Path('tools/mised_reader_likelihood.py'), Path('slm_baselines/modeling.py'),
             Path('slm_baselines/common.py'), Path('mised_baselines/data.py')]
    for folder in ('example-1-IS1005a', 'example-2-ES2012d'):
        files += list((PREVIEW / folder).glob('*'))
    signature = {'hashes': {str(f): sha256_file(f) for f in files if f.is_file()},
                 'panel': panel, 'conditions': variants, 'demo_contents': items,
                 'reader_system': REVISED_ANSWER, 'guard': GUARD, 'summary_budget': BUDGET,
                 'reader_output_cap': 512, 'summary_generation_cap': 2112,
                 'decoding': 'greedy, thinking disabled', 'score_eos': False}
    questions = sum(len(r['dialog']['dialogTurns']) for r in records)
    plan = {'split': 'train', 'evaluation_24': panel, 'demonstrations': list(DEMOS),
            'panel_change': 'Replace demonstration ES2012d with previous demonstration IS1004a; retain other 23.',
            'conditions': [c['name'] for c in variants] + ['full', 'cached_original_B'],
            'expected_memories': len(panel) * len(variants),
            'expected_predictions': questions * (len(variants) + 2),
            'expected_likelihoods': (questions + 4 * len(verified)) * (len(variants) + 2),
            'questions': questions, 'verified_questions': len(verified),
            'max_compressor': max(lengths, key=lambda row: row['input_tokens']),
            'input_guard': GUARD, 'token_counts': lengths,
            'scope': ['Exploratory previously inspected train-pilot meetings; not validation/test.',
                      'IS1005a is relatively stronger, not an established clean positive.',
                      'Reference NLL is wording-sensitive; verified targets are a selected diagnostic subset.',
                      'Gold preceding dialogue retained identically in all reader conditions.',
                      '2048-token retained summaries; natural over-budget output is recorded before clipping.',
                      'OpenAI API review is deferred; no agent correctness metric is computed here.']}
    return signature, plan, records, sources, items, variants, verified


def report(plan):
    preds = read_jsonl(OUT / 'predictions.jsonl')
    scores = read_jsonl(OUT / 'likelihoods.jsonl')
    pg, sg = defaultdict(list), defaultdict(list)
    for p in preds:
        pg[p['condition']].append(p)
    for s in scores:
        sg[(s['condition'], s['target_kind'])].append(s)
    rows = []
    for condition in plan['conditions']:
        ps, ss = pg[condition], sg[(condition, 'reference')]
        row = {'condition': condition, 'predictions': len(ps), 'reference_likelihoods': len(ss)}
        if ps:
            row.update(f1=statistics.mean(p['answer_f1'] for p in ps),
                       meeting_macro_f1=statistics.mean(statistics.mean(p['answer_f1'] for p in ps if p['meeting_id'] == mid)
                                                       for mid in {p['meeting_id'] for p in ps}),
                       answer_limit_hits=sum(p['generation']['hit_output_limit'] for p in ps))
        if ss:
            row.update(reference_nll=statistics.mean(s['mean_nll'] for s in ss),
                       reference_token_nll=sum(s['sum_nll'] for s in ss)/sum(s['target_tokens'] for s in ss))
        vs = sg[(condition, 'verified')]
        if vs:
            row['verified_four_wordings_mean_nll'] = statistics.mean(s['mean_nll'] for s in vs)
        rows.append(row)
    complete = len(preds) == plan['expected_predictions'] and len(scores) == plan['expected_likelihoods']
    payload = {'complete': complete, 'prediction_count': len(preds), 'likelihood_count': len(scores),
               'expected_predictions': plan['expected_predictions'], 'expected_likelihoods': plan['expected_likelihoods'],
               'conditions': rows, 'scope': plan['scope']}
    write_json(RESULTS / 'summary.json', payload)
    lines = ['# MISeD ICL: IS1005a and ES2012d', '', f'Complete: **{complete}**. Predictions {len(preds)}/{plan["expected_predictions"]}; NLL records {len(scores)}/{plan["expected_likelihoods"]}.', '',
             'All readers use the same revised prompt, full gold preceding discussion, greedy decoding and a 512-token answer cap. F1 is word overlap; NLL is answer-token mean negative log likelihood, excluding prompt and EOS. Lower NLL is better. No OpenAI API review has been run.', '',
             '| Condition | Answers | F1 (%) | Reference NLL | Verified NLL (4 wordings) |',
             '| --- | ---: | ---: | ---: | ---: |']
    for row in rows:
        f = lambda k, scale=1: f'{row[k]*scale:.4f}' if k in row else 'pending'
        lines.append(f'| {row["condition"]} | {row["predictions"]} | {f("f1",100)} | {f("reference_nll")} | {f("verified_four_wordings_mean_nll")} |')
    lines += ['', 'Q = existing Qwen draft with critique; T = teacher summary with feedback; QT = both versions, source included once. Stronger/bad names describe the chosen meetings, not guaranteed summary correctness. Full is the source-transcript reader; cached_original_B uses the previous zero-shot memory with this run’s reader prompt.', '', *plan['scope']]
    (RESULTS / 'report.md').write_text('\n'.join(lines) + '\n')
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['plan', 'fit', 'run', 'report'], default='plan')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.stage == 'report':
        print(json.dumps(report(json.loads((RESULTS / 'plan.json').read_text())), indent=2))
        return
    with (OUT / 'writer.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        from transformers import AutoTokenizer
        config = json.loads(Path('configs/mised_qwen35_4b.json').read_text())
        tok = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'])
        signature, plan, records, sources, items, variants, verified = prepare(tok)
        signature = json.loads(json.dumps(signature))
        manifest = OUT / 'manifest.json'
        if manifest.exists():
            if json.loads(manifest.read_text()) != signature:
                raise ValueError('Frozen signature changed; use a new run directory')
        else:
            write_json(manifest, signature)
        write_json(RESULTS / 'plan.json', plan)
        for c in variants:
            s, u = compressor_prompt(c, '[NEW_MEETING_TRANSCRIPT]', items)
            path = RESULTS / 'prompts' / (c['name'] + '.json')
            write_json(path, {'system': s, 'user_template': u})
        print('PLAN', json.dumps({k: v for k, v in plan.items() if k != 'token_counts'}), flush=True)
        if args.stage == 'plan':
            return
        model, tok = load_model(config)
        def memory(c, mid):
            path = OUT / 'memories' / c['name'] / (mid + '.json')
            if path.exists():
                return json.loads(path.read_text())
            system, user = compressor_prompt(c, sources[mid], items)
            result = generate(model, tok, system, user, 2112, GUARD)
            natural = extract_answer(result['text'])
            retained = cap_context(tok, natural, BUDGET)
            if not retained:
                raise ValueError('Empty memory')
            value = {'condition': c['name'], 'meeting_id': mid, 'memory': retained,
                     'natural_summary': natural, 'generation': result,
                     'natural_tokens': len(tok.encode(natural, add_special_tokens=False)),
                     'retained_tokens': len(tok.encode(retained, add_special_tokens=False)),
                     'hard_clipped': retained != natural,
                     'source_sha256': fingerprint(sources[mid]), 'prompt_sha256': fingerprint([system, user])}
            write_json(path, value)
            print('MEMORY', c['name'], mid, value['retained_tokens'], result['generation_seconds'], flush=True)
            return value
        worst = plan['max_compressor']
        fit = memory(next(c for c in variants if c['name'] == worst['condition']), worst['meeting_id'])
        write_json(RESULTS / 'gpu-fit.json', {'passed': True, 'worst_prompt': worst, 'generation': fit['generation']})
        if args.stage == 'fit':
            return
        oldrows = read_jsonl(Path('artifacts/mised-pilot-v1/predictions.jsonl'))
        oldmemories = {}
        for p in oldrows:
            if p['condition'] == 'B_t2048' and p['meeting_id'] in plan['evaluation_24']:
                if p['meeting_id'] in oldmemories and oldmemories[p['meeting_id']] != p['context']:
                    raise ValueError('Conflicting cached memory')
                oldmemories[p['meeting_id']] = p['context']
        del oldrows
        done_p = {p['key'] for p in read_jsonl(OUT / 'predictions.jsonl')}
        done_s = {s['key'] for s in read_jsonl(OUT / 'likelihoods.jsonl')}
        with (OUT / 'predictions.jsonl').open('a', buffering=1) as pf, (OUT / 'likelihoods.jsonl').open('a', buffering=1) as sf:
            # Controls first, then all frozen ICL variants. Each successful call is saved.
            for c in [{'name': 'full'}, {'name': 'cached_original_B'}] + variants:
                for mid in plan['evaluation_24']:
                    source = (sources[mid] if c['name'] == 'full' else oldmemories[mid] if c['name'] == 'cached_original_B'
                              else memory(c, mid)['memory'])
                    for record in [r for r in records if r['meeting']['meetingId'] == mid]:
                        for t, turn in enumerate(record['dialog']['dialogTurns']):
                            key = f'{c["name"]}/{record["dialogId"]}/{t}'
                            past = history(record, t)
                            user = reader_user(source, past, turn['query'])
                            common = {'key': key, 'condition': c['name'], 'dialog_id': record['dialogId'], 'turn': t,
                                      'meeting_id': mid, 'question': turn['query']}
                            if key not in done_p:
                                # No reference/target is passed into generation.
                                result = generate(model, tok, REVISED_ANSWER, user, 512, GUARD)
                                pred = extract_answer(result['text'])
                                row = dict(common, prediction=pred, reference=turn['response'], generation=result,
                                           **answer_scores(pred, [turn['response']]))
                                pf.write(json.dumps(row, ensure_ascii=False) + '\n')
                                done_p.add(key)
                            targets = [('reference', 0, turn['response'])]
                            if (record['dialogId'], t) in verified:
                                targets += [('verified', i, text) for i, text in enumerate(verified[(record['dialogId'], t)]['texts'])]
                            for kind, index, text in targets:
                                skey = f'{key}/{kind}/{index}'
                                if skey in done_s:
                                    continue
                                prefix = chat_ids(tok, REVISED_ANSWER, user)
                                ids = tok.encode(text, add_special_tokens=False)
                                result = likelihood(model, prefix, ids, GUARD)
                                sf.write(json.dumps(dict(common, key=skey, target_kind=kind, target_index=index,
                                                         target_text=text, **result), ensure_ascii=False) + '\n')
                                done_s.add(skey)
                    state = report(plan)
                    print('PROGRESS', c['name'], mid, len(done_p), len(done_s), flush=True)
            state = report(plan)
            if not state['complete']:
                raise ValueError('Unexpected incomplete result counts')
            write_json(RESULTS / 'completion.json', {'complete': True, 'unix_time': time.time(),
                       'prediction_sha256': sha256_file(OUT / 'predictions.jsonl'),
                       'likelihood_sha256': sha256_file(OUT / 'likelihoods.jsonl')})
            print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
