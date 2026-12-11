"""Resumable train-only 2x2 evaluation. No silent full-context truncation."""
import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import time

from slm_baselines.common import (answer_scores, bm25_order, environment, extract_answer,
                                  fingerprint, sha256_file, write_json)
from slm_baselines.evaluate import cap_context, read_results, token_count
from slm_baselines.modeling import chat_ids, generate, load_model
from .data import history, label, load_partition, select_meetings, transcript, schema_report

ANSWER = ('Answer the current question using only the meeting evidence and preceding discussion. '
          'The discussion helps resolve references and what has already been discussed; do not treat '
          'it as new meeting evidence. Give a concise but complete answer, preserving essential '
          'details and qualifications. If the meeting evidence is insufficient, output exactly UNKNOWN. '
          'Do not invent details or provide an explanation of your process.')
MEETING = ('Compress this meeting transcript into factual notes for answering future questions '
           'that are not available yet. Preserve speaker identities, proposals, alternatives, '
           'decisions, reasons, disagreements, dates, quantities, and negations. Keep who said '
           'what and what was decided distinct. Cover the whole meeting; invent nothing. '
           'Output only the notes, using at most {budget} tokens.')
DIALOGUE = ('Compress only this preceding user-assistant discussion into memory for an unknown '
            'future follow-up. Preserve people and pronoun referents, topics already discussed, '
            'alternatives already listed, unresolved questions, and essential details from previous '
            'answers. Invent nothing. Output only memory, using at most {budget} tokens.')


def reader_user(source, past, question):
    return f'Meeting evidence:\n{source}\n\nPreceding discussion:\n{past}\n\nCurrent question: {question}'


def conditions(tb, hb):
    out = [('full', 'full', 0, 0), ('no_history', 'none', 0, 0)]
    for b in tb:
        out.extend([(f'truncate_t{b}', 'truncate', b, 0), (f'bm25_t{b}', 'bm25', b, 0),
                    (f'B_t{b}', 'meeting', b, 0)])
    for h in hb:
        out.append((f'C_h{h}', 'dialogue', 0, h))
        for b in tb:
            out.append((f'D_t{b}_h{h}', 'both', b, h))
    return out


def chunks(record, tokenizer, budget=256):
    result = []
    for i, segment in enumerate(record['meeting']['transcriptSegments']):
        ids = tokenizer.encode(segment['text'], add_special_tokens=False)
        for start in range(0, len(ids), budget):
            result.append({'idx': len(result), 'title': f'[{i}] {segment["speakerName"]}',
                           'paragraph_text': tokenizer.decode(ids[start:start + budget], skip_special_tokens=True)})
    return result


def retrieve(record, tokenizer, question, past, budget):
    # Explicitly query-aware: uses current query plus gold prior dialogue, never annotations.
    docs = chunks(record, tokenizer)
    chosen = []
    render = lambda xs: '\n'.join(docs[j]['title'] + ': ' + docs[j]['paragraph_text'] for j in sorted(xs))
    order = bm25_order(question + '\n' + past, docs)
    for j in order:
        if token_count(tokenizer, render(chosen + [j])) <= budget:
            chosen.append(j)
    return render(chosen) if chosen else cap_context(tokenizer, render(order[:1]), budget)


def memory(root, model, tokenizer, config, kind, source, budget, identity):
    if not source:
        return '', None
    system = (MEETING if kind == 'meeting' else DIALOGUE).format(budget=budget)
    key = fingerprint([kind, identity, source, budget, system])
    path = root / 'memories' / f'{key}.json'
    if path.exists():
        cached = json.loads(path.read_text())
    else:
        started = time.perf_counter()
        result = generate(model, tokenizer, system, source, budget + 64, config['max_input_tokens'])
        natural = extract_answer(result['text'])
        retained = cap_context(tokenizer, natural, budget)
        cached = {'key': key, 'kind': kind, 'identity': identity, 'budget': budget,
                  'source_sha256': fingerprint(source), 'source_tokens': token_count(tokenizer, source),
                  'memory': retained, 'natural_tokens': token_count(tokenizer, natural),
                  'retained_tokens': token_count(tokenizer, retained), 'hard_clipped': natural != retained,
                  'missing_final_memory': not bool(retained), 'generation': result,
                  'wall_seconds': time.perf_counter() - started}
        write_json(path, cached)
        print('MEMORY', kind, identity, budget, cached['retained_tokens'], flush=True)
    return cached['memory'], key


def aggregate(rows, expected):
    groups = defaultdict(list)
    for row in rows:
        for subset in ['all', 'context_dependent', 'answerable', 'unanswerable']:
            if subset == 'all' or (subset == 'context_dependent' and row['context_dependent'] is True) or (
                subset == 'answerable' and row['unanswerable'] is False) or (
                subset == 'unanswerable' and row['unanswerable'] is True):
                groups[(row['condition'], subset)].append(row)
    report = {}
    for (condition, subset), rs in groups.items():
        report.setdefault(condition, {})[subset] = {
            'n': len(rs), 'reference_f1': sum(r['answer_f1'] for r in rs) / len(rs),
            'reference_em': sum(r['answer_em'] for r in rs) / len(rs),
            'unknown_rate': sum(r['prediction'] == 'UNKNOWN' for r in rs) / len(rs),
            'mean_context_tokens': sum(r['context_tokens'] for r in rs) / len(rs),
            'mean_history_tokens': sum(r['history_tokens'] for r in rs) / len(rs),
            'reader_seconds': sum(r['reader']['generation_seconds'] for r in rs),
            'reader_model_tokens': sum(r['reader']['input_tokens'] + r['reader']['output_tokens'] for r in rs),
            'answer_limit_hits': sum(r['reader']['hit_output_limit'] for r in rs),
        }
    return {'complete': len(rows) == expected, 'predictions': len(rows), 'expected': expected,
            'metrics': report,
            'limitations': 'Lexical reference F1/EM are descriptive, not grounded correctness. '
            'UNKNOWN is scored lexically against the original reference (no inferred answerability labels). '
            'Missing labels are unknown and excluded from labeled slices. '
            'Memory costs are unique cache generations in memory-costs.json, not repeated per question.'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/MISeD/mised/train.jsonl')
    p.add_argument('--config', default='configs/mised_qwen35_4b.json')
    p.add_argument('--output', required=True)
    p.add_argument('--meetings', type=int, default=30)
    p.add_argument('--transcript-budgets', type=int, nargs='+', default=[2048])
    p.add_argument('--dialogue-budgets', type=int, nargs='+', default=[512])
    p.add_argument('--context-label-path', help='Dot path to a boolean in each original dialog turn')
    p.add_argument('--unanswerable-label-path', help='Dot path to a boolean in each original dialog turn')
    p.add_argument('--plan', action='store_true', help='Tokenizer-only preflight; no model weights loaded')
    a = p.parse_args()
    if Path(a.data).name != 'train.jsonl':
        p.error('This exploratory runner intentionally accepts train.jsonl only')
    if a.meetings < 0 or min(a.transcript_budgets + a.dialogue_budgets) < 1:
        p.error('Meeting count must be nonnegative and budgets positive')
    if len(set(a.transcript_budgets)) != len(a.transcript_budgets) or len(set(a.dialogue_budgets)) != len(a.dialogue_budgets):
        p.error('Duplicate budgets')
    config = json.loads(Path(a.config).read_text())
    records = select_meetings(load_partition(a.data), a.meetings, config['seed'])
    root = Path(a.output)
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'writer.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        variants = conditions(a.transcript_budgets, a.dialogue_budgets)
        signature = {'config': config, 'dataset': sha256_file(a.data),
                     'dialogs': [r['dialogId'] for r in records], 'conditions': variants,
                     'context_label_path': a.context_label_path, 'unanswerable_label_path': a.unanswerable_label_path,
                     'sources': {str(f): sha256_file(f) for f in [Path(__file__), Path('mised_baselines/data.py'),
                                 Path('slm_baselines/modeling.py'), Path('slm_baselines/evaluate.py'), Path('slm_baselines/common.py')]},
                     'packages': environment()['packages']}
        manifest = root / 'manifest.json'
        # JSON canonicalization converts tuples to lists for stable resume comparisons.
        signature = json.loads(json.dumps(signature))
        if manifest.exists():
            if json.loads(manifest.read_text())['signature'] != signature:
                raise ValueError('Run signature changed; use a fresh output directory')
        else:
            write_json(manifest, {'signature': signature, 'environment': environment()})
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'])
        lengths, violations = [], []
        for r in records:
            source = transcript(r)
            for t, turn in enumerate(r['dialog']['dialogTurns']):
                past = history(r, t)
                # Validate explicitly configured labels before inference.
                label(turn, a.context_label_path)
                label(turn, a.unanswerable_label_path)
                prompts = [('reader', ANSWER, reader_user(source, past, turn['query']))]
                prompts += [('meeting', MEETING.format(budget=b), source) for b in a.transcript_budgets]
                if past:
                    prompts += [('dialogue', DIALOGUE.format(budget=h), past) for h in a.dialogue_budgets]
                for kind, system, user in prompts:
                    n = len(chat_ids(tokenizer, system, user))
                    lengths.append(n)
                    if n > config['max_input_tokens']:
                        violations.append({'dialog': r['dialogId'], 'turn': t, 'kind': kind, 'tokens': n})
        plan = dict(schema_report(records), conditions=[x[0] for x in variants],
                    expected_predictions=sum(len(r['dialog']['dialogTurns']) for r in records) * len(variants),
                    maximum_prompt_tokens=max(lengths), input_guard=config['max_input_tokens'],
                    overflow=violations, context_label_available=bool(a.context_label_path),
                    unanswerable_label_available=bool(a.unanswerable_label_path))
        write_json(root / 'plan.json', plan)
        print(json.dumps(plan, indent=2), flush=True)
        if violations:
            raise ValueError('Full prompts exceed input guard. No examples dropped or truncated. Inspect plan.json.')
        if a.plan:
            return
        rows = read_results(root / 'predictions.jsonl')
        expected = {(r['dialogId'], t, c[0]) for r in records
                    for t in range(len(r['dialog']['dialogTurns'])) for c in variants}
        done = {(r['dialog_id'], r['turn'], r['condition']) for r in rows}
        if len(done) != len(rows) or not done <= expected:
            raise ValueError('Duplicate or unexpected predictions')
        model = None
        if done != expected:
            model, tokenizer = load_model(config)
            generate(model, tokenizer, ANSWER, reader_user('One plus one is two.', '', 'What is one plus one?'), 8, config['max_input_tokens'])
        with (root / 'predictions.jsonl').open('a', buffering=1) as stream:
            for r in records:
                mid, did = r['meeting']['meetingId'], r['dialogId']
                raw = transcript(r)
                for t, turn in enumerate(r['dialog']['dialogTurns']):
                    past = history(r, t)
                    for name, mode, tb, hb in variants:
                        if (did, t, name) in done:
                            continue
                        started = time.perf_counter()
                        context, discussion, keys = raw, past, []
                        if mode in ('meeting', 'both'):
                            context, key = memory(root, model, tokenizer, config, 'meeting', raw, tb, mid)
                            keys.append(key)
                        if mode in ('dialogue', 'both'):
                            discussion, key = memory(root, model, tokenizer, config, 'dialogue', past, hb, [did, t])
                            if key:
                                keys.append(key)
                        if mode == 'none':
                            discussion = ''
                        if mode == 'truncate':
                            context = cap_context(tokenizer, raw, tb)
                        if mode == 'bm25':
                            context = retrieve(r, tokenizer, turn['query'], past, tb)
                        answer = generate(model, tokenizer, ANSWER, reader_user(context, discussion, turn['query']),
                                          config['max_answer_tokens'], config['max_input_tokens'])
                        prediction = extract_answer(answer['text'])
                        row = {'meeting_id': mid, 'dialog_id': did, 'turn': t, 'condition': name,
                               'question': turn['query'], 'reference': turn['response'], 'prediction': prediction,
                               'context_dependent': label(turn, a.context_label_path),
                               'unanswerable': label(turn, a.unanswerable_label_path),
                               'context': context, 'history': discussion, 'memory_keys': keys,
                               'source_tokens': token_count(tokenizer, raw), 'context_tokens': token_count(tokenizer, context),
                               'history_tokens': token_count(tokenizer, discussion), 'reader': answer,
                               'wall_seconds': time.perf_counter() - started,
                               'gold_attribution_diagnostic_only': turn.get('responseAttribution'),
                               **answer_scores(prediction, [turn['response']])}
                        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                        rows.append(row)
                        done.add((did, t, name))
                        write_json(root / 'metrics.json', aggregate(rows, len(expected)))
                        print('PREDICTIONS', len(done), '/', len(expected), did, t, name, flush=True)
        caches = [json.loads(f.read_text()) for f in (root / 'memories').glob('*.json')]
        write_json(root / 'memory-costs.json', {
            'unique_generations': len(caches),
            'input_tokens': sum(c['generation']['input_tokens'] for c in caches),
            'output_tokens': sum(c['generation']['output_tokens'] for c in caches),
            'generation_seconds': sum(c['generation']['generation_seconds'] for c in caches),
            'output_limit_hits': sum(c['generation']['hit_output_limit'] for c in caches),
            'hard_clips': sum(c['hard_clipped'] for c in caches)})
        write_json(root / 'metrics.json', aggregate(rows, len(expected)))
        print('COMPLETE', len(rows), flush=True)


if __name__ == '__main__':
    main()
