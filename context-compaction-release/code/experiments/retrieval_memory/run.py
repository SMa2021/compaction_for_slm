"""Versioned, resumable train-only retrieval/memory study; stages run sequentially."""
import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path

from mised_baselines.data import history, load_partition, select_meetings, transcript
from mised_baselines.run import MEETING, reader_user
from slm_baselines.common import answer_scores, environment, extract_answer, fingerprint, sha256_file, write_json
from slm_baselines.evaluate import read_results, token_count
from slm_baselines.modeling import chat_ids, generate, load_model
from tools.mised_reader_likelihood import REVISED_ANSWER
from .core import BUDGETS, MEMORY_BUDGETS, METHODS, attribution_issue, chunk_source, conditions, lexical_order, pack, query, rrf, support_recall

AWARE = (
    '\n\nThe answerer will also have query-aware retrieval from the original transcript. '
    'Retrieval uses {retriever}, 350-token contiguous chunks, and bounded passage packing. '
    'The joint memory-plus-retrieval allowance is 2,048 tokens. Your memory ceiling is '
    '{budget} tokens, leaving at most {retrieval_budget} tokens for retrieved passages '
    'in the matched joint-budget condition. At zero retrieval allowance these notes '
    'must stand alone. '
    'It can recover local passages with names, distinctive terms and specific details, but '
    'may miss distributed relationships, referents, reasons, changes of position, and unresolved '
    'versus final decisions. Allocate these notes to complement that bounded retrieval: prioritize '
    'meeting structure, cross-passage connections, who proposed or opposed what, and decision states, '
    'while retaining essential facts that would otherwise be hard to reconstruct. Do not assume '
    'retrieval is perfect or invent facts. You cannot see future questions or perform retrieval '
    'while writing. The same notes will also be tested alone as a diagnostic. '
    'Output only the notes, using at most {budget} tokens.'
)
MEMORY_TARGET_RATIOS = (1.0, 0.8, 0.6, 0.4, 0.2)
MEMORY_FORMAT_FALLBACK = (
    '\nThe token ceiling is a hard constraint. Select and combine the most essential '
    'facts from across the whole meeting. Return at most eight compact bullet points, '
    'each containing at most two short sentences. Use terse phrases. Do not include '
    'a heading, attendance list, agenda, or repeated procedural remarks. Include names '
    'where needed to preserve who said or decided what. Finish the notes completely; '
    'do not attempt an exhaustive transcript outline.'
)
MEMORY_USER_TAIL = (
    '\n\nEND OF TRANSCRIPT.\nNow write the final memory for unknown future questions. '
    'Hard ceiling: {budget} tokens. Return at most eight compact bullet points, '
    'with only one short sentence per bullet. Select the most essential facts across '
    'the whole meeting. Do not give a heading, attendance list, or exhaustive outline. '
    'Preserve crucial identities, relations, decisions, reasons and uncertainty. '
    'Finish the complete notes and stop within the ceiling.\nFinal notes:\n'
)
MEMORY_WORD_TAIL = (
    '\n\nEND OF TRANSCRIPT.\nWrite a short factual abstract of the whole meeting in '
    'one paragraph of at most {words} words. This word ceiling is a conservative '
    'length-control instruction; the retained token ceiling is {budget}. '
    'Select only the most important proposals, decisions, reasons, relationships '
    'and unresolved issues across the whole meeting. Mention names only where '
    'needed for those facts. Do not give a heading, attendance list, agenda, '
    'or turn-by-turn report. Finish the abstract and stop.\nAbstract:\n'
)


def memory_system(kind, budget, chosen):
    base = MEETING.format(budget=budget)
    return base if kind == 'ordinary' else base + AWARE.format(retriever=chosen, budget=budget, retrieval_budget=2048-budget)


def memory_attempt_prompts(kind, budget, chosen):
    system = memory_system(kind, budget, chosen)
    attempts = [(system if i == 0 else system + f'\nBe especially concise: aim for {int(budget*ratio)} tokens so the complete notes fit below the {budget}-token ceiling.', '')
                for i, ratio in enumerate(MEMORY_TARGET_RATIOS)]
    formatted = system + MEMORY_FORMAT_FALLBACK
    attempts.extend([(formatted, ''), (formatted, MEMORY_USER_TAIL.format(budget=budget)),
                     (formatted, MEMORY_WORD_TAIL.format(words=budget//4, budget=budget))])
    return attempts


def question_key(record, turn):
    return record['dialogId'] + ':' + str(turn)


def meeting_key(record):
    return record['meeting']['meetingId']


def evidence_user(memory, evidence, past, question):
    # Channel labels are fixed instruction overhead; both content budgets are recorded separately.
    return reader_user(f'Persistent memory:\n{memory}\n\nTranscript evidence:\n{evidence}', past, question)


def grouped(records):
    out = defaultdict(list)
    for record in records:
        out[meeting_key(record)].append(record)
    return out


def artifact(root, folder, mid):
    return root / folder / (fingerprint(mid) + '.json')


def preflight(root, records, tokenizer, config):
    issues = [{'key': question_key(r, t), 'meeting_id': meeting_key(r), 'issue': issue,
               'raw_attribution': turn.get('responseAttribution')}
              for r in records for t, turn in enumerate(r['dialog']['dialogTurns'])
              if (issue := attribution_issue(r, t))]
    write_json(root/'attribution-audit.json', {
        'unusable_attribution_questions': len(issues), 'questions_retained_for_inference': True,
        'policy': 'Attribution recall is unavailable for a question with incomplete/invalid ranges. No endpoints are inferred; no QA question is dropped.',
        'issues': issues})
    lengths = []
    for record in records:
        raw = transcript(record)
        for kind in ('ordinary', 'aware'):
            for budget in MEMORY_BUDGETS:
                lengths.append(len(chat_ids(tokenizer, memory_system(kind, budget, 'hybrid RRF plus Qwen reranker'), raw)))
        for t, turn in enumerate(record['dialog']['dialogTurns']):
            lengths.append(len(chat_ids(tokenizer, REVISED_ANSWER,
                                       evidence_user('', raw, history(record, t), turn['query']))))
    plan = {'meetings': len(grouped(records)), 'dialogs': len(records),
            'questions': sum(len(r['dialog']['dialogTurns']) for r in records),
            'conditions': conditions(), 'maximum_full_prompt_tokens': max(lengths),
            'input_guard': config['max_input_tokens'],
            'budget_definition': 'Memory body plus retrieved transcript body, excluding fixed channel labels, question, instructions, and full gold history.',
            'selection': 'All 30 training meetings used for retrieval selection and memory comparison, per user instruction. In-sample exploratory comparison.',
            'reader_prompt': REVISED_ANSWER,
            'ordinary_prompt': MEETING, 'aware_addition': AWARE}
    write_json(root / 'plan.json', plan)
    if max(lengths) > config['max_input_tokens']:
        raise ValueError('Full-context preflight exceeds input guard')
    print('PREFLIGHT', json.dumps({k: v for k, v in plan.items() if k not in ('reader_prompt', 'ordinary_prompt', 'aware_addition')}), flush=True)


def dense_phase(root, records, tokenizer, specs, cache):
    from .retrievers import Dense
    encoder = None
    for mid, rs in grouped(records).items():
        path = artifact(root, 'dense', mid)
        if path.exists():
            continue
        chunks = chunk_source(rs[0], tokenizer)
        items = [(r, t) for r in rs for t in range(len(r['dialog']['dialogTurns']))]
        if encoder is None:
            encoder = Dense(specs['dense'], cache)
        vectors, doc_cost = encoder.encode([c['paragraph_text'] for c in chunks])
        queries, query_cost = encoder.encode([query(r, t) for r, t in items], queries=True)
        scores = (queries @ vectors.T).tolist()
        rows = []
        for (r, t), similarities in zip(items, scores):
            q = query(r, t)
            lexical = lexical_order(q, chunks)
            dense = sorted(range(len(chunks)), key=lambda i: (-similarities[i], i))
            rows.append({'key': question_key(r, t), 'query': q,
                         'rankings': {'bm25': lexical, 'dense': dense, 'hybrid': rrf(lexical, dense)}})
        write_json(path, {'meeting_id': mid, 'chunks': chunks, 'questions': rows,
                          'document_cost': doc_cost, 'query_cost': query_cost})
        print('DENSE', mid, len(chunks), len(rows), flush=True)


def rerank_phase(root, records, tokenizer, specs, cache, candidates):
    from .retrievers import Reranker
    model = None
    lookup = {question_key(r, t): (r, t) for r in records for t in range(len(r['dialog']['dialogTurns']))}
    for mid in grouped(records):
        path = artifact(root, 'retrieval', mid)
        if path.exists():
            continue
        source = json.loads(artifact(root, 'dense', mid).read_text())
        checkpoint = artifact(root, 'rerank-checkpoints', mid)
        rows = json.loads(checkpoint.read_text()) if checkpoint.exists() else []
        done = {row['key'] for row in rows}
        for item in source['questions']:
            if item['key'] in done:
                continue
            if model is None:
                model = Reranker(specs['reranked'], cache)
            pool = item['rankings']['hybrid'][:candidates]
            scores, cost = model.scores(item['query'], [source['chunks'][i]['paragraph_text'] for i in pool])
            ranking = sorted(zip(pool, scores), key=lambda x: (-x[1], x[0]))
            # Only the reranked candidate pool is eligible; no unscored tail silently promoted.
            ranks = dict(item['rankings'], reranked=[i for i, _ in ranking])
            packed = {}
            r, t = lookup[item['key']]
            for method in METHODS:
                packed[method] = {}
                for budget in BUDGETS:
                    p = pack(source['chunks'], ranks[method], tokenizer, budget)
                    p['support'] = support_recall(r, t, p['spans'])
                    packed[method][str(budget)] = p
            rows.append({**item, 'rankings': ranks, 'reranker_scores': ranking,
                         'reranker_cost': cost, 'packed': packed})
            write_json(checkpoint, rows)
            print('RERANK', len(rows), '/', len(source['questions']), item['key'], flush=True)
        write_json(path, {'meeting_id': mid, 'chunks': source['chunks'], 'questions': rows})


def retrieval_map(root, records):
    return {item['key']: item for mid in grouped(records)
            for item in json.loads(artifact(root, 'retrieval', mid).read_text())['questions']}


def summarize(rows):
    result = {}
    for condition in sorted({r['condition'] for r in rows}):
        rs = [r for r in rows if r['condition'] == condition]
        supports = [r['support']['character_recall'] for r in rs if r.get('support') and r['support']['character_recall'] is not None]
        result[condition] = {'n': len(rs), 'reference_f1': sum(r['answer_f1'] for r in rs)/len(rs),
                             'reference_em': sum(r['answer_em'] for r in rs)/len(rs),
                             'mean_evidence_tokens': sum(r['evidence_tokens'] for r in rs)/len(rs),
                             'mean_memory_tokens': sum(r['memory_tokens'] for r in rs)/len(rs),
                             'mean_retrieval_tokens': sum(r['retrieval_tokens'] for r in rs)/len(rs),
                             'reader_seconds': sum(r['reader']['generation_seconds'] for r in rs),
                             'reader_input_tokens': sum(r['reader']['input_tokens'] for r in rs),
                             'reader_output_tokens': sum(r['reader']['output_tokens'] for r in rs),
                             'answer_limit_hits': sum(r['reader']['hit_output_limit'] for r in rs),
                             'attribution_questions': len(supports),
                             'retrieval_character_recall': sum(supports)/len(supports) if supports else None}
    return result


def prediction(model, tokenizer, config, record, t, condition, memory, retrieved, memory_tokens, support, memory_key=None):
    turn = record['dialog']['dialogTurns'][t]
    past = history(record, t)
    generated = generate(model, tokenizer, REVISED_ANSWER,
                         evidence_user(memory, retrieved, past, turn['query']),
                         config['max_answer_tokens'], config['max_input_tokens'])
    text = extract_answer(generated['text'])
    rt = token_count(tokenizer, retrieved)
    return {'key': question_key(record, t), 'meeting_id': meeting_key(record),
            'dialog_id': record['dialogId'], 'turn': t, 'condition': condition,
            'question': turn['query'], 'reference': turn['response'], 'prediction': text,
            'memory': memory, 'retrieved': retrieved, 'history': past, 'memory_key': memory_key,
            'memory_tokens': memory_tokens, 'retrieval_tokens': rt, 'evidence_tokens': memory_tokens+rt,
            'history_tokens': token_count(tokenizer, past), 'support': support, 'reader': generated,
            **answer_scores(text, [turn['response']])}


def select_phase(root, records, tokenizer, config):
    retrieval = retrieval_map(root, records)
    path = root / 'selection-predictions.jsonl'
    rows = read_results(path)
    expected = {(question_key(r, t), method) for r in records
                for t in range(len(r['dialog']['dialogTurns'])) for method in METHODS}
    done = {(r['key'], r['condition']) for r in rows}
    if len(done) != len(rows) or not done <= expected:
        raise ValueError('Duplicate or unexpected selection rows')
    model = None
    with path.open('a', buffering=1) as stream:
        for record in records:
            for t in range(len(record['dialog']['dialogTurns'])):
                for method in METHODS:
                    key = question_key(record, t)
                    if (key, method) in done:
                        continue
                    if model is None:
                        model, tokenizer = load_model(config)
                        generate(model, tokenizer, REVISED_ANSWER, evidence_user('', 'A meeting.', '', 'What happened?'), 8, config['max_input_tokens'])
                    p = retrieval[key]['packed'][method]['2048']
                    row = prediction(model, tokenizer, config, record, t, method, '', p['context'], 0, p['support'])
                    stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                    rows.append(row)
                    done.add((key, method))
                    write_json(root / 'selection-progress.json', {'complete': done == expected, 'rows': len(rows), 'expected': len(expected)})
                    print('SELECT', len(rows), '/', len(expected), key, method, flush=True)
    scores = summarize(rows)
    # Frozen before memory generation: primary mean lexical F1, attribution recall tie-break, fixed method order.
    chosen = max(METHODS, key=lambda m: (scores[m]['reference_f1'], scores[m]['retrieval_character_recall'] or 0, -METHODS.index(m)))
    frozen = {'retriever': chosen, 'rule': 'Highest all-question mean lexical reference F1 at 2048 tokens; attribution character recall then fixed method order break ties.',
              'scores': scores, 'selection_predictions_sha256': sha256_file(path),
              'selection_meetings': list(grouped(records)), 'selected_before_memory_generation': True,
              'limitation': 'In-sample training selection and comparison; lexical F1 does not establish grounded correctness.'}
    target = root / 'frozen-retriever.json'
    if target.exists() and json.loads(target.read_text()) != frozen:
        raise ValueError('Frozen retriever changed')
    write_json(target, frozen)
    print('FROZEN_RETRIEVER', chosen, flush=True)


def memory_phase(root, records, tokenizer, config):
    chosen = json.loads((root / 'frozen-retriever.json').read_text())['retriever']
    model = None
    for mid, rs in grouped(records).items():
        raw = transcript(rs[0])
        for kind in ('ordinary', 'aware'):
            for budget in MEMORY_BUDGETS:
                path = root / 'memories' / f'{fingerprint([mid, kind, budget])}.json'
                if path.exists():
                    continue
                if model is None:
                    model, tokenizer = load_model(config)
                attempts = []
                retained = ''
                # The same predetermined retry schedule applies to both prompts. Every attempt
                # independently reads the original transcript, never another budget's memory.
                prompts = memory_attempt_prompts(kind, budget, chosen)
                for attempt, (prompt, tail) in enumerate(prompts):
                    result = generate(model, tokenizer, prompt, raw+tail, budget+128, config['max_input_tokens'])
                    natural = extract_answer(result['text'])
                    attempts.append({'system': prompt, 'user_tail': tail, 'generation': result, 'natural_tokens': token_count(tokenizer, natural)})
                    if natural and token_count(tokenizer, natural) <= budget and not result['hit_output_limit']:
                        retained = natural
                        break
                if not retained:
                    write_json(path.with_suffix('.failed.json'), {'meeting_id': mid, 'kind': kind, 'budget': budget, 'attempts': attempts})
                    raise ValueError(f'Memory did not fit its ceiling after {len(prompts)} independent attempts: {mid} {kind} {budget}; inspect failed artifact')
                write_json(path, {'key': path.stem, 'meeting_id': mid, 'kind': kind, 'budget': budget,
                                  'source_sha256': fingerprint(raw), 'memory': retained,
                                  'tokens': token_count(tokenizer, retained), 'attempts': attempts,
                                  'hard_clipped': False, 'retriever': chosen,
                                  'format_fallback': len(attempts) > len(MEMORY_TARGET_RATIOS),
                                  'tail_reminder': len(attempts) > len(MEMORY_TARGET_RATIOS)+1,
                                  'word_target_used': len(attempts) > len(MEMORY_TARGET_RATIOS)+2})
                print('MEMORY', mid, kind, budget, token_count(tokenizer, retained), 'attempts', len(attempts), flush=True)


def evaluate_phase(root, records, tokenizer, config):
    chosen = json.loads((root / 'frozen-retriever.json').read_text())['retriever']
    retrieval = retrieval_map(root, records)
    selected = {row['key']: row for row in read_results(root / 'selection-predictions.jsonl') if row['condition'] == chosen}
    variants = conditions()
    expected = {(question_key(r, t), c[0]) for r in records for t in range(len(r['dialog']['dialogTurns'])) for c in variants}
    rows = read_results(root / 'predictions.jsonl')
    done = {(row['key'], row['condition']) for row in rows}
    if len(done) != len(rows) or not done <= expected:
        raise ValueError('Duplicate or unexpected comparison rows')
    model = None
    with (root / 'predictions.jsonl').open('a', buffering=1) as stream:
        for record in records:
            for t in range(len(record['dialog']['dialogTurns'])):
                key = question_key(record, t)
                for name, kind, mb, rb in variants:
                    if (key, name) in done:
                        continue
                    mem, mt, mk = '', 0, None
                    if kind:
                        m = json.loads((root / 'memories' / f'{fingerprint([meeting_key(record), kind, mb])}.json').read_text())
                        mem, mt, mk = m['memory'], m['tokens'], m['key']
                    p = retrieval[key]['packed'][chosen][str(rb)] if rb else None
                    evidence, support = (p['context'], p['support']) if p else ('', None)
                    if name == 'full':
                        evidence = transcript(record)
                    if name == 'rag_r2048':
                        row = dict(selected[key], condition=name, reused_selection=True)
                    else:
                        if model is None:
                            model, tokenizer = load_model(config)
                            generate(model, tokenizer, REVISED_ANSWER, evidence_user('', 'A meeting.', '', 'What happened?'), 8, config['max_input_tokens'])
                        row = prediction(model, tokenizer, config, record, t, name, mem, evidence, mt, support, mk)
                    row['memory_budget'], row['retrieval_budget'] = mb, rb
                    if name != 'full' and (row['memory_tokens'] > mb or row['retrieval_tokens'] > rb or row['evidence_tokens'] > 2048):
                        raise ValueError('Budget violation')
                    stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                    rows.append(row)
                    done.add((key, name))
                    write_json(root / 'comparison-progress.json', {'complete': done == expected, 'rows': len(rows), 'expected': len(expected)})
                    print('COMPARE', len(rows), '/', len(expected), key, name, flush=True)
    write_json(root / 'metrics.json', {'complete': done == expected, 'rows': len(rows), 'expected': len(expected), 'metrics': summarize(rows)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['plan', 'dense', 'rerank', 'select', 'memory', 'evaluate'])
    p.add_argument('--data', default='data/MISeD/mised/train.jsonl')
    p.add_argument('--config', default='configs/mised_qwen35_4b.json')
    p.add_argument('--models', default='artifacts/retrieval-memory-models/models.json')
    p.add_argument('--output', default='artifacts/retrieval-memory-v7')
    p.add_argument('--meetings', type=int, default=30)
    p.add_argument('--candidates', type=int, default=20)
    a = p.parse_args()
    if Path(a.data).name != 'train.jsonl' or a.meetings < 1 or a.candidates < 8:
        p.error('Train-only, positive meeting count, at least eight reranking candidates')
    root = Path(a.output)
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'writer.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = json.loads(Path(a.config).read_text())
        specs = json.loads(Path(a.models).read_text())
        records = select_meetings(load_partition(a.data), a.meetings, config['seed'])
        files = [*Path('experiments/retrieval_memory').glob('*.py'), Path('mised_baselines/data.py'),
                 Path('mised_baselines/run.py'), Path('slm_baselines/modeling.py'),
                 Path('slm_baselines/common.py'), Path('slm_baselines/evaluate.py'), Path('tools/mised_reader_likelihood.py')]
        signature = {'dataset': sha256_file(a.data), 'dialogs': [r['dialogId'] for r in records],
                     'config': config, 'models': specs, 'candidates': a.candidates,
                     'sources': {str(f): sha256_file(f) for f in sorted(files)},
                     'packages': environment()['packages'], 'conditions': conditions()}
        signature = json.loads(json.dumps(signature))
        path = root / 'manifest.json'
        if path.exists():
            if json.loads(path.read_text())['signature'] != signature:
                raise ValueError('Run identity changed; use a fresh versioned output directory')
        else:
            write_json(path, {'signature': signature, 'environment': environment()})
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'])
        cache = str(Path(a.models).parent / 'cache')
        if a.phase == 'plan':
            preflight(root, records, tokenizer, config)
        elif a.phase == 'dense':
            dense_phase(root, records, tokenizer, specs, cache)
        elif a.phase == 'rerank':
            rerank_phase(root, records, tokenizer, specs, cache, a.candidates)
        elif a.phase == 'select':
            select_phase(root, records, tokenizer, config)
        elif a.phase == 'memory':
            memory_phase(root, records, tokenizer, config)
        else:
            evaluate_phase(root, records, tokenizer, config)
    print('STAGE_COMPLETE', a.phase, flush=True)


if __name__ == '__main__':
    main()
