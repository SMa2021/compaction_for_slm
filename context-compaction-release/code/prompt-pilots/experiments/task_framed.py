"""Question-withheld QA preparation, natural and 40%-target notes, fixed 100 IDs."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.compaction_methods import passage_input, stage_cost
from experiments.official_ratio import ratio_target
from slm_baselines.common import answer_scores, environment, extract_answer, sha256_file, write_json
from slm_baselines.evaluate import ANSWER_SYSTEM, answer_user, cap_context, read_results, token_count
from slm_baselines.modeling import generate, load_model

PROMPT = (
    'You will answer a reading-comprehension question using the supplied passages. '
    'The question will be provided in a later step and is not available yet. '
    'Before receiving the question, compress the passages into factual notes that will '
    'replace the original passages when answering. Preserve information needed to connect '
    'facts across passages: entity identities and aliases, who did what, relationships '
    'and their direction, dates, locations, negation and essential qualifiers. '
    'Distribute attention across the supplied passages. Use only facts stated in them. '
    'Keep source disagreements explicit; do not invent missing links or guess the question. '
    'Output only the compressed passage notes, without a description of the session, '
    'a plan, a request for the question, or an answer.'
)
SUFFIX = ('\n\nThe passage text contains {source} Qwen tokenizer tokens. '
          'Target at most {budget} tokens for the complete notes (40% of the source tokens).')
ROOT = Path('artifacts/task-framed-dev100-20261110')
BASE = Path('/home/gpuworker2/slm-compaction-baselines')


def prepare(example, tokenizer, ratio=False):
    raw = passage_input(example)
    source = token_count(tokenizer, raw)
    budget = ratio_target(source, .4)
    system = PROMPT + (SUFFIX.format(source=source, budget=budget) if ratio else '')
    user = 'Passages to read before the question is supplied:\n' + raw
    return system, user, source, budget


def notes_from(raw, capped):
    text = re.sub(r'<analysis>[\s\S]*?</analysis>\s*', '', raw)
    text = re.sub(r'<analysis>[\s\S]*$', '', text)
    text = extract_answer(text)
    return text if not capped else ''


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / 'writer.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    (ROOT / 'writer.pid').write_text(str(os.getpid()))
    cfg = json.loads((BASE / 'configs/qwen35_4b.json').read_text())
    cfg.update(max_input_tokens=32768, max_summary_tokens=20000, context_budget=None)
    ids = json.loads(Path('artifacts/official-ratio-dev100-20261110/selected-ids.json').read_text())
    assert len(ids) == len(set(ids)) == 100
    dataset = BASE / 'data/musique/musique_ans_v1.0_dev.jsonl'
    examples = {e['id']: e for e in map(json.loads, dataset.open())}
    signature = {'config': cfg, 'selected_ids': ids, 'prompt': PROMPT, 'ratio_suffix': SUFFIX,
                 'reader_prompt': ANSWER_SYSTEM, 'ratio': .4, 'script_sha256': sha256_file(__file__),
                 'dataset_sha256': sha256_file(dataset),
                 'sources': {p: sha256_file(p) for p in ['slm_baselines/modeling.py', 'slm_baselines/common.py',
                            'slm_baselines/evaluate.py', 'experiments/compaction_methods.py', 'experiments/official_ratio.py']},
                 'policy': 'Question and annotations withheld until the reader. No XML schema or explicit drafting. '
                           'Natural and ratio-soft retain complete notes without a fixed memory cap. '
                           'Ratio-hard prefix-clips the same ratio generation. Capped/unfinished outputs yield empty memory; '
                           'all examples remain in scores. Greedy and native thinking off, as in previous pilots.'}
    path = ROOT / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_text())['signature'] == signature
    else:
        write_json(path, {'signature': signature, 'environment': environment()})
    rows = read_results(ROOT / 'predictions.jsonl')
    done = {(r['id'], r['condition']) for r in rows}
    expected = {(qid, c) for qid in ids for c in ['qa_natural', 'qa_ratio_soft', 'qa_ratio_hard']}
    assert len(rows) == len(done) and done <= expected
    if done == expected:
        print('COMPLETE 300', flush=True)
        return
    model, tokenizer = load_model(cfg)
    generate(model, tokenizer, ANSWER_SYSTEM, answer_user('What is 1 + 1?', '1 + 1 = 2.'), 8, cfg['max_input_tokens'])
    (ROOT / 'generations').mkdir(exist_ok=True)
    with (ROOT / 'predictions.jsonl').open('a', buffering=1) as stream:
        for i, qid in enumerate(ids, 1):
            e = examples[qid]
            answered = {r['context_sha256']: r for r in rows if r['id'] == qid}
            for ratio, conditions in [(False, ['qa_natural']), (True, ['qa_ratio_soft', 'qa_ratio_hard'])]:
                if all((qid, c) in done for c in conditions):
                    continue
                system, user, source, budget = prepare(e, tokenizer, ratio)
                path = ROOT / 'generations' / (hashlib.sha256(qid.encode()).hexdigest() + ('-ratio' if ratio else '-natural') + '.json')
                if path.exists():
                    cached = json.loads(path.read_text())
                    assert cached['input_sha256'] == hashlib.sha256((system + '\0' + user).encode()).hexdigest()
                else:
                    result = generate(model, tokenizer, system, user, 20000, cfg['max_input_tokens'])
                    cached = {'id': qid, 'ratio': ratio, 'input_sha256': hashlib.sha256((system + '\0' + user).encode()).hexdigest(),
                              'generation': result, 'memory': notes_from(result['text'], result['hit_output_limit'])}
                    write_json(path, cached)
                    print('GENERATION', i, 'ratio' if ratio else 'natural', result['output_tokens'],
                          'CAPPED', result['hit_output_limit'], flush=True)
                memory = cached['memory']
                for c in conditions:
                    if (qid, c) in done:
                        continue
                    context = cap_context(tokenizer, memory, budget) if c.endswith('hard') else memory
                    digest = hashlib.sha256(context.encode()).hexdigest()
                    if digest in answered:
                        prior = answered[digest]
                        pred, reader = prior['prediction'], dict(prior['reader_cost'], reused=True)
                    else:
                        answer = generate(model, tokenizer, ANSWER_SYSTEM, answer_user(e['question'], context), 64, cfg['max_input_tokens'])
                        pred, reader = extract_answer(answer['text']), stage_cost(answer)
                    compact = stage_cost(cached['generation'], reused=c.endswith('hard'))
                    row = {'id': qid, 'condition': c, 'question': e['question'], 'answer': e['answer'],
                           'answer_aliases': e.get('answer_aliases', []), 'prediction': pred,
                           'context': context, 'context_sha256': digest, 'context_tokens': token_count(tokenizer, context),
                           'source_tokens': source, 'target_tokens': budget, 'unclipped_memory_tokens': token_count(tokenizer, memory),
                           'hard_clipped': memory != context, 'missing_final_memory': not bool(memory),
                           'compactor_stages': [compact], 'reader_cost': reader,
                           'total_model_tokens': sum(s['input_tokens'] + s['output_tokens'] for s in [compact, reader]),
                           **answer_scores(pred, [e['answer']] + e.get('answer_aliases', []))}
                    assert not c.endswith('hard') or row['context_tokens'] <= budget
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                    rows.append(row)
                    answered[digest] = row
                    done.add((qid, c))
            print('QUESTIONS', i, 'ROWS', len(done), flush=True)
    assert done == expected
    print('COMPLETE 300', flush=True)


if __name__ == '__main__':
    main()
