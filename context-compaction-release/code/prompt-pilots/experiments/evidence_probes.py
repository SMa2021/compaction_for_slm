"""Post-hoc, oracle-assisted subquestion recoverability; never used in compaction."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.compaction_methods import stage_cost
from slm_baselines.common import answer_scores, environment, extract_answer, paragraph_text, write_json, sha256_file
from slm_baselines.evaluate import ANSWER_SYSTEM, answer_user, read_results
from slm_baselines.modeling import generate, load_model


def resolve_question(hop, decomposition):
    return re.sub(r'#(\d+)', lambda match: decomposition[int(match[1]) - 1]['answer'], hop['question'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-repo', required=True)
    parser.add_argument('--memories', default='artifacts/experiment-b')
    parser.add_argument('--output', default='artifacts/evidence-probes')
    args = parser.parse_args()
    repo, memories, output = Path(args.baseline_repo), Path(args.memories), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'writer.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = json.loads((repo / 'configs/qwen35_4b.json').read_text())
    examples = {e['id']: e for e in map(json.loads, (repo / 'data/musique/musique_ans_v1.0_dev.jsonl').open())}
    selected = json.loads((memories / 'selected-ids.json').read_text())
    contexts = {(r['id'], r['condition']): r['context'] for r in read_results(memories / 'predictions.jsonl')}
    if any((qid, condition) not in contexts for qid in selected for condition in ['B1', 'B2', 'B3', 'B4']):
        raise ValueError('B must be complete before evidence probing')
    signature = {'selected_ids': selected, 'config': cfg, 'reader_prompt': ANSWER_SYSTEM,
                 'memory_prediction_sha256': sha256_file(memories / 'predictions.jsonl'),
                 'script_sha256': sha256_file(__file__),
                 'interpretation': 'Oracle-assisted, reader-dependent recoverability proxy. Gold previous-hop entities replace # references only in evaluation questions; clean current support passage is an extraction-ability control, and empty memory is a question-only control. No probe input/score goes to compactor, verifier, or prompt optimizer.'}
    manifest = output / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['signature'] != signature:
            raise ValueError('Probe identity changed')
    else:
        write_json(manifest, {'signature': signature, 'environment': environment()})
    target = output / 'predictions.jsonl'
    done = {(r['id'], r['hop'], r['condition']) for r in read_results(target)}
    model, tokenizer = load_model(cfg)
    generate(model, tokenizer, ANSWER_SYSTEM, answer_user('What is 1 + 1?', '1 + 1 = 2.'), 8, cfg['max_input_tokens'])
    with target.open('a', buffering=1) as stream:
        for n, qid in enumerate(selected):
            example = examples[qid]
            paragraphs = {p['idx']: p for p in example['paragraphs']}
            for i, hop in enumerate(example['question_decomposition']):
                references = [int(value) - 1 for value in re.findall(r'#(\d+)', hop['question'])]
                if any(reference < 0 or reference >= i for reference in references):
                    raise ValueError('Probe reference is not to an earlier hop')
                question = resolve_question(hop, example['question_decomposition'])
                for condition in ['clean-hop-source', 'no-memory', 'B1', 'B2', 'B3', 'B4']:
                    if (qid, i, condition) in done:
                        continue
                    context = (paragraph_text(paragraphs[hop['paragraph_support_idx']])
                               if condition == 'clean-hop-source' else '' if condition == 'no-memory'
                               else contexts[qid, condition])
                    result = generate(model, tokenizer, ANSWER_SYSTEM, answer_user(question, context),
                                      cfg['max_answer_tokens'], cfg['max_input_tokens'])
                    prediction = extract_answer(result['text'])
                    row = {'id': qid, 'hop': i, 'condition': condition, 'question': question,
                           'support_idx': hop['paragraph_support_idx'], 'answer': hop['answer'],
                           'prediction': prediction, 'cost': stage_cost(result),
                           'context_sha256': hashlib.sha256(context.encode()).hexdigest(),
                           **answer_scores(prediction, [hop['answer']])}
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                    done.add((qid, i, condition))
            if (n + 1) % 16 == 0:
                print('PROBED_QUESTIONS', n + 1, 'ROWS', len(done), flush=True)
    print('COMPLETE', len(done), flush=True)


if __name__ == '__main__':
    main()
