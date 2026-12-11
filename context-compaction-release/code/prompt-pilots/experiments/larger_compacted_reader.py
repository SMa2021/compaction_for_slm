"""Read each completed B memory with the larger frozen A1 reader."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.compaction_methods import stage_cost
from slm_baselines.common import answer_scores, environment, extract_answer, write_json, sha256_file
from slm_baselines.evaluate import ANSWER_SYSTEM, answer_user, read_results
from slm_baselines.modeling import generate, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memories', default='artifacts/experiment-b')
    parser.add_argument('--output', default='artifacts/reader-9b-new-memories')
    parser.add_argument('--config', default='configs/qwen35_9b.json')
    args = parser.parse_args()
    memories, output = Path(args.memories), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'writer.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = json.loads(Path(args.config).read_text())
    original = read_results(memories / 'predictions.jsonl')
    selected = json.loads((memories / 'selected-ids.json').read_text())
    if len(original) != len(selected) * 4:
        raise ValueError('B incomplete')
    signature = {'config': cfg, 'prompt': ANSWER_SYSTEM, 'source_sha256': sha256_file(memories / 'predictions.jsonl'),
                 'script_sha256': sha256_file(__file__), 'selected_ids': selected}
    manifest = output / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['signature'] != signature:
            raise ValueError('Identity changed')
    else:
        write_json(manifest, {'signature': signature, 'environment': environment()})
    target = output / 'predictions.jsonl'
    done = {(r['id'], r['condition']) for r in read_results(target)}
    # B1 uses the exact same 9B baseline-summary A1 results already measured.
    baseline = {r['id']: r for r in read_results(Path('artifacts/reader-9b-summary/predictions.jsonl')) if r['variant'] == 'A1'}
    model, tokenizer = load_model(cfg)
    generate(model, tokenizer, ANSWER_SYSTEM, answer_user('What is 1 + 1?', '1 + 1 = 2.'), 8, cfg['max_input_tokens'])
    with target.open('a', buffering=1) as stream:
        for i, source in enumerate(original):
            key = source['id'], source['condition']
            if key in done:
                continue
            if source['condition'] == 'B1':
                cached = baseline[source['id']]
                if cached['context_sha256'] != source['context_sha256']:
                    raise AssertionError('B1 memory mismatch')
                prediction = cached['prediction']
                cost = {key: cached[key] for key in ['input_tokens', 'output_tokens', 'generation_seconds', 'peak_allocated_gib', 'hit_output_limit']}
                cost['reused'] = True
            else:
                result = generate(model, tokenizer, ANSWER_SYSTEM, answer_user(source['question'], source['context']),
                                  cfg['max_answer_tokens'], cfg['max_input_tokens'])
                prediction, cost = extract_answer(result['text']), stage_cost(result)
            row = {key: source[key] for key in ['id', 'condition', 'question', 'answer', 'answer_aliases', 'hops', 'context_sha256']}
            row.update(prediction=prediction, reader_cost=cost,
                       **answer_scores(prediction, [source['answer']] + source['answer_aliases']))
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            done.add(key)
            if (i + 1) % 64 == 0:
                print('READER_ROWS', len(done), flush=True)
    print('COMPLETE', len(done), flush=True)


if __name__ == '__main__':
    main()
