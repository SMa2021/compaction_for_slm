"""Reader-instruction controls on a frozen saved-memory file, without recompaction."""

import argparse
import fcntl
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.reader_instructions import PROMPTS
from experiments.compaction_methods import stage_cost
from slm_baselines.common import answer_scores, environment, extract_answer, sha256_file, write_json
from slm_baselines.evaluate import answer_user, read_results
from slm_baselines.modeling import generate, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memories', default='artifacts/plain-bounded-summary')
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', default='configs/qwen35_4b.json')
    args = parser.parse_args()
    memories, output = Path(args.memories), Path(args.output)
    source_manifest = json.loads((memories / 'manifest.json').read_text())['signature']
    source = [json.loads(line) for line in (memories / 'predictions.jsonl').open()]
    selected = source_manifest['selected_ids']
    assert len(source) == len(selected) and {r['id'] for r in source} == set(selected)
    cfg = json.loads(Path(args.config).read_text())
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'writer.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    signature = {'config': cfg, 'selected_ids': selected, 'prompts': PROMPTS,
                 'native_thinking': False, 'source_sha256': sha256_file(memories / 'predictions.jsonl'),
                 'source_manifest_sha256': sha256_file(memories / 'manifest.json'),
                 'script_sha256': sha256_file(__file__)}
    manifest = output / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['signature'] != signature:
            raise ValueError('Saved-memory reader identity changed')
    else:
        write_json(manifest, {'signature': signature, 'environment': environment()})
    target = output / 'predictions.jsonl'
    rows = read_results(target)
    done = {(r['id'], r['variant']) for r in rows}
    allowed = {(qid, v) for qid in selected for v in PROMPTS}
    if len(done) != len(rows) or not done <= allowed:
        raise ValueError('Unexpected saved-memory reader rows')
    if done == allowed:
        print('COMPLETE', len(done), flush=True)
        return
    model, tokenizer = load_model(cfg)
    generate(model, tokenizer, PROMPTS['A1'], answer_user('What is 1 + 1?', '1 + 1 = 2.'), 8, cfg['max_input_tokens'])
    reuse_a1 = cfg == source_manifest['config'] and PROMPTS['A1'] == source_manifest['reader_prompt']
    with target.open('a', buffering=1) as stream:
        for i, memory in enumerate(source):
            for variant, prompt in PROMPTS.items():
                if (memory['id'], variant) in done:
                    continue
                reused = variant == 'A1' and reuse_a1
                if reused:
                    prediction, cost = memory['prediction'], dict(memory['reader_cost'], reused=True)
                else:
                    result = generate(model, tokenizer, prompt, answer_user(memory['question'], memory['context']),
                                      cfg['max_answer_tokens'], cfg['max_input_tokens'])
                    prediction, cost = extract_answer(result['text']), stage_cost(result)
                row = {key: memory[key] for key in ['id', 'question', 'answer', 'answer_aliases', 'hops', 'context_sha256']}
                row.update(variant=variant, contexts='plain-bounded-summary', prediction=prediction,
                           baseline_reused=reused, **cost,
                           **answer_scores(prediction, [memory['answer']] + memory['answer_aliases']))
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                done.add((memory['id'], variant))
            if (i + 1) % 16 == 0:
                print('READER_QUESTIONS', i + 1, flush=True)
    print('COMPLETE', len(done), flush=True)


if __name__ == '__main__':
    main()
