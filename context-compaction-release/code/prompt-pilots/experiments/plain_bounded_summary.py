"""Validate the exact six-probe bounded prompt on the matched 128-question pilot."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.probe_summary_limits import BOUNDED_SYSTEM, CASES
from experiments.compaction_methods import passage_input, single_pass, stage_cost
from slm_baselines.common import answer_scores, environment, extract_answer, sha256_file, write_json
from slm_baselines.evaluate import ANSWER_SYSTEM, answer_user, read_results, token_count
from slm_baselines.modeling import generate, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-repo', required=True)
    parser.add_argument('--output', default='artifacts/plain-bounded-summary')
    args = parser.parse_args()
    repo, output = Path(args.baseline_repo), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'writer.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = json.loads((repo / 'configs/qwen35_4b.json').read_text())
    selected = json.loads(Path('artifacts/experiment-b/selected-ids.json').read_text())
    dataset = repo / 'data/musique/musique_ans_v1.0_dev.jsonl'
    examples = {e['id']: e for e in map(json.loads, dataset.open())}
    signature = {'config': cfg, 'selected_ids': selected, 'compressor_prompt': BOUNDED_SYSTEM,
                 'reader_prompt': ANSWER_SYSTEM, 'native_thinking': False,
                 'dataset_sha256': sha256_file(dataset), 'script_sha256': sha256_file(__file__),
                 'original_probe_source_sha256': sha256_file('tools/probe_summary_limits.py'),
                 'helper_sha256': sha256_file('experiments/compaction_methods.py'),
                 'diagnostic_case_overlap': sorted(set(selected).intersection(q for _, q in CASES)),
                 'boundary': 'Exact earlier bounded prompt, query-blind; same model, reader, generation/retained ceilings and IDs as B. Added after A/B as an exploratory missing control.'}
    manifest = output / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['signature'] != signature:
            raise ValueError('Bounded baseline identity changed')
    else:
        write_json(manifest, {'signature': signature, 'environment': environment()})
    target = output / 'predictions.jsonl'
    rows = read_results(target)
    done = {r['id'] for r in rows}
    if len(done) != len(rows) or not done <= set(selected):
        raise ValueError('Duplicate or unexpected bounded-summary results')
    if len(done) == len(selected):
        print('COMPLETE', len(done), flush=True)
        return
    model, tokenizer = load_model(cfg)
    generate(model, tokenizer, ANSWER_SYSTEM, answer_user('What is 1 + 1?', '1 + 1 = 2.'), 8, cfg['max_input_tokens'])
    with target.open('a', buffering=1) as stream:
        for i, qid in enumerate(selected):
            if qid in done:
                continue
            example = examples[qid]
            notes, compact = single_pass(model, tokenizer, cfg, passage_input(example), BOUNDED_SYSTEM)
            answer = generate(model, tokenizer, ANSWER_SYSTEM, answer_user(example['question'], notes),
                              cfg['max_answer_tokens'], cfg['max_input_tokens'])
            prediction = extract_answer(answer['text'])
            stages, reader = [stage_cost(compact)], stage_cost(answer)
            row = {'id': qid, 'condition': 'plain_bounded', 'question': example['question'],
                   'answer': example['answer'], 'answer_aliases': example.get('answer_aliases', []),
                   'hops': len(example['question_decomposition']), 'prediction': prediction,
                   'context': notes, 'raw_memory': compact['text'],
                   'context_sha256': hashlib.sha256(notes.encode()).hexdigest(),
                   'context_tokens': token_count(tokenizer, notes),
                   'compactor_stages': stages, 'reader_cost': reader,
                   'total_model_tokens': sum(s['input_tokens'] + s['output_tokens'] for s in stages + [reader]),
                   'modeled_generation_seconds': sum(s['generation_seconds'] for s in stages + [reader]),
                   'incremental_model_tokens': sum(s['input_tokens'] + s['output_tokens'] for s in stages + [reader]),
                   **answer_scores(prediction, [example['answer']] + example.get('answer_aliases', []))}
            assert row['context_tokens'] <= cfg['context_budget']
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            done.add(qid)
            print('BOUNDED_QUESTIONS', i + 1, 'TOKENS', row['context_tokens'],
                  'CAPPED', compact['hit_output_limit'], flush=True)
    print('COMPLETE', len(done), flush=True)


if __name__ == '__main__':
    main()
