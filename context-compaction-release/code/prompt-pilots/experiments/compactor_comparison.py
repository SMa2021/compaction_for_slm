"""Experiment B: fixed reader, query-blind compaction, stage-by-stage accounting."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.compaction_methods import (
    STRUCTURED_PROMPT, AUDIT_PROMPT, REPAIR_PROMPT, passage_input, single_pass,
    verify_repair, stage_cost, baseline_compactor_cost,
)
from slm_baselines.common import answer_scores, environment, extract_answer, fingerprint, write_json, sha256_file
from slm_baselines.evaluate import ANSWER_SYSTEM, SUMMARY_SYSTEM, answer_user, read_results, token_count
from slm_baselines.modeling import generate, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-repo', required=True)
    parser.add_argument('--output', default='artifacts/experiment-b')
    parser.add_argument('--optimized-prompt', default='artifacts/b4-prompt-search/selected-prompt.json')
    parser.add_argument('--limit', type=int, default=128)
    args = parser.parse_args()
    repo, output = Path(args.baseline_repo), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'writer.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = json.loads((repo / 'configs/qwen35_4b.json').read_text())
    dataset = repo / 'data/musique/musique_ans_v1.0_dev.jsonl'
    source = repo / 'artifacts/qwen35-4b-dev-all-fla/predictions.jsonl'
    originals = {e['id']: e for e in map(json.loads, dataset.open())}
    baseline = {r['id']: r for r in map(json.loads, source.open()) if r['method'] == 'summary'}
    selected = sorted(baseline, key=lambda qid: fingerprint([42, qid]))[:args.limit]
    optimized = json.loads(Path(args.optimized_prompt).read_text())
    prompts = {'B1': SUMMARY_SYSTEM, 'B2': STRUCTURED_PROMPT, 'B3_audit': AUDIT_PROMPT,
               'B3_repair': REPAIR_PROMPT, 'B4': optimized['prompt'], 'reader': ANSWER_SYSTEM}
    signature = {'selected_ids': selected, 'config': cfg, 'prompts': prompts,
                 'baseline_sha256': sha256_file(source), 'dataset_sha256': sha256_file(dataset),
                 'optimized_prompt_sha256': sha256_file(args.optimized_prompt),
                 'source_hashes': {p.name: sha256_file(p) for p in
                                   [Path(__file__), Path(__file__).with_name('compaction_methods.py')]},
                 'native_thinking': False,
                 'boundary': 'Only public original passages, draft, audit enter compaction. No questions or labels.',
                 'accounting': 'Hypothetical per-method cost includes cached initial compaction/reader; actual incremental cost excludes reused stages.'}
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())['signature'] != signature:
            raise ValueError('Run identity changed')
    else:
        write_json(manifest_path, {'signature': signature, 'environment': environment()})
    write_json(output / 'selected-ids.json', selected)
    target = output / 'predictions.jsonl'
    rows = read_results(target)
    done = {(r['id'], r['condition']) for r in rows}
    allowed = {(qid, condition) for qid in selected for condition in ['B1', 'B2', 'B3', 'B4']}
    if len(done) != len(rows) or not done <= allowed:
        raise ValueError('Unexpected or duplicate results')
    if done == allowed:
        print('ALREADY_COMPLETE', flush=True)
        return
    model, tokenizer = load_model(cfg)
    generate(model, tokenizer, ANSWER_SYSTEM, answer_user('What is 1 + 1?', '1 + 1 = 2.'), 8, cfg['max_input_tokens'])
    with target.open('a', buffering=1) as stream:
        for index, qid in enumerate(selected):
            example, original = originals[qid], baseline[qid]
            raw = passage_input(example)
            for condition in ['B1', 'B2', 'B3', 'B4']:
                if (qid, condition) in done:
                    continue
                started = time.perf_counter()
                details, stages = {}, []
                if condition == 'B1':
                    notes = original['context']
                    stages.append(baseline_compactor_cost(original))
                elif condition in ['B2', 'B4']:
                    notes, compact = single_pass(model, tokenizer, cfg, raw, prompts[condition])
                    details['raw_memory'] = compact['text']
                    stages.append(stage_cost(compact))
                else:
                    notes, audit, repair = verify_repair(model, tokenizer, cfg, raw, original['context'])
                    details.update({'draft_sha256': hashlib.sha256(original['context'].encode()).hexdigest(),
                                    'audit': audit['text'], 'raw_memory': repair['text']})
                    stages.extend([baseline_compactor_cost(original), stage_cost(audit), stage_cost(repair)])
                if condition == 'B1':
                    prediction = original['prediction']
                    reader = {'input_tokens': original['solver_input_tokens'],
                              'output_tokens': original['solver_output_tokens'],
                              'generation_seconds': original['solver_generation_seconds'],
                              'hit_output_limit': original['answer_hit_output_limit'],
                              'peak_allocated_gib': None, 'reused': True}
                else:
                    result = generate(model, tokenizer, ANSWER_SYSTEM, answer_user(example['question'], notes),
                                      cfg['max_answer_tokens'], cfg['max_input_tokens'])
                    prediction, reader = extract_answer(result['text']), stage_cost(result)
                all_stages = stages + [reader]
                row = {'id': qid, 'condition': condition, 'question': example['question'],
                       'answer': example['answer'], 'answer_aliases': example.get('answer_aliases', []),
                       'hops': len(example['question_decomposition']), 'prediction': prediction,
                       'context': notes, 'context_sha256': hashlib.sha256(notes.encode()).hexdigest(),
                       'raw_context_sha256': hashlib.sha256(raw.encode()).hexdigest(),
                       'context_tokens': token_count(tokenizer, notes),
                       'compactor_stages': stages, 'reader_cost': reader,
                       'total_model_tokens': sum(s['input_tokens'] + s['output_tokens'] for s in all_stages),
                       'modeled_generation_seconds': sum(s['generation_seconds'] for s in all_stages),
                       'incremental_model_tokens': sum(s['input_tokens'] + s['output_tokens'] for s in all_stages if not s['reused']),
                       'incremental_wall_seconds': time.perf_counter() - started,
                       **details, **answer_scores(prediction, [example['answer']] + example.get('answer_aliases', []))}
                if row['context_tokens'] > cfg['context_budget']:
                    raise AssertionError('Retained budget exceeded')
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                done.add((qid, condition))
                print(json.dumps({'question': index + 1, 'total': len(selected), 'condition': condition,
                                  'seconds': row['incremental_wall_seconds'], 'tokens': row['context_tokens']}), flush=True)
    print('COMPLETE', len(done), flush=True)


if __name__ == '__main__':
    main()
