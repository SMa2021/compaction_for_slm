"""Experiment A: identical saved memories, short answers, instruction-only changes."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slm_baselines.common import answer_scores, environment, extract_answer, fingerprint, write_json
from slm_baselines.evaluate import ANSWER_SYSTEM, answer_user
from slm_baselines.modeling import generate, load_model

PROMPTS = {
    'A1': ANSWER_SYSTEM,
    'A2': ANSWER_SYSTEM + (
        ' Before answering, identify the relevant entities and facts in the context, '
        'then connect the dependencies needed to reach the requested answer. '
        'Check each link rather than stopping at an intermediate entity. '
        'Perform these checks silently; output only the short final answer.'
    ),
    'A3': ANSWER_SYSTEM + (
        ' Before answering, check your candidate against the supplied facts. '
        'Distinguish directly stated facts, conclusions supported by linked facts, '
        'and unsupported guesses. Check entity identity, relation direction, dates, '
        'and conflicting assumptions. Resolve conflicts using the context rather '
        'than outside knowledge. Return UNKNOWN only if the context cannot support '
        'an answer. Perform these checks silently; output only the short final answer.'
    ),
}


def text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-repo', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--variants', nargs='+', default=['A1', 'A2', 'A3'], choices=list(PROMPTS))
    parser.add_argument('--model-config')
    parser.add_argument('--selection', help='Optional JSON list of question IDs')
    parser.add_argument('--contexts', choices=['summary', 'full', 'oracle-support'], default='summary')
    parser.add_argument('--reproduce', type=int, default=24)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    repo, output = Path(args.baseline_repo), Path(args.output)
    source = repo / 'artifacts/qwen35-4b-dev-all-fla/predictions.jsonl'
    cfg = json.loads(Path(args.model_config or repo / 'configs/qwen35_4b.json').read_text())
    baseline_cfg = json.loads((repo / 'configs/qwen35_4b.json').read_text())
    originals = {e['id']: e for e in map(json.loads, (repo / 'data/musique/musique_ans_v1.0_dev.jsonl').open())}
    baseline = {e['id']: e for e in map(json.loads, source.open()) if e['method'] == 'summary'}
    if args.selection:
        selected = json.loads(Path(args.selection).read_text())
    else:
        selected = sorted(baseline, key=lambda qid: fingerprint([42, qid]))
    if args.limit:
        selected = selected[:args.limit]
    output.mkdir(parents=True, exist_ok=True)
    signature = {
        'model_config': cfg, 'prompts': PROMPTS, 'selected_ids': selected,
        'contexts': args.contexts, 'variants': args.variants,
        'baseline_prediction_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'script_sha256': text_hash(Path(__file__).read_text()),
        'environment': environment(),
        'native_thinking': False, 'answer_max_new_tokens': cfg['max_answer_tokens'],
        'note': 'A2/A3 request silent evidence checks, with no exposed reasoning trace',
    }
    if args.dry_run:
        print(json.dumps({'n': len(selected), 'signature': signature}, indent=2))
        return
    manifest = output / 'manifest.json'
    if manifest.exists():
        prior = json.loads(manifest.read_text())
        for key in ['model_config', 'prompts', 'selected_ids', 'contexts', 'variants',
                    'baseline_prediction_sha256', 'script_sha256']:
            if prior[key] != signature[key]:
                raise ValueError(f'Run identity changed: {key}')
    else:
        write_json(manifest, signature)
    lock = (output / 'writer.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    target = output / 'predictions.jsonl'
    rows = [json.loads(line) for line in target.open()] if target.exists() else []
    done = {(r['id'], r['variant']) for r in rows}
    model, tokenizer = load_model(cfg)
    generate(model, tokenizer, ANSWER_SYSTEM, answer_user('What is 1 + 1?', '1 + 1 = 2.'), 8, cfg['max_input_tokens'])
    same_model = cfg['model'] == baseline_cfg['model'] and cfg['revision'] == baseline_cfg['revision']
    # Reproduction anchors validate the unchanged A1 reader against saved predictions.
    if same_model and args.contexts == 'summary' and not (output / 'reproduction.json').exists():
        checks = []
        for qid in selected[:args.reproduce]:
            e = originals[qid]
            r = generate(model, tokenizer, ANSWER_SYSTEM,
                         answer_user(e['question'], baseline[qid]['context']),
                         cfg['max_answer_tokens'], cfg['max_input_tokens'])
            answer = extract_answer(r['text'])
            checks.append({'id': qid, 'saved': baseline[qid]['prediction'],
                           'new': answer, 'exactly_matches': answer == baseline[qid]['prediction']})
        write_json(output / 'reproduction.json', checks)
        if not all(c['exactly_matches'] for c in checks):
            raise ValueError('A1 reproduction differs; investigate before comparative inference')
    with target.open('a', buffering=1) as stream:
        for index, qid in enumerate(selected):
            example, original = originals[qid], baseline[qid]
            if args.contexts == 'summary':
                context = original['context']
            else:
                from slm_baselines.common import public_input, render_context
                paragraphs = public_input(example)['paragraphs']
                if args.contexts == 'oracle-support':
                    support = {p['idx'] for p in example['paragraphs'] if p['is_supporting']}
                    paragraphs = [p for p in paragraphs if p['idx'] in support]
                context = render_context(paragraphs)
            for variant in args.variants:
                if (qid, variant) in done:
                    continue
                reused = variant == 'A1' and same_model and args.contexts == 'summary'
                if reused:
                    answer = original['prediction']
                    cost = {'input_tokens': original['solver_input_tokens'],
                            'output_tokens': original['solver_output_tokens'],
                            'generation_seconds': original['solver_generation_seconds'],
                            'peak_allocated_gib': None,
                            'peak_memory_note': 'Saved baseline peak includes compaction; not a reader-only measurement',
                            'hit_output_limit': original['answer_hit_output_limit']}
                else:
                    cost = generate(model, tokenizer, PROMPTS[variant], answer_user(example['question'], context),
                                    cfg['max_answer_tokens'], cfg['max_input_tokens'])
                    answer = extract_answer(cost['text'])
                row = {'id': qid, 'variant': variant, 'contexts': args.contexts,
                       'context_sha256': text_hash(context), 'question': example['question'],
                       'prediction': answer, 'answer': example['answer'],
                       'answer_aliases': example.get('answer_aliases', []),
                       'hops': len(example['question_decomposition']),
                       'baseline_reused': reused, **cost,
                       **answer_scores(answer, [example['answer']] + example.get('answer_aliases', []))}
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                done.add((qid, variant))
            if (index + 1) % 25 == 0 or index + 1 == len(selected):
                print(json.dumps({'completed_questions': index + 1, 'total': len(selected),
                                  'rows': len(done)}), flush=True)
    print('COMPLETE', len(done), flush=True)


if __name__ == '__main__':
    main()
