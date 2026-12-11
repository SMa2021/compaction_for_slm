"""Train-only, two-round failure-analysis prompt search; freeze before dev runs."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.compaction_methods import STRUCTURED_PROMPT, passage_input, single_pass, stage_cost
from slm_baselines.common import answer_scores, environment, extract_answer, fingerprint, write_json
from slm_baselines.evaluate import ANSWER_SYSTEM, SUMMARY_SYSTEM, answer_user
from slm_baselines.evaluate import read_results
from slm_baselines.modeling import generate, load_model

OPTIMIZER_PROMPT = (
    'Design a general system instruction for a query-blind document-memory compressor. '
    'The following are TRAINING-ONLY failures, not deployment inputs. '
    'Use them to improve preservation of entities, relation chains, exact roles and '
    'qualifiers under a fixed memory budget. Write reusable instructions, not answers '
    'to these examples. Do not include any example-specific entity names or questions. '
    'The deployed compressor will see only passages and no questions, answers or labels. '
    'Require at most 350 words, a target of 750 tokens and hard retained limit of 1024 tokens, source indices, '
    'coverage of all passage topics before elaboration, and source-grounded relations. '
    'Return only the improved compressor system prompt, at most 250 words.'
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-repo', required=True)
    parser.add_argument('--output', default='artifacts/b4-prompt-search')
    args = parser.parse_args()
    repo, output = Path(args.baseline_repo), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'writer.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = json.loads((repo / 'configs/qwen35_4b.json').read_text())
    train_path = repo / 'data/musique/musique_ans_v1.0_train.jsonl'
    all_train = [json.loads(line) for line in train_path.open()]
    ordered = sorted(all_train, key=lambda e: fingerprint([20261110, e['id']]))
    optimization, selection = ordered[:16], ordered[16:32]
    dev_ids = {json.loads(line)['id'] for line in (repo / 'data/musique/musique_ans_v1.0_dev.jsonl').open()}
    assert not dev_ids.intersection(e['id'] for e in optimization + selection)
    manifest = {'optimization_ids': [e['id'] for e in optimization],
                'selection_ids': [e['id'] for e in selection],
                'dataset_sha256': hashlib.sha256(train_path.read_bytes()).hexdigest(),
                'config': cfg, 'environment': environment(),
                'optimizer_prompt': OPTIMIZER_PROMPT, 'rounds': 2,
                'selection_rule': 'Among two failure-optimized candidates: highest mean F1, then EM, then lower generated tokens. Structured base evaluated as a control only.',
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'helper_sha256': hashlib.sha256(Path(__file__).with_name('compaction_methods.py').read_bytes()).hexdigest(),
                'calibration': 'A preceding train-only token-target attempt was archived; only its unchanged original-prompt evaluations and full-context controls are reused.',
                'boundary': 'Only training data used; deployed compressor never sees questions or labels'}
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text())
        for key in ['optimization_ids', 'selection_ids', 'dataset_sha256', 'config',
                    'optimizer_prompt', 'script_sha256', 'helper_sha256', 'selection_rule']:
            if manifest[key] != prior[key]:
                raise ValueError('Prompt-search identity changed: ' + key)
    else:
        write_json(manifest_path, manifest)
    if (output / 'selected-prompt.json').exists():
        print('ALREADY_COMPLETE', flush=True)
        return
    model, tokenizer = load_model(cfg)
    generate(model, tokenizer, ANSWER_SYSTEM, answer_user('What is 1 + 1?', '1 + 1 = 2.'), 8, cfg['max_input_tokens'])
    cache_path = output / 'training-evaluations.jsonl'
    evaluations = read_results(cache_path)
    cache = {(r['id'], r['prompt_sha256']): r for r in evaluations}

    def evaluate(example, prompt, name):
        prompt_hash = fingerprint(prompt)
        key = (example['id'], prompt_hash)
        if key in cache:
            return cache[key]
        raw = passage_input(example)
        notes, compact = single_pass(model, tokenizer, cfg, raw, prompt)
        answer = generate(model, tokenizer, ANSWER_SYSTEM, answer_user(example['question'], notes),
                          cfg['max_answer_tokens'], cfg['max_input_tokens'])
        prediction = extract_answer(answer['text'])
        result = {'id': example['id'], 'name': name, 'prompt_sha256': prompt_hash,
                  'notes': notes, 'prediction': prediction,
                  'compactor_cost': stage_cost(compact), 'reader_cost': stage_cost(answer),
                  **answer_scores(prediction, [example['answer']] + example.get('answer_aliases', []))}
        with cache_path.open('a') as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
        cache[key] = result
        print('TRAIN_RESULT', example['id'], name, result['answer_f1'], flush=True)
        return result

    # Full-context ability is a train-only failure-selection control.
    full_path = output / 'full-context-controls.json'
    full = json.loads(full_path.read_text()) if full_path.exists() else {}
    for example in optimization:
        if example['id'] not in full:
            result = generate(model, tokenizer, ANSWER_SYSTEM,
                              answer_user(example['question'], passage_input(example)),
                              cfg['max_answer_tokens'], cfg['max_input_tokens'])
            prediction = extract_answer(result['text'])
            full[example['id']] = {**answer_scores(prediction, [example['answer']] + example.get('answer_aliases', [])),
                                   'prediction': prediction, 'cost': stage_cost(result)}
            write_json(full_path, full)
    current_prompt = SUMMARY_SYSTEM
    current_results = [evaluate(example, current_prompt, 'original') for example in optimization]
    candidates = [('structured_base', STRUCTURED_PROMPT)]
    for round_number in (1, 2):
        candidate_path = output / f'candidate-{round_number}.json'
        if candidate_path.exists():
            current_prompt = json.loads(candidate_path.read_text())['prompt']
        else:
            pairs = list(zip(optimization, current_results))
            hard = [pair for pair in pairs if full[pair[0]['id']]['answer_em'] == 1 and pair[1]['answer_em'] == 0]
            if not hard:
                hard = sorted(pairs, key=lambda pair: pair[1]['answer_f1'])
            examples_for_optimizer = []
            for example, result in hard[:4]:
                examples_for_optimizer.append({
                    'training_question': example['question'],
                    'annotated_evidence_for_training_only': [
                        {'idx': p['idx'], 'title': p['title'], 'text': p['paragraph_text']}
                        for p in example['paragraphs'] if p['is_supporting']],
                    'current_memory': result['notes'],
                    'compressed_reader_prediction': result['prediction'],
                    'compressed_answer_f1': result['answer_f1'],
                    'summary_hit_output_limit': result['compactor_cost']['hit_output_limit'],
                    'summary_word_count': len(result['notes'].split()),
                    'full_context_reader_succeeded': bool(full[example['id']]['answer_em']),
                })
            user = 'CURRENT GENERAL PROMPT:\n' + current_prompt + '\n\nTRAINING FAILURE EXAMPLES:\n' + json.dumps(examples_for_optimizer, ensure_ascii=False)
            proposed = generate(model, tokenizer, OPTIMIZER_PROMPT, user, 768, cfg['max_input_tokens'])
            proposal = extract_answer(proposed['text'])
            if not proposal.strip():
                raise RuntimeError('Optimizer produced empty instructions')
            current_prompt = ('Write at most 350 words of memory, aiming for at most 750 tokens; '
                              'the complete memory must fit within 1024 tokens. '
                              'Attach source passage indices to retained facts.\n\n' + proposal)
            write_json(candidate_path, {'prompt': current_prompt, 'optimizer_input': user,
                                        'cost': stage_cost(proposed), 'round': round_number})
        candidates.append((f'failure_optimized_{round_number}', current_prompt))
        if round_number == 1:
            current_results = [evaluate(example, current_prompt, f'round_{round_number}') for example in optimization]
    candidate_scores = []
    for name, prompt in candidates:
        results = [evaluate(example, prompt, name) for example in selection]
        candidate_scores.append({'name': name, 'prompt': prompt, 'n': len(results),
                                 'answer_f1': sum(r['answer_f1'] for r in results) / len(results),
                                 'answer_em': sum(r['answer_em'] for r in results) / len(results),
                                 'mean_generated_tokens': sum(r['compactor_cost']['output_tokens'] for r in results) / len(results),
                                 'output_limit_rate': sum(r['compactor_cost']['hit_output_limit'] for r in results) / len(results)})
        write_json(output / 'candidate-scores.json', candidate_scores)
    selected = max([r for r in candidate_scores if r['name'].startswith('failure_optimized')],
                   key=lambda r: (r['answer_f1'], r['answer_em'], -r['mean_generated_tokens']))
    write_json(output / 'selected-prompt.json', selected)
    print('COMPLETE', json.dumps(selected), flush=True)


if __name__ == '__main__':
    main()
