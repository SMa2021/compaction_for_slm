"""Separate 32-question 2x2 native-thinking pilot, using structured B2 memory."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.compaction_methods import STRUCTURED_PROMPT, passage_input, stage_cost
from slm_baselines.common import answer_scores, environment, extract_answer, write_json, sha256_file
from slm_baselines.evaluate import ANSWER_SYSTEM, answer_user, read_results, cap_context, token_count
from slm_baselines.modeling import generate, load_model


def parse_thinking_output(tokenizer, generated):
    closing_ids = tokenizer.encode('</think>', add_special_tokens=False)
    closing_index = next((i + len(closing_ids) for i in range(len(generated))
                          if generated[i:i + len(closing_ids)] == closing_ids), None)
    final = extract_answer(tokenizer.decode(generated[closing_index:], skip_special_tokens=True)) if closing_index is not None else ''
    return final, closing_index


def generate_thinking(model, tokenizer, system, user, max_tokens, max_input_tokens):
    import torch

    ids = tokenizer.apply_chat_template(
        [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
        tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=True)
    if len(ids) > max_input_tokens:
        raise ValueError('Native-thinking input exceeds explicit guard')
    inputs = torch.tensor([ids], dtype=torch.long, device='cuda:0')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                max_new_tokens=max_tokens, do_sample=False, num_beams=1,
                                use_cache=True, pad_token_id=tokenizer.pad_token_id, logits_to_keep=1)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    generated = output[0, len(ids):].tolist()
    raw = tokenizer.decode(generated, skip_special_tokens=False)
    # The prompt already opens <think>; missing closing tag means no final answer.
    # Never score the generated deliberation as the final answer/memory.
    final, closing_index = parse_thinking_output(tokenizer, generated)
    eos_ids = model.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else (eos_ids or [])
    return {'text': final, 'raw_output': raw, 'input_tokens': len(ids),
            'output_tokens': len(generated), 'thinking_closed': closing_index is not None,
            'thinking_tokens_including_close': closing_index,
            'generation_seconds': seconds,
            'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
            'hit_output_limit': len(generated) == max_tokens and generated[-1] not in eos_ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-repo', required=True)
    parser.add_argument('--memories', default='artifacts/experiment-b')
    parser.add_argument('--output', default='artifacts/native-thinking-pilot')
    args = parser.parse_args()
    repo, memories, output = Path(args.baseline_repo), Path(args.memories), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'writer.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = json.loads((repo / 'configs/qwen35_4b.json').read_text())
    selected = json.loads((memories / 'selected-ids.json').read_text())[:32]
    examples = {e['id']: e for e in map(json.loads, (repo / 'data/musique/musique_ans_v1.0_dev.jsonl').open())}
    baseline = {r['id']: r for r in read_results(memories / 'predictions.jsonl') if r['condition'] == 'B2'}
    signature = {'selected_ids': selected, 'config': cfg, 'compressor_prompt': STRUCTURED_PROMPT,
                 'reader_prompt': ANSWER_SYSTEM, 'compressor_thinking_max_tokens': 4096,
                 'reader_thinking_max_tokens': 2048, 'retained_memory_budget': 1024,
                 'decoding': 'Greedy in every cell; native template flag varies. Thinking includes larger generation ceilings. This is not equal-compute or official-sampling evaluation.',
                 'script_sha256': sha256_file(__file__),
                 'baseline_memory_sha256': sha256_file(memories / 'predictions.jsonl')}
    manifest = output / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['signature'] != signature:
            raise ValueError('Native pilot identity changed')
    else:
        write_json(manifest, {'signature': signature, 'environment': environment()})
    target = output / 'predictions.jsonl'
    done_rows = read_results(target)
    done = {(r['id'], r['condition']) for r in done_rows}
    model, tokenizer = load_model(cfg)
    generate(model, tokenizer, ANSWER_SYSTEM, answer_user('What is 1 + 1?', '1 + 1 = 2.'), 8, cfg['max_input_tokens'])
    with target.open('a', buffering=1) as stream:
        for index, qid in enumerate(selected):
            example = examples[qid]
            # Persist native compressor results independently so both reader modes share bytes.
            cache_path = output / 'thinking-memories' / (hashlib.sha256(qid.encode()).hexdigest() + '.json')
            if cache_path.exists():
                thinking_memory = json.loads(cache_path.read_text())
            else:
                result = generate_thinking(model, tokenizer, STRUCTURED_PROMPT,
                                           'Passages:\n' + passage_input(example), 4096, cfg['max_input_tokens'])
                thinking_memory = {'context': cap_context(tokenizer, result['text'], 1024), 'generation': result}
                write_json(cache_path, thinking_memory)
            for compact_think, reader_think in [(False, False), (False, True), (True, False), (True, True)]:
                condition = f'C{int(compact_think)}R{int(reader_think)}'
                if (qid, condition) in done:
                    continue
                context = thinking_memory['context'] if compact_think else baseline[qid]['context']
                if not compact_think and not reader_think:
                    prediction, cost = baseline[qid]['prediction'], dict(baseline[qid]['reader_cost'], reused=True)
                else:
                    result = (generate_thinking(model, tokenizer, ANSWER_SYSTEM,
                                               answer_user(example['question'], context), 2048, cfg['max_input_tokens'])
                              if reader_think else generate(model, tokenizer, ANSWER_SYSTEM,
                                                           answer_user(example['question'], context), 64, cfg['max_input_tokens']))
                    prediction, cost = result['text'], stage_cost(result)
                    if reader_think:
                        cost.update(thinking_closed=result['thinking_closed'],
                                    thinking_tokens_including_close=result['thinking_tokens_including_close'])
                compactor = stage_cost(thinking_memory['generation']) if compact_think else dict(baseline[qid]['compactor_stages'][0], reused=True)
                if compact_think:
                    compactor.update(thinking_closed=thinking_memory['generation']['thinking_closed'],
                                     thinking_tokens_including_close=thinking_memory['generation']['thinking_tokens_including_close'])
                row = {'id': qid, 'condition': condition, 'question': example['question'],
                       'answer': example['answer'], 'prediction': extract_answer(prediction),
                       'context': context, 'context_tokens': token_count(tokenizer, context),
                       'context_sha256': hashlib.sha256(context.encode()).hexdigest(),
                       'compactor_cost': compactor, 'reader_cost': cost,
                       'total_model_tokens': sum(s['input_tokens'] + s['output_tokens'] for s in [compactor, cost]),
                       **answer_scores(extract_answer(prediction), [example['answer']] + example.get('answer_aliases', []))}
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                done.add((qid, condition))
            print('NATIVE_QUESTIONS', index + 1, 'ROWS', len(done), flush=True)
    print('COMPLETE', len(done), flush=True)


if __name__ == '__main__':
    main()
