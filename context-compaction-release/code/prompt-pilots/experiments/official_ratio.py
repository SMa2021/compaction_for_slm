"""Frozen 100-case official Qwen prompt and source-relative memory-budget pilot."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.compaction_methods import passage_input, stage_cost
from slm_baselines.common import answer_scores, environment, extract_answer, sha256_file, write_json
from slm_baselines.evaluate import ANSWER_SYSTEM, answer_user, cap_context, read_results, token_count
from slm_baselines.modeling import chat_ids, generate, load_model

REFERENCE = Path('artifacts/qwen-code-official-reference-20261110')
RATIO_SUFFIX = (
    '\n\nLength target for the final memory: The supplied passage text contains '
    '{source_tokens} Qwen tokenizer tokens. Aim for a complete final <state_snapshot> '
    'of at most {target_tokens} Qwen tokenizer tokens, or {ratio_percent:g}% of the '
    'supplied passage tokens. This target includes the XML markup and excludes '
    'the drafting <analysis> block. Keep the required XML structure.'
)


def official_prompt(reference=REFERENCE):
    manifest = json.loads((reference / 'source-manifest.json').read_text())
    path = reference / 'prompts.ts'
    assert sha256_file(path) == manifest['files']['prompts.ts']['sha256']
    source = path.read_text()
    marker = 'export function getCompressionPrompt(): string {'
    start = source.index(marker)
    opening = source.index('return `', start) + len('return `')
    closing = source.index('`.trim();', opening)
    prompt = source[opening:closing].strip()
    assert '${' not in prompt and '350' not in prompt
    return prompt, manifest


def ratio_target(source_tokens, ratio):
    if not 0 < ratio < 1 or source_tokens < 1:
        raise ValueError('Require positive source length and a retained/source ratio between zero and one')
    return max(1, math.floor(source_tokens * ratio))


def ratio_prompt(prompt, source_tokens, ratio):
    target = ratio_target(source_tokens, ratio)
    return prompt + RATIO_SUFFIX.format(source_tokens=source_tokens, target_tokens=target,
                                       ratio_percent=ratio * 100)


def parse_memory(raw, hit_output_limit):
    # Port the pinned Qwen Code stripAnalysisBlock behavior, including incomplete drafts.
    stripped = re.sub(r'<analysis>[\s\S]*?</analysis>\s*', '', raw)
    stripped = re.sub(r'<analysis>[\s\S]*$', '', stripped).strip()
    opening, closing = '<state_snapshot>', '</state_snapshot>'
    start = stripped.find(opening)
    end = stripped.find(closing, start + len(opening)) if start >= 0 else -1
    closed = start >= 0 and end > start + len(opening) and bool(stripped[start + len(opening):end].strip())
    well_formed = False
    if closed:
        try:
            ET.fromstring(stripped[start:end + len(closing)])
            well_formed = True
        except ET.ParseError:
            pass
    # Do not hand unfinished drafting or externally stopped fragments to the reader.
    accepted = closed and not hit_output_limit
    return {'candidate_memory': stripped, 'memory': stripped if accepted else '',
            'has_closed_snapshot': closed, 'xml_well_formed': well_formed,
            'accepted_memory': accepted, 'missing_final_memory': not accepted}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-repo', required=True)
    parser.add_argument('--output', default='artifacts/official-ratio-dev100-20261110')
    parser.add_argument('--ratio', type=float, default=0.4)
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.limit != 100 or args.ratio != 0.4:
        raise ValueError('This frozen pilot is exactly 100 examples and a 0.4 retained/source target')
    repo, output = Path(args.baseline_repo), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'writer.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    (output / 'writer.pid').write_text(str(os.getpid()) + '\n')
    config = json.loads((repo / 'configs/qwen35_4b.json').read_text())
    config.update(max_input_tokens=32768, max_summary_tokens=20000, context_budget=None)
    prompt, reference = official_prompt()
    selected = json.loads(Path('artifacts/experiment-b/selected-ids.json').read_text())[:args.limit]
    assert len(selected) == 100 and len(set(selected)) == 100
    dataset = repo / 'data/musique/musique_ans_v1.0_dev.jsonl'
    examples = {e['id']: e for e in map(json.loads, dataset.open())}
    if args.preflight:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'])
        measurements = []
        for qid in selected:
            raw = passage_input(examples[qid])
            nsource = token_count(tokenizer, raw)
            prompts = [prompt, ratio_prompt(prompt, nsource, args.ratio)]
            counts = []
            for system in prompts:
                ids = chat_ids(tokenizer, system, 'Passages:\n' + raw)
                assert ids and all(isinstance(i, int) for i in ids)
                assert len(ids) <= config['max_input_tokens']
                counts.append(len(ids))
            measurements.append({'id': qid, 'source_tokens': nsource,
                                 'target_tokens': ratio_target(nsource, args.ratio), 'prompt_tokens': counts})
        write_json(output / 'preflight.json', {'script_sha256': sha256_file(__file__),
                   'official_prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                   'measurements': measurements})
        print('PREFLIGHT_PASSED', len(measurements), 'SOURCE_MIN_MAX',
              min(m['source_tokens'] for m in measurements), max(m['source_tokens'] for m in measurements),
              'TARGET_MIN_MAX', min(m['target_tokens'] for m in measurements),
              max(m['target_tokens'] for m in measurements), flush=True)
        return
    signature = {
        'config': config, 'selected_ids': selected, 'retained_source_ratio_target': args.ratio,
        'official_prompt': prompt, 'ratio_suffix_template': RATIO_SUFFIX, 'reader_prompt': ANSWER_SYSTEM,
        'official_source_manifest': reference, 'official_prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
        'postprocessing_source_sha256': sha256_file(REFERENCE / 'postCompactAttachments.ts'),
        'dataset_sha256': sha256_file(dataset), 'script_sha256': sha256_file(__file__),
        'source_hashes': {name: sha256_file(name) for name in
                          ['slm_baselines/modeling.py', 'slm_baselines/evaluate.py', 'slm_baselines/common.py',
                           'experiments/compaction_methods.py']},
        'boundaries': 'Only paragraph indices, titles and text enter either compressor. Same Passages user message. '
                      'Official system prompt is unchanged; ratio prompt appends only a numeric length target. '
                      'Greedy, native thinking off; explicit analysis requested by the official prompt is counted then stripped. '
                      'No coding resume trailer or attachments; this runs the official prompt, not the full Qwen Code app.',
        'memory_policy': 'No 1024-token clipping. Official and ratio-soft read complete analysis-stripped outputs. '
                         'Capped, empty or unclosed snapshots produce empty memory, remain in every denominator. '
                         'Ratio-hard prefix-clips the same accepted ratio generation to floor(0.4 * source_tokens). '
                         'Source tokens count rendered passages only; targets include final XML markup. '
                         'XML well-formedness is diagnostic; the pinned app checks a nonempty closed snapshot.',
    }
    manifest = output / 'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())['signature'] == signature, 'Run identity changed'
    else:
        write_json(manifest, {'signature': signature, 'environment': environment()})
        write_json(output / 'selected-ids.json', selected)
    target = output / 'predictions.jsonl'
    rows = read_results(target)
    done = {(r['id'], r['condition']) for r in rows}
    allowed = {(qid, name) for qid in selected for name in ['official', 'ratio40_soft', 'ratio40_hard']}
    assert len(done) == len(rows) and done <= allowed
    if done == allowed:
        print('COMPLETE', len(rows), flush=True)
        return
    model, tokenizer = load_model(config)
    generate(model, tokenizer, ANSWER_SYSTEM, answer_user('What is 1 + 1?', '1 + 1 = 2.'), 8, config['max_input_tokens'])
    caches = output / 'generations'
    caches.mkdir(exist_ok=True)
    with target.open('a', buffering=1) as stream:
        for number, qid in enumerate(selected, 1):
            example = examples[qid]
            raw = passage_input(example)
            source_tokens = token_count(tokenizer, raw)
            budget = ratio_target(source_tokens, args.ratio)
            answered = {r['context_sha256']: r for r in rows if r['id'] == qid}
            for stage, names in [('official', ['official']), ('ratio40', ['ratio40_soft', 'ratio40_hard'])]:
                if all((qid, name) in done for name in names):
                    continue
                system = prompt if stage == 'official' else ratio_prompt(prompt, source_tokens, args.ratio)
                cache_path = caches / (hashlib.sha256(qid.encode()).hexdigest() + '-' + stage + '.json')
                if cache_path.exists():
                    cache = json.loads(cache_path.read_text())
                    assert cache['source_sha256'] == hashlib.sha256(raw.encode()).hexdigest()
                    assert cache['system_prompt_sha256'] == hashlib.sha256(system.encode()).hexdigest()
                else:
                    generation = generate(model, tokenizer, system, 'Passages:\n' + raw,
                                          config['max_summary_tokens'], config['max_input_tokens'])
                    cache = {'id': qid, 'stage': stage, 'source_tokens': source_tokens, 'target_tokens': budget,
                             'source_sha256': hashlib.sha256(raw.encode()).hexdigest(),
                             'system_prompt_sha256': hashlib.sha256(system.encode()).hexdigest(),
                             'generation': generation, **parse_memory(generation['text'], generation['hit_output_limit'])}
                    write_json(cache_path, cache)
                    print('GENERATION', number, stage, 'OUTPUT', generation['output_tokens'],
                          'MEMORY', token_count(tokenizer, cache['memory']), 'ACCEPTED', cache['accepted_memory'],
                          'CAPPED', generation['hit_output_limit'], flush=True)
                for name in names:
                    if (qid, name) in done:
                        continue
                    memory = cache['memory']
                    context = cap_context(tokenizer, memory, budget) if name == 'ratio40_hard' else memory
                    digest = hashlib.sha256(context.encode()).hexdigest()
                    reused = digest in answered
                    if reused:
                        previous = answered[digest]
                        prediction, reader = previous['prediction'], dict(previous['reader_cost'], reused=True)
                    else:
                        answer = generate(model, tokenizer, ANSWER_SYSTEM, answer_user(example['question'], context),
                                          config['max_answer_tokens'], config['max_input_tokens'])
                        prediction, reader = extract_answer(answer['text']), stage_cost(answer)
                    compact = stage_cost(cache['generation'], reused=name == 'ratio40_hard')
                    row = {'id': qid, 'condition': name, 'question': example['question'],
                           'answer': example['answer'], 'answer_aliases': example.get('answer_aliases', []),
                           'hops': len(example['question_decomposition']), 'prediction': prediction,
                           'context': context, 'context_sha256': digest, 'context_tokens': token_count(tokenizer, context),
                           'source_tokens': source_tokens, 'target_tokens': budget,
                           'candidate_memory_tokens': token_count(tokenizer, cache['candidate_memory']),
                           'unclipped_memory_tokens': token_count(tokenizer, memory),
                           'hard_clipped': context != memory,
                           **{key: cache[key] for key in ['has_closed_snapshot', 'xml_well_formed', 'accepted_memory', 'missing_final_memory']},
                           'compactor_stages': [compact], 'reader_cost': reader,
                           'total_model_tokens': sum(s['input_tokens'] + s['output_tokens'] for s in [compact, reader]),
                           'modeled_generation_seconds': sum(s['generation_seconds'] for s in [compact, reader]),
                           **answer_scores(prediction, [example['answer']] + example.get('answer_aliases', []))}
                    assert name != 'ratio40_hard' or row['context_tokens'] <= budget
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                    rows.append(row)
                    answered[digest] = row
                    done.add((qid, name))
            print('QUESTIONS', number, 'ROWS', len(done), flush=True)
    assert done == allowed
    print('COMPLETE', len(done), flush=True)


if __name__ == '__main__':
    main()
