"""Frozen TACO stdin/stdout transfer pilot for the MuSiQue NLL writer."""
import argparse
from collections import Counter
import errno
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT/'artifacts/full-compaction-20261125'
SNAPSHOT = ROOT/'source-snapshot'
sys.path[:0] = [str(SNAPSHOT), str(PROJECT)]

from compaction_dpo.core import fingerprint, frozen_json, read, sha, write

OUTPUT = PROJECT/'artifacts/taco-transfer-20261206'
ARROW = OUTPUT/'data/test/data-00000-of-00001.arrow'
REVISION = 'd593ed0a2becbbc952230bb89be09189bf1056dc'
SANDBOX = PROJECT/'tools/taco_sandbox.py'
TRAINING = ROOT/'nll-1750-20261206'
CONDITIONS = ('full_spec', 'retrieval_256', 'prefix_matched', 'retrieval_matched', 'prompted_memory', 'nll_memory')
RETRIEVAL_BUDGET = 256
CUE_TOKENS = 128
CODE_LIMIT = 2048
MEMORY_LIMIT = 4096
WRITER = ('Write a compact factual synopsis of the public programming specification for a later Python implementer. '
          'Preserve the objective, input and output formats, exact constraints, edge cases and useful examples. '
          'Parts of the original specification can be retrieved. Use the original text only. '
          'Return concise notes without solution code, introduction or commentary.')
READER = ('Implement the specified algorithm as a complete Python 3 program. Read standard input and write standard output. '
          'Use the supplied context for the task requirements. Return only the program, with no explanation.')
NONUNIQUE = re.compile(r'if there are (?:several|multiple) (?:valid |possible )?(?:answers|solutions)|'
                       r'print any (?:valid |possible )?(?:answer|solution)|output any (?:valid |possible )?(?:answer|solution)', re.I)


def prepare():
    import pyarrow as pa
    from transformers import AutoTokenizer
    cfg_path = SNAPSHOT/'configs/mised_qwen35_4b.json'
    cfg = read(cfg_path)
    tokenizer = AutoTokenizer.from_pretrained(cfg['model'], revision=cfg['revision'], local_files_only=True)
    eligible = {'easy_medium': [], 'higher': []}
    columns = ['question', 'input_output', 'difficulty', 'starter_code', 'picture_num', 'name', 'source', 'url']
    index = 0
    with pa.memory_map(str(ARROW), 'r') as stream:
        for batch in pa.ipc.open_stream(stream):
            for row in batch.select(columns).to_pylist():
                index += 1
                tests = json.loads(row['input_output'])
                inputs, outputs = tests['inputs'], tests['outputs']
                if (tests.get('fn_name') or row['starter_code'] or row['picture_num'] or not inputs or
                    len(inputs) != len(outputs) or not all(isinstance(x, str) for x in inputs+outputs) or NONUNIQUE.search(row['question'])):
                    continue
                full = row['question'].strip()
                tokens = tokenizer.encode(full, add_special_tokens=False)
                if not 700 <= len(tokens) <= 4500:
                    continue
                cue = tokenizer.decode(tokens[:CUE_TOKENS])
                # Split at Unicode-safe text boundaries while preserving the full public statement exactly.
                if not full.startswith(cue):
                    continue
                body = full[len(cue):]
                sid = f'taco-test-{index:04d}'
                task = 'Implement the problem described by this opening and the available specification.\n'+cue
                stratum = 'easy_medium' if row['difficulty'] in ('EASY', 'MEDIUM') else 'higher'
                record = {'id': sid, 'name': row['name'], 'difficulty': row['difficulty'], 'source_url': row['url'],
                          'source': body, 'full': full, 'cue': cue, 'cue_tokens': len(tokenizer.encode(cue, add_special_tokens=False)),
                          'source_tokens': len(tokens), 'qas': [{'hop_targets': [{'id': sid, 'question': task}]}]}
                eligible[stratum].append((record, tests))
    assert index == 1000, f'Unexpected official test row count: {index}'
    if any(len(rows) < 8 for rows in eligible.values()):
        raise ValueError('Insufficient eligible cases for the frozen strata')
    selected = [pair for rows in eligible.values() for pair in sorted(rows, key=lambda p: fingerprint([20261206, p[0]['id']]))[:8]]
    records = [p[0] for p in selected]
    if len({fingerprint(r['full']) for r in records}) != len(records):
        raise ValueError('Duplicate statement in the selected panel')
    for record, tests in selected:
        frozen_json(OUTPUT/'scoring-tests'/(record['id']+'.json'), {'inputs': tests['inputs'], 'outputs': tests['outputs']})
    frozen_json(OUTPUT/'data.json', {'records': records})
    hashes = {str(path): sha(path) for path in [Path(__file__), SANDBOX, cfg_path, ARROW, OUTPUT/'data.json',
              *sorted((OUTPUT/'scoring-tests').glob('*.json'))]}
    manifest = {'dataset_revision': REVISION, 'original_split': 'test', 'selection_seed': 20261206, 'questions': len(records),
        'eligibility': '700–4500 tokenizer tokens, string stdin/stdout with paired tests, no starter code, function name, images or obvious nonunique-output instructions.',
        'selection': 'Eight EASY/MEDIUM and eight higher-difficulty, drawn by seeded ID hash before model outputs.',
        'eligible_counts': {name: len(rows) for name, rows in eligible.items()}, 'difficulty_counts': dict(Counter(r['difficulty'] for r in records)),
        'conditions': list(CONDITIONS), 'fixed_retrieval_budget': RETRIEVAL_BUDGET, 'cue_tokens': CUE_TOKENS, 'code_limit': CODE_LIMIT,
        'writer_prompt': WRITER, 'reader_prompt': READER, 'protected_files': hashes,
        'metric': 'One greedy program per problem. Pass requires every supplied test under exact whitespace-token comparison, 3s CPU / 5s wall per test, 512 MiB address-space limit. No contest-specific checker.',
        'input_visibility': 'All readers get the same opening cue. Writers see only the original public statement. Hidden test pairs, reference solutions and dataset tags are unavailable to writer, retriever and reader.'}
    frozen_json(OUTPUT/'manifest.json', manifest)
    print('TACO_PANEL_FROZEN', len(records), manifest['eligible_counts'], manifest['difficulty_counts'], flush=True)


def execute(code, input_text):
    with tempfile.TemporaryDirectory(prefix='taco-case-') as tmp:
        path = Path(tmp)/'solution.py'
        path.write_text(code)
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            try:
                process = subprocess.run(['/usr/bin/python3', '-I', '-B', str(SANDBOX), str(path)], input=input_text.encode(),
                                         stdout=stdout, stderr=stderr, cwd=tmp, env={}, timeout=5)
            except subprocess.TimeoutExpired:
                return 'timeout', ''
            stdout.seek(0)
            stderr.seek(0)
            if process.returncode == 125:
                raise RuntimeError(stderr.read(500).decode(errors='replace'))
            return ('ok' if process.returncode == 0 else 'runtime_error'), stdout.read(1 << 20).decode(errors='replace')


def judge(code, tests):
    if not code.strip():
        return {'passed': False, 'failure': 'no_code', 'tests_passed': 0}
    for i, (input_text, expected) in enumerate(zip(tests['inputs'], tests['outputs'])):
        outcome, output = execute(code, input_text)
        if outcome != 'ok' or output.split() != expected.split():
            return {'passed': False, 'failure': 'wrong_output' if outcome == 'ok' else outcome, 'tests_passed': i}
    return {'passed': True, 'failure': None, 'tests_passed': len(tests['inputs'])}


def smoke():
    tests = {'inputs': ['2 5\n', '9 -2\n'], 'outputs': ['7\n', '7']}
    assert judge('import sys\nprint(sum(map(int, sys.stdin.read().split())))', tests)['passed']
    assert judge('print(0)', tests)['failure'] == 'wrong_output'
    assert execute('while True: pass', '')[0] in ('timeout', 'runtime_error')
    with tempfile.TemporaryDirectory(prefix='taco-preflight-') as temp:
        canary = Path(temp)/'private-canary.txt'
        canary.write_text('private')
        code = f'''import os, socket
try:
    open({str(canary)!r}).read()
except PermissionError:
    print('filesystem blocked')
try:
    socket.socket()
except PermissionError:
    print('network blocked')
try:
    os.fork()
except PermissionError:
    print('fork blocked')
'''
        outcome, output = execute(code, '')
        assert outcome == 'ok' and output.splitlines() == ['filesystem blocked', 'network blocked', 'fork blocked'], (outcome, output)
    print('TACO_CPU_PREFLIGHT_PASSED', flush=True)


def run():
    from clean_test_baselines import retrieval
    from compaction_dpo.modeling import Runtime
    from experiments.retrieval_memory.core import pack
    from full_compaction_training.protocol import Config
    from judge_training.state import restore

    smoke()
    manifest = read(OUTPUT/'manifest.json')
    if any(sha(path) != expected for path, expected in manifest['protected_files'].items()):
        raise ValueError('The frozen TACO inputs changed')
    completed = read(TRAINING/'COMPLETE.json')
    if completed['sources'] != 1750 or completed['results_sha256'] != sha(TRAINING/'results.json'):
        raise ValueError('NLL-1750 must finish before TACO transfer')
    checkpoint = TRAINING/'nll-weighted/epoch-006/checkpoint/training.pt'
    intended = read(TRAINING/'results.json')['evaluations'][-1]['policy']
    frozen_json(OUTPUT/'run-config.json', {'checkpoint_sha256': sha(checkpoint), 'policy': intended,
                'manifest_sha256': sha(OUTPUT/'manifest.json'), 'training_results_sha256': completed['results_sha256']})
    if (OUTPUT/'COMPLETE.json').exists():
        if read(OUTPUT/'COMPLETE.json')['results_sha256'] != sha(OUTPUT/'results.json'):
            raise ValueError('Completed TACO result checksum changed')
        return
    retrieval.run(OUTPUT)
    config = Config(**dict(read(TRAINING/'config.json'), output=str(OUTPUT))).validate()
    runtime = Runtime(config)
    if restore(runtime, checkpoint, restore_rng=False)['policy'] != intended:
        raise ValueError('The loaded TACO writer differs from NLL-1750')
    tok = runtime.tok
    def count(text):
        return len(tok.encode(text, add_special_tokens=False))
    rows = []
    records = read(OUTPUT/'data.json')['records']
    for index, record in enumerate(records):
        case = OUTPUT/'cases'/record['id']
        query = record['qas'][0]['hop_targets'][0]
        ranking = read(OUTPUT/'retrieval'/(retrieval.query_key(record, query)+'.json'))
        if ranking['source_sha256'] != fingerprint(record['source']) or ranking['question'] != query['question']:
            raise ValueError('Retrieval candidate cache is stale')
        def retrieve_budget(budget):
            return pack(ranking['chunks'], ranking['ranking'], tok, budget)['context']
        local = retrieve_budget(RETRIEVAL_BUDGET)
        notes = {}
        for kind in ('prompted_memory', 'nll_memory'):
            path = case/(kind+'-writer.json')
            source = 'Specification:\n'+record['full']+'\n\nWrite only the notes.'
            if path.exists():
                generation = read(path)
            elif kind == 'prompted_memory':
                with runtime.frozen():
                    generation = runtime._generate(WRITER, source, MEMORY_LIMIT, config.seed, False)
                write(path, generation)
            else:
                runtime.model.set_adapter('judge')
                runtime.model.eval()
                generation = runtime._generate(WRITER, source, MEMORY_LIMIT, config.seed, False)
                write(path, generation)
            if generation['prefix_sha256'] != fingerprint(runtime.ids(WRITER, source)):
                raise ValueError('Memory writer used a different public statement')
            notes[kind] = ('' if generation['hit_limit'] else generation['text'].strip(), generation)
        budget = count(notes['nll_memory'][0])+count(local)
        controls = {'full_spec': record['source'], 'retrieval_256': local, 'retrieval_matched': retrieve_budget(budget),
                    'prefix_matched': tok.decode(tok.encode(record['source'], add_special_tokens=False)[:budget]),
                    'prompted_memory': local, 'nll_memory': local}
        for condition in CONDITIONS:
            path = case/(condition+'.json')
            text = controls[condition]
            memory, writer = notes.get(condition, ('', None))
            user = 'Problem opening:\n'+record['cue']+'\n\n'
            if memory:
                user += 'Specification notes:\n'+memory+'\n\n'
            user += 'Specification continuation:\n'+text+'\n\nReturn Python code only.'
            prefix = fingerprint(runtime.ids(READER, user))
            if path.exists():
                row = read(path)
                if row['generation']['prefix_sha256'] != prefix:
                    raise ValueError('Cached program used a different reader prompt')
            else:
                with runtime.frozen():
                    generation = runtime._generate(READER, user, CODE_LIMIT, config.seed, False)
                raw = generation['text'].strip()
                fences = re.findall(r'```(?:python|py)?[ \t]*\n(.*?)```', raw, flags=re.S | re.I)
                code = fences[0].strip() if len(fences) == 1 else raw if not fences else ''
                tests = read(OUTPUT/'scoring-tests'/(record['id']+'.json'))
                score = judge(code, tests)
                row = {'id': record['id'], 'condition': condition, 'score': score, 'generation': generation, 'code': code,
                       'source_tokens': record['source_tokens'], 'evidence_tokens': record['source_tokens'] if condition == 'full_spec'
                       else record['cue_tokens']+count(memory)+count(text), 'memory_failed': writer is not None and not memory,
                       'writer_tokens': writer['input_tokens']+writer['output_tokens'] if writer is not None else 0}
                write(path, row)
            rows.append(row)
        write(OUTPUT/'status.json', {'state': 'inference', 'completed': index+1, 'total': len(records)})
        print('TACO_CASE_COMPLETE', record['id'], index+1, flush=True)
    if len(rows) != len(records)*len(CONDITIONS) or runtime.adapter_digest('judge') != intended:
        raise ValueError('TACO run did not preserve checkpoint and case coverage')
    summaries = {}
    for condition in CONDITIONS:
        matched = [r for r in rows if r['condition'] == condition]
        summaries[condition] = {'passed': sum(r['score']['passed'] for r in matched), 'questions': len(matched),
            'pass_at_1': statistics.mean(r['score']['passed'] for r in matched),
            'evidence_reduction': 1-sum(r['evidence_tokens'] for r in matched)/sum(r['source_tokens'] for r in matched),
            'mean_total_model_tokens': statistics.mean(r['writer_tokens']+r['generation']['input_tokens']+r['generation']['output_tokens'] for r in matched),
            'memory_failures': sum(r['memory_failed'] for r in matched), 'generation_limit_hits': sum(r['generation']['hit_limit'] for r in matched)}
    write(OUTPUT/'results.json', {'scope': 'TACO specification transfer pilot', 'policy': intended, 'summaries': summaries, 'rows': rows})
    write(OUTPUT/'COMPLETE.json', {'results_sha256': sha(OUTPUT/'results.json')})
    write(OUTPUT/'status.json', {'state': 'complete', 'questions': len(records)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'smoke', 'run'))
    args = parser.parse_args()
    {'prepare': prepare, 'smoke': smoke, 'run': run}[args.action]()
