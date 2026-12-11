"""Validate MISeD ICL coverage and export paired numerical comparisons."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

from mised_baselines.data import load_partition
from slm_baselines.common import sha256_file, write_json

ROOT = Path('artifacts/mised-icl-es2012d-is1005a-v1')
OUT = Path('results/mised-icl-es2012d-is1005a-v1')


def read(path):
    if not path.exists():
        return []
    text = path.read_text()
    lines = text.splitlines() if text.endswith('\n') else text.splitlines()[:-1]
    return [json.loads(line) for line in lines if line.strip()]


def analyze(require_complete=False):
    plan = json.loads((OUT / 'plan.json').read_text())
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    for path, digest in manifest['hashes'].items():
        if sha256_file(path) != digest:
            raise ValueError(f'Frozen input/code changed: {path}')
    assert not set(plan['evaluation_24']) & set(plan['demonstrations'])
    assert len(plan['evaluation_24']) == len(set(plan['evaluation_24'])) == 24
    records = [r for r in load_partition('data/MISeD/mised/train.jsonl') if r['meeting']['meetingId'] in plan['evaluation_24']]
    expected = {f'{c}/{r["dialogId"]}/{t}' for c in plan['conditions'] for r in records
                for t in range(len(r['dialog']['dialogTurns']))}
    ps = read(ROOT / 'predictions.jsonl')
    ss = read(ROOT / 'likelihoods.jsonl')
    bykey = {p['key']: p for p in ps}
    if len(bykey) != len(ps) or not set(bykey) <= expected:
        raise ValueError('Duplicate/unexpected predictions')
    sbykey = {s['key']: s for s in ss}
    if len(sbykey) != len(ss):
        raise ValueError('Duplicate likelihoods')
    refs = {}
    for s in ss:
        suffix = f'/{s["target_kind"]}/{s["target_index"]}'
        assert s['key'].endswith(suffix)
        pk = s['key'][:-len(suffix)]
        if pk not in expected:
            raise ValueError('Unexpected likelihood question/condition')
        if s['target_tokens'] != len(s['token_nll']) or not s['target_tokens']:
            raise ValueError('Likelihood length mismatch')
        if not all(math.isfinite(v) and v >= 0 for v in s['token_nll']):
            raise ValueError('Invalid likelihood')
        if not math.isclose(s['mean_nll'], statistics.mean(s['token_nll']), abs_tol=1e-9):
            raise ValueError('Likelihood aggregation mismatch')
        if s['target_kind'] == 'reference':
            refs[pk] = s
            if pk in bykey and s['target_text'] != bykey[pk]['reference']:
                raise ValueError('Generation/scoring reference mismatch')
    memory_files = list((ROOT / 'memories').glob('*/*.json'))
    memories = [json.loads(path.read_text()) for path in memory_files]
    memory_ids = {(m['condition'], m['meeting_id']) for m in memories}
    expected_memories = {(c, mid) for c in plan['conditions'] if c not in ('full', 'cached_original_B')
                         for mid in plan['evaluation_24']}
    if len(memory_ids) != len(memories) or not memory_ids <= expected_memories:
        raise ValueError('Duplicate/unexpected memory files')
    if any(not 0 < m['retained_tokens'] <= 2048 for m in memories):
        raise ValueError('Memory budget violation')
    complete = (set(bykey) == expected and set(refs) == expected and
                memory_ids == expected_memories and len(ss) == plan['expected_likelihoods'])
    if require_complete and not complete:
        raise ValueError('Results incomplete')
    paired = []
    for key, p in bykey.items():
        if key not in refs:
            continue
        identity = key.split('/', 1)[1]
        for anchor in ('full', 'zero_shot_matched', 'cached_original_B'):
            ak = anchor + '/' + identity
            if ak not in bykey or ak not in refs:
                continue
            paired.append({'condition': p['condition'], 'anchor': anchor, 'meeting_id': p['meeting_id'],
                           'dialog_id': p['dialog_id'], 'turn': p['turn'],
                           'f1_delta': p['answer_f1'] - bykey[ak]['answer_f1'],
                           'reference_nll_delta': refs[key]['mean_nll'] - refs[ak]['mean_nll']})
    write_json(OUT / 'paired-numerical-changes.json', paired)
    groups = defaultdict(list)
    for row in paired:
        groups[(row['condition'], row['anchor'])].append(row)
    changes = []
    for (condition, anchor), rows in groups.items():
        changes.append({'condition': condition, 'anchor': anchor, 'questions': len(rows),
                        'mean_f1_delta': statistics.mean(r['f1_delta'] for r in rows),
                        'mean_reference_nll_delta': statistics.mean(r['reference_nll_delta'] for r in rows),
                        'f1_improved': sum(r['f1_delta'] > 1e-9 for r in rows),
                        'f1_worsened': sum(r['f1_delta'] < -1e-9 for r in rows),
                        'nll_improved': sum(r['reference_nll_delta'] < -1e-9 for r in rows),
                        'nll_worsened': sum(r['reference_nll_delta'] > 1e-9 for r in rows)})
    write_json(OUT / 'paired-change-summary.json', changes)
    cost = defaultdict(lambda: defaultdict(float))
    for p in ps:
        g = p['generation']
        c = cost[p['condition']]
        c['reader_input_tokens'] += g['input_tokens']
        c['reader_output_tokens'] += g['output_tokens']
        c['reader_seconds'] += g['generation_seconds']
    for m in memories:
        g = m['generation']
        c = cost[m['condition']]
        c['compressor_input_tokens'] += g['input_tokens']
        c['compressor_output_tokens'] += g['output_tokens']
        c['compressor_seconds'] += g['generation_seconds']
        c['summaries'] += 1
        c['clipped_summaries'] += m['hard_clipped']
        c['summary_output_limit_hits'] += g['hit_output_limit']
        c['maximum_compressor_peak_gib'] = max(c['maximum_compressor_peak_gib'], g['peak_allocated_gib'])
    for s in ss:
        cost[s['condition']]['likelihood_seconds'] += s['scoring_seconds']
    write_json(OUT / 'costs.json', dict(cost))
    validation = {'valid_partial': True, 'complete': complete, 'predictions': len(ps), 'likelihoods': len(ss),
                  'memories': len(memories), 'input_hashes_unchanged': True,
                  'question_coverage_exact_so_far': True, 'no_demo_evaluation_overlap': True}
    write_json(OUT / 'validation.json', validation)
    return validation


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--require-complete', action='store_true')
    a = p.parse_args()
    print(json.dumps(analyze(a.require_complete), indent=2))


if __name__ == '__main__':
    main()
