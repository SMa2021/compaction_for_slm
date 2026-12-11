"""Freeze and score a matched, passage-disjoint official-validation comparison."""
import argparse
from collections import Counter
import math
from pathlib import Path
import statistics as st
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT/'artifacts/full-compaction-20261125'
SNAPSHOT = ROOT/'source-snapshot'
sys.path[:0] = [str(SNAPSHOT), str(PROJECT)]

from clean_test_baselines.data import DATA, load_jsonl
from clean_test_baselines.protocol import context_for, passage_hashes
from compaction_dpo.core import READER, fingerprint, frozen_json, read, sha, write, writer_messages
from compaction_dpo.data import paragraph_groups

NAME = 'musique-final-matched-20261208'
OUTPUT = ROOT/NAME
CHECKPOINT = ROOT/'nll-1250-20261205/nll-weighted/epoch-004/checkpoint/training.pt'
PRIOR_REPO = Path('/home/gpuworker2/slm-memory-experiments/artifacts')
EVALS = {
    'full_context': ('full_context', None),
    'rag512': ('rag512', None),
    'rag1024': ('rag1024', None),
    'prompted_memory_rag512': ('base_memory_rag512', 'prompted'),
    'nll1250_memory_rag512': ('base_memory_rag512', 'nll1250'),
    'rag_matched_prompted': ('rag_matched_to_base_memory', 'prompted'),
    'rag_matched_nll1250': ('rag_matched_to_base_memory', 'nll1250'),
}


def verified_results(directory):
    result = directory/'results.json'
    if read(directory/'COMPLETE.json')['results_sha256'] != sha(result):
        raise ValueError('Incomplete or changed results: '+str(directory))
    return read(result)


def prepare():
    from transformers import AutoTokenizer
    from full_compaction_training.data import make_record

    audit_path = ROOT/'official-validation-disjoint-audit-20261204.json'
    eligible = set(read(audit_path)['ids'])
    raw_dev = DATA/'musique_ans_v1.0_dev.jsonl'
    raw_train = DATA/'musique_ans_v1.0_train.jsonl'
    validation = load_jsonl(raw_dev)
    original_train = {p for example in load_jsonl(raw_train) for p in passage_hashes(example)}
    actual = {example['id'] for example in validation if original_train.isdisjoint(passage_hashes(example))}
    if eligible != actual or len(actual) != 167:
        raise ValueError('The source split does not reproduce the audited 167 cases')

    # Exclude targeted prompt/reader diagnostics and LoRA development cases. The full
    # official validation baseline was scored historically, so this panel has prior exposure.
    recent = ROOT/'qwen-1500-20261202'
    panel_paths = [recent/'data.json', recent/'additional-validation/data.json', ROOT/'clean-dev49-20261204/training-data.json']
    excluded = {}
    for path in panel_paths:
        splits = read(path)['splits']
        excluded[str(path)] = {q['id'] for rec in splits['dev']+splits['test'] for q in rec['qas']}
    diagnostics = PRIOR_REPO/'diagnostic-selected-ids.json'
    excluded[str(diagnostics)] = set(read(diagnostics))
    for name in ('official-ratio-dev100-20261110', 'task-framed-dev100-20261110', 'experiment-b'):
        path = PRIOR_REPO/name/'manifest.json'
        excluded[str(path)] = set(read(path)['signature']['selected_ids'])
    for name in ('b4-prompt-search', 'b4-token-target-calibration'):
        path = PRIOR_REPO/name/'manifest.json'
        manifest = read(path)
        excluded[str(path)] = set(manifest['optimization_ids']+manifest['selection_ids'])
    removed = set().union(*excluded.values()) & eligible
    choices = [e for e in validation if e['id'] in eligible-removed]
    choices.sort(key=lambda e: fingerprint([20261208, e['id']]))
    if len(choices) != len(eligible)-len(removed) or not choices:
        raise ValueError('The final panel does not contain all remaining eligible questions')

    config_path = SNAPSHOT/'configs/full_compaction_qwen_20261125.json'
    reader_config_path = SNAPSHOT/'configs/mised_qwen35_4b.json'
    reader_config = read(reader_config_path)
    tok = AutoTokenizer.from_pretrained(reader_config['model'], revision=reader_config['revision'], local_files_only=True)
    records = [make_record(e, tok) for e in choices]
    comparisons = {
        'nll1250_memory_rag512': ('prompted_memory_rag512', 'rag_matched_nll1250', 'full_context', 'rag1024'),
        'prompted_memory_rag512': ('rag_matched_prompted', 'full_context'),
    }
    parent = verified_results(ROOT/'nll-1250-20261205')
    later = verified_results(ROOT/'nll-1750-20261206')
    history = verified_results(ROOT/'clean-dev49-loras-20261204')
    dev_nll = {int(p['training_sources']): p['summary'] for p in history['points'] if p['method'] == 'nll'}
    dev_nll[1250] = parent['dev49']['memory_rag512']['all']
    dev_nll.update({p['sources']: p['dev49']['memory_rag512']['all'] for p in later['evaluations']})
    qualifies = [n for n, s in dev_nll.items() if s['aggregate_evidence_reduction'] >= .5]
    if min(qualifies, key=lambda n: dev_nll[n]['final_answer_ppl']) != 1250:
        raise ValueError('NLL-1250 does not match the declared development selection rule')
    selection = {'role': 'final project comparison on an audited subset of official validation',
        'hop_counts': dict(Counter(r['metadata']['hops'] for r in records)), 'candidates': len(eligible), 'questions': len(records),
        'excluded_ids': sorted(removed), 'exclusions_by_artifact': {path: sorted(ids & eligible) for path, ids in excluded.items()},
        'passage_overlap_with_official_train': 0, 'passage_clusters': len(paragraph_groups(records)),
        'exposure': 'Official validation was previously scored in broad baseline runs. Known targeted LoRA development, prompting and reader diagnostic question IDs were removed. This subset is not the official test set.',
        'checkpoint_rule': 'Within the NLL arm choose lowest dev49 final PPL among checkpoints with >=50% observed evidence reduction, before scoring this panel.'}
    frozen_json(OUTPUT/'data.json', {'records': records, 'provenance': selection})
    deps = [Path(__file__), PROJECT/'scripts/run_musique_final_matched.sh', audit_path, raw_train, raw_dev, config_path,
            reader_config_path, CHECKPOINT, OUTPUT/'data.json', ROOT/'common-initialization.json',
            ROOT/'nll-1250-20261205/results.json', ROOT/'nll-1750-20261206/results.json', ROOT/'clean-dev49-loras-20261204/results.json',
            PROJECT/'artifacts/retrieval-memory-models/models.json', *map(Path, excluded)]
    frozen = read(ROOT/'clean-dev49-20261204/manifest.json')
    protected = dict(frozen['scientific_runtime_hashes'], **frozen['source_hashes'])
    protected.update({str(p): sha(p) for p in deps})
    manifest = {'data_sha256': sha(OUTPUT/'data.json'), 'panel': selection, 'comparison_pairs': comparisons,
                'conditions': list(EVALS), 'writer_policy': parent['policy'], 'checkpoint': str(CHECKPOINT),
                'frozen_reader': READER, 'writer_prompt': writer_messages(''),
                'generation': 'Greedy, thinking off, same writer prompt and exact R512 evidence. No memory trimming; failed notes fall back to retrieval.',
                'metrics': 'Canonical final-answer PPL, alias-aware F1/EM, actual evidence tokens and 95% passage-cluster bootstrap intervals.',
                'protected_files': protected}
    frozen_json(OUTPUT/'manifest.json', manifest)
    print('MUSIQUE_FINAL_FROZEN', len(records), selection['hop_counts'], 'excluded', len(removed), flush=True)


def model_preflight(runtime, record, manifest):
    import torch
    from judge_training.state import restore

    initial = runtime.adapter_digest('nll')
    if initial != read(ROOT/'common-initialization.json')['policy']:
        raise ValueError('The prompted writer differs from the original untrained initialization')
    system, user = writer_messages(record['source'])
    prefix = runtime.ids(system, user)
    sample = runtime.memory_tokens('A factual note.')
    runtime.model.set_adapter('nll')
    runtime.model.eval()
    with torch.no_grad():
        active = float(runtime._logp(prefix, sample))
    if not math.isclose(active, runtime.reference_logp(prefix, sample), abs_tol=1e-3, rel_tol=1e-6):
        raise ValueError('The untrained adapter differs from the frozen base')
    if restore(runtime, manifest['checkpoint'], restore_rng=False)['policy'] != manifest['writer_policy']:
        raise ValueError('The restored adapter differs from the frozen NLL-1250 checkpoint')
    return {'prompted': initial, 'nll1250': manifest['writer_policy']}


def score_case(runtime, rec, condition, memory, rankings):
    from clean_test_baselines.inference import score_target
    from compaction_dpo_branches.evaluation import answer

    mode, writer = EVALS[condition]
    qa = rec['qas'][0]
    final, hops = None, []
    for target, ranking in zip(qa['hop_targets'], rankings, strict=True):
        notes, evidence, _ = context_for(mode, rec, target, ranking, memory, runtime.tok)
        scored = score_target(runtime, target, notes, evidence, OUTPUT)
        hops.append({'id': target['id'], 'kind': target['kind'], 'nll': scored['mean_nll'], 'nll_cache': scored['cache_key']})
        if target['kind'] == 'original_final':
            final = notes, evidence, scored
    if final is None:
        raise ValueError('Missing final answer in the decomposition')
    notes, evidence, scored = final
    prediction = answer(runtime, dict(qa, retrieved=evidence), notes, OUTPUT/'answer-cache', qa['aliases'])
    note_tokens = len(runtime.tok.encode(notes, add_special_tokens=False))
    retrieval_tokens = len(runtime.tok.encode(evidence, add_special_tokens=False))
    uses_notes = mode == 'base_memory_rag512'
    return {'id': rec['id'], 'condition': condition, 'hops': rec['metadata']['hops'], 'final_nll': scored['mean_nll'],
        'hop_nll': st.mean(x['nll'] for x in hops), 'hop_scores': hops, 'answer': prediction,
        'memory': notes, 'retrieved_evidence': evidence, 'source_tokens': rec['source_tokens'],
        'memory_tokens': note_tokens, 'retrieval_tokens': retrieval_tokens, 'evidence_tokens': note_tokens+retrieval_tokens,
        'memory_failed': uses_notes and not memory['valid'], 'matched_budget_source_failed': writer is not None and not memory['valid'],
        'writer_generation_tokens': sum(a['input_tokens']+a['output_tokens'] for a in memory['attempts']) if uses_notes else 0}


def run():
    from clean_test_baselines import retrieval
    from clean_test_baselines.inference import summary
    from clean_test_baselines.report import paired
    from compaction_dpo.modeling import Runtime
    from full_compaction_training.protocol import Config

    manifest = read(OUTPUT/'manifest.json')
    def protect():
        for path, digest in manifest['protected_files'].items():
            if sha(path) != digest:
                raise ValueError('A frozen final comparison input changed: '+path)
    def status(**fields):
        write(OUTPUT/'status.json', fields)
        write(ROOT/'active-phase.json', dict(phase=NAME, status_file=str(OUTPUT/'status.json'), **fields))
    started = time.monotonic()
    try:
        protect()
        if (OUTPUT/'COMPLETE.json').exists():
            verified_results(OUTPUT)
            return
        records = read(OUTPUT/'data.json')['records']
        status(state='retrieval', completed=0, total=len(records))
        retrieval.run(OUTPUT)
        status(state='initializing_reader', completed=0, total=len(records))
        config = Config(**dict(read(SNAPSHOT/'configs/full_compaction_qwen_20261125.json'), output=str(OUTPUT))).validate()
        runtime = Runtime(config)
        policies = model_preflight(runtime, records[0], manifest)
        frozen_json(OUTPUT/'reader-preflight.json', {'policies': policies, 'zero_adapter_matches_base': True})
        rows = []
        empty = {'memory': '', 'tokens': 0, 'valid': True}
        for i, record in enumerate(records):
            directory = OUTPUT/'cases'/record['id']
            status(state='scoring', completed=i, total=len(records), active_id=record['id'])
            ranked = []
            for target in record['qas'][0]['hop_targets']:
                ranking = read(OUTPUT/'retrieval'/(retrieval.query_key(record, target)+'.json'))
                if ranking['source_sha256'] != fingerprint(record['source']) or ranking['question'] != target['question']:
                    raise ValueError('Retrieval cache uses an unexpected question or source')
                ranked.append(ranking)
            writer_prefix = fingerprint(runtime.ids(*writer_messages(record['source'])))
            memories = {None: empty}
            for label, arm in (('prompted', 'nll'), ('nll1250', 'judge')):
                path = directory/(label+'-writer.json')
                if path.exists():
                    memory = read(path)
                else:
                    public_record = {key: record[key] for key in ('id', 'source', 'source_tokens')}
                    memory = runtime.generate_memory(arm, public_record, 0, 0, evaluation=True)
                    write(path, memory)
                if memory['policy_sha256'] != policies[label] or memory['attempts'][0]['prefix_sha256'] != writer_prefix:
                    raise ValueError('The saved memory differs from the frozen prompt, source, or policy')
                memories[label] = memory
            current = {}
            for condition, (_, writer) in EVALS.items():
                path = directory/(condition+'.json')
                if path.exists():
                    row = read(path)
                else:
                    row = score_case(runtime, record, condition, memories[writer], ranked)
                    row.update(data_sha256=manifest['data_sha256'], writer_policy=policies.get(writer))
                    write(path, row)
                if (row['id'], row['condition'], row['data_sha256'], row['writer_policy']) != (
                        record['id'], condition, manifest['data_sha256'], policies.get(writer)):
                    raise ValueError('Stale result row')
                current[condition] = row
            if len({current[name]['retrieved_evidence'] for name in ('rag512', 'prompted_memory_rag512', 'nll1250_memory_rag512')}) != 1:
                raise ValueError('The three R512 conditions received different retrieved text')
            rows.extend(current.values())
            print('MUSIQUE_FINAL_CASE', i+1, len(records), record['id'], flush=True)
        if runtime.adapter_digest('judge') != policies['nll1250'] or runtime.adapter_digest('nll') != policies['prompted']:
            raise ValueError('Evaluation modified the writer adapters')
        by_condition = {condition: {row['id']: row for row in rows if row['condition'] == condition} for condition in EVALS}
        if any(len(value) != len(records) for value in by_condition.values()):
            raise ValueError('The matched evaluation did not cover every frozen question')
        groups = [[r['id'] for r in group] for group in paragraph_groups(records)]
        stats = {name: {'all': summary(list(mapping.values())), 'by_hop': {str(h): summary([r for r in mapping.values() if r['hops'] == h])
                 for h in (2, 3, 4)}} for name, mapping in by_condition.items()}
        pair_stats = {f'{left}_minus_{right}': paired(by_condition[left], by_condition[right], groups, 20261208)
                      for left, rights in manifest['comparison_pairs'].items() for right in rights}
        protect()
        result = {'panel': manifest['panel'], 'data_sha256': manifest['data_sha256'], 'policies': policies,
                  'summaries': stats, 'paired': pair_stats, 'case_rows': len(rows), 'seconds': time.monotonic()-started,
                  'api_calls': 0, 'training_updates': 0}
        write(OUTPUT/'results.json', result)
        write(OUTPUT/'COMPLETE.json', {'results_sha256': sha(OUTPUT/'results.json'), 'questions': len(records), 'conditions': len(EVALS)})
        status(state='complete', completed=len(records), total=len(records))
    except Exception as error:
        status(state='needs_attention', error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'run'))
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else run)()
