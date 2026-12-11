"""Fixed baselines with the adapter-disabled reader and untrained writer only."""
import math
from pathlib import Path
import statistics as st
import time

from compaction_dpo.core import read, write, frozen_json, fingerprint, sha, READER, reader_message, writer_messages
from clean_test_baselines.protocol import CONDITIONS, context_for
from clean_test_baselines.retrieval import query_key


def score_target(runtime, target, memory, evidence, output):
    qa = dict(target, retrieved=evidence)
    prefix = runtime.ids(READER, reader_message(memory, qa))
    tokens = runtime.tok.encode(qa['answers'][0], add_special_tokens=False)
    key = fingerprint([prefix, tokens])
    path = output/'nll-cache'/(key+'.json')
    if path.exists():
        result = read(path)
    else:
        start = time.monotonic()
        summed = -runtime.reference_logp(prefix, tokens)
        result = {'prefix_sha256': fingerprint(prefix), 'target_text': qa['answers'][0],
                  'target_ids': tokens, 'target_tokens': len(tokens), 'sum_nll': summed,
                  'mean_nll': summed/len(tokens), 'seconds': time.monotonic()-start}
        write(path, result)
    if result['prefix_sha256'] != fingerprint(prefix) or result['target_ids'] != tokens:
        raise ValueError('Wrong cached reader prefix or fixed reference target')
    return dict(result, cache_key=key)


def summary(rows):
    if not rows:
        return {'questions': 0}
    return {'questions': len(rows), 'final_answer_ppl': math.exp(st.mean(r['final_nll'] for r in rows)),
        'hop_average_ppl': math.exp(st.mean(r['hop_nll'] for r in rows)),
        'f1': 100*st.mean(r['answer']['aliases']['answer_f1'] for r in rows),
        'em': 100*st.mean(r['answer']['aliases']['answer_em'] for r in rows),
        'mean_evidence_tokens': st.mean(r['evidence_tokens'] for r in rows),
        'mean_source_tokens': st.mean(r['source_tokens'] for r in rows),
        'mean_memory_tokens': st.mean(r['memory_tokens'] for r in rows),
        'mean_retrieval_tokens': st.mean(r['retrieval_tokens'] for r in rows),
        'aggregate_evidence_reduction': 1-sum(r['evidence_tokens'] for r in rows)/sum(r['source_tokens'] for r in rows),
        'mean_reader_generation_tokens': st.mean(r['answer']['generation']['input_tokens']+r['answer']['generation']['output_tokens'] for r in rows),
        'mean_single_question_writer_and_reader_generation_tokens': st.mean(r['writer_generation_tokens']+r['answer']['generation']['input_tokens']+r['answer']['generation']['output_tokens'] for r in rows),
        'memory_failures': sum(r['memory_failed'] for r in rows),
        'answer_limit_hits': sum(r['answer']['generation']['hit_limit'] for r in rows)}


def run(output):
    from compaction_dpo.modeling import Runtime
    from full_compaction_training.protocol import Config
    from compaction_dpo_branches.evaluation import answer
    output = Path(output)
    manifest = read(output/'manifest.json')
    if tuple(manifest['conditions']) != CONDITIONS:
        raise ValueError('Frozen baseline conditions changed')
    records = read(output/'data.json')['records']
    cfg = Config(**dict(read('configs/full_compaction_qwen_20261125.json'),
                        dataset=str(output/'data.json'), output=str(output))).validate()
    runtime = Runtime(cfg)
    initial = runtime.adapter_digest('judge')
    expected = read('artifacts/full-compaction-20261125/common-initialization.json')['policy']
    if initial != expected:
        raise ValueError('Baseline writer is not the original untrained policy')
    probe = records[0]
    prefix = runtime.ids(*writer_messages(probe['source']))
    target = runtime.memory_tokens('A factual note.')
    import torch
    runtime.model.set_adapter('judge')
    runtime.model.eval()
    with torch.no_grad():
        active = float(runtime._logp(prefix, target))
    disabled = runtime.reference_logp(prefix, target)
    if not math.isclose(active, disabled, abs_tol=1e-3, rel_tol=1e-6):
        raise ValueError('Zero-initialized writer differs from the frozen base')
    frozen_json(output/'preflight-model.json', {'passed': True, 'untrained_policy': initial,
        'zero_adapter_matches_base': True, 'reader_system': READER, 'answer_limit': runtime.base_cfg['max_answer_tokens']})
    rows = []
    for condition in CONDITIONS:
        for index, rec in enumerate(records):
            path = output/'cases'/rec['id']/(condition+'.json')
            if path.exists():
                row = read(path)
                if row['data_sha256'] != manifest['data_sha256'] or row['policy'] != initial:
                    raise ValueError('Stale baseline result')
                if row['id'] != rec['id'] or row['condition'] != condition:
                    raise ValueError('Wrong cached baseline question/condition')
                rows.append(row)
                continue
            memory = {'memory': '', 'tokens': 0, 'valid': True}
            uses_memory = condition in ('base_memory_only', 'base_memory_rag512', 'rag_matched_to_base_memory')
            if uses_memory:
                memory_path = output/'memories'/(rec['id']+'.json')
                if memory_path.exists():
                    memory = read(memory_path)
                else:
                    public = {k: rec[k] for k in ('id', 'source', 'source_tokens')}
                    memory = runtime.generate_memory('judge', public, 0, 0, evaluation=True)
                    write(memory_path, memory)
                if memory['policy_sha256'] != initial or memory['attempts'][0]['prefix_sha256'] != fingerprint(runtime.ids(*writer_messages(rec['source']))):
                    raise ValueError('Wrong question-blind memory prefix')
            qa = rec['qas'][0]
            all_hops = []
            final_context = None
            for t in qa['hop_targets']:
                ranking = read(output/'retrieval'/(query_key(rec, t)+'.json'))
                if ranking['source_sha256'] != fingerprint(rec['source']) or ranking['question'] != t['question']:
                    raise ValueError('Stale frozen retrieval ranking')
                notes, evidence, budget = context_for(condition, rec, t, ranking, memory, runtime.tok)
                scored = score_target(runtime, t, notes, evidence, output)
                all_hops.append({'id': t['id'], 'kind': t['kind'], 'nll': scored['mean_nll'], 'nll_cache': scored['cache_key']})
                if t['kind'] == 'original_final':
                    final_context = (notes, evidence, budget, scored)
            notes, evidence, budget, scored = final_context
            reader_qa = dict(qa, retrieved=evidence)
            prediction = answer(runtime, reader_qa, notes, output/'answer-cache', qa['aliases'])
            writer_tokens = 0
            if condition in ('base_memory_only', 'base_memory_rag512'):
                writer_tokens = sum(a['input_tokens']+a['output_tokens'] for a in memory['attempts'])
            memory_count = len(runtime.tok.encode(notes, add_special_tokens=False))
            retrieval_count = len(runtime.tok.encode(evidence, add_special_tokens=False))
            row = {'id': rec['id'], 'condition': condition, 'hops': rec['metadata']['hops'],
                   'policy': initial, 'data_sha256': manifest['data_sha256'],
                   'final_nll': scored['mean_nll'], 'hop_nll': st.mean(h['nll'] for h in all_hops),
                   'hop_scores': all_hops, 'answer': prediction, 'memory': notes, 'retrieved_evidence': evidence,
                   'memory_tokens': memory_count, 'retrieval_tokens': retrieval_count,
                   'evidence_tokens': memory_count+retrieval_count, 'source_tokens': rec['source_tokens'],
                   'retrieval_budget': budget, 'writer_generation_tokens': writer_tokens,
                   'memory_failed': uses_memory and not memory['valid'],
                   'matched_budget_note': 'Length control derived without QA outcomes; an unfilled source cannot be padded to its target budget.' if condition == 'rag_matched_to_base_memory' else None}
            write(path, row)
            rows.append(row)
            write(output/'status.json', {'state': 'baseline_inference', 'condition': condition,
                                        'completed_in_condition': index+1, 'total': len(records)})
            print('TEST150_BASELINE', condition, index+1, rec['id'], row['final_nll'], flush=True)
        condition_rows = [r for r in rows if r['condition'] == condition]
        write(output/'summaries'/(condition+'.json'), {'all': summary(condition_rows),
            'by_hop': {str(h): summary([r for r in condition_rows if r['hops'] == h]) for h in (2, 3, 4)}})
    if runtime.adapter_digest('judge') != initial:
        raise ValueError('Baseline inference changed the writer')
    return rows
