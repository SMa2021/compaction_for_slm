"""Selection and context policies independent of model performance."""
import random
from collections import Counter

from compaction_dpo.core import fingerprint

SEED = 20261204
CONDITIONS = ('question_only', 'full_context', 'gold_support_oracle', 'rag512', 'rag1024',
              'rag1536', 'rag2048', 'base_memory_only', 'base_memory_rag512', 'rag_matched_to_base_memory')
RAG_BUDGETS = {'rag512': 512, 'rag1024': 1024, 'rag1536': 1536, 'rag2048': 2048}


def passage_hashes(example):
    return [fingerprint([p['title'], p['paragraph_text']]) for p in example['paragraphs']]


def select_panel(examples, excluded_ids, seen_passages, seen_bundles, overlap_policy, per_hop=50, seed=SEED):
    if overlap_policy not in ('question-disjoint', 'passage-disjoint'):
        raise ValueError('An explicit test-overlap policy is required')
    candidates = {h: [] for h in (2, 3, 4)}
    for e in examples:
        hops = len(e['question_decomposition'])
        if hops not in candidates or e['id'] in excluded_ids or not e.get('answerable', True):
            continue
        hashes = passage_hashes(e)
        if fingerprint(sorted(hashes)) in seen_bundles:
            continue
        if overlap_policy == 'passage-disjoint' and seen_passages.intersection(hashes):
            continue
        candidates[hops].append(e)
    if len({e['id'] for rows in candidates.values() for e in rows}) != sum(map(len, candidates.values())):
        raise ValueError('Repeated candidate question IDs')
    counts = {str(h): len(rows) for h, rows in candidates.items()}
    if any(len(v) < per_hop for v in candidates.values()):
        raise ValueError('Insufficient eligible questions for requested hop counts: '+str(counts))
    chosen = []
    for hop in (2, 3, 4):
        rng = random.Random(seed+hop)
        chosen.extend(rng.sample(sorted(candidates[hop], key=lambda e: e['id']), per_hop))
    random.Random(seed).shuffle(chosen)
    audit = []
    for e in chosen:
        ph = passage_hashes(e)
        supporting = [x for x, p in zip(ph, e['paragraphs']) if p.get('is_supporting')]
        audit.append({'id': e['id'], 'hops': len(e['question_decomposition']),
                      'passages': len(ph), 'overlapping_previously_seen_passages': len(set(ph)&seen_passages),
                      'supporting_passages': len(supporting),
                      'overlapping_previously_seen_supports': len(set(supporting)&seen_passages)})
    return chosen, {'seed': seed, 'per_hop': per_hop, 'candidate_counts': counts,
                    'hop_counts': dict(Counter(len(e['question_decomposition']) for e in chosen)),
                    'overlap_policy': overlap_policy, 'case_overlap_audit': audit,
                    'selection': 'Uniform sampling without replacement within each hop stratum, then random order. No length, answer-prior or performance matching.'}


def context_for(condition, record, target, ranking, memory, tokenizer):
    from experiments.retrieval_memory.core import pack
    if condition == 'question_only':
        return '', '', None
    if condition == 'full_context':
        return '', record['source'], None
    if condition == 'gold_support_oracle':
        return '', record['gold_support_source'], None
    if condition in RAG_BUDGETS:
        budget = RAG_BUDGETS[condition]
        return '', pack(ranking['chunks'], ranking['ranking'], tokenizer, budget)['context'], budget
    notes = memory['memory'] if memory['valid'] else ''
    if condition == 'base_memory_only':
        return notes, '', None
    packed = pack(ranking['chunks'], ranking['ranking'], tokenizer, 512)
    if condition == 'base_memory_rag512':
        return notes, packed['context'], 512
    if condition == 'rag_matched_to_base_memory':
        budget = (memory['tokens'] if memory['valid'] else 0)+packed['tokens']
        return '', pack(ranking['chunks'], ranking['ranking'], tokenizer, budget)['context'], budget
    raise ValueError('Unknown frozen baseline condition')
