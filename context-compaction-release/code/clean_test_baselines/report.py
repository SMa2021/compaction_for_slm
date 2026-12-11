"""Matched-question baseline reports; test outcomes never select configurations."""
import math
from pathlib import Path
import random

from compaction_dpo.core import read, write, sha, fingerprint
from clean_test_baselines.protocol import CONDITIONS, SEED
from clean_test_baselines.inference import summary

COMPARISONS = [(c, 'full_context') for c in CONDITIONS if c != 'full_context']+[
    ('base_memory_rag512', 'rag512'), ('base_memory_rag512', 'rag_matched_to_base_memory'),
    ('base_memory_only', 'question_only')]


def paired(left, right, groups, seed, draws=2000):
    if set(left) != set(right) or set(left) != {x for g in groups for x in g}:
        raise ValueError('Unmatched test questions or clusters')
    def values(r):
        return (r['final_nll'], r['hop_nll'], 100*r['answer']['aliases']['answer_f1'], r['evidence_tokens'])
    names = ('final_nll', 'hop_nll', 'f1_points', 'evidence_tokens')
    deltas = {sid: tuple(a-b for a, b in zip(values(left[sid]), values(right[sid]))) for sid in left}
    means = [sum(v[j] for v in deltas.values())/len(deltas) for j in range(len(names))]
    boot = [[] for _ in names]
    if len(groups) >= 2:
        # Resample connected passage-sharing components, retaining all their questions.
        totals = [tuple(sum(deltas[s][j] for s in g) for j in range(len(names))) for g in groups]
        rng = random.Random(seed)
        for _ in range(draws):
            selected = rng.choices(range(len(groups)), k=len(groups))
            n = sum(len(groups[i]) for i in selected)
            for j in range(len(names)):
                boot[j].append(sum(totals[i][j] for i in selected)/n)
    result = {'questions': len(left), 'passage_clusters': len(groups),
        'uncertainty_note': 'Connected full-passage clusters resampled. Shared passages can leave few independent clusters; do not treat a narrow interval as proof of generalization.'}
    for j, name in enumerate(names):
        ordered = sorted(boot[j])
        result[name] = {'left_minus_right': means[j], 'cluster_bootstrap_95pct':
            [ordered[int(.025*draws)], ordered[min(draws-1, int(.975*draws))]] if ordered else None}
    result['final_ppl_ratio_left_over_right'] = math.exp(means[0])
    return result


def build(output, rows):
    from compaction_dpo.data import paragraph_groups
    output = Path(output)
    data = read(output/'data.json')
    records = {r['id']: r for r in data['records']}
    by_condition = {c: {r['id']: r for r in rows if r['condition'] == c} for c in CONDITIONS}
    if len(rows) != len(records)*len(CONDITIONS) or any(set(v) != set(records) for v in by_condition.values()):
        raise ValueError('Incomplete or duplicate baseline rows')
    panels = {'all': list(records), **{'hop'+str(h): [sid for sid, r in records.items() if r['metadata']['hops'] == h] for h in (2, 3, 4) if any(r['metadata']['hops'] == h for r in records.values())}}
    summaries, comparisons = {}, {}
    for panel, ids in panels.items():
        groups = [[r['id'] for r in group] for group in paragraph_groups([records[s] for s in ids])]
        summaries[panel] = {c: summary([by_condition[c][s] for s in ids]) for c in CONDITIONS}
        comparisons[panel] = {a+'_minus_'+b: paired(
            {s: by_condition[a][s] for s in ids}, {s: by_condition[b][s] for s in ids},
            groups, int(fingerprint([SEED, panel, a, b])[:8], 16)) for a, b in COMPARISONS}
    result = {'protocol': read(output/'manifest.json')['protocol'], 'test_data_sha256': sha(output/'data.json'),
        'summaries': summaries, 'paired': comparisons, 'selection': data['provenance'],
        'records': rows, 'role': data['role'], 'scope': 'Baseline evaluation on the saved panel; see selection provenance for composition and development/test role.',
        'metric_notes': ['PPL = exp(mean per-question answer-token NLL), canonical final reference only.',
            'Hop PPL averages equal-weight local-hop NLLs within each question first. Intermediate questions use gold prior-hop answers, so this is an oracle-conditioned diagnostic.',
            'F1/EM use released answer aliases; canonical scores also retained in each case.',
            'Memory and retrieved evidence are separate token counts; total serialized reader input and writer+reader generation tokens are also reported.',
            'Use the actual saved panel mixture, not a reweighted estimate of the natural dataset. Absent hop strata have no performance estimate.',
            'Gold-support oracle uses annotated source labels and is not a deployable baseline.'],
        'api_calls': 0, 'training_updates': 0}
    write(output/'results.json', result)
    lines = ['# Baseline evaluation', '', f"{len(records)} questions; role: {data['role']}. See selection.json for composition and passage protection.", '',
             '| Condition | Final PPL | Hop PPL | F1 | Evidence tokens |', '| --- | ---: | ---: | ---: | ---: |']
    for c, s in summaries['all'].items():
        lines.append(f"| {c} | {s['final_answer_ppl']:.3f} | {s['hop_average_ppl']:.3f} | {s['f1']:.2f} | {s['mean_evidence_tokens']:.0f} |")
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    return result
