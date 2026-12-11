"""Pure preference rules; calibration uses prior training labels only."""
import math
import statistics as st

from compaction_dpo.core import parse_judge


def strict_judge_preference(judgment, a, b):
    outputs = judgment.get('outputs', [])
    if len(outputs) != 2 or any(not o or o[-1].get('error') for o in outputs):
        return {'winner': None, 'signal': 'invalid_judgment'}
    try:
        forward, reverse = [parse_judge(o[-1]['text'])['preference'] for o in outputs]
        reverse = {'A': 'B', 'B': 'A', 'TIE': 'TIE', 'UNCERTAIN': 'UNCERTAIN'}[reverse]
    except (ValueError, TypeError, KeyError):
        return {'winner': None, 'signal': 'invalid_judgment'}
    verdict = {'winner': None, 'canonical_preferences': [forward, reverse]}
    if forward == reverse and forward in ('A', 'B'):
        verdict.update(winner=(a if forward == 'A' else b)['id'],
                       signal='consistent_quality_preference')
    elif forward == reverse == 'TIE':
        shorter = a if a['tokens'] < b['tokens'] else b
        verdict.update(winner=shorter['id'] if a['tokens'] != b['tokens'] else None,
                       signal='consistent_explicit_tie_shorter',
                       token_saving=abs(a['tokens']-b['tokens']))
    else:
        verdict['signal'] = 'discarded_disagreement_or_uncertainty'
    return verdict


def calibrate_gaps(gaps):
    if not gaps or any(not math.isfinite(g) or g <= 0 for g in gaps):
        raise ValueError('Positive finite prior-training gaps required')
    median = st.median(gaps)
    normalizer = st.mean(min(g/median, 2.) for g in gaps)
    ordered = sorted(gaps)
    return {'pairs': len(gaps), 'median_cost_gap': median, 'raw_cap': 2.,
            'normalizer': normalizer, 'maximum_weight': 2./normalizer,
            'quantiles': {str(q): ordered[int(q*(len(ordered)-1))]
                          for q in (.1, .25, .5, .75, .9)},
            'formula': 'min(abs(adjusted_cost_A-adjusted_cost_B)/median_training_gap,2)/fixed_training_normalizer',
            'batch_reweighting': 'Mean weighted losses over pair count; never divide by the batch sum of weights.',
            'filter': 'Retain the existing adjusted-gap <= 0.001 rejection; no additional hard filter.'}


def gap_weight(gap, rule):
    if not math.isfinite(gap) or gap < 0:
        raise ValueError('Invalid preference score gap')
    return min(gap/rule['median_cost_gap'], rule['raw_cap'])/rule['normalizer']


def weighted_dpo_terms(chosen, rejected, refc, refr, beta, length_margin, weight):
    from compaction_dpo.modeling import dpo_terms
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('Invalid pair weight')
    loss, coefficient = dpo_terms(chosen, rejected, refc, refr, beta, length_margin)
    return loss*weight, coefficient*weight, loss


def revised_label(delegate, runtime, record, candidates, cfg, index, variant, rule):
    result = delegate(runtime, record, candidates, cfg, index)
    pairs = result['accepted'] + result['rejected']
    result['accepted'], result['rejected'] = [], []
    for pair in pairs:
        if variant.endswith('-strict'):
            pair['labels']['judge'] = strict_judge_preference(pair['judge'], pair['a'], pair['b'])
        label = pair['labels']['judge']
        pair['training_weight'] = (gap_weight(abs(label['gap']), rule)
                                   if variant == 'nll-weighted' and label['winner'] is not None else 1.)
        pair['feedback_revision'] = variant
        result['accepted' if label['winner'] is not None else 'rejected'].append(pair)
    return result


def probe_metrics(rows):
    if not rows:
        return {'pairs': 0}
    return {'pairs': len(rows), 'dpo_loss': st.mean(r['loss'] for r in rows),
            'weighted_dpo_loss': st.mean(r['loss']*r['weight'] for r in rows),
            'reference_relative_accuracy': st.mean(r['accuracy'] for r in rows),
            'reference_relative_margin': st.mean(r['margin'] for r in rows),
            'by_signal': {s: {'pairs': sum(r['signal'] == s for r in rows),
                             'dpo_loss': st.mean(r['loss'] for r in rows if r['signal'] == s),
                             'accuracy': st.mean(r['accuracy'] for r in rows if r['signal'] == s)}
                          for s in sorted({r['signal'] for r in rows})}}
