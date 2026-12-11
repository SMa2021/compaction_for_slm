"""Consistent quality ties can supply an explicit preference for a shorter memory."""
from compaction_dpo_independent.labels import label_arm as original_label,check_replay as original_replay


TIE_POLICY='consistent-quality-tie-prefer-strictly-shorter-v1'


def resolve_tie(pair):
    if not pair['judge']['valid'] or pair['judge']['preference']!='TIE':return pair
    a,b=pair['a'],pair['b']
    if a['tokens']==b['tokens']:return pair
    winner=a if a['tokens']<b['tokens'] else b
    pair['labels']['judge']={'winner':winner['id'],'preference':'TIE','signal':'consistent_quality_tie_shorter',
        'quality_preference':'TIE','token_saving':abs(a['tokens']-b['tokens'])}
    return pair


def label_arm(runtime,record,candidates,arm,index,cfg):
    result=original_label(runtime,record,candidates,arm,index,cfg)
    if not cfg.prefer_shorter_on_tie:return result
    if arm!='judge':raise ValueError('Tie-shorter continuation trains only the judge arm')
    pairs=result['accepted']+result['rejected'];accepted=[];rejected=[]
    for pair in pairs:
        pair['tie_policy']=TIE_POLICY
        resolve_tie(pair)
        (accepted if pair['labels']['judge']['winner'] is not None else rejected).append(pair)
    result.update(accepted=accepted,rejected=rejected,
        tie_shorter_accepted=sum(p['labels']['judge'].get('signal')=='consistent_quality_tie_shorter' for p in accepted))
    return result


def check_replay(pair,arm,cfg):
    original_replay(pair,arm,cfg)
    expected=TIE_POLICY if cfg.prefer_shorter_on_tie else None
    if pair.get('tie_policy')!=expected:raise ValueError('Replay tie policy differs; never import unrelabelled preferences')
    if pair['labels'][arm].get('signal')=='consistent_quality_tie_shorter':
        a,b=pair['a'],pair['b'];shorter=a if a['tokens']<b['tokens'] else b
        if not pair['judge']['valid'] or pair['judge']['preference']!='TIE' or a['tokens']==b['tokens'] or pair['labels'][arm]['winner']!=shorter['id']:
            raise ValueError('Invalid quality-tie shortening preference')
    return pair
