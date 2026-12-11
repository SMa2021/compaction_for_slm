"""No cross-arm candidates, labels, eligibility gates or replay."""
from compaction_dpo.core import fingerprint,writer_messages,make_pairs,judge_label
from .core import nll_cost,nll_preference


def label_arm(runtime,record,candidates,arm,index,cfg):
    if any(c['origin']!=arm or c['source_id']!=record['id'] for c in candidates):
        raise ValueError('Foreign candidate in independent arm')
    valid=[c for c in candidates if c['valid']]
    baseline=runtime.qa_nll(record,'') if arm=='nll' else None
    scores={c['id']:runtime.qa_nll(record,c['memory']) for c in valid} if arm=='nll' else {}
    selected=make_pairs(valid,record['id'],index,cfg.seed,1)
    prefix=runtime.ids(*writer_messages(record['source'],cfg.memory_budget))
    references={c['id']:runtime.reference_logp(prefix,runtime.memory_tokens(c['memory']))
                for c in valid if any(c['id'] in (a['id'],b['id']) for a,b in selected)}
    accepted=[]; rejected=[]
    for a,b in selected:
        judge=runtime.judge_pair(record,a,b) if arm=='judge' else None
        if arm=='judge':
            label=judge_label(a,b,judge['preference']) if judge['valid'] else {'winner':None,'signal':'invalid_judge'}
        else:
            label=nll_preference(a,b,scores[a['id']],scores[b['id']],record['source_tokens'],cfg.nll_length_price,cfg.preference_margin)
        pair={'feedback_schema':'independent-v1','id':fingerprint(['independent',arm,index,record['id'],a['id'],b['id']]),
            'arm':arm,'source_id':record['id'],'round_created':index,'a':a,'b':b,'labels':{arm:label},
            'judge':judge,'answer_nlls':scores,'retrieval_only_nll':baseline,
            'references':{c['id']:references[c['id']] for c in (a,b)},'lambdas':dict(cfg.lambdas),
            'nll_length_price':cfg.nll_length_price if arm=='nll' else None}
        (accepted if label['winner'] is not None else rejected).append(pair)
    costs=[nll_cost(scores[c['id']],c['tokens'],record['source_tokens'],cfg.nll_length_price) for c in valid] if arm=='nll' else []
    return {'arm':arm,'source_id':record['id'],'candidate_ids':[c['id'] for c in candidates],
        'valid_candidates':len(valid),'accepted':accepted,'rejected':rejected,
        'retrieval_only_nll':baseline,'answer_nlls':scores,
        'empty_baseline_would_win':bool(costs and baseline<min(costs)),
        'empty_is_training_candidate':False}


def check_replay(pair,arm,cfg):
    if pair.get('feedback_schema')!='independent-v1' or pair.get('arm')!=arm:
        raise ValueError('Independent replay requires the same arm and protocol')
    if any(pair[k]['origin']!=arm for k in ('a','b')): raise ValueError('Foreign replay origin')
    if pair['lambdas']!=cfg.lambdas: raise ValueError('Changed DPO price requires a new replay protocol')
    if arm=='nll' and pair['nll_length_price']!=cfg.nll_length_price:
        raise ValueError('Changed NLL price requires relabeling, never reuse stale labels')
    return pair
