import copy
from dataclasses import dataclass,field
from pathlib import Path

from compaction_dpo.core import ARMS,read,sha,fingerprint
from compaction_dpo_independent.core import Config as IndependentConfig,nll_preference
from compaction_dpo_independent.labels import check_replay


@dataclass
class Config(IndependentConfig):
    parents:dict=field(default_factory=dict)
    answer_baseline_cache:str|None=None

    def validate(self):
        super().validate()
        if set(self.parents)!=set(ARMS): raise ValueError('Both arm parents are required')
        if self.resume_checkpoint or self.initial_dev_cache: raise ValueError('Use explicit per-arm parents')
        for arm,parent in self.parents.items():
            if set(parent)!={'checkpoint','dev','round_offset','replay'}: raise ValueError('Invalid parent specification')
            if type(parent['round_offset']) is not int or parent['round_offset']<1: raise ValueError('Invalid parent round')
            if not parent['checkpoint'] or not parent['dev'] or not isinstance(parent['replay'],list): raise ValueError('Missing parent artifacts')
        return self

    def arm_index(self,arm,phase): return self.parents[arm]['round_offset']+phase


def parent_evidence(cfg):
    result={}
    for arm,parent in cfg.parents.items():
        checkpoint=Path(parent['checkpoint']); directory=checkpoint.parent.parent
        manifest=read(directory.parent/'manifest.json'); summary=read(directory/'summary.json')
        if summary['global_round']!=parent['round_offset']: raise ValueError('Parent round does not match its checkpoint')
        if manifest['dataset_sha256']!=sha(cfg.dataset) or manifest['model_config']!=read(cfg.model_config):
            raise ValueError('Parent data/model changed')
        if any(sha(p)!=h for p,h in manifest['code'].items()): raise ValueError('Parent writer/reader runtime changed')
        dev=read(parent['dev'])
        if dev['policies'][arm]!=summary['updated_policies'][arm]: raise ValueError('Parent dev/checkpoint policy mismatch')
        result[arm]={'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
            'dev':parent['dev'],'dev_sha256':sha(parent['dev']),
            'round_offset':parent['round_offset'],'policy':dev['policies'][arm],
            'replay_files':{p:sha(p) for p in parent['replay']}}
    return result


def relabel_parent_pair(pair,arm,cfg,records):
    if pair.get('feedback_schema')!='independent-v1' or pair.get('arm')!=arm:
        raise ValueError('Only independent own-arm replay is accepted')
    if pair['source_id'] not in records: raise ValueError('Evaluation source in replay')
    if pair['round_created']>=cfg.parents[arm]['round_offset']: raise ValueError('Replay comes after the parent checkpoint')
    if any(pair[k]['origin']!=arm or not pair[k]['valid'] for k in ('a','b')): raise ValueError('Invalid replay provenance')
    result=copy.deepcopy(pair)
    result['lambdas']=dict(cfg.lambdas)
    if arm=='nll':
        a,b=result['a'],result['b']; scores=result['answer_nlls']
        result['labels'][arm]=nll_preference(a,b,scores[a['id']],scores[b['id']],
            records[pair['source_id']]['source_tokens'],cfg.nll_length_price,cfg.preference_margin)
        result['nll_length_price']=cfg.nll_length_price
    if result['labels'][arm]['winner'] is None: return None
    result['replay_origin']={'pair_id':pair['id'],'price':pair.get('nll_length_price'),
        'label':pair['labels'][arm],'round_created':pair['round_created']}
    result['id']=fingerprint(['parent-replay',arm,pair['id'],cfg.lambdas,cfg.nll_length_price if arm=='nll' else None])
    return check_replay(result,arm,cfg)


def parent_replay(cfg,records):
    result={a:[] for a in ARMS}; report={}
    for arm in ARMS:
        seen=set(); counts={'input':0,'accepted':0,'near_ties_dropped':0,'changed_winners':0}
        for path in cfg.parents[arm]['replay']:
            for pair in read(path):
                if pair['id'] in seen: raise ValueError('Duplicate parent replay')
                seen.add(pair['id']); counts['input']+=1
                revised=relabel_parent_pair(pair,arm,cfg,records)
                if revised is None: counts['near_ties_dropped']+=1;continue
                counts['accepted']+=1
                counts['changed_winners']+=revised['labels'][arm]['winner']!=pair['labels'][arm]['winner']
                result[arm].append(revised)
        report[arm]=counts
    return result,report
