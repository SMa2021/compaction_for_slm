"""Independent protocol configuration and interpretable NLL trade-off labels."""
from dataclasses import dataclass,field,fields
import math

from compaction_dpo.core import Config as LegacyConfig,ARMS,fingerprint,quality_preference


@dataclass
class Config(LegacyConfig):
    dataset:str='artifacts/compaction-dpo-pilot-20261121/data.json'
    output:str='artifacts/compaction-dpo-independent/run'
    rounds:int=2
    seed:int=20261123
    samples_per_arm:int=2
    max_pairs_per_source:int=1
    gradient_accumulation:int=4
    lambdas:dict=field(default_factory=lambda:{'judge':5.,'nll':0.})
    nll_length_price:float=1.
    rollout_sources_per_batch:int=8
    round_offset:int=5
    resume_checkpoint:str|None=None
    initial_dev_cache:str|None=None
    train_source_limit:int|None=None
    dev_source_limit:int|None=None

    def validate(self):
        # Reuse common numeric validation without the legacy protocol's
        # shared-regularizer constraint. Validate the actual independent values below.
        common={f.name:getattr(self,f.name) for f in fields(LegacyConfig)}
        LegacyConfig(**dict(common,lambdas={'judge':0.,'nll':0.})).validate()
        if set(self.lambdas)!=set(ARMS) or any(not math.isfinite(v) or v<0 for v in self.lambdas.values()):
            raise ValueError('Finite nonnegative arm-specific DPO coefficients required')
        if self.lambdas['nll']!=0: raise ValueError('NLL length is priced in labels; do not also penalize it inside DPO')
        if not math.isfinite(self.nll_length_price) or self.nll_length_price<0: raise ValueError('Invalid NLL length price')
        if type(self.rollout_sources_per_batch) is not int or self.rollout_sources_per_batch<1:
            raise ValueError('Positive rollout-source batch size required')
        if type(self.round_offset) is not int or self.round_offset<0: raise ValueError('Invalid round offset')
        if self.samples_per_arm!=2 or self.max_pairs_per_source!=1:
            raise ValueError('Independent protocol samples two candidates and compares their single pair per source/arm')
        for name in ('train_source_limit','dev_source_limit'):
            value=getattr(self,name)
            if value is not None and (type(value) is not int or value<1): raise ValueError('Invalid source limit')
        if self.memory_budget is not None: raise ValueError('This protocol uses soft length costs without a memory ceiling')
        return self


def nll_cost(nll,tokens,source_tokens,price):
    if not all(math.isfinite(v) for v in (nll,tokens,source_tokens,price)) or nll<0 or tokens<0 or source_tokens<=0 or price<0:
        raise ValueError('Invalid NLL/length/source/price')
    return nll+price*tokens/source_tokens


def nll_preference(a,b,nll_a,nll_b,source_tokens,price,margin):
    costs=[nll_cost(nll_a,a['tokens'],source_tokens,price),nll_cost(nll_b,b['tokens'],source_tokens,price)]
    result=quality_preference(a,b,-costs[0],-costs[1],margin)
    return dict(result,signal='negative_mean_answer_nll_minus_memory_ratio_cost',costs=costs,
        answer_nlls=[nll_a,nll_b],ratios=[a['tokens']/source_tokens,b['tokens']/source_tokens],price=price)


def select_records(data,cfg):
    result={k:list(v) for k,v in data['splits'].items()}
    for split,limit in [('train',cfg.train_source_limit),('dev',cfg.dev_source_limit)]:
        if limit is not None:
            result[split]=sorted(result[split],key=lambda r:fingerprint([cfg.seed,'source-selection',split,r['id']]))[:limit]
    return dict(data,splits=result)
