from dataclasses import dataclass,field
from pathlib import Path
from compaction_dpo.core import read,sha
from compaction_dpo_independent.core import Config as BaseConfig


@dataclass
class Config(BaseConfig):
    parent_checkpoint:str='artifacts/compaction-dpo-branches-20261123/run/round-000/checkpoint/training.pt'
    parent_dev:str='artifacts/compaction-dpo-branches-20261123/run/round-000/dev.json'
    provider:str='local'
    api_model:str|None=None
    api_key_env:str|None=None
    api_key_file:str|None=None
    api_max_output_tokens:int=4096
    api_reasoning_effort:str='low'
    api_timeout_seconds:int=180
    api_prior_ledgers:list[str]=field(default_factory=list)
    prefer_shorter_on_tie:bool=False

    def validate(self):
        super().validate()
        if self.provider not in ('local','openai','digitalocean'):raise ValueError('Unsupported judge provider')
        if self.provider!='local' and not self.api_model:raise ValueError('External judge model required')
        if self.api_reasoning_effort not in ('low','medium','high'):raise ValueError('Fixed reasoning effort required')
        if self.api_max_output_tokens<512 or self.api_timeout_seconds<1:raise ValueError('Invalid API allowance')
        if type(self.prefer_shorter_on_tie) is not bool:raise ValueError('Boolean tie setting required')
        if not isinstance(self.api_prior_ledgers,list) or any(not isinstance(p,str) for p in self.api_prior_ledgers):raise ValueError('Explicit prior ledger paths required')
        if len(set(self.api_prior_ledgers))!=len(self.api_prior_ledgers):raise ValueError('Duplicate prior API ledger')
        if str(Path(self.output)/'api-ledger.json') in self.api_prior_ledgers:raise ValueError('Cannot count own API ledger as prior spending')
        if self.api_key_file and any(p=='.env' or p.startswith('.env.') for p in Path(self.api_key_file).parts):
            raise ValueError('.env credentials are prohibited')
        if self.resume_checkpoint or self.initial_dev_cache:raise ValueError('Use explicit selected-judge parent')
        return self


def parent_metadata(cfg):
    checkpoint=Path(cfg.parent_checkpoint);directory=checkpoint.parent.parent
    from compaction_dpo.engine import verify_completion
    verify_completion(directory)
    parent=read(directory.parent/'manifest.json');summary=read(directory/'summary.json');dev=read(cfg.parent_dev)
    if parent['dataset_sha256']!=sha(cfg.dataset) or parent['model_config']!=read(cfg.model_config):raise ValueError('Changed parent data/model')
    archive=directory.parent.parent/'source-snapshot'
    for p,h in parent['code'].items():
        if sha(p)==h:continue
        # The training orchestration can evolve, but its archived parent must remain verifiable.
        # Writer, reader, reference, tokenizer and scoring implementations must stay identical.
        if not p.startswith('judge_training/') or not (archive/p).is_file() or sha(archive/p)!=h:
            raise ValueError('Changed parent writer/reader runtime or unverifiable archived trainer')
    parent_round=summary['global_round'] if 'global_round' in summary else summary['global_rounds']['judge']
    policy=summary['updated_policy'] if 'updated_policy' in summary else summary['updated_policies']['judge']
    dev_policy=dev['policy'] if 'policy' in dev else dev['policies']['judge']
    if parent_round!=cfg.round_offset:raise ValueError('Wrong selected parent round')
    if policy!=dev_policy:raise ValueError('Parent dev has wrong policy')
    return {'checkpoint':cfg.parent_checkpoint,'checkpoint_sha256':sha(checkpoint),'dev':cfg.parent_dev,
        'dev_sha256':sha(cfg.parent_dev),'policy_digest':dev_policy,'global_round':cfg.round_offset}


def parent_dev_rows(parent):
    return [r for r in parent['records'] if r.get('arm','judge')=='judge' and r.get('variant','with_headings')=='with_headings']


def parent_dev_summary(parent):
    return parent['summary']['with_headings'] if 'policy' in parent else parent['summary']['judge']
