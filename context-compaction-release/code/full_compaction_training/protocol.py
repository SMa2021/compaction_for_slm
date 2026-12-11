from dataclasses import dataclass, field
import math
import re

from compaction_dpo.core import fingerprint, parse_judge
from compaction_dpo_independent.core import Config as BaseConfig


@dataclass
class Config(BaseConfig):
    dataset: str = 'artifacts/full-compaction-20261125/data.json'
    output: str = 'artifacts/full-compaction-20261125/qwen'
    arm: str = 'qwen'
    rounds: int = 1
    round_offset: int = 0
    seed: int = 20261125
    epoch_sources: int = 250
    rollout_sources_per_batch: int = 8
    max_pairs_per_source: int = 1
    gradient_accumulation: int = 4
    replay_fraction: float = 0.
    lambdas: dict = field(default_factory=lambda: {'judge': 1., 'nll': 0.})
    nll_length_price: float = .1
    judge_max_tokens: int = 512
    provider: str = 'local'
    api_model: str = 'gpt-6-luna'
    api_key_env: str = 'OPENAI_API_KEY'
    api_key_file: str | None = None
    api_max_output_tokens: int = 4096
    api_reasoning_effort: str = 'low'
    api_timeout_seconds: int = 180
    api_prior_ledgers: list = field(default_factory=list)
    evaluation_time_ratio: float = .2

    def validate(self):
        super().validate()
        if self.arm not in ('qwen', 'gpt', 'nll'): raise ValueError('Unknown feedback arm')
        if self.provider != ('openai' if self.arm == 'gpt' else 'local'): raise ValueError('Wrong provider')
        if self.rounds != 1 or self.round_offset or self.replay_fraction or self.resume_checkpoint:
            raise ValueError('Fresh initialization and one pass, without replay or imported checkpoints')
        if type(self.epoch_sources) is not int or self.epoch_sources < 1: raise ValueError('Invalid epoch block')
        if self.arm == 'nll' and self.lambdas['judge'] != 0: raise ValueError('NLL length cost belongs only in its preference label')
        if not math.isfinite(self.evaluation_time_ratio) or not 0 < self.evaluation_time_ratio <= .2:
            raise ValueError('Evaluation/training ratio must be at most 1:5')
        return self


def blocks(ids, size=250):
    return [ids[i:i+size] for i in range(0, len(ids), size)]


def hop_targets(example):
    """H-1 oracle-conditioned local hops, followed by the original final question."""
    decomposition = example['question_decomposition']
    if len(decomposition) not in (2, 3, 4): raise ValueError('Unexpected hop count')
    prior = {}; targets = []; seen_ids = set()
    for index, hop in enumerate(decomposition):
        def replace(match):
            key = int(match.group(1))
            # MuSiQue includes the song title "#9 Dream". Out-of-range numbers are literal text.
            if key > len(decomposition): return match.group(0)
            if key not in prior: raise ValueError('Missing or forward hop reference')
            return prior[key]
        resolved = re.sub(r'#(\d+)', replace, hop['question'])
        if index < len(decomposition)-1:
            targets.append({'id': example['id'] + '/hop-' + str(hop['id']),
                'question': resolved, 'answers': [hop['answer'].strip()],
                'kind': 'oracle_conditioned_intermediate', 'hop_index': index+1})
        if not hop['answer'].strip() or hop['id'] in seen_ids: raise ValueError('Invalid hop annotation')
        # #1 is the first decomposition POSITION, not the dataset's single-hop QA id.
        prior[index+1] = hop['answer'].strip(); seen_ids.add(hop['id'])
    targets.append({'id': example['id'], 'question': example['question'],
        'answers': [example['answer'].strip()], 'kind': 'original_final', 'hop_index': len(decomposition)})
    if any(not t['answers'][0] for t in targets): raise ValueError('Empty hop answer')
    return targets


def judge_preference(judgment, a, b):
    """Valid indecision or order disagreement prefers shorter; broken output is not a label."""
    outputs = judgment.get('outputs', [])
    if len(outputs) != 2 or any(not attempts or attempts[-1].get('error') for attempts in outputs):
        return {'winner': None, 'signal': 'invalid_judgment'}
    try:
        forward, reverse = [parse_judge(attempts[-1]['text'])['preference'] for attempts in outputs]
    except (ValueError, TypeError, KeyError): return {'winner': None, 'signal': 'invalid_judgment'}
    reverse = {'A':'B', 'B':'A', 'TIE':'TIE', 'UNCERTAIN':'UNCERTAIN'}[reverse]
    if forward == reverse and forward in ('A', 'B'):
        return {'winner': (a if forward == 'A' else b)['id'], 'signal': 'consistent_quality_preference',
            'canonical_preferences': [forward, reverse]}
    shorter = a if a['tokens'] < b['tokens'] else b
    return {'winner': shorter['id'] if a['tokens'] != b['tokens'] else None,
        'signal': 'shorter_on_indecision_or_order_disagreement',
        'canonical_preferences': [forward, reverse], 'token_saving': abs(a['tokens']-b['tokens'])}


def mean_hop_nll(runtime, record, memory):
    questions = []
    for q in record['qas']:
        losses = []
        for target in q['hop_targets']:
            loss = runtime.qa_nll(dict(record, qas=[target]), memory)
            losses.append({'id': target['id'], 'kind': target['kind'], 'answer_nll': loss})
        questions.append({'id': q['id'], 'mean_hop_nll': sum(x['answer_nll'] for x in losses)/len(losses), 'hops': losses})
    return {'mean_nll': sum(q['mean_hop_nll'] for q in questions)/len(questions), 'questions': questions}


def validate_partition(data):
    from compaction_dpo.core import validate_data
    counts = validate_data(data)
    protected = set(data['provenance']['protected_question_ids'])
    train_qids = [q['id'] for r in data['splits']['train'] for q in r['qas']]
    if protected.intersection(train_qids) or len(train_qids) != len(set(train_qids)):
        raise ValueError('Repeated or held-out training question')
    for rows in data['splits'].values():
        for r in rows:
            for q in r['qas']:
                if len(q['hop_targets']) != q['hops']: raise ValueError('Wrong number of hop targets')
                if sum(t['kind']=='original_final' for t in q['hop_targets']) != 1:
                    raise ValueError('Final answer must occur once')
    if [r['id'] for r in data['splits']['train']] != data['provenance']['training_order']:
        raise ValueError('Changed common training order')
    return counts
