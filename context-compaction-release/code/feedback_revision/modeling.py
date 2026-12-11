"""Original sequential DPO backward with a scalar weight per complete pair."""
import math
import random

from .core import weighted_dpo_terms


class WeightedTrainingMixin:
    def train_pairs(self, arm, pairs, records, round_index):
        import torch
        from compaction_dpo.core import ARMS, writer_messages, ratio_margin
        self.model.set_adapter(arm)
        self.model.train()
        opt = self.optimizers[arm]
        before = self.adapter_digest(arm)
        other = next(a for a in ARMS if a != arm)
        other_before = self.adapter_digest(other)
        order = list(pairs)
        random.Random(self.cfg.seed+round_index).shuffle(order)
        stats, steps = [], []
        for epoch in range(self.cfg.epochs_per_round):
            for start in range(0, len(order), self.cfg.gradient_accumulation):
                batch = order[start:start+self.cfg.gradient_accumulation]
                opt.zero_grad(set_to_none=True)
                for pair in batch:
                    rec = records[pair['source_id']]
                    prefix = self.ids(*writer_messages(rec['source'], self.cfg.memory_budget))
                    winner = pair['labels'][arm]['winner']
                    chosen = pair['a'] if pair['a']['id'] == winner else pair['b']
                    rejected = pair['b'] if chosen is pair['a'] else pair['a']
                    ct, rt = self.memory_tokens(chosen['memory']), self.memory_tokens(rejected['memory'])
                    refc, refr = pair['references'][chosen['id']], pair['references'][rejected['id']]
                    penalty = pair.get('lambdas', self.cfg.lambdas)[arm]
                    length_margin = ratio_margin(chosen['tokens'], rejected['tokens'], rec['source_tokens'], penalty)
                    weight = pair.get('training_weight', 1.)
                    with torch.no_grad():
                        current_c, current_r = self._logp(prefix, ct), self._logp(prefix, rt)
                        loss, coefficient, unweighted = weighted_dpo_terms(
                            current_c, current_r, refc, refr, self.cfg.beta, length_margin, weight)
                    if not torch.isfinite(loss):
                        raise RuntimeError('Nonfinite weighted DPO loss')
                    # Divide by the number of pairs, not by the sum of confidence weights.
                    (-coefficient*self._logp(prefix, ct)/len(batch)).backward()
                    (coefficient*self._logp(prefix, rt)/len(batch)).backward()
                    stats.append({'epoch': epoch, 'pair_id': pair['id'], 'loss': float(loss),
                                  'unweighted_loss': float(unweighted), 'training_weight': weight,
                                  'chosen_id': chosen['id'], 'rejected_id': rejected['id'],
                                  'length_delta': (chosen['tokens']-rejected['tokens'])/rec['source_tokens'],
                                  'length_penalty': penalty, 'length_margin': length_margin,
                                  'chosen_current_logp': float(current_c), 'rejected_current_logp': float(current_r)})
                gradients = [p.grad for p in self.parameters[arm] if p.grad is not None]
                if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                    raise RuntimeError('Missing/nonfinite weighted LoRA gradient')
                norm = torch.nn.utils.clip_grad_norm_(self.parameters[arm], self.cfg.max_grad_norm)
                if not torch.isfinite(norm) or norm <= 0:
                    raise RuntimeError('Zero/nonfinite weighted gradient norm')
                steps.append({'pairs': len(batch), 'mean_weight': sum(p.get('training_weight', 1.) for p in batch)/len(batch),
                              'gradient_norm_before_clipping': float(norm)})
                opt.step()
                opt.zero_grad(set_to_none=True)
        after = self.adapter_digest(arm)
        if before == after:
            raise RuntimeError('Adapter did not change')
        if self.adapter_digest(other) != other_before:
            raise RuntimeError('Inactive adapter modified')
        return {'arm': arm, 'pairs': len(pairs), 'microsteps': len(stats),
                'updates': self.cfg.epochs_per_round*math.ceil(len(order)/self.cfg.gradient_accumulation),
                'before_sha256': before, 'after_sha256': after, 'inactive_adapter_unchanged': True,
                'losses': stats, 'steps': steps}
