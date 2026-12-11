"""Run against the frozen original runtime from an isolated parent-1250 branch."""
import argparse
from collections import Counter
import math
from pathlib import Path

from compaction_dpo.core import read, write, sha, frozen_json, writer_messages
from feedback_revision.core import revised_label, strict_judge_preference, gap_weight, probe_metrics
from feedback_revision.modeling import WeightedTrainingMixin


class InspectionBoundary(Exception):
    pass


def fixed_probe(runtime, root, branch, variant, rule):
    import torch
    probe = root/'learning-diagnostics-20261127'
    output = branch/'fixed-probe'
    records = {r['id']: r for r in read(root/'data.json')['splits']['dev']}
    legacy = set(read(root/'data.json')['provenance']['legacy_dev_ids'])
    pairs = read(probe/'pairs.json')['pairs']
    arm = variant.split('-')[0]
    policy = runtime.adapter_digest('judge')
    runtime.model.set_adapter('judge')
    runtime.model.eval()
    pools = {'current1500': {}, 'base0': {}, 'parent750': {}, 'parent1000': {}, 'parent1250': {}}
    for name in [arm+'500'] + ([arm+'750'] if arm != 'nll' else []):
        pools[name] = {}
    for pair in pairs:
        pid = pair['id']
        path = output/'logps'/(pid+'.json')
        if path.exists():
            value = read(path)
            if value['policy'] != policy or value['pair_sha256'] != sha(probe/'pairs.json'):
                raise ValueError('Stale branch fixed-pair scores')
        else:
            rec = records[pair['source_id']]
            prefix = runtime.ids(*writer_messages(rec['source']))
            with torch.no_grad():
                logps = {c['id']: float(runtime._logp(prefix, runtime.memory_tokens(c['memory'])))
                         for c in (pair['a'], pair['b'])}
            value = {'policy': policy, 'pair_sha256': sha(probe/'pairs.json'), 'logps': logps}
            write(path, value)
        refs = read(probe/'references'/(pid+'.json'))['logps']
        pools['current1500'][pid] = value['logps']
        pools['base0'][pid] = refs
        pools['parent750'][pid] = read(root/'feedback-revision-20261128'/variant/'fixed-probe/logps'/(pid+'.json'))['logps']
        pools['parent1000'][pid] = read(root/'feedback-1000-20261129'/variant/'fixed-probe/logps'/(pid+'.json'))['logps']
        pools['parent1250'][pid] = read(root/'qwen-1250-20261201'/variant/'fixed-probe/logps'/(pid+'.json'))['logps']
        for name in pools:
            if name not in ('current1500', 'base0', 'parent750', 'parent1000', 'parent1250'):
                pools[name][pid] = read(probe/'scores'/name/(pid+'.json'))['logps']
        print('REVISION_PROBE_SCORED', variant, len(pools['current1500']), flush=True)
    summaries = {}
    for label_policy in ('original', 'revised'):
        summaries[label_policy] = {}
        for name, scored in pools.items():
            rows = []
            excluded = Counter()
            for pair in pairs:
                saved = read(probe/'labels'/arm/(pair['id']+'.json'))
                label = (strict_judge_preference(saved['judge'], pair['a'], pair['b'])
                         if label_policy == 'revised' and arm != 'nll' else saved['label'])
                if label['winner'] is None:
                    excluded[label['signal']] += 1
                    continue
                chosen = label['winner']
                rejected = pair['b']['id'] if chosen == pair['a']['id'] else pair['a']['id']
                refs = pools['base0'][pair['id']]
                logps = scored[pair['id']]
                margin = runtime.cfg.beta*((logps[chosen]-refs[chosen])-(logps[rejected]-refs[rejected]))
                ct = pair['a'] if chosen == pair['a']['id'] else pair['b']
                rt = pair['b'] if ct is pair['a'] else pair['a']
                lm = runtime.cfg.lambdas['judge']*(ct['tokens']-rt['tokens'])/records[pair['source_id']]['source_tokens']
                z = -margin-lm
                rows.append({'loss': max(z, 0.)+math.log1p(math.exp(-abs(z))),
                             'weight': gap_weight(abs(label['gap']), rule) if arm == 'nll' else 1.,
                             'accuracy': .5 if abs(margin) <= 1e-5 else float(margin > 0),
                             'margin': margin, 'signal': label['signal'],
                             'panel': 'legacy16' if pair['source_id'] in legacy else 'fresh48'})
            summaries[label_policy][name] = {'all': probe_metrics(rows),
                'by_panel': {p: probe_metrics([r for r in rows if r['panel'] == p]) for p in ('legacy16', 'fresh48')},
                'excluded': dict(excluded)}
    write(output/'results.json', {'policy': policy, 'summaries': summaries,
          'pairs_sha256': sha(probe/'pairs.json'),
          'interpretation': 'Use unweighted DPO loss for direct comparison; also report gap-weighted loss for both NLL variants. No new labels or training.'})
    write(output/'COMPLETE.json', {'results_sha256': sha(output/'results.json')})


def main():
    from full_compaction_training import engine
    from full_compaction_training.protocol import Config
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--inspect', action='store_true')
    args = parser.parse_args()
    phase = Path(args.phase)
    root = phase.parent
    variant = args.variant
    branch = phase/variant
    plan = read(phase/'plan.json')
    main_root = Path(__file__).resolve().parents[1]
    if any(sha(main_root/path) != expected for path, expected in plan['revision_source_hashes'].items()):
        raise ValueError('Revision code changed after its plan was frozen')
    rule = read(phase/'gap-rule.json')
    cfg = Config(**read(phase/'configs'/(variant+'.json'))).validate()
    first_commit = branch/'epoch-005/batch-000/COMPLETE.json'
    if args.inspect and first_commit.exists():
        return
    instances = []
    class Runtime(WeightedTrainingMixin, engine.Runtime):
        def __init__(self, config):
            super().__init__(config)
            instances.append(self)
    original_label, original_manifest = engine.label, engine.code_manifest
    original_evaluate, original_write = engine.evaluate, engine.write
    original_restore = engine.state.restore
    engine.Runtime = Runtime
    engine.label = lambda rt, rec, cs, config, index: revised_label(
        original_label, rt, rec, cs, config, index, variant, rule)
    def manifest(config):
        result = original_manifest(config)
        result.update(protocol='feedback-revision-parent1250-v1',
                      initialization='Create identical fresh runtime, then restore exact parent1250 adapter, Adam state and RNG from an isolated copy.',
                      feedback_revision=variant, revision_plan_sha256=sha(phase/'plan.json'),
                      revision_source_hashes=plan['revision_source_hashes'],
                      judge_ties='Keep consistent A/B quality preferences. Prefer strictly shorter only when BOTH orders explicitly say TIE. Discard UNCERTAIN and all disagreements.',
                      nll_weighting=rule if variant == 'nll-weighted' else 'Unit weights',
                      parent=plan['parents'][cfg.arm], validation_time_limit=None)
        return result
    engine.code_manifest = manifest
    def restore_and_verify(rt, path, restore_rng=True):
        result = original_restore(rt, path, restore_rng=restore_rng)
        if result['policy'] != read(Path(path).parent/'commit.json')['policy']:
            raise ValueError('Restored checkpoint policy differs from its commit')
        return result
    engine.state.restore = restore_and_verify
    engine.evaluate = lambda rt, data, path, shared, epoch, probe=False, available_seconds=None: original_evaluate(
        rt, data, path, shared, epoch, probe=probe, available_seconds=None)
    def write_and_inspect(path, value):
        path = Path(path)
        if path.name == 'summary.json' and path.parent.name.startswith('batch-'):
            labels = [read(p) for p in (path.parent/'labels').glob('*.json')]
            value = dict(value, explicit_tie_shorter_pairs=sum(
                p['labels']['judge']['signal'] == 'consistent_explicit_tie_shorter'
                for l in labels for p in l['accepted']),
                discarded_disagreement_pairs=sum(
                p['labels']['judge']['signal'] == 'discarded_disagreement_or_uncertainty'
                for l in labels for p in l['rejected']))
        original_write(path, value)
        if args.inspect and path == first_commit:
            raise InspectionBoundary()
    engine.write = write_and_inspect
    try:
        engine.run(cfg, through_epoch=5, api_budget=10.)
    except InspectionBoundary:
        write(branch/'INSPECTION_READY.json', {'first_new_batch_committed': True, 'sources_seen': 1258,
                                               'variant': variant, 'not_full_validation': True})
        return
    if read(branch/'progress.json')['last_source_index'] != 1500:
        raise ValueError('Branch did not stop exactly at 1500 sources')
    fixed_probe(instances[-1], root, branch, variant, rule)
    write(branch/'COMPLETE.json', {'dev_sha256': sha(branch/'epoch-005/dev.json'),
                                   'fixed_probe_sha256': sha(branch/'fixed-probe/results.json')})


if __name__ == '__main__':
    main()
