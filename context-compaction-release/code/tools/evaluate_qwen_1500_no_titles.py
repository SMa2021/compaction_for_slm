"""Writer-input-only title/number ablation on both saved 1500-source QA panels."""
import argparse
import copy
import math
from pathlib import Path
import statistics as st
import sys

# Prefer the unchanged scientific runtime in the process working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path.cwd()))

from compaction_dpo.core import read, write, sha, fingerprint, frozen_json, writer_messages
from tools.ablate_nll_source_headings import strip_source_headings

NAME = 'no-titles-qwen1500-20261203'


def strip_record(record):
    stripped, removed = strip_source_headings(record['source'], len(record['paragraph_hashes']))
    writer = copy.deepcopy(record)
    writer['source'] = stripped
    if writer['qas'] != record['qas'] or len(removed) != len(record['paragraph_hashes']):
        raise ValueError('Title ablation changed questions or missed headings')
    return writer, removed


def panel_definitions(root):
    parent = root/'qwen-1500-20261202'
    return {'primary64': {'data': parent/'data.json',
                         'baseline': parent/'qwen-strict/epoch-005/dev.json', 'epoch': 5},
            'additional96': {'data': parent/'additional-validation/data.json',
                             'baseline': parent/'additional-validation/qwen1500/epoch-000/dev.json', 'epoch': 0}}


def prepare(root):
    root = Path(root).resolve()
    output = root/NAME
    output.mkdir(parents=True, exist_ok=True)
    parent = root/'qwen-1500-20261202'
    if read(parent/'COMPLETE.json')['results_sha256'] != sha(parent/'results.json'):
        raise ValueError('Titled parent phase is not verified complete')
    panels = panel_definitions(root)
    protected = {str(parent/f): sha(parent/f) for f in ('results.json', 'COMPLETE.json', 'plan.json',
        'qwen-strict/progress.json', 'qwen-strict/manifest.json', 'qwen-strict/epoch-005/checkpoint/training.pt')}
    for name, expected in read(parent/'qwen-strict/manifest.json')['code'].items():
        path = Path(name).resolve()
        if sha(path) != expected:
            raise ValueError('Scientific runtime differs from the titled run: '+name)
        protected[str(path)] = expected
    counts = {}
    expected_policy = read(panels['primary64']['baseline'])['policy']
    for name, definition in panels.items():
        data, baseline = read(definition['data']), read(definition['baseline'])
        original = {r['source_id']: r for r in baseline['records']}
        records = data['splits']['dev']
        expected_count = 64 if name == 'primary64' else 96
        if len(records) != expected_count or set(original) != {r['id'] for r in records} or baseline['policy'] != expected_policy:
            raise ValueError('Unmatched source panels or checkpoint')
        for record in records:
            writer, removed = strip_record(record)
            counts[name+'/'+record['id']] = len(removed)
            case = output/name/'cases'/fingerprint(record['id'])
            case.mkdir(parents=True, exist_ok=True)
            path = case/'writer-input.txt'
            if path.exists() and path.read_text() != writer['source']:
                raise ValueError('Cached ablated writer input changed')
            path.write_text(writer['source'])
            frozen_json(case/'removed-headings.json', removed)
        protected.update({str(definition[k]): sha(definition[k]) for k in ('data', 'baseline')})
    manifest = {'protocol': 'qwen1500-writer-no-titles-v1', 'policy': expected_policy,
        'checkpoint': str(parent/'qwen-strict/epoch-005/checkpoint/training.pt'),
        'protected_files': protected, 'sources': 160, 'paragraph_counts': counts,
        'evaluator_sha256': sha(__file__), 'stripper_sha256': sha(Path(sys.modules[strip_source_headings.__module__].__file__)),
        'intervention': 'Remove complete [number] title header lines from writer input only. Preserve body text, order and separators exactly. Keep no standalone paragraph numbers.',
        'unchanged': ['Qwen1500 LoRA', 'synopsis prompt', 'greedy decoding', 'thinking disabled',
                      'evaluation seed/round', 'original question-aware R512 including its titles',
                      'frozen reader/reference', 'final/hop NLL and answer scoring'],
        'denominator': 'Use original titled source tokens for paired retention comparison; also report ablated writer-input token ratio.',
        'inference_only': True, 'training': 'No training, optimizer steps or adapter exports.', 'api_calls_expected': 0}
    frozen_json(output/'manifest.json', manifest)
    write(output/'preflight-inputs.json', {'passed': True, 'sources_checked': 160,
        'paragraph_count_values': sorted(set(counts.values())), 'bodies_and_source_order_preserved': True})
    print('NO_TITLES_1500_INPUT_PREFLIGHT_PASSED', 160, flush=True)
    return root, output, manifest, panels


def add_input_metrics(result, additional=False):
    if additional:
        for row in result['records']:
            row['panel'] = 'additional96'
        result['summary']['by_panel'] = {'additional96': dict(result['summary']['all'])}
    def augment(metrics, rows):
        if rows:
            metrics['mean_memory_writer_input_ratio'] = st.mean(r['memory_tokens']/r['writer_input_tokens'] for r in rows)
            metrics['mean_writer_input_tokens'] = st.mean(r['writer_input_tokens'] for r in rows)
    rows = result['records']
    augment(result['summary']['all'], rows)
    for name, value in result['summary']['by_panel'].items():
        augment(value, [r for r in rows if r['panel'] == name])
    for h, value in result['summary']['by_hop'].items():
        augment(value, [r for r in rows if r['hops'] == int(h)])
    result['scope'] = 'Inference-only title/number ablation: '+('additional96 development panel' if additional else 'original dev64, with fresh48 and legacy16 separate')
    result['writer_input'] = 'Passage bodies with all [number] title header lines removed; no paragraph numbering remains.'
    return result


def run(root):
    from compaction_dpo.modeling import Runtime
    from compaction_dpo.data import paragraph_groups
    from full_compaction_training.protocol import Config
    from full_compaction_training import engine
    from full_compaction_training.data import attach_retrieval
    from judge_training import state
    from tools.rotate_compaction_blocks import paired_comparison
    root, output, manifest, panels = prepare(root)
    def protect():
        if any(sha(p) != h for p, h in manifest['protected_files'].items()) or sha(__file__) != manifest['evaluator_sha256']:
            raise ValueError('Protected inputs, checkpoint or evaluator changed')
        if sha(Path(sys.modules[strip_source_headings.__module__].__file__)) != manifest['stripper_sha256']:
            raise ValueError('Title removal implementation changed')
    def status(**fields):
        write(output/'status.json', fields)
        write(root/'active-phase.json', dict(phase=NAME, status_file=str(output/'status.json'), **fields))
    try:
        protect()
        if (output/'COMPLETE.json').exists():
            return
        status(state='loading_checkpoint', checkpoint_sources=1500)
        cfg = Config(**dict(read(root/'qwen-1500-20261202/qwen-strict/manifest.json')['config'], output=str(output))).validate()
        runtime = Runtime(cfg)
        if state.restore(runtime, manifest['checkpoint'], restore_rng=False)['policy'] != manifest['policy']:
            raise ValueError('Wrong ablation checkpoint')
        data_sets = {n: read(d['data']) for n, d in panels.items()}
        baselines = {n: read(d['baseline']) for n, d in panels.items()}
        preflight = {}
        status(state='reader_preflight', checkpoint_sources=1500)
        for name, data in data_sets.items():
            rec = attach_retrieval(data['splits']['dev'][0], root)
            base = next(r for r in baselines[name]['records'] if r['source_id'] == rec['id'])
            memory = base['generation']['memory'] if base['generation']['valid'] else ''
            value = runtime.qa_nll(rec, memory)
            if not math.isclose(value, base['final_answer_nll'], abs_tol=1e-5):
                raise ValueError('Frozen reader failed to reproduce the titled baseline')
            preflight[name] = {'reader_nll_reproduced': True, 'source_id': rec['id']}
        frozen_json(output/'preflight-reader.json', preflight)
        original_generate, original_write = runtime.generate_memory, engine.write
        active, metadata = {}, {}
        def generate(arm, record, round_index, sample_index, evaluation=False):
            writer, removed = strip_record(record)
            writer['source_tokens'] = len(runtime.tok.encode(writer['source'], add_special_tokens=False))
            case = output/active['name']/'cases'/fingerprint(record['id'])
            path = case/'generation.json'
            prefix = fingerprint(runtime.ids(*writer_messages(writer['source'])))
            if path.exists():
                generation = read(path)
                if generation['policy_sha256'] != manifest['policy'] or generation['attempts'][0]['prefix_sha256'] != prefix:
                    raise ValueError('Stale no-title generation cache')
            else:
                print('NO_TITLES_1500_GENERATE', active['name'], record['id'], flush=True)
                generation = original_generate(arm, writer, round_index, sample_index, evaluation=evaluation)
                write(path, generation)
            (case/'generated-summary.txt').write_text(generation['memory'])
            (case/'summary-used-by-reader.txt').write_text(generation['memory'] if generation['valid'] else '')
            return generation
        runtime.generate_memory = generate
        def write_ablation(path, value):
            path = Path(path)
            if path.parent.name == 'dev-cache' and 'generation' in value:
                info = metadata[value['source_id']]
                value.update(info)
                if active['name'] == 'additional96':
                    value['panel'] = 'additional96'
                status(state='evaluating', panel=active['name'], completed=len(list(path.parent.glob('*.json')))+1,
                       total=active['total'])
            if path.name == 'dev.json' and 'records' in value:
                add_input_metrics(value, additional=active['name'] == 'additional96')
            original_write(path, value)
        engine.write = write_ablation
        results = {}
        for name, definition in panels.items():
            data = data_sets[name]
            active.update(name=name, total=len(data['splits']['dev']))
            originals = {r['source_id']: r for r in baselines[name]['records']}
            for rec in data['splits']['dev']:
                writer, removed = strip_record(rec)
                metadata[rec['id']] = {'writer_input_sha256': fingerprint(writer['source']),
                    'original_source_sha256': fingerprint(rec['source']), 'removed_heading_count': len(removed),
                    'writer_input_tokens': len(runtime.tok.encode(writer['source'], add_special_tokens=False))}
                cached = output/name/('epoch-%03d'%definition['epoch'])/'dev-cache'/(fingerprint(rec['id'])+'.json')
                if cached.exists():
                    row = read(cached)
                    if any(row.get(k) != v for k, v in metadata[rec['id']].items()) or fingerprint(row['retrieval_only']) != fingerprint(originals[rec['id']]['retrieval_only']):
                        raise ValueError('Cached intervention input or baseline changed')
            status(state='evaluating', panel=name, total=active['total'])
            current = engine.evaluate(runtime, data, output/name, root, definition['epoch'], available_seconds=None)
            if len(current['records']) != active['total'] or current['policy'] != manifest['policy']:
                raise ValueError('Incomplete ablation')
            rows = {r['source_id']: r for r in current['records']}
            if any(fingerprint(r['retrieval_only']) != fingerprint(originals[s]['retrieval_only']) for s, r in rows.items()):
                raise ValueError('Reader retrieval-only baseline changed')
            records = {r['id']: r for r in data['splits']['dev']}
            subsets = [('all', list(records))]+[
                ('hop'+str(h), [s for s, rec in records.items() if rec['metadata']['hops'] == h]) for h in (2, 3, 4)]
            if name == 'primary64':
                subsets += [('legacy16', data['provenance']['legacy_dev_ids']), ('fresh48', data['provenance']['fresh_dev_ids'])]
            comparisons = {}
            for subset, ids in subsets:
                groups = [[r['id'] for r in g] for g in paragraph_groups([records[s] for s in ids])]
                comparisons[subset] = paired_comparison({s: rows[s] for s in ids}, {s: originals[s] for s in ids}, groups, 20261203)
            results[name] = {'with_titles': baselines[name]['summary'], 'without_titles': current['summary'],
                             'paired_without_minus_with': comparisons, 'records': current['records']}
            write(output/name/'results.json', results[name])
            protect()
        if runtime.adapter_digest('judge') != manifest['policy']:
            raise ValueError('Inference changed writer weights')
        write(output/'results.json', {'checkpoint_sources': 1500, 'policy': manifest['policy'], 'panels': results,
                                     'inference_only': True, 'writer_weights_unchanged': True, 'api_calls': 0})
        protect()
        write(output/'COMPLETE.json', {'results_sha256': sha(output/'results.json'), 'sources': 160,
                                       'protected_files_unchanged': True})
        status(state='complete', sources=160)
    except Exception as error:
        status(state='needs_attention', error_type=type(error).__name__)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--root', default='artifacts/full-compaction-20261125')
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else run)(Path(args.root))
