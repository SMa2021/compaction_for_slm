"""Prior-use audit and explicit, immutable project-test sampling."""
import copy
import json
from pathlib import Path
import zipfile

from compaction_dpo.core import read, write, sha, frozen_json, fingerprint
from clean_test_baselines.protocol import select_panel, passage_hashes, CONDITIONS

FULL = Path('artifacts/full-compaction-20261125')
DATA = Path('/home/gpuworker2/slm-compaction-baselines/data/musique')


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def prior_use():
    latest = FULL/'qwen-1500-20261202'
    current = read(latest/'data.json')
    sources = current['splits']['train'][:1500]+current['splits']['dev']+current['splits']['test']
    sources += read(latest/'additional-validation/data.json')['splits']['dev']
    excluded = {q['id'] for r in sources for q in r['qas']}
    seen = {p for r in sources for p in r['paragraph_hashes']}
    bundles = {fingerprint(sorted(r['paragraph_hashes'])) for r in sources}
    trained = {p for r in current['splits']['train'][:1500] for p in r['paragraph_hashes']}
    inputs = {str(latest/'data.json'): sha(latest/'data.json'),
              str(latest/'additional-validation/data.json'): sha(latest/'additional-validation/data.json')}
    def raw_examples(path):
        if not path.exists():
            raise ValueError('Required prior-use audit input missing: '+str(path))
        inputs[str(path)] = sha(path)
        examples = read(path)
        for e in examples:
            excluded.add(e['id'])
            ph = passage_hashes(e)
            seen.update(ph)
            bundles.add(fingerprint(sorted(ph)))
    for name in ('hop-memory-pilot-v1/musique/panel.json', 'hop-memory-pilot-v2/musique/panel.json',
                 'hop-memory-expanded-20261119-v1/panel.json'):
        raw_examples(Path('artifacts')/name)
    pool = Path('artifacts/hop-memory-expanded-20261119-v1/pool.json')
    inputs[str(pool)] = sha(pool)
    excluded.update(e['id'] for e in read(pool))
    scores = Path('artifacts/hop-memory-expanded-20261119-v1/question-only.jsonl')
    inputs[str(scores)] = sha(scores)
    excluded.update(e['id'] for e in load_jsonl(scores))
    old = Path('artifacts/compaction-dpo-pilot-20261121/data.json')
    inputs[str(old)] = sha(old)
    for records in read(old)['splits'].values():
        for rec in records:
            excluded.update(q['id'] for q in rec['qas'])
            seen.update(rec['paragraph_hashes'])
            bundles.add(fingerprint(sorted(rec['paragraph_hashes'])))
    for name in ('b4-prompt-search', 'b4-token-target-calibration'):
        path = Path('/home/gpuworker2/slm-memory-experiments/artifacts')/name/'manifest.json'
        inputs[str(path)] = sha(path)
        m = read(path)
        excluded.update(m['optimization_ids'])
        excluded.update(m['selection_ids'])
    # The entire official dev split was already used in the original reader study.
    dev_path = DATA/'musique_ans_v1.0_dev.jsonl'
    inputs[str(dev_path)] = sha(dev_path)
    for e in load_jsonl(dev_path):
        excluded.add(e['id'])
        ph = passage_hashes(e)
        seen.update(ph)
        bundles.add(fingerprint(sorted(ph)))
    return current, excluded, seen, trained, bundles, inputs


def official_test_schema():
    archive = DATA/'musique_v1.0.zip'
    with zipfile.ZipFile(archive) as z:
        name = 'data/musique_ans_v1.0_test.jsonl'
        with z.open(name) as stream:
            first = json.loads(stream.readline())
    return {'archive_sha256': sha(archive), 'member': name, 'keys': list(first),
            'reference_answers_present': isinstance(first.get('answer'), str),
            'hop_decompositions_present': bool(first.get('question_decomposition')),
            'meaning': 'The downloaded official test member is unlabeled. This project test uses never-used labeled training questions instead.'}


def audit_availability(output):
    from collections import Counter
    output = Path(output)
    _, excluded, seen, trained, bundles, inputs = prior_use()
    counts = {mode: Counter() for mode in ('question-disjoint', 'passage-disjoint')}
    for e in load_jsonl(DATA/'musique_ans_v1.0_train.jsonl'):
        if e['id'] in excluded or fingerprint(sorted(passage_hashes(e))) in bundles:
            continue
        h = len(e['question_decomposition'])
        counts['question-disjoint'][h] += 1
        if not seen.intersection(passage_hashes(e)):
            counts['passage-disjoint'][h] += 1
    value = {'candidate_counts': {k: dict(v) for k, v in counts.items()}, 'excluded_question_ids': len(excluded),
             'official_test_schema': official_test_schema(), 'prior_use_inputs': inputs,
             'selection_performed': False, 'inference_performed': False}
    write(output/'availability-audit.json', value)
    return value


def prepare(output, overlap_policy):
    from transformers import AutoTokenizer
    from full_compaction_training.data import make_record
    from slm_baselines.common import public_input, render_context
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    current, excluded, seen, trained, bundles, inputs = prior_use()
    raw_path = DATA/'musique_ans_v1.0_train.jsonl'
    selected, selection = select_panel(load_jsonl(raw_path), excluded, seen, bundles, overlap_policy)
    cfg = read('configs/mised_qwen35_4b.json')
    tok = AutoTokenizer.from_pretrained(cfg['model'], revision=cfg['revision'], local_files_only=True)
    records = []
    for e in selected:
        rec = make_record(e, tok)
        supporting = [p for p in public_input(e)['paragraphs'] if next(x for x in e['paragraphs'] if x['idx'] == p['idx']).get('is_supporting')]
        rec['gold_support_source'] = render_context(supporting)
        if not rec['gold_support_source'] or rec['source_tokens']+8192+2048 > 32768:
            raise ValueError('Invalid/oversized selected source; do not silently replace random test examples')
        ph = set(rec['paragraph_hashes'])
        rec['test_overlap'] = {'trained_passage_overlap': len(ph&trained), 'prior_experiment_passage_overlap': len(ph&seen)}
        records.append(rec)
    test_ids = {q['id'] for rec in records for q in rec['qas']}
    test_bundles = {fingerprint(sorted(rec['paragraph_hashes'])) for rec in records}
    frozen_json(output/'data.json', {'version': 1, 'role': 'project_test', 'records': records,
        'provenance': dict(selection, raw_official_split='train', raw_dataset_sha256=sha(raw_path),
                           excluded_prior_ids=sorted(excluded), prior_use_inputs=inputs,
                           official_test_schema=official_test_schema())})
    # Exclude held-out questions and identical passage bundles from all future updates.
    future = copy.deepcopy(current)
    remove = {r['id'] for r in future['splits']['train'] if test_ids.intersection(q['id'] for q in r['qas']) or fingerprint(sorted(r['paragraph_hashes'])) in test_bundles}
    if remove.intersection(r['id'] for r in future['splits']['train'][:1500]):
        raise ValueError('Selected test would overlap already trained source bundles')
    future['splits']['train'] = [r for r in future['splits']['train'] if r['id'] not in remove]
    future['provenance'].update(training_order=[r['id'] for r in future['splits']['train']],
        training_sources=len(future['splits']['train']), project_test150_ids=sorted(test_ids),
        project_test150_source_quarantine=sorted(remove), project_test150_path=str(output/'data.json'))
    future['provenance']['protected_question_ids'] = sorted(set(future['provenance']['protected_question_ids'])|test_ids)
    frozen_json(output/'future-training-data.json', future)
    frozen_json(FULL/'heldout-test150-20261204.json', {'data': str(output/'data.json'),
        'data_sha256': sha(output/'data.json'), 'future_training_data': str(output/'future-training-data.json'),
        'question_ids': sorted(test_ids), 'source_quarantine': sorted(remove), 'overlap_policy': overlap_policy})
    freeze_manifest(output, selection)
    return selection


def freeze_manifest(output, selection, role='project_test', protocol='random-hop-stratified-project-test150-v1'):
    output = Path(output)
    cfg = read('configs/mised_qwen35_4b.json')
    project = Path(__file__).resolve().parents[1]
    source_files = sorted((project/'clean_test_baselines').glob('*.py'))+[
        project/'tools/run_clean_test_baselines.py', project/'scripts/run_clean_test_baselines.sh']
    scientific = read(FULL/'qwen-1500-20261202/qwen-strict/manifest.json')['code']
    for name, expected in scientific.items():
        if sha(name) != expected:
            raise ValueError('Frozen scientific runtime changed: '+name)
    scientific = {str(Path(name).resolve()): value for name, value in scientific.items()}
    config_paths = [Path('configs/mised_qwen35_4b.json'), Path('configs/full_compaction_qwen_20261125.json'),
                    Path('artifacts/retrieval-memory-models/models.json'), FULL/'common-initialization.json']
    scientific.update({str(p.resolve()): sha(p) for p in config_paths})
    frozen_json(output/'manifest.json', {'protocol': protocol, 'role': role,
        'data_sha256': sha(output/'data.json'), 'source_hashes': {str(p): sha(p) for p in source_files},
        'scientific_runtime_hashes': scientific,
        'conditions': list(CONDITIONS), 'selection': selection, 'reader_config': cfg,
        'writer': 'Frozen untrained Qwen3.5-4B, current retrieval-aware synopsis prompt, no demonstrations, greedy and thinking off.',
        'metrics': 'Final canonical answer NLL/PPL primary; oracle-conditioned local-hop PPL diagnostic; generated answer EM/F1 with released aliases.',
        'test_policy': 'Development baseline; subsequent tuning is allowed and must not be described as an untouched final test.' if role == 'development' else 'Methods and prompts frozen before inference. Do not select prompts or training recipes using these test outcomes.',
        'memory_length': 'No saved-memory ceiling or clipping; retain existing 8192 generation safety guard and retrieval-only failure fallback.',
        'cost': 'Memory+retrieval evidence and writer+reader generation costs separately. Gold likelihood scoring is evaluation overhead, not deployment generation cost.',
        'gold_support': 'Oracle diagnostic only, not a deployment method.',
        'training': 'None', 'api_calls': 0})
