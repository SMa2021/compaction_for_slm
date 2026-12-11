"""Load official MISeD records without deriving labels from answer text."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from slm_baselines.common import fingerprint, sha256_file, write_json

REPOSITORY = 'https://github.com/google-research-datasets/MISeD.git'


def download(root):
    root = Path(root)
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--depth', '1', REPOSITORY, str(root)], check=True)
    url = subprocess.check_output(['git', '-C', str(root), 'remote', 'get-url', 'origin'], text=True).strip()
    if url.removesuffix('.git') != REPOSITORY.removesuffix('.git'):
        raise ValueError(f'Unexpected dataset origin: {url}')
    revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    # Never update an existing checkout silently.
    return revision


def load_partition(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('Empty MISeD partition')
    seen, meetings = set(), {}
    for r in rows:
        did, mid = r['dialogId'], r['meeting']['meetingId']
        segments, turns = r['meeting']['transcriptSegments'], r['dialog']['dialogTurns']
        if did in seen or not segments or not turns:
            raise ValueError(f'Duplicate/empty dialog: {did}')
        seen.add(did)
        for s in segments:
            if not isinstance(s['text'], str) or not isinstance(s['speakerName'], str):
                raise ValueError('Invalid transcript segment')
        for t in turns:
            if not all(isinstance(t[k], str) and t[k].strip() for k in ('query', 'response')):
                raise ValueError('Invalid query/response')
        digest = fingerprint(segments)
        if mid in meetings and meetings[mid] != digest:
            raise ValueError(f'Conflicting transcripts for meeting {mid}')
        meetings[mid] = digest
    return rows


def select_meetings(rows, count, seed):
    ids = sorted({r['meeting']['meetingId'] for r in rows}, key=lambda x: fingerprint([seed, x]))
    if count:
        ids = ids[:count]
    selected = set(ids)
    return sorted([r for r in rows if r['meeting']['meetingId'] in selected],
                  key=lambda r: (ids.index(r['meeting']['meetingId']), r['dialogId']))


def transcript(record):
    return '\n'.join(f'[{i}] {s["speakerName"]}: {s["text"]}'
                     for i, s in enumerate(record['meeting']['transcriptSegments']))


def history(record, checkpoint):
    # Explicit allowlist: current/future answers and all annotations excluded.
    return '\n\n'.join(f'User: {t["query"]}\nAssistant: {t["response"]}'
                       for t in record['dialog']['dialogTurns'][:checkpoint])


def label(turn, path):
    if not path:
        return None
    value = turn
    for key in path.split('.'):
        value = value[key]
    if type(value) is not bool:
        raise ValueError(f'Label at {path} must be a JSON boolean, got {value!r}')
    return value


def leaf_paths(value, prefix=''):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from leaf_paths(v, f'{prefix}.{k}' if prefix else k)
    elif not isinstance(value, list):
        yield prefix, value


def schema_report(rows):
    counts, examples = Counter(), {}
    for r in rows:
        for t in r['dialog']['dialogTurns']:
            for path, value in leaf_paths(t):
                if path in ('query', 'response'):
                    continue
                counts[path] += 1
                bucket = examples.setdefault(path, [])
                if len(bucket) < 5 and value not in bucket:
                    bucket.append(value)
    return {'dialogs': len(rows), 'meetings': len({r['meeting']['meetingId'] for r in rows}),
            'questions': sum(len(r['dialog']['dialogTurns']) for r in rows),
            'turn_metadata': {p: {'count': n, 'examples': examples[p]} for p, n in sorted(counts.items())}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='data/MISeD')
    p.add_argument('--download', action='store_true')
    p.add_argument('--output', default='artifacts/mised-data-audit.json')
    a = p.parse_args()
    revision = download(a.root) if a.download else None
    parts = {s: load_partition(Path(a.root) / 'mised' / f'{s}.jsonl')
             for s in ('train', 'validation', 'test')}
    sets = {s: {r['meeting']['meetingId'] for r in rs} for s, rs in parts.items()}
    for x, y in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        if sets[x] & sets[y]:
            raise ValueError(f'Meeting overlap between {x} and {y}: {sets[x] & sets[y]}')
    report = {'repository': REPOSITORY, 'revision': revision,
              'partitions': {s: dict(schema_report(rs), sha256=sha256_file(Path(a.root) / 'mised' / f'{s}.jsonl'))
                             for s, rs in parts.items()}}
    write_json(a.output, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
