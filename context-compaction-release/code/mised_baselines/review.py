"""Export a deterministic, question-paired grounded review set; never invent judge scores."""
import argparse
import json
from pathlib import Path

from slm_baselines.common import fingerprint
from .data import load_partition, transcript


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--data', default='data/MISeD/mised/train.jsonl')
    p.add_argument('--questions', type=int, default=20)
    a = p.parse_args()
    if a.questions < 1:
        p.error('--questions must be positive')
    root = Path(a.run)
    data = {r['dialogId']: r for r in load_partition(a.data)}
    rows = [json.loads(line) for line in (root / 'predictions.jsonl').read_text().splitlines()]
    keys = sorted({(r['dialog_id'], r['turn']) for r in rows}, key=lambda k: fingerprint([42, k]))[:a.questions]
    with (root / 'grounded-review.jsonl').open('w') as stream:
        for did, t in keys:
            record = data[did]
            turn = record['dialog']['dialogTurns'][t]
            item = {'dialog_id': did, 'turn': t, 'question': turn['query'],
                    'reference': turn['response'], 'meeting_transcript': transcript(record),
                    'attribution_diagnostic_only': turn.get('responseAttribution'),
                    'rubric': 'Judge factual correctness and completeness against the full meeting and '
                    'preceding gold discussion. Accept faithful paraphrases. Mark unsupported claims, '
                    'missing essential details, mistaken referents, or repeated topics when asked for others. '
                    'UNKNOWN is correct only when the full evidence cannot answer the question. '
                    'For errors, inspect retained evidence and dialogue memory separately.',
                    'conditions': [{'condition': r['condition'], 'prediction': r['prediction'],
                                    'retained_evidence': r['context'], 'retained_history': r['history'],
                                    'grounded_correct': None, 'error_notes': None}
                                   for r in rows if (r['dialog_id'], r['turn']) == (did, t)]}
            # Full gold preceding turns help a reviewer resolve conversational references.
            from .data import history
            item['full_preceding_discussion'] = history(record, t)
            stream.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(root / 'grounded-review.jsonl')


if __name__ == '__main__':
    main()
