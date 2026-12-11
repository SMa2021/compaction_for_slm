"""Export transcript-only teacher inputs and separate evaluated Qwen candidates."""
import json
from pathlib import Path
import statistics

from mised_baselines.data import load_partition, transcript
from slm_baselines.common import fingerprint, sha256_file, write_json


SELECTED = [('meeting-a', 'Bro025'), ('meeting-b', 'ES2012d')]


def main():
    out = Path('artifacts/mised-icl-examples-20261115')
    report = Path('results/mised-icl-examples-20261115')
    report.mkdir(parents=True, exist_ok=True)
    data = Path('data/MISeD/mised/train.jsonl')
    run = Path('artifacts/mised-pilot-v1')
    records = load_partition(data)
    bymeeting = {r['meeting']['meetingId']: r for r in records}
    rows = [json.loads(line) for line in (run/'predictions.jsonl').read_text().splitlines()]
    lengths = {r['meeting_id']: r for r in json.loads(Path('results/mised-icl-capacity-20261114/lengths.json').read_text())
               if r['task'] == 'meeting'}
    likelihood = json.loads(Path('results/mised-paraphrase-likelihood-20261114/summary.json').read_text())
    annotation = json.loads(Path('results/mised-reader-analysis-20261114/annotated-cases.json').read_text())
    selected = []
    for label, mid in SELECTED:
        blind = out/'blind'/label
        review = out/'review-inputs'/label
        blind.mkdir(parents=True, exist_ok=True)
        review.mkdir(parents=True, exist_ok=True)
        source = transcript(bymeeting[mid])
        # This folder deliberately contains no follow-up queries, references, metrics or Qwen notes.
        (blind/'transcript.txt').write_text(source+'\n')
        baselines = [r for r in rows if r['meeting_id'] == mid and r['condition'] == 'B_t2048']
        all_source = [r for r in rows if r['meeting_id'] == mid and r['condition'] == 'full']
        summary = baselines[0]['context']
        assert all(r['context'] == summary for r in baselines)
        (review/'qwen-summary.md').write_text(summary+'\n')
        memory = json.loads((run/'memories'/f'{baselines[0]["memory_keys"][0]}.json').read_text())
        write_json(review/'original-memory.json', memory)
        reviewed_nll = [r for r in likelihood['per_case'] if r['family'] == 'verified' and
                        r['condition'] == 'B_t2048' and r['meeting_id'] == mid]
        metric = {'label': label, 'meeting_id': mid, 'questions_in_meeting': len(baselines),
            'all_question_F1_full': statistics.mean(r['answer_f1'] for r in all_source),
            'all_question_F1_qwen_summary': statistics.mean(r['answer_f1'] for r in baselines),
            'verified_target_NLL': [{k:r[k] for k in ('case', 'original_delta_nll', 'paraphrase_mean_delta_nll',
                                      'paraphrase_min_delta_nll', 'paraphrase_max_delta_nll')} for r in reviewed_nll],
            'existing_agent_reviews': [{k:r[k] for k in ('case', 'question', 'A_status', 'paired', 'paired_notes') if k in r}
                                      for r in annotation if r['meeting_id'] == mid and r.get('strict_cohort')],
            'source_tokens': lengths[mid]['source_tokens'], 'qwen_summary_tokens': lengths[mid]['summary_tokens'],
            'estimated_demo_tokens_comment256': lengths[mid]['demo_without_comment_tokens']+256,
            'qwen_hard_clipped': memory['hard_clipped'],
            'qwen_generation_hit_output_limit': memory['generation']['hit_output_limit'],
            'source_sha256': sha256_file(blind/'transcript.txt'),
            'qwen_summary_sha256': sha256_file(review/'qwen-summary.md')}
        selected.append(metric)
    demo_ids = {mid for _, mid in SELECTED}
    remaining = sorted(set(lengths)-demo_ids, key=lambda m: fingerprint([42, 'mised-icl-24-v1', m]))
    selection = {'split': 'train', 'demonstrations': selected,
        'selection_status': 'Proposed relatively successful and failed compression examples; independent question-blind agent audit pending.',
        'selection_limits': 'F1 is all 20/18 questions, while NLL and earlier agent labels cover only selected reviewed questions. These are not exhaustive three-metric meeting quality scores.',
        'approximately_requested_demo_budget': 20228,
        'two_qwen_examples_estimated_tokens_with_comments': sum(r['estimated_demo_tokens_comment256'] for r in selected),
        'remaining_pilot_meetings': len(remaining), 'proposed_evaluation_24': remaining[:24],
        'held_aside_4': remaining[24:],
        'evaluation_selection_rule': 'Ascending fingerprint([42, mised-icl-24-v1, meeting_id]), after excluding both demonstration meetings; no length/score filtering.',
        'no_ICL_inference_run': True,
        'teacher_blinding': 'Teacher agents receive only one transcript file and task/budget instructions. No follow-up questions, prior dialogue, reference answers, Qwen memory, labels or metrics.',
        'inputs': {str(p):sha256_file(p) for p in (data, run/'predictions.jsonl', run/'manifest.json')},
        'script_sha256': sha256_file(__file__)}
    write_json(report/'selection.json', selection)
    print(json.dumps(selection, indent=2))


if __name__ == '__main__':
    main()
