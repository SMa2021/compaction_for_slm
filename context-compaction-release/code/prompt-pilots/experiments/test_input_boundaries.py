"""Meaningful guards: labels/future questions cannot enter compaction or repair."""

import copy
import unittest
from unittest.mock import patch

from experiments.compaction_methods import passage_input, single_pass, verify_repair
from experiments.evidence_probes import resolve_question
from experiments.native_thinking_pilot import parse_thinking_output
from experiments.analyze_experiments import paired


class InputBoundaryTests(unittest.TestCase):
    def test_annotations_and_question_cannot_change_compactor_input(self):
        example = {'id': 'x', 'question': 'SECRET_QUESTION', 'answer': 'SECRET_ANSWER',
                   'question_decomposition': ['SECRET_CHAIN'],
                   'paragraphs': [{'idx': 0, 'title': 'Public title',
                                   'paragraph_text': 'Public evidence.', 'is_supporting': True}]}
        changed = copy.deepcopy(example)
        changed.update(question='DIFFERENT_QUESTION', answer='DIFFERENT_ANSWER',
                       question_decomposition=['DIFFERENT_CHAIN'])
        changed['paragraphs'][0]['is_supporting'] = False
        self.assertEqual(passage_input(example), passage_input(changed))
        self.assertEqual(passage_input(example), '[0] Public title\nPublic evidence.')

    def test_verifier_sees_original_draft_then_audit_only(self):
        result = lambda text: {'text': text}
        config = {'max_summary_tokens': 1024, 'max_input_tokens': 16384, 'context_budget': 1024}
        with patch('experiments.compaction_methods.generate', side_effect=[result('ISSUE'), result('REPAIR')]) as generate:
            with patch('experiments.compaction_methods.cap_context', side_effect=lambda t, s, n: s):
                notes, _, _ = verify_repair(None, None, config, 'PUBLIC', 'DRAFT')
        self.assertEqual(notes, 'REPAIR')
        first, second = generate.call_args_list
        self.assertEqual(first.args[3], 'ORIGINAL PASSAGES:\nPUBLIC\n\nDRAFT MEMORY:\nDRAFT')
        self.assertEqual(second.args[3], first.args[3] + '\n\nAUDIT:\nISSUE')
        self.assertEqual(first.args[4], 256)
        self.assertEqual(second.args[4], 1024)

    def test_reference_resolution_uses_complete_reference_numbers(self):
        decomposition = [{'answer': f'Entity {i + 1}'} for i in range(10)]
        self.assertEqual(resolve_question({'question': 'Link #10 to #1?'}, decomposition),
                         'Link Entity 10 to Entity 1?')

    def test_unfinished_native_thinking_is_never_scored_as_answer(self):
        class Tokenizer:
            def encode(self, text, **kwargs):
                return [99]
            def decode(self, ids, **kwargs):
                return ''.join({1: 'deliberation', 2: 'Final answer', 99: '</think>'}[i] for i in ids)
        self.assertEqual(parse_thinking_output(Tokenizer(), [1]), ('', None))
        self.assertEqual(parse_thinking_output(Tokenizer(), [1, 99, 2]), ('Final answer', 2))

    def test_paired_statistics_align_ids_and_preserve_constant_change(self):
        left = [{'id': str(i), 'answer_em': 0, 'answer_f1': 0} for i in range(4)]
        right = [{'id': str(i), 'answer_em': 1, 'answer_f1': 1} for i in reversed(range(4))]
        comparison = paired(left, right)
        self.assertEqual(comparison['em_gained'], 4)
        self.assertEqual(comparison['em_lost'], 0)
        self.assertEqual(comparison['answer_f1_95ci_pp'], [100, 100])


if __name__ == '__main__':
    unittest.main()
