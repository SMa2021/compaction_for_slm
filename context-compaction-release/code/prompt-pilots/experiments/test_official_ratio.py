"""Check source fidelity, leakage boundaries, incomplete drafts and ratio budgets."""

import copy
import unittest

from experiments.compaction_methods import passage_input
from experiments.official_ratio import official_prompt, parse_memory, ratio_prompt, ratio_target


class OfficialRatioTests(unittest.TestCase):
    def test_official_prompt_is_exact_pinned_return_string(self):
        prompt, manifest = official_prompt()
        source = __import__('pathlib').Path('artifacts/qwen-code-official-reference-20261110/prompts.ts').read_text()
        self.assertIn('return `\n' + prompt + '\n`.trim();', source)
        self.assertEqual(manifest['revision'], '5a98d0ea45c7f8a34a532235818c8815e02b1a10')
        self.assertNotIn('350', prompt)

    def test_drafting_is_removed_and_unfinished_draft_never_leaks(self):
        snapshot = '<state_snapshot><current_work>Public fact.</current_work></state_snapshot>'
        parsed = parse_memory('<analysis>SECRET DRAFT</analysis>\n' + snapshot, False)
        self.assertEqual(parsed['memory'], snapshot)
        self.assertTrue(parsed['accepted_memory'])
        self.assertEqual(parse_memory('<analysis>Unfinished ' + snapshot, False)['memory'], '')
        self.assertEqual(parse_memory(snapshot, True)['memory'], '')
        self.assertEqual(parse_memory('<state_snapshot>unfinished', False)['memory'], '')
        self.assertEqual(parse_memory('<state_snapshot> </state_snapshot>', False)['memory'], '')

    def test_label_changes_cannot_affect_compressor_payload(self):
        example = {'id': 'public-id', 'question': 'SECRET', 'answer': 'GOLD', 'question_decomposition': ['GOLD_CHAIN'],
                   'paragraphs': [{'idx': 0, 'title': 'Public', 'paragraph_text': 'Evidence.', 'is_supporting': True}]}
        changed = copy.deepcopy(example)
        changed.update(question='OTHER', answer='OTHER', question_decomposition=[])
        changed['paragraphs'][0]['is_supporting'] = False
        self.assertEqual(passage_input(example), passage_input(changed))
        self.assertNotIn('SECRET', ratio_prompt('OFFICIAL', 1001, 0.4))

    def test_ratio_means_retained_over_source_and_rounds_down(self):
        self.assertEqual(ratio_target(1001, .4), 400)
        self.assertEqual(ratio_target(2000, .4), 800)
        self.assertIn('400 Qwen tokenizer tokens', ratio_prompt('OFFICIAL', 1001, .4))
        self.assertIn('40%', ratio_prompt('OFFICIAL', 1001, .4))
        for invalid in [0, -0.1, 1, 2]:
            with self.assertRaises(ValueError):
                ratio_target(1001, invalid)


if __name__ == '__main__':
    unittest.main()
