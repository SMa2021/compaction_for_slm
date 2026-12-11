import copy
import unittest
from experiments.task_framed import prepare, notes_from

class Boundaries(unittest.TestCase):
    def test_future_question_and_labels_cannot_change_inputs(self):
        class Tokenizer:
            def encode(self, text, **kwargs):
                return list(text.encode())
        e = {'id': 'x', 'question': 'SECRET QUESTION', 'answer': 'SECRET ANSWER',
             'paragraphs': [{'idx': 0, 'title': 'Public', 'paragraph_text': 'Public fact.', 'is_supporting': True}]}
        changed = copy.deepcopy(e)
        changed.update(question='OTHER', answer='OTHER', question_decomposition=['OTHER'])
        changed['paragraphs'][0]['is_supporting'] = False
        for ratio in [False, True]:
            original = prepare(e, Tokenizer(), ratio)
            self.assertEqual(original, prepare(changed, Tokenizer(), ratio))
            self.assertNotIn('SECRET', original[0] + original[1])

    def test_unfinished_drafts_and_caps_are_not_reader_memory(self):
        self.assertEqual(notes_from('<analysis>unfinished', False), '')
        self.assertEqual(notes_from('incomplete notes', True), '')
        self.assertEqual(notes_from('A is B.', False), 'A is B.')

if __name__ == '__main__':
    unittest.main()
