"""A parent program read localizes a post-trial window when the candidate's expression there is identical."""
from pathlib import Path
import sys
import types
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.framework.bounded_evidence import TaskReader as EvidenceReader

PROGRAM = {'definitions': {'gap': {'op': 'sub', 'args': [{'ref': 'a'}, {'ref': 'b'}]}}}


def reader(trial_program, read):
    r = EvidenceReader.__new__(EvidenceReader)
    r.descriptor, r.programs = {'task_id': 'T'}, {'s': PROGRAM}
    r.trial_sources = {'L1': {'programs': {'T': {'s': trial_program}}}}
    r.covers = lambda source, ident, pointer: read and source == 'program'
    return r


class TrialExpressionTests(unittest.TestCase):
    def test_identical_expression_counts_and_a_changed_one_does_not(self):
        window = {'source_id': 'L1', 'evidence_role': 'post_trial'}
        self.assertTrue(reader(PROGRAM, True).same_trial_expression(window, 's', '/definitions/gap'))
        changed = {'definitions': {'gap': {'op': 'add', 'args': [{'ref': 'a'}, {'ref': 'b'}]}}}
        self.assertFalse(reader(changed, True).same_trial_expression(window, 's', '/definitions/gap'))
        self.assertFalse(reader(PROGRAM, False).same_trial_expression(window, 's', '/definitions/gap'))


if __name__ == '__main__':
    unittest.main()
