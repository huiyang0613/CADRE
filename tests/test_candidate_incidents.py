"""Confirmed advertised-interface defects cannot hide inside partial admission."""
import copy
from pathlib import Path
import tempfile
import unittest

import test_agent_feedback as fixtures
from test_agent_feedback import fixture, load
from cadre.framework import agent_feedback as hf, multilevel_feedback as levels
from cadre.framework.config import digest
from cadre.framework.feedback_errors import FeedbackImplementationError


class CandidateIncidentTests(unittest.TestCase):
    def prepare(self, root, field='aperture_fraction', advertised=True):
        helper = fixtures.AdmissionTests(); helper.setUp()
        cfg, destination, histories, admitted = helper.make_round(root)
        parent = helper.parent
        candidate = copy.deepcopy(parent)
        program = candidate[helper.task]['stages'][0]['constraint']['program']
        program['diagnostics']['course_reach_approach_credit'] = {'read': ['initial', 'gripper', field]}
        folder = destination/'candidates/L4'
        hf.write(folder/'candidate_descriptors.json', candidate)
        report = {'update': 100, 'status': 'accepted_for_trial', 'level': 4,
            'parent_descriptor_hash': digest(parent), 'descriptor_hash': digest(candidate),
            'descriptors': str(folder/'candidate_descriptors.json'), 'artifact_dir': str(folder),
            'trial_id': 'synthetic-L4'}
        if advertised:
            hf.write(destination/'course_redesign/packet.json', {'interfaces': {
                'state_schema_example': fixture(parent)['synthetic_fixture'][0]['state'],
                'initial_semantics': 'Physical state at this episode reset; same measurement layout as state.'}})
        return cfg, destination, histories, admitted, parent, report

    def test_confirmed_candidate_defect_persists_incident_before_round_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg, destination, histories, first, parent, broken = self.prepare(root)
            first.update(level=3, actual_intervention_level=3, artifact_dir=str(destination/'candidates/L3'))
            comparison = {'update': 100, 'status': 'multilevel_proposed', 'candidates': [first, broken]}
            with self.assertRaisesRegex(FeedbackImplementationError, 'Advertised reset-state') as caught:
                levels.admit(cfg, destination, comparison, parent, load('reward_config.json'),
                             fixture(parent), histories, {})
            self.assertTrue(caught.exception.incident_id)
            self.assertTrue((destination/'candidates/L3/report.json').is_file())
            self.assertTrue((destination/'candidates/L4/failed_admission_report.json').is_file())
            self.assertFalse((destination/'multilevel_candidates.json').exists())
            self.assertEqual(len(list((destination/'maintenance_incidents').glob('*.json'))), 1)
            self.assertFalse(broken['diagnosis_completed'])

    def test_unadvertised_invented_field_is_only_a_candidate_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg, destination, histories, _, parent, report = self.prepare(root, field='invented_measurement')
            result = hf.finish_round(cfg, Path(report['artifact_dir']), report, parent,
                load('reward_config.json'), fixture(parent), histories, {})
            self.assertEqual(result['status'], 'rejected_agent_admission')
            self.assertFalse((destination/'maintenance_incidents').exists())


if __name__ == '__main__':
    unittest.main()
