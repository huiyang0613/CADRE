"""A final-course reset level raised by the level plateau is a course entry certified by its own evaluation."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(0, str(ROOT/'tests'))
from cadre.framework import course_origin as origin, branch_trials as trials
from cadre.framework.config import digest
from cadre.framework.curriculum import Coordinator
from test_curriculum_scheduler import configuration, evaluation
from test_final_course import POLICY, report


def plateau_run(root):
    """Pass every course, then fail full_task until its level plateau raises the reset level."""
    cfg = configuration(reset=True)
    cfg.update(output=str(root), updates=10000)
    cfg['agent_runtime'] = {'course_entry_recovery': {
        'policy_id': origin.POLICY, 'stall_evaluations': 5, 'max_retries_per_context': 3}}
    cfg['curriculum']['final_course'] = dict(POLICY)
    reward = {'synthetic/task': 'R0'}
    cfg['curriculum']['reference_descriptor_hash'] = digest(reward)
    c = Coordinator(cfg)
    def checkpoint(update):
        return {'update': update, 'config': copy.deepcopy(cfg), 'curriculum': c.state_dict(),
            'observation_spec': {'dimension': 71}, 'agent': {'weight': torch.tensor([update])},
            'optimizer': {'state': torch.tensor([update+1]), 'param_groups': [{'lr': .001}]},
            'torch_rng': torch.tensor([update+2]), 'descriptors': reward, 'descriptor_hash': digest(reward)}
    trials.save(root/'initial.pt', checkpoint(0))
    update = 0
    while True:
        update += 100
        final = c.state['course_index'] == len(c.courses) - 1
        value = report(c, update, 0.) if final else evaluation(c, update, True)
        value['descriptor_hash'] = digest(reward)
        folder = root/'evaluations'/f'update_{update:06d}'
        trials.write(folder/'report.json', value)
        trials.save(root/'checkpoints'/f'update_{update:06d}.pt', checkpoint(update))
        trials.write(folder/'evidence_manifest.json', {'report_hash': digest(value),
            'checkpoint_sha256': trials.sha(root/'checkpoints'/f'update_{update:06d}.pt')})
        decision = c.review(value, update)
        c.state['last_boundary_completed_update'] = update
        decision.update(state=c.state_dict(), evaluation_hash=digest(value), boundary_completed=True)
        trials.write(root/'curriculum'/f'update_{update:06d}.json', decision)
        if decision['action'] == 'increase_distance':
            return cfg, checkpoint(update), update
        if update > 2000:
            raise AssertionError('The level plateau never raised the reset level')


class PlateauAnchorTests(unittest.TestCase):
    def test_the_plateau_entry_is_pinned_with_its_own_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, current, update = plateau_run(root)
            ledger = current['curriculum']['evaluation_ledger']
            self.assertFalse(ledger[-1]['passed'])
            receipt = json.loads(Path(origin.pin_anchor(cfg, current)['path']).read_text())
            self.assertEqual(receipt['context']['entry_update'], update)
            reports = [r for r in receipt['certification'] if Path(r['path']).name == 'report.json']
            self.assertEqual([Path(r['path']).parent.name for r in reports], [f'update_{update:06d}'])

    def test_an_increase_without_a_plateau_still_needs_two_passes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, current, update = plateau_run(root)
            decision_file = root/'curriculum'/f'update_{update:06d}.json'
            decision = json.loads(decision_file.read_text())
            decision['state']['final_course']['level_evaluations_since_progress'] = 2
            decision_file.write_text(json.dumps(decision))
            with self.assertRaisesRegex(ValueError, '2 consecutive certified passes'):
                origin.pin_anchor(cfg, current)


if __name__ == '__main__':
    unittest.main()
