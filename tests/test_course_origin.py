"""Course-entry restoration must survive diagnosis resets and preserve learner identity."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.framework import course_origin as origin, branch_trials as trials
from cadre.framework.curriculum import Coordinator
from cadre.framework.config import digest
from test_curriculum_scheduler import configuration, evaluation, completion, consume


def configured(root):
    cfg = configuration()
    cfg.update(output=str(root), updates=10000)
    cfg['agent_runtime'] = {'course_entry_recovery': {
        'policy_id': origin.POLICY, 'stall_evaluations': 5, 'max_retries_per_context': 3}}
    return cfg


class CourseOriginTests(unittest.TestCase):
    def fixture(self, root):
        cfg = configured(root)
        coord = Coordinator(cfg)
        reward = {'synthetic/task': 'R0'}
        cfg['curriculum']['reference_descriptor_hash'] = digest(reward)
        coord = Coordinator(cfg)
        def checkpoint(update, number):
            return {'update': update, 'config': copy.deepcopy(cfg), 'curriculum': coord.state_dict(),
                'observation_spec': {'dimension': 71}, 'agent': {'weight': torch.tensor([number])},
                'optimizer': {'state': torch.tensor([number+1]), 'param_groups': [{'lr': number/1000}]},
                'torch_rng': torch.tensor([number+2]), 'descriptors': reward, 'descriptor_hash': digest(reward)}
        trials.save(root/'initial.pt', checkpoint(0, 1))
        for update in (100, 200):
            report = evaluation(coord, update, True, reward=digest(reward))
            trials.write(root/'evaluations'/f'update_{update:06d}'/'report.json', report)
            trials.save(root/'checkpoints'/f'update_{update:06d}.pt', checkpoint(update, update))
            trials.write(root/'evaluations'/f'update_{update:06d}'/'evidence_manifest.json',
                {'checkpoint_sha256': trials.sha(root/'checkpoints'/f'update_{update:06d}.pt'),
                 'report_hash': digest(report)})
            decision = coord.review(report, update)
            coord.state['last_boundary_completed_update'] = update
            decision.update(state=coord.state_dict(), evaluation_hash=digest(report), boundary_completed=True)
            trials.write(root/'curriculum'/f'update_{update:06d}.json', decision)
        for update in (300, 400, 500, 600, 700):
            coord.review(evaluation(coord, update, False, reward=digest(reward)), update)
        coord.complete_diagnosis(completion(coord), 700)
        coord.state['last_boundary_completed_update'] = 700
        current = checkpoint(700, 700)
        trials.save(root/'latest.pt', current)
        return cfg, current

    def test_diagnosis_and_reward_activation_cannot_clear_recovery(self):
        cfg = configured('/tmp/synthetic')
        c = Coordinator(cfg)
        consume(c, [False]*5)
        c.complete_diagnosis(completion(c), 500)
        c.reward_activated('new-reward', 500)
        self.assertEqual(c.state['no_promotion_count'], 0)
        self.assertEqual(c.state['attempt_no_advancement_count'], 5)
        self.assertTrue(c.state['recovery_required'])
        # Duplicate or malformed observations cannot extend the attempt count.
        c.review(evaluation(c, 500), 500)
        invalid = evaluation(c, 600); invalid['curriculum']['tasks'][0]['episode_count'] = 1
        c.review(invalid, 600)
        self.assertEqual(c.state['attempt_no_advancement_count'], 5)

    def test_fresh_startup_pins_initial_before_latest_exists(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg, _ = self.fixture(root)
            (root/'latest.pt').unlink()
            initial = torch.load(root/'initial.pt', map_location='cpu', weights_only=False)
            reference = origin.pin_startup(cfg, resumed=False)
            anchor, receipt = origin.load_anchor(cfg, reference, initial)
            self.assertEqual(anchor['update'], 0)
            self.assertEqual(trials.learning_identity(anchor), trials.learning_identity(initial))
            self.assertEqual(receipt['source_checkpoint'], trials.ref(root/'initial.pt'))
            self.assertFalse((root/'latest.pt').exists())

    def test_startup_origin_distinguishes_fresh_from_resumed_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg, current = self.fixture(root)
            initial = torch.load(root/'initial.pt', map_location='cpu', weights_only=False)
            fresh = origin.pin_startup(cfg, resumed=False)
            resumed = origin.pin_startup(cfg, resumed=True)
            self.assertEqual(origin.load_anchor(cfg, fresh, initial)[0]['update'], 0)
            self.assertEqual(origin.load_anchor(cfg, resumed, current)[0]['update'], 200)
            (root/'latest.pt').unlink()
            with self.assertRaises(FileNotFoundError):
                origin.pin_startup(cfg, resumed=True)

    def test_no_recovery_ablation_logs_stalls_and_never_requests_diagnosis(self):
        cfg = configured('/tmp/synthetic')
        cfg['ablation'] = origin.NO_RECOVERY
        coord = Coordinator(cfg)
        decisions = consume(coord, [False] * 7)
        self.assertEqual({d['action'] for d in decisions}, {'continue'})
        self.assertFalse(coord.diagnosis_due())
        self.assertFalse(coord.state['recovery_required'])
        reasons = [e['reason'] for e in coord.state['scheduler_events']]
        self.assertGreaterEqual(reasons.count('stall_observed'), 1)
        self.assertEqual(Coordinator(configured('/tmp/synthetic')).state['recovery_required'], False)

    def test_promotion_is_unchanged_by_the_ablation(self):
        cfg = configured('/tmp/synthetic')
        cfg['ablation'] = origin.NO_RECOVERY
        coord = Coordinator(cfg)
        self.assertEqual(consume(coord, [False, False, True, True])[-1]['action'], 'promote')

    def test_fifth_evaluation_promotion_takes_priority(self):
        c = Coordinator(configured('/tmp/synthetic'))
        decisions = consume(c, [False, False, False, True, True])
        self.assertEqual(decisions[-1]['action'], 'promote')
        self.assertFalse(c.state['recovery_required'])
        self.assertEqual(c.state['attempt_no_advancement_count'], 0)

    def test_restoration_uses_200_learning_state_and_700_evidence_clock(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg, current = self.fixture(root)
            ref = origin.pin_anchor(cfg, current)
            anchor, _ = origin.load_anchor(cfg, ref, current)
            result = origin.restored(cfg, current, ref, candidate={'synthetic/task': 'candidate'})
            self.assertEqual(trials.learning_identity(result), trials.learning_identity(anchor))
            self.assertNotEqual(trials.learning_identity(result), trials.learning_identity(current))
            self.assertEqual(result['update'], 700)
            self.assertEqual(result['curriculum']['course_origin']['learning_origin_update'], 200)
            self.assertEqual(result['curriculum']['evaluation_ledger'], current['curriculum']['evaluation_ledger'])
            self.assertEqual(result['curriculum']['attempt_no_advancement_count'], 0)
            self.assertEqual(result['curriculum']['learner_entry_update'], 700)
            self.assertFalse(result['curriculum']['recovery_required'])
            self.assertEqual(origin.pin_anchor(cfg, result), ref)

    def test_restored_state_reconstructs_count_after_completed_diagnosis(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg, current = self.fixture(Path(temp))
            state = current['curriculum']
            for k in ('attempt_id', 'attempt_no_advancement_count', 'attempt_evaluation_ids', 'recovery_required', 'course_recovery_count'):
                state.pop(k)
            restored = Coordinator(cfg, state)
            self.assertEqual(restored.state['attempt_no_advancement_count'], 5)
            self.assertTrue(restored.state['recovery_required'])

    def test_missing_promotion_or_changed_certification_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg, current = self.fixture(root)
            promotion = root/'curriculum/update_000200.json'
            value = json.loads(promotion.read_text()); value['action'] = 'continue'
            promotion.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'committed promotion'):
                origin.pin_anchor(cfg, current)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg, current = self.fixture(root)
            ref = origin.pin_anchor(cfg, current)
            (root/'evaluations/update_000200/report.json').write_text('{}')
            with self.assertRaises(ValueError):
                origin.restored(cfg, current, ref)

    def test_recovery_retry_budget_is_finite_and_does_not_mutate_anchor(self):
        from cadre.framework.branch_trials import learning_identity
        with tempfile.TemporaryDirectory() as temp:
            cfg, current = self.fixture(Path(temp)); ref = origin.pin_anchor(cfg, current)
            for _ in range(3):
                current = origin.restored(cfg, current, ref)
            ended = origin.restored(cfg, current, ref)
            stop = ended['curriculum']['early_stop']
            self.assertEqual((stop['reason'], stop['scope']), ('course_entry_retries_exhausted', 'course'))
            self.assertFalse(ended['curriculum']['recovery_required'])
            self.assertEqual(learning_identity(ended), learning_identity(current))
            self.assertEqual(origin.pin_anchor(cfg, current), ref)

    def test_uncapped_restores_continue_and_keep_the_update_clock(self):
        # CADRE sets no restore cap: the update budget, not a restore count, ends the run.
        with tempfile.TemporaryDirectory() as temp:
            cfg, current = self.fixture(Path(temp)); ref = origin.pin_anchor(cfg, current)
            cfg['agent_runtime']['course_entry_recovery']['max_retries_per_context'] = None
            for count in range(1, 7):
                current = origin.restored(cfg, current, ref)
                self.assertNotIn('early_stop', current['curriculum'])
                self.assertEqual(current['curriculum']['course_recovery_count'], count)
                self.assertEqual(current['update'], 700)

    def test_all_nonpromoted_stopped_branches_cannot_be_adopted_for_improvement(self):
        rows = [{'level': k, 'promoted': False, 'selection_eligible': False,
                 'recovery_required': True,
                 'primary_rate': .9, 'effect_delta': .8, 'retention_delta': 0} for k in (1, 2, 3, 4)]
        winner, _ = trials.select(rows, min_effect=.1, regression_delta=.1, tie_tolerance=.05)
        self.assertIsNone(winner)

    def test_no_proposal_recovery_is_idempotent_and_respects_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg, current = self.fixture(root)
            request = {'parent_checkpoint': trials.ref(root/'latest.pt'),
                       'course_entry_anchor': origin.pin_anchor(cfg, current), 'report': None}
            # Pin the stalled source; publication may replace latest.pt.
            request['parent_checkpoint'] = trials.copy_file(root/'latest.pt', root/'stalled.pt')
            folder = root/'comparisons/update_000700_course_entry_v1'
            target = trials.publish_recovery(cfg, request, folder)
            self.assertEqual(trials.publish_recovery(cfg, request, folder), target)
            saved = torch.load(target, map_location='cpu', weights_only=False)
            self.assertEqual(saved['curriculum']['course_origin']['learning_origin_update'], 200)
            self.assertNotIn('reseed', saved)
            (root/'STOP').touch()
            with self.assertRaises((RuntimeError, InterruptedError)):
                trials.publish_recovery(cfg, request, folder)


    def test_branch_stops_at_fifth_evaluation_before_long_cap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg, current = self.fixture(root)
            cfg['_agent_branch'] = {'start_update': 200, 'learning_origin_update': 200}
            trials.write(root/'curriculum/update_000700.json',
                {'action': 'diagnose', 'state': current['curriculum']})
            trials.write(root/'evaluations/update_000700/report.json', {})
            with patch('cadre.framework.train.publish_status'):
                self.assertTrue(trials.boundary_handoff(cfg, root, 700, 0))
            result = json.loads((root/'branch_complete.json').read_text())
            self.assertTrue(result['recovery_required'])
            self.assertFalse(result['promoted'])
            self.assertEqual(result['ppo_updates'], 500)

    def test_candidate_admission_parent_stays_700_but_all_learners_start_at_200(self):
        from test_multilevel_trials import policy
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg, current = self.fixture(root)
            cfg['agent_runtime']['multilevel'] = policy()
            request = {'parent_checkpoint': trials.ref(root/'latest.pt'), 'update': 700,
                       'course_entry_anchor': origin.pin_anchor(cfg, current)}
            identities = []
            for level in (1,2,3,4):
                proposal = root/'feedback'/f'L{level}'
                candidate = {'level': level, 'parent_descriptor_hash': current['descriptor_hash'],
                    'agent_context': str(proposal/'context.json'), 'artifact_dir': str(proposal),
                    'descriptors': str(proposal/'descriptors.json')}
                reward = {'synthetic/task': 'reward_'+str(level)}
                trials.write(proposal/'context.json', {'diagnosis_request': {}})
                trials.write(proposal/'descriptors.json', reward)
                trials.write(proposal/'admission_receipt.json', {'status': 'trial_permitted',
                    'candidate_hash': digest(reward), 'parent_hash': current['descriptor_hash']})
                folder = root/'comparisons/update_000700'/f'L{level}'
                with patch('cadre.framework.agent_feedback.verify_activation') as verify:
                    branch_cfg = trials.prepare_branch(cfg, request, candidate, folder, 1700)
                    self.assertEqual(verify.call_args.args[2], 700)
                start = torch.load(folder/'start.pt', map_location='cpu', weights_only=False)
                trials.verify_branch(branch_cfg, folder/'start.pt', start)
                self.assertEqual(start['update'], 700)
                self.assertEqual(branch_cfg['_agent_branch']['learning_origin_update'], 200)
                self.assertEqual(start['descriptors'], reward)
                identities.append(trials.learning_identity(start))
            self.assertEqual(len(set(identities)), 1)
            self.assertNotEqual(identities[0], trials.learning_identity(current))


if __name__ == '__main__':
    unittest.main()
