"""Course evidence budgets do not grow with the raw evaluation archive."""
import copy
import gzip
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre.framework import course_evidence as bounded
from cadre.framework import temporal_evidence as temporal, branch_trials as bt
from cadre.framework.config import digest
from cadre.framework.feedback_errors import FeedbackCapacityError


def state(seed):
    rng = random.Random(seed)
    vector = lambda n: [rng.random() for _ in range(n)]
    return {'bodies': {name: {'position': vector(3), 'rotation': [vector(3) for _ in range(3)],
            'corners': [vector(3) for _ in range(8)], 'velocity': vector(3)} for name in ('object', 'basket')},
        'sites': {name: {'position': vector(3), 'rotation': [vector(3) for _ in range(3)],
            'half_size': vector(3)} for name in ('object_region', 'basket_region')},
        'gripper': {'position': vector(3), 'rotation': [vector(3) for _ in range(3)], 'aperture_fraction': rng.random()},
        'finger_contacts': {name: {'left': seed % 2 == 0, 'right': seed % 3 == 0} for name in ('object', 'basket')}}


def record(branch, episode, count=20):
    windows = [{'start_step': start, 'end_step': start+2, 'reason': reason}
               for start, reason in [(5, 'contact_change'), (28, 'episode_end'), (0, 'reset')]]
    return {'level': branch, 'update': 5900, 'cohort': 'primary' if episode < count//2 else 'original',
        'episode_native_success': episode == count-1,
        'trajectory': {'path': f'/synthetic/L{branch}/task_000_episode_{episode:03}.jsonl.gz', 'sha256': str(episode)},
        'report': {'path': f'/synthetic/L{branch}/report.json', 'sha256': str(branch)},
        'manifest': {'path': f'/synthetic/L{branch}/manifest.json', 'sha256': str(branch)},
        'fixed_current_rates': {'native_success': 0.}, 'fixed_original_rates': {'native_success': .1},
        'windows': windows, 'source_control_steps': 30,
        'physical_states': [{'step': step, 'state': state(branch*10000+episode*100+step), 'native_success': False}
            for w in windows for step in range(w['start_step'], w['end_step']+1)]}


def config(budget=64000):
    return {'tasks': ['task'], 'agent_runtime': {'context_budget': {'text_tokens': budget}},
        '_agent_context': {'context_hash': 'fixture', 'rules': {}}, '_agent_feedback_dir': '/synthetic',
        'feedback': {'model': 'synthetic', 'provider': 'fixture', 'max_proposal_attempts': 1,
                     'cli_path': 'never_execute', 'timeout_seconds': 1}}


class CourseEvidenceTests(unittest.TestCase):
    def test_archive_growth_keeps_budget_memory_cohorts_and_successes(self):
        for count in (20, 100):
            with self.subTest(episodes=count), tempfile.TemporaryDirectory() as tmp:
                rows = [record(branch, episode, count) for branch in (2, 4) for episode in range(count)]
                packet = {'latest_physical_evidence': rows,
                          'previous_trial_memory': [{'id': i, 'prediction': 'Preserve this failed prediction.'} for i in range(9)]}
                before = digest(packet)
                result = bounded.fit_request(config(), tmp, 'Synthetic request', packet, {'type': 'object'})
                delivery = result['evidence_delivery']
                self.assertEqual(delivery['available_trajectories'], count*2)
                self.assertEqual(delivery['delivered_trajectories'], 6)
                self.assertEqual(len(delivery['fixed_evaluations']), 2)
                self.assertEqual(result['previous_trial_memory'], packet['previous_trial_memory'])
                self.assertEqual(before, digest(packet))
                self.assertEqual({(r['level'], r['cohort'], r['episode_native_success']) for r in rows},
                    {(r['level'], r['cohort'], r['episode_native_success']) for r in result['latest_physical_evidence']})
                receipt = json.loads((Path(tmp)/'evidence_selection.json').read_text())
                self.assertLessEqual(receipt['text_tokens'], 59904)
                self.assertEqual(len(json.loads((Path(tmp)/'evidence_index.json').read_text())['trajectories']), count*2)
                originals = {r['trajectory']['path']: r for r in rows}
                for r in result['latest_physical_evidence']:
                    original = originals[r['trajectory']['path']]
                    for s in r['physical_states']:
                        self.assertIn(s, original['physical_states'])
                    for w in r['windows']:
                        self.assertTrue(set(range(w['start_step'], w['end_step']+1)) <= {s['step'] for s in r['physical_states']})
                # Retrying identical evidence is deterministic and preserves immutable receipts.
                self.assertEqual(result, bounded.fit_request(config(), tmp, 'Synthetic request', packet, {'type': 'object'}))

    def test_budget_shrinks_windows_including_schema_and_preserves_required_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            packet = {'latest_physical_evidence': [record(b, e) for b in (2, 4) for e in range(20)],
                      'previous_trial_memory': [{'id': i, 'fact': str(i)*100} for i in range(9)]}
            schema = {'type': 'object', 'description': ' '.join('schema'+str(i) for i in range(1800))}
            result = bounded.fit_request(config(16000), tmp, 'Synthetic request', packet, schema)
            receipt = json.loads((Path(tmp)/'evidence_selection.json').read_text())
            self.assertGreater(receipt['reductions'], 0)
            self.assertLessEqual(receipt['text_tokens'], 14000)
            self.assertEqual(result['previous_trial_memory'], packet['previous_trial_memory'])

    def test_oversized_mandatory_context_stays_an_explicit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            packet = {'latest_physical_evidence': [record(4, 0)],
                      'previous_trial_memory': ' '.join('required_fact_'+str(i) for i in range(18000))}
            original = digest(packet)
            with self.assertRaises(FeedbackCapacityError):
                bounded.fit_request(config(16000), tmp, 'Request', packet, {})
            self.assertEqual(original, digest(packet))
            self.assertTrue((Path(tmp)/'evidence_budget_error.json').exists())

    def test_actual_call_path_and_isolated_l4_use_budgeted_packet(self):
        for isolated in (False, True):
            with self.subTest(isolated=isolated), tempfile.TemporaryDirectory() as tmp:
                cfg = config(); rows = [record(b, e) for b in (2, 4) for e in range(20)]
                if isolated:
                    packet = {k: {} for k in ('task_requirements', 'current_course', 'interfaces', 'sampling',
                        'observations', 'prior_experience', 'prior_trial_outcome', 'fixed_metrics', 'trial_limits',
                        'causal_objective', 'scope', 'rules')}
                    packet.update(input_profile='isolated_course_redesign_v1', failure_evidence=rows)
                    profile = {'input_profile': 'isolated_course_redesign_v1'}
                else:
                    packet = {'latest_physical_evidence': rows, 'previous_trial_memory': [{'decision': 'keep'}]}
                    profile = {}
                # Intercept at the provider boundary, after real projection, transport,
                # token guards and request receipts. No model call is made.
                with patch.object(temporal, 'reuse_archived_review', return_value={'fixture': True}) as provider:
                    result = temporal.call_agent(cfg, Path(tmp), 'Synthetic request', packet, {'type': 'object'}, [], lambda v: None, **profile)
                self.assertTrue(result['fixture'])
                delivered = provider.call_args.args[2]
                self.assertEqual(set(delivered), set(packet) if isolated else set(packet)|{'agent_context','evidence_delivery'})
                metrics = json.loads((Path(tmp)/'input_metrics.json').read_text())
                receipt = json.loads((Path(tmp)/'evidence_selection.json').read_text())
                self.assertEqual(metrics['text_tokens'], receipt['text_tokens'])
                self.assertIn('evidence_selection', metrics)
                if isolated:
                    self.assertIn('budgeted_evidence', delivered['sampling'])
                    self.assertNotIn('agent_context', delivered)


    def test_declared_window_cannot_hide_a_missing_state(self):
        r = record(4, 0); r['physical_states'].pop(1)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, 'missing physical states'):
            bounded.fit_request(config(), tmp, 'Request', {'latest_physical_evidence':[r]}, {})


if __name__ == '__main__': unittest.main()
