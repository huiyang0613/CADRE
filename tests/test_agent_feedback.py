"""CPU-only admission fixtures; no simulator, model calls or historical runs."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runtime/source'))
from cadre.framework import agent_feedback as hf
from cadre.framework.config import digest
from cadre.rewards.program import identity_program

# A frozen salad pick/place R0 used only as admission test data (stage_01 grasp/lift credits, stage_02 place).
PACK = ROOT/'tests/fixtures/salad_r0'
METHOD = ROOT/'configs/method/cadre_v1.json'
TASK = 'libero_object/pick_up_the_salad_dressing_and_place_it_in_the_basket'
# Course potentials over the R0 credits, as declared (data-defined) courses.
CREDITS = ('approach_credit', 'closing_credit', 'stability_credit', 'lifting_credit')
POTENTIALS = {'reach': [(0, 1.)], 'couple': [(0, .2/.75), (1, .3/.75), (2, .25/.75)],
              'raise': [(0, .2), (1, .3), (2, .25), (3, .25)]}


# A stateless course target that the synthetic fixture state never completes, so no subgoal terminal
# or bonus enters the replayed learner reward.
UNREACHED_TARGET = {'definitions': {}, 'outputs': {
    'score': {'read': ['state', 'gripper', 'aperture_fraction']},
    'complete': {'op': 'ge', 'args': [{'read': ['state', 'gripper', 'aperture_fraction']}, {'const': 2.}]}}}


def load(name):
    return json.loads((PACK/name).read_text())


def course_potentials():
    rows = {name: [{'source': 'diagnostic', 'stage': 'stage_01', 'name': CREDITS[i], 'weight': w} for i, w in terms]
            for name, terms in POTENTIALS.items()}
    return {**rows, 'full_task': []}


def course_context(course='reach'):
    """The declared feedback context of one course, as curriculum.data_feedback_context builds it."""
    from cadre.framework.curriculum_spec import DATA_ADAPTER
    names = list(course_potentials())
    index = names.index(course)
    full_task = course == 'full_task'
    return {'course_adapter': DATA_ADAPTER, 'course': course, 'course_index': index, 'full_task': full_task,
            'course_count': len(names), 'prior_targets': names[:index], 'course_potentials': course_potentials(),
            'allowed_stage_ids': ['stage_02', 'stage_01'] if full_task else ['stage_01']}


def config():
    cfg = json.loads(METHOD.read_text())
    cfg.pop('_comment')
    cfg.update(schema_version='cadre.experiment.v3', tasks=[TASK], horizon=300, envs_per_task=512, eval_episodes=50,
               updates=10000, device='cuda:0', expected_world_size=1, simulation_backend='isaac_physx',
               controller='osc_relative', output='runs/admission_test', reward_config=str(PACK/'reward_config.json'))
    from cadre.framework.config import digest
    from cadre.framework import curriculum_spec as spec
    cfg['curriculum'].update(reference_descriptors=str(PACK/'reference_descriptors.json'),
        reference_descriptor_hash=digest(load('reference_descriptors.json')),
        courses=[*({'id': name, 'horizon': 100, 'hold_steps': 3, 'prerequisites': [], 'potential': terms,
                    'program': spec.compile_program(UNREACHED_TARGET)}
                   for name, terms in course_potentials().items() if name != 'full_task'),
                 {'id': 'full_task', 'horizon': 300}])
    cfg['agent_runtime']['multilevel']['parallel']['device_groups'] = [['0'], ['0'], ['1'], ['2']]
    cfg['curriculum']['reset'].update(bank='unused', bank_hash='fixture-bank', levels=[
        {'id': 'near', 'distance_m': [.05, .1]}, {'id': 'middle', 'distance_m': [.1, .2]},
        {'id': 'far', 'distance_m': [.2, .35]}, {'id': 'original', 'distance_m': None}])
    cfg['_curriculum_feedback'] = course_context()
    return cfg


def fixture(descriptors):
    task = next(iter(descriptors))
    rotation = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    corners = [[x, y, z] for x in [-.02, .02] for y in [-.02, .02] for z in [0., .1]]
    state = {'bodies': {name: {'position': [0., 0., .05] if name != 'basket_1' else [.3, 0., .05],
        'rotation': rotation, 'velocity': [0., 0., 0.], 'corners': corners}
        for name in descriptors[task]['entities']}, 'sites': {}, 'joints': {}, 'contacts': [],
        'support_contacts': [], 'finger_contacts': {'salad_dressing_1': {'left': False, 'right': False}},
        'gripper': {'position': [.1, 0., .05], 'rotation': rotation, 'aperture_fraction': 1.,
            'left_finger_body_position': [.1, .04, .05], 'right_finger_body_position': [.1, -.04, .05]}}
    return {'synthetic_fixture': [{'task_id': task, 'state': copy.deepcopy(state), 'control_step': j,
        'update': 100, 'evidence_ref': 'synthetic:'+str(j)} for j in range(4)]}


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.parent = load('initial_descriptors.json')
        self.task = next(iter(self.parent))
        self.cfg = config()
        self.context = {'current_course': self.cfg['_curriculum_feedback']}

    def candidate(self):
        candidate = copy.deepcopy(self.parent)
        candidate[self.task]['stages'][0]['constraint']['program']['definitions']['approach_credit'] = {'const': .4}
        return candidate

    def test_soft_expression_is_admissible(self):
        check = hf.check_scope(self.parent, self.candidate(), self.context)
        self.assertEqual(check['status'], 'passed')
        self.assertEqual(len(check['active_signal_changes']), 1)

    def test_hard_alias_and_memory_changes_rejected(self):
        for key in ['event_lifting', 'demo_relative_position']:
            candidate = self.candidate()
            candidate[self.task]['stages'][0]['constraint']['program']['definitions'][key] = {'const': 0}
            with self.assertRaisesRegex(ValueError, 'Hard event'):
                hf.check_scope(self.parent, candidate, self.context)

    def test_fixed_geometry_and_future_stage_rejected(self):
        candidate = self.candidate()
        candidate[self.task]['stages'][0]['constraint']['phase_contract']['lift_min_m'] = 0
        with self.assertRaisesRegex(ValueError, 'Fixed task'):
            hf.check_scope(self.parent, candidate, self.context)
        candidate = self.candidate()
        candidate[self.task]['stages'][1]['constraint']['program'] = identity_program()
        with self.assertRaisesRegex(ValueError, 'Future-course'):
            hf.check_scope(self.parent, candidate, self.context)

    def test_inactive_score_change_is_not_prefix_signal(self):
        candidate = copy.deepcopy(self.parent)
        candidate[self.task]['stages'][0]['constraint']['program']['outputs']['score'] = {'const': .2}
        with self.assertRaisesRegex(ValueError, 'no_effect'):
            hf.check_scope(self.parent, candidate, self.context)
        context = {'current_course': course_context('full_task')}
        self.assertEqual(hf.check_scope(self.parent, candidate, context)['status'], 'passed')

    def test_identical_candidate_rejected(self):
        with self.assertRaisesRegex(ValueError, 'no_effect'):
            hf.check_scope(self.parent, self.parent, self.context)

    def test_unchanged_downstream_cross_program_hard_read_rejected(self):
        parent = copy.deepcopy(self.parent)
        program = identity_program()
        program['outputs']['complete'] = {'read': ['stages', 'stage_01', 'score']}
        parent[self.task]['stages'][1]['constraint']['program'] = program
        candidate = copy.deepcopy(parent)
        candidate[self.task]['stages'][0]['constraint']['program']['definitions']['approach_credit'] = {'const': .4}
        with self.assertRaisesRegex(ValueError, 'cross-program'):
            hf.check_scope(parent, candidate, self.context)

    def test_actual_curriculum_wrapper_signal_and_reset(self):
        check = hf.execution_check(self.cfg, self.parent, self.candidate(), load('reward_config.json'), fixture(self.parent))
        self.assertEqual(check['status'], 'passed')
        self.assertTrue(check['actual_curriculum_wrapper'])
        self.assertEqual(check['changed_reward_steps'], 3)
        self.assertEqual(check['reset_replays'], 1)
        unchanged = hf.execution_check(self.cfg, self.parent, self.parent, load('reward_config.json'), fixture(self.parent))
        self.assertEqual(unchanged['status'], 'insufficient_coverage')

    def test_nonfinite_or_out_of_bounds_credit_rejected(self):
        candidate = self.candidate()
        candidate[self.task]['stages'][0]['constraint']['program']['definitions']['approach_credit'] = {'const': 2.}
        with self.assertRaises((RuntimeError, ValueError)):
            hf.execution_check(self.cfg, self.parent, candidate, load('reward_config.json'), fixture(self.parent))

    def make_round(self, folder):
        destination = folder/'feedback/update_000100'
        cfg = config()
        cfg['agent_runtime'] = {'run_root': str(folder), 'method_id': 'test-method'}
        for key in ('rules_path',):
            rule = folder/'rules'/key
            rule.parent.mkdir(exist_ok=True)
            rule.write_text('Frozen synthetic test rule; no model invocation.')
            cfg['agent_runtime'][key] = str(rule)
        cfg['_agent_diagnosis'] = {'request_id': 'request-100', 'context_id': 'course0/reset0',
            'trigger_update': 100, 'evidence_cutoff_update': 100, 'allow_activation': True,
            'pending_trial': None, 'final_budget': False}
        measured = {'course': 'open_alignment', 'reset': {'level_index': 0},
            'tasks': [{'success_rates': {'open_alignment': 0., 'native_success': 0.}}]}
        history = [{'report': {'update': 100, 'curriculum': measured}}]
        hf.prepare_context(cfg, destination, self.parent, history[0]['report'])
        candidate = self.candidate()
        hf.write(destination/'candidate_descriptors.json', candidate)
        report = {'status': 'accepted_for_trial', 'update': 100,
            'parent_descriptor_hash': digest(self.parent), 'descriptor_hash': digest(candidate),
            'descriptors': str(destination/'candidate_descriptors.json'),
            'trial_id': 'test-trial', 'expected_outcomes': [{'phase_expectation': 'Test hypothesis'}]}
        return cfg, destination, history, report

    def test_admission_activation_receipt_and_idempotent_reapply(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg, folder, history, report = self.make_round(Path(temporary))
            declared = {'primary_metric': 'native_success', 'primary_aggregation': 'each_task',
                'minimum_effect_delta': .1, 'max_updates': 1000,
                'minimum_post_evaluations': 3, 'predicted_transition': 'Synthetic retained approach',
                'falsification': 'No fixed-metric improvement after the declared budget'}
            report['escalation_plan'] = {'trial': declared}
            hf.finish_round(cfg, folder, report, self.parent, load('reward_config.json'), fixture(self.parent), history, {})
            self.assertEqual(report['admission_status'], 'trial_permitted')
            self.assertFalse(report['online_learning_validated'])
            self.assertEqual(report['trial_spec']['review_after_update'], 1100)
            self.assertEqual(report['trial_spec']['declared_primary_criterion'], declared)
            self.assertIsNot(report['trial_spec']['declared_primary_criterion'], declared)
            receipt = hf.read(report['admission_receipt'])
            self.assertEqual(receipt['trial_spec']['declared_primary_criterion'], declared)
            for _ in range(2):
                self.assertEqual(hf.verify_activation(cfg, folder.parent.parent, 100, report, self.parent), self.candidate())
            candidate = self.candidate(); candidate[self.task]['stages'][0]['constraint']['program']['definitions']['approach_credit'] = {'const': .5}
            hf.write(folder/'candidate_descriptors.json', candidate)
            with self.assertRaisesRegex(ValueError, 'changed'):
                hf.verify_activation(cfg, folder.parent.parent, 100, report, self.parent)

    def test_diagnosis_completes_while_pending_without_admission(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg, folder, history, report = self.make_round(Path(temporary))
            cfg['_agent_diagnosis']['allow_activation'] = False
            cfg['_agent_diagnosis']['pending_trial'] = {'trial_id': 'prior', 'status': 'pending', 'review_after_update': 500}
            hf.finish_round(cfg, folder, report, self.parent, load('reward_config.json'), {}, history, {})
            self.assertTrue(report['diagnosis_completed'])
            self.assertFalse(report['prior_trial_review_completed'])
            self.assertEqual(report['admission_status'], 'not_requested')
            self.assertEqual(report['status'], 'no_change')

    def test_frozen_rules_and_request_are_rechecked_at_activation(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg, folder, history, report = self.make_round(Path(temporary))
            hf.finish_round(cfg, folder, report, self.parent, load('reward_config.json'), fixture(self.parent), history, {})
            cfg['_agent_diagnosis']['context_id'] = 'different-reset'
            with self.assertRaisesRegex(ValueError, 'context changed'):
                hf.verify_activation(cfg, folder.parent.parent, 100, report, self.parent)
            cfg['_agent_diagnosis']['context_id'] = 'course0/reset0'
            Path(cfg['agent_runtime']['rules_path']).write_text('tampered')
            with self.assertRaisesRegex(ValueError, 'rule file changed'):
                hf.verify_activation(cfg, folder.parent.parent, 100, report, self.parent)

    def test_learner_evidence_records_actual_wrapper_and_excludes_tail(self):
        cfg = config(); cfg['curriculum']['courses'][0]['horizon'] = 2
        rows = fixture(self.parent)['synthetic_fixture']
        result = hf.learner_signal_evidence(cfg, self.parent[self.task], rows)
        self.assertEqual(len(result['transitions']), 2)
        self.assertEqual(result['excluded_tail_steps'], 1)
        self.assertTrue(result['transitions'][-1]['curriculum_truncated'])
        self.assertIn('stage_01/approach_credit', result['transitions'][0]['credits'])


    def test_trace_uses_observed_usage_and_unknowns(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            attempt = folder/'diagnosis/attempt_00'
            attempt.mkdir(parents=True)
            hf.write(attempt/'timing.json', {'wall_seconds': .5, 'status': 'returned', 'provider_usage': [
                {'input_tokens': 10, 'cached_input_tokens': 2, 'output_tokens': 3}]})
            (attempt/'stdout.jsonl').write_text(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 10}})+'\n')
            cfg = {'agent_runtime': {'trace_renderer_path': str(ROOT/'tools/render_trace.py')}}
            hf.export_trace(cfg, folder); hf.export_trace(cfg, folder)
            trace = json.loads((folder/'agent_steps.json').read_text())
            self.assertEqual(trace['origin'], 'observed')
            self.assertEqual(len(trace['steps']), 2)
            self.assertEqual(trace['steps'][0]['usage']['input_tokens'], 10)
            self.assertIsNone(trace['steps'][0]['started_at'])
            self.assertNotIn('usage', trace['steps'][1])
            self.assertEqual(len((folder/'events.jsonl').read_text().splitlines()), 2)
            self.assertTrue((folder/'agent_steps.html').is_file())

    def test_rule_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary); (folder/'rule').write_text('rule')
            (folder/'link').symlink_to(folder/'rule')
            with self.assertRaisesRegex(ValueError, 'Symlink'):
                hf.file_ref(folder/'link')


if __name__ == '__main__':
    unittest.main()
