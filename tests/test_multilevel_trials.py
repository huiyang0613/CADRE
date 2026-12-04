"""Candidate classification, independent admission and fair checkpoint selection."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre.framework import multilevel_feedback as levels, branch_trials as branches
from cadre.framework import agent_feedback as hf
from cadre.framework.config import digest
from cadre.framework.curriculum import Coordinator
from cadre.feedback.program import programs
import test_agent_feedback as admission_fixtures
from test_agent_feedback import config, fixture, load


def policy():
    return {'enabled': True, 'policy_id': levels.POLICY_ID, 'levels': [3, 4],
        'selection': 'first_promotion_then_fixed_progress_v1',
        'execution': 'parallel_matched_checkpoint_v1', 'max_trial_updates': 1000,
        'tie_tolerance': .05, 'early_stop': 'matched_first_promotion_v1',
        'parallel': {'device_groups': [['0'], ['0'], ['1'], ['2']], 'poll_seconds': 1, 'shutdown_grace_seconds': 30}}


class MultilevelTests(unittest.TestCase):
    def setUp(self):
        self.parent = load('initial_descriptors.json')
        self.task = next(iter(self.parent))
        self.course = config()['_curriculum_feedback']
        self.program = self.parent[self.task]['stages'][0]['constraint']['program']
        old = self.program['definitions']['approach_credit']
        self.expressions = {1: {'op': 'mul', 'args': [{'const': .8}, old]},
                            2: {'op': 'sqrt', 'args': [old]}, 3: {'const': .4}}

    def candidate(self, level):
        candidate = copy.deepcopy(self.parent)
        candidate[self.task]['stages'][0]['constraint']['program']['definitions']['approach_credit'] = self.expressions[level]
        return candidate

    def test_actual_graph_classification_and_unused_helper(self):
        for level in (1, 2, 3):
            self.assertEqual(levels.classify(self.parent, self.candidate(level), self.course), level)
        unused = copy.deepcopy(self.parent)
        unused[self.task]['stages'][0]['constraint']['program']['definitions']['unused'] = {'const': .9}
        self.assertEqual(levels.classify(self.parent, unused, self.course), 0)
        self.assertEqual(levels.classify(self.parent, self.parent, self.course), 0)

    def test_soft_gate_numeric_change_is_structural(self):
        def gate(x):
            return {'op': 'where', 'args': [{'op': 'gt', 'args': [{'read': ['gripper', 'aperture_fraction']}, {'const': x}]},
                                          {'const': .4}, {'const': .2}]}
        self.expressions[1] = gate(.4); self.expressions[2] = gate(.6)
        self.assertEqual(levels.classify(self.candidate(1), self.candidate(2), self.course), 3)

    def test_rational_univariate_curves_keep_their_level(self):
        x = {'read': ['state', 'gripper', 'aperture_fraction']}
        c = {'read': ['constraint', 'phase_contract', 'closure_min_travel_m']}
        ratio = {'op': 'div', 'args': [x, c]}
        self.expressions[1] = {'op': 'clamp', 'args': [ratio, {'const': 0}, {'const': 1}]}
        parent = self.candidate(1)
        curves = [
            {'op': 'div', 'args': [x, {'op': 'add', 'args': [x, c]}]},
            {'op': 'sub', 'args': [{'const': 1}, {'op': 'div', 'args': [
                {'const': 1}, {'op': 'add', 'args': [{'const': 1}, ratio]}]}]},
        ]
        for expr in curves:
            self.expressions[2] = expr
            self.assertEqual(levels.classify(parent, self.candidate(2), self.course), 2)
        self.expressions[3] = {'op': 'add', 'args': [curves[0],
            {'read': ['state', 'bodies', '$subject', 'position']}]}
        self.assertEqual(levels.classify(parent, self.candidate(3), self.course), 3)

    def proposal(self):
        template, row = next(iter(programs(self.parent).items()))
        cases = {'issue': {'case_id': 'issue', 'template_id': template, 'task_id': self.task}}
        evidence = {'observed': {'task_id': self.task}}
        limits = {'fixed_target': 'open_alignment', 'minimum_effect_delta': .1,
                  'trial_updates': 1000, 'min_post_evaluations': 3}
        causal = 'Test the same observed approach guidance failure.'
        value = {'summary': 'Three alternatives from one parent.', 'causal_objective': causal,
                 'case_ids': ['issue'], 'candidates': []}
        path = '/definitions/approach_credit'
        for level in (1, 2, 3):
            edit = {'template_id': template, 'parent_program_hash': row['program_hash'],
                'hypothesis': 'A synthetic test hypothesis.', 'alternatives': 'A competing physical explanation.',
                'expected_online_effect': 'A future fixed-reference effect.', 'evidence_refs': ['observed'],
                'operations': [{'op': 'replace', 'path': path, 'value_json': json.dumps(self.expressions[level])}], 'checks': []}
            revision = {'case_id': 'issue', 'decision': 'revise', 'edit_paths': [path],
                **{k: 'A concrete synthetic test statement.' for k in ('observation', 'hypothesis', 'reason',
                    'phase_expectation', 'native_expectation', 'falsification')}}
            trial = {'structural_strategy': 'A declared synthetic reward strategy.', 'causal_objective': causal,
                'changed_paths': [path], 'predicted_transition': 'Approach should improve in future observations.',
                'competing_explanation': 'The observed control strategy may dominate reward.',
                'primary_metric': 'open_alignment', 'primary_aggregation': 'each_task', 'minimum_effect_delta': .1,
                'max_updates': 1000, 'minimum_post_evaluations': 3,
                'falsification': 'No increase after the declared trial budget.', 'stop_criteria': ['Nonfinite reward stops training.']}
            sub = {'summary': 'A candidate for testing.', 'case_revisions': [revision],
                'response': {'summary': 'A concrete reward patch.', 'decision': 'revise', 'edits': [edit], 'unavailable_measurements': []}}
            value['candidates'].append({'level': level, 'status': 'proposed', 'reason': 'Evidence-linked synthetic alternative.',
                                        'submission': sub, 'trial': trial})
        return value, levels.proposal_schema(cases, limits), cases, evidence

    def test_submission_contract_exposes_hash_and_pointer_errors_without_changing_rewards(self):
        import jsonschema
        value, schema, cases, evidence = self.proposal()
        catalog = programs(self.parent)
        original = copy.deepcopy(value)
        self.assertEqual(levels.submission_metadata_errors(value, catalog, cases), [])
        row = value['candidates'][1]
        edit = row['submission']['response']['edits'][0]
        edit['parent_program_hash'] = edit['parent_program_hash'][:-1]
        row['submission']['response']['edits'].append(copy.deepcopy(edit))
        row['trial']['changed_paths'] = [edit['template_id']+':/definitions/approach_credit']
        errors = levels.submission_metadata_errors(value, catalog, cases)
        message = '; '.join(errors)
        self.assertIn('duplicate template', message)
        self.assertIn(catalog[edit['template_id']]['program_hash'], message)
        self.assertIn("expected ['/definitions/approach_credit']", message)
        limits = {'fixed_target': 'open_alignment', 'minimum_effect_delta': .1,
                  'trial_updates': 1000, 'min_post_evaluations': 3}
        bound = levels.proposal_schema(cases, limits, catalog=catalog)
        jsonschema.validate(original, bound)
        for field in ('hash', 'path'):
            malformed = copy.deepcopy(original)
            row = malformed['candidates'][1]
            if field == 'hash':
                row['submission']['response']['edits'][0]['parent_program_hash'] = 'wrong'
            else:
                row['trial']['changed_paths'] = ['template:/outputs/score']
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(malformed, bound)
        result = levels.validate_proposal(original, bound, self.parent, cases, evidence, {'current_course': self.course})
        self.assertEqual(set(result), {1, 2, 3})

    def test_real_program_proposal_validation_rejects_mislabel_and_hard_edit(self):
        value, schema, cases, evidence = self.proposal()
        context = {'current_course': self.course}
        result = levels.validate_proposal(value, schema, self.parent, cases, evidence, context)
        self.assertEqual(set(result), {1, 2, 3})
        wrong = copy.deepcopy(value); wrong['candidates'][0]['submission'] = copy.deepcopy(value['candidates'][1]['submission'])
        with self.assertRaisesRegex(ValueError, 'mislabeled'):
            levels.validate_proposal(wrong, schema, self.parent, cases, evidence, context)
        wrong = copy.deepcopy(value)
        wrong['candidates'][0]['submission']['response']['edits'][0]['operations'][0]['path'] = '/definitions/event_lifting'
        with self.assertRaises(ValueError):
            levels.validate_proposal(wrong, schema, self.parent, cases, evidence, context)


    def test_two_branch_policy_asks_only_for_l3_in_the_joint_call(self):
        cfg = {'agent_runtime': {'multilevel': policy()}, 'feedback': {'trial_updates': 1000}, 'expected_world_size': 1}
        self.assertEqual(levels.proposal_levels(cfg), [3])
        for wrong in ([3], [1, 4], [2, 3, 4]):
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, 'Unsupported multilevel'):
                levels.options({**cfg, 'agent_runtime': {'multilevel': {**policy(), 'levels': wrong}}})
        text = levels.prompt([3])
        self.assertIn('Design one structural reward intervention', text)
        self.assertIn('Give one executable L3 candidate', text)
        self.assertNotIn('L1 parameters', text)
        self.assertNotIn('L2 shaping_curve', text)
        value, _, cases, evidence = self.proposal()
        limits = {'fixed_target': 'open_alignment', 'minimum_effect_delta': .1,
                  'trial_updates': 1000, 'min_post_evaluations': 3}
        schema = levels.proposal_schema(cases, limits, levels=[3])
        context = {'current_course': self.course}
        only = copy.deepcopy(value); only['candidates'] = [value['candidates'][2]]
        self.assertEqual(set(levels.validate_proposal(only, schema, self.parent, cases, evidence, context, [3])), {3})
        # A coefficient-only or curve-only change cannot pass as L3.
        for source in (0, 1):
            wrong = copy.deepcopy(only); wrong['candidates'][0]['submission'] = copy.deepcopy(value['candidates'][source]['submission'])
            with self.subTest(source), self.assertRaisesRegex(ValueError, 'mislabeled'):
                levels.validate_proposal(wrong, schema, self.parent, cases, evidence, context, [3])

    def test_trial_descriptions_may_differ_but_fixed_metrics_and_budgets_cannot(self):
        import jsonschema
        value, schema, cases, evidence = self.proposal()
        for row in value['candidates']:
            row['trial']['causal_objective'] = 'Test a distinct mechanism against the same fixed course target.'
        result = levels.validate_proposal(value, schema, self.parent, cases, evidence,
                                         {'current_course': self.course})
        self.assertEqual(set(result), {1, 2, 3})
        for key, invalid in (('primary_metric', 'native_success'), ('max_updates', 2000),
                             ('minimum_effect_delta', .01)):
            changed = copy.deepcopy(value)
            changed['candidates'][0]['trial'][key] = invalid
            with self.assertRaises(jsonschema.ValidationError):
                levels.validate_proposal(changed, schema, self.parent, cases, evidence,
                                         {'current_course': self.course})

    def test_l4_is_generated_even_when_l1_l3_generation_fails(self):
        from cadre.framework.feedback_errors import FeedbackUnavailableError
        value, _, cases, evidence = self.proposal()
        cfg = config(); cfg['agent_runtime']['multilevel'] = policy()
        cfg['_agent_context'] = {'current_course': {**self.course, 'target': 'open_alignment'}}
        packet = {'temporal_reviews': [{'task_id': self.task,
            'diagnosis': {'cases': list(cases.values())}}],
            'learning_history': [{'update': 100}], 'method_hash': 'synthetic'}
        with tempfile.TemporaryDirectory() as temporary, \
                patch('cadre.framework.constraint_search.call_agent',
                      side_effect=FeedbackUnavailableError('Synthetic exhausted provider')), \
                patch('cadre.framework.course_redesign.run',
                      return_value=({'level': 4, 'status': 'not_applicable'}, None)) as redesign:
            with self.assertRaises(FeedbackUnavailableError):
                levels.run_proposal(cfg, Path(temporary), self.parent, {}, packet, evidence)
            redesign.assert_called_once()

    def test_early_promotion_beats_late_higher_rate_without_level_veto(self):
        def row(level, at, rate, promoted=True, eligible=True):
            return dict(level=level, end_update=at, primary_rate=rate, promoted=promoted,
                        effect_delta=rate, retention_delta=0., selection_eligible=eligible)
        choose = lambda rows: branches.select(rows, min_effect=.1, regression_delta=.1, tie_tolerance=.05)
        self.assertEqual(choose([row(1, 500, .9), row(2, 300, .8), row(3, 400, 1.)])[0], 2)
        self.assertEqual(choose([row(1, 300, .8), row(2, 300, .84), row(3, 500, 1.)])[0], 1)
        self.assertEqual(choose([row(1, 300, .9, eligible=False), row(2, 400, .8)])[0], 1)
        self.assertIsNone(choose([row(1, 1000, .05, False), row(2, 1000, 0., False)])[0])
        bad = row(2, 1000, .3, False); bad['retention_delta'] = -.3
        self.assertIsNone(choose([bad])[0])

    def test_promotion_cannot_bypass_physical_retention(self):
        regressed = dict(level=4, promoted=True, end_update=300, primary_rate=.9,
                         effect_delta=.9, retention_delta=-.5)
        retained = dict(level=2, promoted=True, end_update=400, primary_rate=.8,
                        effect_delta=.8, retention_delta=-.1)
        choose = lambda rows: branches.select(rows, min_effect=.1, regression_delta=.1, tie_tolerance=.05)
        self.assertEqual(choose([regressed, retained]), (2, 'first_fixed_promotion'))
        self.assertIsNone(choose([regressed])[0])

    def test_escalation_requires_actual_stronger_trial_before_any_winner(self):
        candidates = [{'level': 1, 'descriptor_hash': 'R1', 'actual_intervention_level': 1},
                      {'level': 4, 'descriptor_hash': 'R4', 'actual_intervention_level': 2}]
        report = {'feedback_escalation': {'active': True}, 'admitted_candidates': candidates}
        rows = [{**candidate, 'ppo_updates': 200} for candidate in candidates]
        receipt = branches.verify_stronger_tests(report, rows)
        self.assertEqual(receipt['tested_levels'], [4])
        with self.assertRaisesRegex(ValueError, 'Every admitted'):
            branches.verify_stronger_tests(report, rows[:1])
        rows[1]['ppo_updates'] = 0
        with self.assertRaisesRegex(ValueError, 'actual training'):
            branches.verify_stronger_tests(report, rows)
        rows[1]['ppo_updates'] = 200
        candidates[1]['actual_intervention_level'] = 1
        rows[1]['actual_intervention_level'] = 1
        with self.assertRaisesRegex(ValueError, 'actually tested'):
            branches.verify_stronger_tests(report, rows)
        candidates[1].pop('actual_intervention_level')
        with self.assertRaisesRegex(ValueError, 'independently classified'):
            branches.verify_stronger_tests(report, rows)

    def test_escalation_rejects_evidence_substitution_and_still_starts_l4(self):
        import jsonschema
        value, _, cases, evidence = self.proposal()
        escalation = {'active': True, 'level': 1, 'identity': 'synthetic',
            'fixed_target': 'open_alignment', 'minimum_effect_delta': .1,
            'trial_updates': 1000, 'min_post_evaluations': 3,
            'available_evidence_tools': ['fixed_evaluation'],
            'current_update': 100, 'evaluation_every': 100, 'evidence_collection_used': False}
        text = 'A concrete discriminating measurement is needed.'
        plan = {'action': 'request_specific_evidence', 'case_ids': ['issue'], 'evidence_refs': ['observed'],
            'observation': text, 'rationale': text, 'trial': None, 'profile_revision': None,
            'evidence_request': {'blocking_condition': 'insufficient_trial_coverage',
                'missing_measurement': text, 'why_required_for_structural_trial': text,
                'tool': 'fixed_evaluation', 'task_id': self.task,
                'measurement_path': '/curriculum/tasks/0/success_rates/open_alignment',
                'checkpoint_update': 300, 'start_step': 0, 'end_step': 0, 'max_calls': 1,
                'max_control_steps': 1, 'hypothesis_a_prediction': 'The fixed target improves with learning.',
                'hypothesis_b_prediction': 'The fixed target remains unchanged.', 'decision_after_measurement': text,
                'execution': 'new_training', 'max_training_updates': 200, 'review_after_update': 300}}
        value.update(candidates=[], escalation_plan=plan)
        context = {'current_course': {**self.course, 'target': 'open_alignment'},
                   'feedback_escalation': escalation}
        schema = levels.proposal_schema(cases, escalation, escalation=escalation, evidence_refs=evidence)
        with self.assertRaises(jsonschema.ValidationError):
            levels.validate_proposal(value, schema, self.parent, cases, evidence, context)
        with tempfile.TemporaryDirectory() as temporary:
            cfg = config(); cfg['agent_runtime']['multilevel'] = policy()
            cfg['_feedback_escalation'] = escalation; cfg['_agent_context'] = context
            packet = {'temporal_reviews': [{'task_id': self.task,
                'diagnosis': {'cases': list(cases.values())}}],
                'learning_history': [{'update': 100}], 'method_hash': 'synthetic'}
            with patch('cadre.framework.constraint_search.call_agent', return_value=value), \
                    patch('cadre.framework.course_redesign.run',
                        return_value=({'level':4,'status':'not_applicable'},None)) as redesign:
                with self.assertRaises(jsonschema.ValidationError):
                    levels.run_proposal(cfg, Path(temporary), self.parent, {}, packet, evidence)
            redesign.assert_called_once()

    def test_escalation_accepts_complete_reward_candidates_without_action_plan(self):
        value, _, cases, evidence = self.proposal()
        escalation = {'active':True,'allowed_actions':['propose_bounded_trial']}
        limits = {'fixed_target':'open_alignment','minimum_effect_delta':.1,
            'trial_updates':1000,'min_post_evaluations':3}
        schema=levels.proposal_schema(cases,limits,escalation=escalation,evidence_refs=evidence)
        self.assertEqual(set(levels.validate_proposal(value,schema,self.parent,cases,evidence,
            {'current_course':self.course,'feedback_escalation':escalation})),{1,2,3})

    def test_matching_state_admission_and_tamper_detection(self):
        import torch
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            helper = admission_fixtures.AdmissionTests(); helper.setUp()
            cfg, folder, history, report = helper.make_round(root)
            cfg['output'] = str(root)
            report = hf.finish_round(cfg, folder, report, self.parent, load('reward_config.json'), fixture(self.parent), history, {})
            report.update(level=3, artifact_dir=str(folder))
            cfg['agent_runtime']['multilevel'] = policy()
            saved = {'update': 100, 'config': copy.deepcopy(cfg), 'descriptors': self.parent,
                'descriptor_hash': digest(self.parent), 'curriculum': Coordinator(cfg).state_dict(),
                'agent': {'w': torch.tensor([.1, .2])}, 'optimizer': {'state': {0: {'momentum': torch.tensor([.4])}}},
                'torch_rng': torch.get_rng_state(), 'cuda_rng': [], 'embeddings': torch.zeros(1, 0)}
            source = root/'comparisons/update_000100/parent_checkpoint.pt'
            branches.save(source, saved)
            request = {'update': 100, 'parent_checkpoint': branches.ref(source)}
            target = source.parent/'L3'
            branch_cfg = branches.prepare_branch(cfg, request, report, target, 1100)
            start = torch.load(target/'start.pt', weights_only=False)
            self.assertEqual(branches.learning_identity(start), branches.learning_identity(saved))
            self.assertNotEqual(start['descriptor_hash'], saved['descriptor_hash'])
            self.assertEqual(start['curriculum']['pass_streak'], 0)
            self.assertEqual(start['curriculum']['course_index'], saved['curriculum']['course_index'])
            branches.verify_branch(branch_cfg, target/'start.pt', start)
            start['optimizer']['state'][0]['momentum'][0] += 1
            with self.assertRaisesRegex(ValueError, 'learning state'):
                branches.verify_branch(branch_cfg, target/'start.pt', start)

    def test_interrupted_branch_continues_from_its_own_state_in_a_new_comparison(self):
        import torch
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            helper = admission_fixtures.AdmissionTests(); helper.setUp()
            cfg, folder, history, report = helper.make_round(root)
            cfg['output'] = str(root)
            report = hf.finish_round(cfg, folder, report, self.parent, load('reward_config.json'), fixture(self.parent), history, {})
            report.update(level=3, artifact_dir=str(folder))
            cfg['agent_runtime']['multilevel'] = policy()
            saved = {'update': 100, 'config': copy.deepcopy(cfg), 'descriptors': self.parent,
                'descriptor_hash': digest(self.parent), 'curriculum': Coordinator(cfg).state_dict(),
                'agent': {'w': torch.tensor([.1, .2])}, 'optimizer': {'state': {0: {'momentum': torch.tensor([.4])}}},
                'torch_rng': torch.get_rng_state(), 'cuda_rng': [], 'embeddings': torch.zeros(1, 0)}
            source = root/'comparisons/update_000100/parent_checkpoint.pt'
            branches.save(source, saved)
            request = {'update': 100, 'parent_checkpoint': branches.ref(source)}
            old = source.parent/'L3'
            branches.prepare_branch(cfg, request, report, old, 1100)
            # The interrupted worker: one completed boundary at 200, then killed at 250.
            trained = torch.load(old/'start.pt', weights_only=False)
            trained['agent']['w'] += 1
            trained['update'] = 250
            trained['curriculum'].update(last_review_update=200, last_boundary_completed_update=200)
            branches.save(old/'latest.pt', trained)
            (old/'evaluations/update_000200').mkdir(parents=True)
            (old/'evaluations/update_000200/report.json').write_text(json.dumps({'update': 200}))
            (old/'checkpoints').mkdir()
            branches.save(old/'checkpoints/update_000200.pt', trained)
            before = {p: branches.sha(p) for p in old.rglob('*') if p.is_file()}

            target = root/'comparisons/update_000100_maintenance_v4/L3'
            branch_cfg = branches.prepare_branch(cfg, request, report, target, 1100)
            item = {'level': 3, 'branch': str(old), 'checkpoint': branches.ref(old/'latest.pt')}
            resume = branches.continue_branch(cfg, target, item)
            self.assertEqual(resume, target/'continuation.pt')
            self.assertEqual(branches.continue_branch(cfg, target, item), resume)
            continued = torch.load(resume, weights_only=False)
            self.assertEqual(continued['update'], 250)
            self.assertEqual(continued['config']['output'], str(target))
            self.assertEqual(branches.learning_identity(continued), branches.learning_identity(trained))
            self.assertTrue((target/'evaluations/update_000200/report.json').is_file())
            self.assertTrue((target/'checkpoints/update_000200.pt').is_file())
            self.assertEqual(before, {p: branches.sha(p) for p in old.rglob('*') if p.is_file()})
            branches.verify_branch(branch_cfg, resume, continued)
            with self.assertRaisesRegex(ValueError, 'recorded interrupted state'):
                branches.verify_branch(branch_cfg, target/'start.pt', continued)
            continued['agent']['w'] += 1
            with self.assertRaisesRegex(ValueError, 'recorded interrupted state'):
                branches.verify_branch(branch_cfg, resume, continued)
            # A completed branch is selected from its own result, never continued.
            (old/'branch_complete.json').write_text('{}')
            other = root/'comparisons/update_000100_maintenance_v5/L3'
            branches.prepare_branch(cfg, request, report, other, 1100)
            with self.assertRaisesRegex(ValueError, 'interrupted branch'):
                branches.continue_branch(cfg, other, item)

    def test_all_excluded_candidates_do_not_create_a_comparison_reference(self):
        cfg = config()
        cfg['_agent_diagnosis'] = {'request_id': 'synthetic', 'pending_trial': None}
        cfg['_agent_context'] = {'context_hash': 'synthetic'}
        report = {'update': 100, 'parent_descriptor_hash': digest(self.parent),
            'descriptor_hash': digest(self.parent), 'trial_id': None,
            'candidates': [{'level': level, 'status': 'not_applicable'} for level in (1, 2, 3, 4)],
            'comparison_result': '/obsolete/placeholder.json'}
        calls = []
        def regenerate(cfg, destination, parent, reward, packet, evidence, *, generate, rejections):
            calls.append((list(generate), {k: len(v) for k, v in rejections.items()}))
            return {'candidates': [{'level': level, 'status': 'not_applicable', 'reason': 'still not applicable'}
                                   for level in generate]}
        with tempfile.TemporaryDirectory() as temporary, patch.object(levels, 'run_proposal', side_effect=regenerate):
            folder = Path(temporary)/'feedback/update_000100'
            result = levels.admit(cfg, folder, report, self.parent, load('reward_config.json'), {},
                                  [{'report': {'update': 100}}], {})
            # Every unadmitted level is generated again, told about each earlier rejection.
            wanted = sorted(levels.options(cfg)['levels'])
            self.assertEqual(calls, [(wanted, {l: 1 for l in wanted}), (wanted, {l: 2 for l in wanted})])
            self.assertEqual(len(result['candidate_regenerations']), levels.REGENERATIONS_PER_LEVEL)
            self.assertEqual(result['status'], 'no_change')
            self.assertEqual(result['decision'], 'keep')
            self.assertEqual(result['admitted_candidates'], [])
            self.assertNotIn('comparison_result', result)
            self.assertNotIn('comparison_result', json.loads((folder/'multilevel_candidates.json').read_text()))


if __name__ == '__main__':
    unittest.main()
