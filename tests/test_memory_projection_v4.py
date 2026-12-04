"""Versioned checked memory compression; synthetic runs and no model calls."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from test_agent_memory import TASK, payload
from cadre.framework import feedback, course_redesign, agent_feedback, agent_memory, temporal_evidence
from cadre.framework.agent_memory import (AgentMemory, MemoryBudgetExceeded,
    project_summary, reference_token_count, validate_context)
from cadre.framework.memory_projection import VERSION, validate_projection


def verbose_payload():
    value = payload()
    case = next(iter(value['cases'].values()))
    case['physical_observation'] = 'The bottle slips from the gripper.'
    case['hypothesis'] = 'Insufficient coordinated motion may explain the failure.'
    explanation = ('The inspection follows the declared comparison protocol. '
        + ('The physical history provides context for the intervention. ' * 1200)
        + 'The bottle slips from the gripper. '
        + ('Insufficient coordinated motion may explain the failure. ' * 100)
        + 'The comparison does not establish a causal benefit. '
        + 'Evidence remains uncertain.')
    value['case_revisions'][0]['reason'] = explanation
    value['trial_spec'] = {'max_updates': 1000, 'review_after_update': 1100,
        'minimum_effect_delta': .1, 'falsification': 'Lift does not improve at the deadline.',
        'stop_rules': ['Stop when retained grasp deteriorates.'], 'rollback': 'Restore the parent.'}
    value['trial_review'] = {'outcome': 'no_improvement', 'fixed_target_delta': -.1,
        'physical_prediction_outcome': 'inconclusive'}
    return value


class CheckedMemoryProjectionTests(unittest.TestCase):
    def test_v4_makes_repeated_explanation_fit_without_mutating_raw_or_v3(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            old = AgentMemory(run/'memory', run_root=run, registry_hash='method')
            event = old.record('100:completed', verbose_payload())
            before = {p: p.read_bytes() for p in (run/'memory').rglob('*.json')}
            with self.assertRaises(MemoryBudgetExceeded):
                old.retrieve_context(TASK, {}, token_budget=8000)
            new = AgentMemory(run/'memory', run_root=run, registry_hash='method', engine_version=VERSION)
            context = new.retrieve_context(TASK, {}, token_budget=8000)
            validate_context(context)
            self.assertEqual(context['engine_version'], VERSION)
            self.assertEqual(new.storage.name, VERSION)
            self.assertEqual(old.storage.name, 'semantic_projection_v3')
            self.assertEqual(context['entries'][0]['payload_sha256'], event['payload_sha256'])
            self.assertTrue(context['coverage']['latest_round_complete'])
            self.assertLess(context['budget']['tokens'], 4000)
            self.assertEqual(before, {p: p.read_bytes() for p in before})
            value = context['entries'][0]
            self.assertEqual(value['trial_spec'], verbose_payload()['trial_spec'])
            self.assertEqual(value['trial_review'], verbose_payload()['trial_review'])
            for key in ('physical_observation', 'hypothesis', 'alternative_causes', 'blocked_condition'):
                self.assertEqual(value['cases'][0][key], next(iter(verbose_payload()['cases'].values()))[key])
            text = value['cases'][0]['revision']['reason']
            self.assertIn('does not establish a causal benefit', text)
            self.assertIn('Evidence remains uncertain.', text)
            self.assertTrue(value['projection']['semantic_compaction']['excerpts'])
            self.assertEqual(project_summary(value, engine_version=VERSION), value)

    def test_unique_middle_outcome_and_negation_are_never_keyword_filtered(self):
        original = {'cases': [{'case_id': 'case', 'revision': {'reason':
            'Opening explanation. ' + ('Repetitive historical commentary. ' * 300)
            + 'The bottle slips from the gripper. '
            + 'The comparison does not establish causality. '
            + 'The cause remains uncertain. Closing explanation.'}}]}
        baseline = project_summary(original)
        result = project_summary(original, engine_version=VERSION)
        validate_projection(baseline, result)
        reason = result['cases'][0]['revision']['reason']
        for sentence in ('The bottle slips from the gripper.',
                'The comparison does not establish causality.', 'The cause remains uncertain.'):
            self.assertIn(sentence, reason)
        self.assertLess(reference_token_count(result), reference_token_count(baseline))
        changed = copy.deepcopy(result)
        changed['cases'][0]['revision']['reason'] = reason.replace('The bottle slips from the gripper. ', '')
        with self.assertRaises(ValueError):
            validate_projection(baseline, changed)

    def test_validator_rejects_changed_critical_fields_or_uncovered_omission(self):
        original = project_summary({'cases': [{'case_id': 'case', 'physical_observation': 'No improvement.',
            'hypothesis': 'Potential coordination failure.', 'revision': {
                'reason': 'First explanation. ' + ('Repeated contextual note. '*300)
                    + 'The bottle slips from the gripper. Last explanation.',
                'falsification': 'No lift after 1000 updates.'}}],
            'trial_spec': {'max_updates': 1000}, 'trial_review': {'outcome': 'no_improvement'}})
        result = project_summary(original, engine_version=VERSION)
        for kind in ('case_id', 'falsification', 'budget', 'outcome'):
            changed = copy.deepcopy(result)
            if kind == 'case_id': changed['cases'][0]['case_id'] = 'different'
            elif kind == 'falsification': changed['cases'][0]['revision']['falsification'] = 'Relaxed'
            elif kind == 'budget': changed['trial_spec']['max_updates'] = 2000
            else: changed['trial_review']['outcome'] = 'improved'
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, 'protected'):
                validate_projection(original, changed)
        changed = copy.deepcopy(result)
        receipt = changed['projection']['semantic_compaction']['excerpts'][0]
        receipt['retained_sentence_ids'].pop(-2)
        with self.assertRaisesRegex(ValueError, 'unique source sentence'):
            validate_projection(original, changed)

    def test_irreducible_unique_memory_defers_without_omitting_latest_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            bank = AgentMemory(run/'memory', run_root=run, registry_hash='method', engine_version=VERSION)
            value = payload()
            value['case_revisions'][0]['reason'] = ' '.join(
                f'At checkpoint {i} the observed outcome remains unresolved.' for i in range(3000))
            bank.record('100:completed', value)
            with self.assertRaises(MemoryBudgetExceeded):
                feedback.retrieve_memory_context(bank, {TASK: {}}, 12000, preferred_token_budget=8000)
            self.assertEqual(len(list((run/'memory/events').glob('*.json'))), 1)

    def test_v4_factory_combined_accounting_and_isolated_redesign_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            cfg = {'agent_runtime': {'memory': {'projection_version': VERSION}}}
            bank = feedback.indexed_memory(cfg, run, 'method')
            value = verbose_payload()
            # Existing implementation metadata is never a compaction witness.
            next(iter(value['cases'].values()))['blocked_condition']['implementation'] = 'DO_NOT_DELIVER_CODE'
            bank.record('100:completed', value)
            contexts = feedback.retrieve_memory_context(bank, {TASK: {}}, 12000, preferred_token_budget=8000)
            self.assertLessEqual(reference_token_count(contexts), 8000)
            context = contexts[TASK]
            validate_context(context)
            history = json.dumps(course_redesign._history(contexts))
            self.assertNotIn('DO_NOT_DELIVER_CODE', history)
            self.assertIn('The bottle slips from the gripper.', history)
            self.assertIn('A valid attempt is rejected by the predicate.', history)
            self.assertIn('Evidence remains uncertain.', history)
            self.assertIn('no_improvement', history)
            self.assertEqual(feedback.indexed_memory({'agent_runtime': {'memory': {}}}, run, 'method').engine_version,
                'semantic_projection_v3')
            with self.assertRaises(ValueError):
                feedback.indexed_memory({'agent_runtime': {'memory': {'projection_version': 'unknown'}}}, run, 'method')

    def test_complete_request_counts_compaction_receipts_and_preserves_original_criteria(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            bank = AgentMemory(run/'memory', run_root=run, registry_hash='method', engine_version=VERSION)
            value = verbose_payload(); value['trial_id'] = 'trial-100'
            bank.record('100:completed', value)
            contexts = feedback.retrieve_memory_context(bank, {TASK: {}}, 12000, preferred_token_budget=8000)
            cfg = {'tasks': [TASK], 'agent_runtime': {'memory': {
                'id': 'agent_memory_v1', 'projection_version': VERSION, 'token_budget': 12000,
                'preferred_token_budget': 8000}}, '_agent_memory_context': contexts,
                '_agent_context': {'profile': agent_feedback.PROFILE, 'rules': {}}}
            _, packet = agent_feedback.prompt_context(cfg, 'Synthetic review', {'task_id': TASK})
            receipt = packet['memory_delivery']
            self.assertEqual(receipt['aggregate_memory_tokens'], reference_token_count({
                'prior_feedback': contexts, 'expanded_memory': []}))
            request = temporal_evidence.measure_agent_request(cfg, 'Synthetic review',
                {'task_id': TASK}, {'type': 'object'})
            self.assertGreater(request['text_tokens'], receipt['aggregate_memory_tokens'])
            self.assertLess(request['text_tokens'], 64000)
            case = next(iter(value['cases'].values()))
            revision = value['case_revisions'][0]
            issue = {**case, 'selected_at_update': 100, 'trial_id': 'trial-100',
                'expected_outcome': {key: revision[key] for key in
                    ('case_id', 'phase_expectation', 'native_expectation', 'falsification')}}
            delivered = agent_feedback.delivered_prior_criterion(issue, contexts[TASK])
            self.assertIsNotNone(delivered)

    def test_latest_trial_baseline_detail_is_archived_only_when_the_round_does_not_fit(self):
        def with_baseline(states):
            value = payload()
            row = {'episode_count': states, 'success_rates': {'stage_01': .5}, 'event_counts': {'stage_01': 3},
                'init_indices': [f'validation_seed_{i}' for i in range(states)],
                'population_statistics': {'signals': {f'signal_{s}': {'mean': .5 + s, 'quantiles': [s * .1 + i for i in range(states)]}
                                                      for s in range(6)}}}
            value['trial_spec'] = {'max_updates': 1000, 'activation_update': 100,
                'baseline_fixed_metrics': {'course': 'stage_01', 'tasks': [copy.deepcopy(row)],
                                           'original_tasks': [copy.deepcopy(row)]}}
            return value, row
        for states, archived in ((2, False), (400, True)):
            with self.subTest(states=states), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                bank = AgentMemory(run/'memory', run_root=run, registry_hash='method', engine_version=VERSION)
                value, row = with_baseline(states)
                event = bank.record('100:completed', value)
                raw = {p: p.read_bytes() for p in (run/'memory/events').glob('*.json')}
                contexts = feedback.retrieve_memory_context(bank, {TASK: {}}, 12000, preferred_token_budget=8000)
                entry = contexts[TASK]['entries'][0]
                validate_context(contexts[TASK])
                self.assertTrue(contexts[TASK]['coverage']['latest_round_complete'])
                self.assertEqual(entry['payload_sha256'], event['payload_sha256'])
                self.assertEqual([c['case_id'] for c in entry['cases']], list(value['cases']))
                for cohort in ('tasks', 'original_tasks'):
                    delivered = entry['trial_spec']['baseline_fixed_metrics'][cohort][0]
                    self.assertEqual(delivered['success_rates'], row['success_rates'])
                    self.assertEqual(delivered['event_counts'], row['event_counts'])
                    if archived:
                        detail = {key: row[key] for key in ('init_indices', 'population_statistics')}
                        self.assertEqual(delivered['archived_detail'], {'fields': ['init_indices', 'population_statistics'],
                            'sha256': agent_memory._hash(detail)})
                        self.assertNotIn('population_statistics', delivered)
                    else:
                        self.assertEqual(delivered, row)
                self.assertEqual('retrieval_archived' in entry['projection'], archived)
                self.assertEqual(raw, {p: p.read_bytes() for p in raw})

    def test_other_tasks_cannot_supply_an_omitted_explanation_witness(self):
        original = {'cases': [{'case_id': 'first', 'task_id': 'a', 'revision': {'reason':
            'First sentence. ' + ('Common historical note. ' * 300)
            + 'The bottle slips from the gripper. Last sentence.'}},
            {'case_id': 'second', 'task_id': 'b', 'physical_observation': 'The bottle slips from the gripper.'}]}
        result = project_summary(original, engine_version=VERSION)
        self.assertIn('The bottle slips from the gripper.', result['cases'][0]['revision']['reason'])


if __name__ == '__main__':
    unittest.main()
