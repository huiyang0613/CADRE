"""Trial-aware compaction and bounded overflow; never read a real run or call a model."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runtime/source'))
from cadre.framework import feedback
from cadre.framework.agent_memory import (AgentMemory, MemoryBudgetExceeded,
    project_summary, reference_token_count, source_artifact_refs, validate_context)


class MemoryCapacityTests(unittest.TestCase):
    def setUp(self):
        self.original = json.loads((ROOT/'tests/fixtures/memory_completed_1900.json').read_text())['v2_summary']

    def test_trial_projection_preserves_semantics_and_criteria(self):
        before = copy.deepcopy(self.original)
        value = project_summary(self.original)
        self.assertEqual(self.original, before)
        self.assertEqual(project_summary(value), value)
        for old, new in zip(self.original['cases'], value['cases']):
            self.assertEqual({k:v for k,v in old.items() if k != 'evidence_windows'},
                             {k:v for k,v in new.items() if k != 'evidence_windows'})
            windows = new['evidence_windows']
            restored = ([dict(zip(windows['columns'], row)) for row in windows['rows']]
                        if isinstance(windows, dict) else windows)
            self.assertEqual(restored, old['evidence_windows'])
        spec = value['trial_spec']; original = self.original['trial_spec']
        self.assertEqual(spec['declared_primary_criterion'], original['declared_primary_criterion'])
        for field in ['max_updates', 'review_after_update', 'minimum_evaluation_episodes',
                      'minimum_effect_delta', 'max_environment_steps', 'stop_rules', 'rollback']:
            self.assertEqual(spec[field], original[field])
        encoded = spec['predictions']; restored = []
        for pointer in encoded['pointers']:
            revision = value['cases'][int(pointer.split('/')[2])]['revision']
            restored.append({key: revision[key] for key in encoded['fields']})
        self.assertEqual(restored, original['predictions'])
        self.assertEqual(source_artifact_refs(value), self.original['source_artifacts'])
        self.assertLess(reference_token_count(value), reference_token_count(self.original)-1400)

    def test_unknown_prediction_is_retained_and_path_escape_rejected(self):
        value = copy.deepcopy(self.original)
        value['trial_spec']['predictions'][0]['falsification'] = 'Different frozen original criterion.'
        self.assertEqual(project_summary(value)['trial_spec']['predictions'], value['trial_spec']['predictions'])
        with self.assertRaises(ValueError):
            source_artifact_refs({'source_artifacts': {'encoding':'common_path_sha256.v1',
                'root':'/synthetic/run', 'rows':[['../external','hash']]}})

    def test_actual_trial_cases_fit_controlled_overflow(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)/'run'; task = self.original['source_tasks'][0]
            memory = AgentMemory(run/'memory', run_root=run, registry_hash='new-method')
            memory.record('1900:completed', {'kind':'completed_feedback', 'status':'accepted_for_trial',
                'registry_hash':'new-method', 'source_tasks':[task], 'case_ids':['template'], 'update':1900,
                'cases':{'case':{'case_id':'case','task_id':task,'template_id':'template'}}})
            projected = project_summary(self.original)
            with patch.object(memory, '_verified_summary', return_value=projected):
                contexts = feedback.retrieve_memory_context(memory, {task:{}}, 12000, preferred_token_budget=8000)
            context = contexts[task]; validate_context(context)
            self.assertEqual(len(context['entries'][0]['cases']), 4)
            self.assertEqual(context['entries'][0]['update'], 1900)
            self.assertEqual(context['budget']['token_budget'], 11914)
            self.assertLessEqual(reference_token_count(contexts), 12000)

    def test_fallback_only_handles_typed_capacity_errors(self):
        memory = Mock(); memory.retrieve_context.side_effect = ValueError('Corrupt immutable source')
        with self.assertRaisesRegex(ValueError, 'Corrupt'):
            feedback.retrieve_memory_context(memory, {'task':{}}, 12000, preferred_token_budget=8000)
        self.assertEqual(memory.retrieve_context.call_count, 1)
        memory = Mock(); memory.retrieve_context.side_effect = MemoryBudgetExceeded('Still too large')
        with self.assertRaises(MemoryBudgetExceeded):
            feedback.retrieve_memory_context(memory, {'task':{}}, 12000, preferred_token_budget=8000)
        self.assertEqual(memory.retrieve_context.call_count, 2)
        allocations = [call.kwargs['token_budget'] for call in memory.retrieve_context.call_args_list]
        self.assertGreater(allocations[1], allocations[0])


if __name__ == '__main__': unittest.main()
