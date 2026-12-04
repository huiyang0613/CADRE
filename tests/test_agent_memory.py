"""Indexed memory and reference-safe maintenance; synthetic CPU-only fixtures."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runtime/source'))
from cadre.framework.agent_memory import (AgentMemory, reference_token_count, validate_context,
    project_summary, ENGINE_VERSION, _hash, _atomic, _compact_trial)

TASK = 'suite/task'


def payload(update=100, *, method='method', classification='policy_learning'):
    case_id = TASK + '/stage_01/issue'
    return {'kind': 'completed_feedback', 'status': 'no_change', 'decision': 'keep',
        'update': update, 'registry_hash': method, 'source_tasks': [TASK], 'case_ids': ['template'],
        'summary': 'Retain the reward and collect discriminating evidence.',
        'cases': {case_id: {'case_id': case_id, 'task_id': TASK, 'stage_id': 'stage_01',
            'template_id': 'template', 'classification': classification, 'blocked': True,
            'blocked_condition': {'source': 'program', 'pointer': '/event', 'observed': False, 'expected': True},
            'physical_observation': 'A bounded synthetic observation.', 'hypothesis': 'Insufficient attempts.',
            'alternative_causes': ['Control error', 'Predicate mismatch'],
            'expected_online_effect': 'Uncertain until measured.',
            'evidence_refs': ['episode:' + str(i) for i in range(20)]}},
        'case_revisions': [{'case_id': case_id, 'decision': 'keep', 'observation': 'No causal comparison.',
            'hypothesis': 'Insufficient attempts.', 'reason': 'No demonstrated reward mismatch.',
            'phase_expectation': 'More attempts.', 'native_expectation': 'Unknown.',
            'falsification': 'A valid attempt is rejected by the predicate.'}],
        'chain_links': [{'case_id': 'template', 'report': None, 'trial_id': None, 'diagnoses': []}]}


class AgentMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.run = Path(self.temporary.name)
        self.memory = AgentMemory(self.run/'memory', run_root=self.run, registry_hash='method')

    def tearDown(self):
        self.temporary.cleanup()

    def record(self, update=100, **kwargs):
        return self.memory.record(f'{update}:completed', payload(update, **kwargs))

    def context(self, **kwargs):
        return self.memory.retrieve_context(TASK, {'stages': []}, **kwargs)

    def test_keep_semantics_and_complete_latest_survive_compression(self):
        self.record()
        context = self.context(token_budget=8000)
        self.assertIs(validate_context(context, token_budget=8000), context)
        case = context['entries'][0]['cases'][0]
        self.assertEqual(case['revision']['decision'], 'keep')
        self.assertEqual(case['revision']['falsification'], payload()['case_revisions'][0]['falsification'])
        for key in ('blocked_condition', 'physical_observation', 'hypothesis', 'alternative_causes'):
            self.assertEqual(case[key], next(iter(payload()['cases'].values()))[key])
        self.assertEqual(case['evidence_refs']['step_ranges'], {'episode': [[0, 19]]})
        self.assertTrue(context['coverage']['latest_round_complete'])
        self.assertEqual(context['budget']['tokens'], reference_token_count(context))

    def test_context_mutation_and_false_measurement_rejected(self):
        self.record(); context = self.context()
        changed = copy.deepcopy(context); changed['entries'][0]['cases'][0]['revision']['decision'] = 'revise'
        with self.assertRaisesRegex(ValueError, 'identity'):
            validate_context(changed)
        changed = copy.deepcopy(context); changed['budget']['tokens'] -= 1
        with self.assertRaisesRegex(ValueError, 'measurement'):
            validate_context(changed)
        with self.assertRaisesRegex(ValueError, 'budget changed'):
            validate_context(context, token_budget=7999)

    def test_budget_cannot_silently_drop_latest_cases(self):
        self.record()
        with self.assertRaisesRegex(ValueError, 'Latest completed'):
            self.context(token_budget=200)
        self.record(200)
        latest_budget = self.context()['budget']['tokens']
        limited = self.context(token_budget=latest_budget-100)
        self.assertEqual(limited['entries'][0]['update'], 200)
        self.assertEqual(limited['coverage']['omitted_rounds'], 1)
        self.assertEqual(len(limited['entries'][0]['cases']), 1)

    def test_new_observation_does_not_replace_completed_history(self):
        self.record()
        observation = {'kind': 'observation', 'registry_hash': 'method', 'source_tasks': [TASK], 'case_ids': ['template']}
        self.memory.record('200:observation', observation)
        self.assertEqual(self.context()['entries'][0]['update'], 100)

    def test_explicit_parent_method_required_and_completed_deduplicates_proposal(self):
        self.record(method='method')
        child = AgentMemory(self.run/'memory', run_root=self.run, registry_hash='next')
        self.assertEqual(child.retrieve_context(TASK, {})['entries'], [])
        allowed = AgentMemory(self.run/'memory', run_root=self.run, registry_hash='next', allowed_parent_registry_hashes=['method'])
        proposal = payload(); proposal['kind'] = 'proposal'
        self.memory.record('100:proposal', proposal)
        context = allowed.retrieve_context(TASK, {})
        self.assertEqual(len(context['entries']), 1)
        self.assertEqual(context['entries'][0]['kind'], 'completed_feedback')
        self.assertTrue(allowed.related(['template'], source_tasks=[TASK], registry_hash='next'))
        with self.assertRaisesRegex(ValueError, 'compatibility'):
            child.record('foreign', payload())

    def test_task_filter_and_multitask_cases(self):
        value = payload(); value['source_tasks'] += ['other/task']
        other = copy.deepcopy(next(iter(value['cases'].values()))); other.update(case_id='other/task/issue', task_id='other/task')
        value['cases']['other'] = other
        self.memory.record('100:completed', value)
        context = self.context()
        self.assertEqual(len(context['entries'][0]['cases']), 1)
        self.assertEqual(self.memory.retrieve_context('absent/task', {})['entries'], [])

    def test_event_idempotence_and_sequence_is_not_file_count(self):
        value = payload()
        self.assertEqual(self.memory.record('same', value), self.memory.record('same', value))
        with self.assertRaisesRegex(ValueError, 'overwritten'):
            self.memory.record('same', {**value, 'status': 'changed'})
        directory = self.run/'memory/events'
        event = {'schema_version': 'cadre.feedback_memory.v1', 'sequence': 50, 'event_key': 'external:50',
            'payload_sha256': _hash(value), 'payload': value}
        _atomic(directory/'00000050_external.json', event)
        appended = self.memory.record('next', payload(200))
        self.assertEqual(appended['sequence'], 51)

    def test_orphan_event_recovers_after_interrupted_index_commit(self):
        self.record()
        original = self.memory._save_index
        with patch.object(self.memory, '_save_index', side_effect=RuntimeError('crash')):
            with self.assertRaisesRegex(RuntimeError, 'crash'):
                self.record(200)
        context = self.context()
        self.assertEqual(context['entries'][0]['update'], 200)
        self.assertEqual(len(list((self.run/'memory/events').glob('*.json'))), 2)

    def test_incremental_index_avoids_full_raw_scan(self):
        for update in range(100, 110):
            self.memory.record(f'{update}:observation', {'kind': 'observation', 'registry_hash': 'method',
                'case_ids': ['template'], 'source_tasks': [TASK]})
        self.record(200)
        self.context()
        before = dict(self.memory.stats)
        one = self.context()
        self.assertEqual(self.memory.stats['raw_event_reads']-before['raw_event_reads'], 1)
        self.assertEqual(self.memory.stats['new_events_indexed'], before['new_events_indexed'])
        index = (self.memory.storage/'index.json').read_bytes()
        self.assertEqual(one, self.context())
        self.assertEqual(index, (self.memory.storage/'index.json').read_bytes())

    def test_raw_tamper_missing_and_index_corruption_fail_closed(self):
        self.record(); event = next((self.run/'memory/events').glob('*.json'))
        original = event.read_bytes(); event.write_bytes(original+b' ')
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.context()
        event.write_bytes(original)
        self.memory.rebuild_index()
        (self.memory.storage/'index.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'explicit rebuild_index'):
            self.context()
        self.memory.rebuild_index(); self.context()
        event.unlink()
        with self.assertRaisesRegex(ValueError, 'missing'):
            self.context()

    def test_proposal_imports_exact_revision_semantics(self):
        trace = self.run/'feedback/revision_trace.json'; trace.parent.mkdir()
        value = payload(); trace.write_text(json.dumps({'update': 900, 'summary': value['summary'],
            'observed_cases': value['cases'], 'case_revisions': value['case_revisions']}))
        proposal = {'kind': 'proposal', 'status': 'no_change', 'registry_hash': 'method', 'source_tasks': [TASK],
            'case_ids': ['template'], 'revision_trace': str(trace), 'chain_links': []}
        self.memory.record('method:parent:900:structured:proposal', proposal)
        context = self.context()
        self.assertEqual(context['entries'][0]['update'], 900)
        self.assertEqual(context['entries'][0]['cases'][0]['revision']['decision'], 'keep')
        trace.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'artifact changed'):
            self.context()

    def test_cross_run_provenance_and_symlink_rejected(self):
        outside = Path(self.temporary.name).parent/'not_this_run'
        value = payload(); value['revision_trace'] = str(outside)
        with self.assertRaisesRegex(ValueError, 'inside this run'):
            self.memory.record('bad', value)
        # The rejected record remains immutable, so use a fresh run for the link test.
        other = self.run/'nested'; other.mkdir()
        (other/'memory').symlink_to(self.run/'memory')
        with self.assertRaisesRegex(ValueError, 'non-symlink'):
            AgentMemory(other/'memory', run_root=other, registry_hash='method')

    def test_maintenance_only_reclaims_owned_unpublished_resolved_cache(self):
        self.record(); context = self.context(); event_id = context['entries'][0]['event_id']
        owned = self.memory.cache_derived({'derived': 'reproducible'}, source_event_ids=[event_id], now=0, ttl_seconds=100)
        published = self.memory.cache_derived({'derived': 'published'}, source_event_ids=[event_id], published=True)
        unknown = self.memory.storage/'derived/unknown.json'; unknown.write_text('do not delete')
        raw_before = {p.name: p.read_bytes() for p in (self.run/'memory/events').glob('*.json')}
        first = self.memory.maintain(now=99)
        self.assertTrue(Path(owned['path']).exists())
        self.assertIn('not_expired', [item['reason'] for item in first['actions']])
        quarantined = self.memory.maintain(now=100, quarantine_grace_seconds=10)
        self.assertFalse(Path(owned['path']).exists()); self.assertTrue(Path(published['path']).exists())
        self.assertEqual(quarantined['reclaimed_bytes'], 0)
        quarantine = self.memory.storage/'quarantine'/Path(owned['path']).name
        self.assertTrue(quarantine.exists())
        grace = self.memory.maintain(now=109, quarantine_grace_seconds=10)
        self.assertTrue(quarantine.exists())
        self.assertIn('quarantine_grace_period', [item['reason'] for item in grace['actions']])
        receipt = self.memory.maintain(now=110, quarantine_grace_seconds=10)
        self.assertFalse(quarantine.exists())
        self.assertTrue(unknown.exists())
        self.assertGreater(receipt['reclaimed_bytes'], 0)
        self.assertIn('unknown_unregistered_artifact', [item['reason'] for item in receipt['actions']])
        self.assertEqual(raw_before, {p.name: p.read_bytes() for p in (self.run/'memory/events').glob('*.json')})
        repeat = self.memory.maintain()
        self.assertEqual(repeat, self.memory.maintain())

    def test_active_lease_and_expired_quarantine_lease_protect_cache(self):
        self.record(); event_id = self.context()['entries'][0]['event_id']
        cached = self.memory.cache_derived({'derived': 'leased'}, source_event_ids=[event_id],
            now=0, ttl_seconds=10, lease_until=20)
        receipt = self.memory.maintain(now=11)
        self.assertTrue(Path(cached['path']).exists())
        self.assertIn('active_lease', [item['reason'] for item in receipt['actions']])
        self.memory.maintain(now=21, quarantine_grace_seconds=10)
        leased = self.memory.cache_derived({'derived': 'leased'}, source_event_ids=[event_id], lease_until=100, now=22)
        self.memory.maintain(now=50, quarantine_grace_seconds=10)
        self.assertTrue(Path(leased['path']).exists())

    def test_maintenance_intent_recovers_after_quarantine_move(self):
        self.record(); event_id = self.context()['entries'][0]['event_id']
        cached = self.memory.cache_derived({'derived': 'crash'}, source_event_ids=[event_id], now=0, ttl_seconds=0)
        original = os.replace
        def interrupt_after_move(source, target):
            original(source, target)
            if Path(source) == Path(cached['path']):
                raise RuntimeError('after quarantine move')
        with patch('cadre.framework.agent_memory.os.replace', side_effect=interrupt_after_move):
            with self.assertRaisesRegex(RuntimeError, 'after quarantine'):
                self.memory.maintain(now=1, quarantine_grace_seconds=10)
        self.assertTrue((self.memory.storage/'.maintenance_pending.json').exists())
        context = self.context()  # Every query first completes durable maintenance.
        self.assertEqual(context['entries'][0]['event_id'], event_id)
        self.assertFalse((self.memory.storage/'.maintenance_pending.json').exists())
        self.assertTrue((self.memory.storage/'quarantine'/Path(cached['path']).name).exists())
        recovered = [json.loads(p.read_text()) for p in (self.memory.storage/'maintenance').glob('*.json')]
        self.assertTrue(any(action['action'] == 'quarantine' for receipt in recovered for action in receipt['actions']))

    def test_new_unfinished_proposal_cannot_replace_completed_round(self):
        self.record()
        proposal = payload(200); proposal['kind'] = 'proposal'
        self.memory.record('200:proposal', proposal)
        self.assertEqual(self.context()['entries'][0]['update'], 100)

    def test_empty_completed_case_requires_explicit_declaration(self):
        empty = payload(); empty['cases'] = {}; empty['case_revisions'] = []
        self.memory.record('empty', empty)
        with self.assertRaisesRegex(ValueError, 'no_case_findings'):
            self.context()

    def test_pinned_unresolved_referenced_and_changed_cache_retained(self):
        self.record(classification='unresolved'); event_id = self.context()['entries'][0]['event_id']
        unresolved = self.memory.cache_derived({'x': 1}, source_event_ids=[event_id])
        self.record(200); resolved_id = self.context()['entries'][0]['event_id']
        pinned = self.memory.cache_derived({'x': 2}, source_event_ids=[resolved_id])
        changed = self.memory.cache_derived({'x': 3}, source_event_ids=[resolved_id]); Path(changed['path']).write_text('changed')
        referenced = self.memory.cache_derived({'x': 4}, source_event_ids=[resolved_id])
        value = payload(300); value['cache_reference'] = referenced['path']; self.memory.record('300:completed', value)
        receipt = self.memory.maintain(pinned_paths=[pinned['path']])
        for item in (unresolved, pinned, changed, referenced):
            self.assertTrue(Path(item['path']).exists())
        self.assertEqual(receipt['reclaimed_bytes'], 0)
        reasons = {item['reason'] for item in receipt['actions']}
        self.assertTrue({'unresolved_or_uncompleted_source','hash_changed','pinned_published_or_referenced'} <= reasons)

    def test_superseded_retrieval_archived_and_reusable(self):
        self.record(); old = self.context(); self.record(200); self.context()
        receipt = self.memory.maintain()
        self.assertTrue(any(item['action'] == 'archive' for item in receipt['actions']))
        archived = self.memory.storage/'archive/retrievals'/(old['identity']+'.json')
        self.assertTrue(archived.exists())
        self.assertEqual(json.loads(archived.read_text()), old)
        self.assertEqual(len(list((self.run/'memory/events').glob('*.json'))), 2)

    def test_v2_namespace_preserves_v1_derived_bytes(self):
        old = self.run/'memory'; old.mkdir()
        files = {'index.json': b'{"old_index":"immutable"}',
            'summaries/old.json': b'old summary', 'retrievals/old.json': b'old retrieval'}
        for relative, data in files.items():
            target = old/relative; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(data)
        self.record(); context = self.context(); self.memory.maintain()
        self.assertEqual(self.memory.storage, old/'engines'/ENGINE_VERSION)
        self.assertEqual(context['engine_version'], ENGINE_VERSION)
        self.assertTrue((self.memory.storage/'index.json').is_file())
        self.assertTrue((old/'events').is_dir())
        for relative, data in files.items():
            self.assertEqual((old/relative).read_bytes(), data)

    def test_real_1400_semantics_fit_8000_including_delivery_wrapper(self):
        captured = json.loads((ROOT/'tests/fixtures/memory_completed_1400.json').read_text())
        original = captured['v1_summary']; before = copy.deepcopy(original)
        self.assertEqual(reference_token_count(original), 8126)
        projected = project_summary(original)
        self.assertEqual(original, before)
        self.assertEqual(project_summary(projected), projected)
        self.assertEqual(projected['projection']['semantic_texts'], 'exact')
        self.assertEqual(projected['projection']['excerpts'], [])
        self.assertEqual(len(projected['cases']), 4)
        self.assertEqual(len(projected['prior_issue_reviews']), 4)
        for actual, expected in zip(projected['cases'], original['cases']):
            for key in expected:
                if key not in ('evidence_refs', 'evidence_windows'):
                    self.assertEqual(actual[key], expected[key], key)
            self.assertEqual(actual['revision']['decision'], 'keep')
            self.assertEqual(actual['revision']['falsification'], expected['revision']['falsification'])
        for actual, expected in zip(projected['prior_issue_reviews'], original['prior_issue_reviews']):
            for key in ('case_id', 'resolution', 'criterion_comparison', 'task_id'):
                self.assertEqual(actual[key], expected[key], key)
            self.assertEqual(actual['evidence_refs']['sha256'], _hash(expected['evidence_refs']))
            self.assertEqual(actual['evidence_refs']['count'], len(expected['evidence_refs']))
        # Replay captured immutable summary content through the real allocation
        # path, without opening or mutating any original run artifact.
        task = original['source_tasks'][0]
        event = payload(1400); event['source_tasks'] = [task]
        self.memory.record('1400:completed', event)
        with patch.object(self.memory, '_verified_summary', return_value=projected):
            context = self.memory.retrieve_context(task, {}, token_budget=7900)
        validate_context(context, token_budget=7900)
        delivered = {'prior_feedback': {task: context}, 'expanded_memory': []}
        self.assertLessEqual(reference_token_count(delivered), 8000)
        self.assertEqual(len(context['entries'][0]['cases']), 4)
        self.assertEqual(context['entries'][0]['payload_sha256'], captured['source']['payload_sha256'])

    def test_projection_size_tracks_semantics_not_repeated_evidence_or_recursive_history(self):
        captured = json.loads((ROOT/'tests/fixtures/memory_completed_1400.json').read_text())['v1_summary']
        for issue in captured['prior_issue_reviews']:
            issue['evidence_refs'] = ['episode:' + str(i) for i in range(2000)]
        captured['current_course']['reset']['distribution']['large_static_payload'] = list(range(2000))
        projected = project_summary(captured)
        self.assertLess(reference_token_count(projected), 7000)
        trial = {'status': 'reviewed', 'outcome': 'inconclusive',
            'criterion_review': {'status': 'observed', 'case_outcomes': [{'criterion_comparison': 'Exact outcome.'}],
                'prior_cases': [captured]*10}, 'prior_parent_programs': {'large': list(range(2000))}}
        compact = _compact_trial(trial)
        self.assertLess(reference_token_count(compact), 300)
        self.assertEqual(compact['criterion_review']['case_outcomes'], trial['criterion_review']['case_outcomes'])
        self.assertIn('prior_cases', compact['criterion_review']['historical_projection']['omitted_fields'])


if __name__ == '__main__':
    unittest.main()
