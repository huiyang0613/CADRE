"""First-request memory delivery and independent budgets, without model calls."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_agent_feedback import config, fixture, load
from cadre.framework import agent_feedback as hf, temporal_evidence as temporal
from cadre.framework.agent_memory import AgentMemory, validate_context
from cadre.feedback.program import replay


def memory_fixture(root, parent, *, budget=4096):
    task = next(iter(parent))
    stage = parent[task]['stages'][0]
    template = stage['constraint']['phase_contract']['template_id']
    case_id = task+'/'+stage['id']+'/synthetic_prior_issue'
    case = {'case_id':case_id, 'task_id':task, 'stage_id':stage['id'], 'template_id':template,
        'blocked':True, 'classification':'policy_learning',
        'physical_observation':'Synthetic observation: contact occurred without upward movement.',
        'hypothesis':'Synthetic hypothesis: the policy has not learned lifting.',
        'alternative_causes':'Synthetic alternative: closure coordination remains inconsistent.',
        'expected_online_effect':'Synthetic prediction: continued learning may produce upward movement.',
        'blocked_condition':{'source':'program', 'pointer':'', 'observed':'No lift', 'expected':'Lift'},
        'evidence_refs':['synthetic-old:1']}
    revision = {'case_id':case_id, 'decision':'keep',
        'reason':'Synthetic decision: preserve the current reward until the competing explanations separate.',
        'falsification':'Synthetic falsification: a sustained verified grasp with attempted lift still fails.',
        'expected_online_effect':'Synthetic prediction: more coherent grasp then lift.'}
    bank = AgentMemory(root/'memory', run_root=root, registry_hash='synthetic-method')
    bank.record('900:completed', {'kind':'completed_feedback', 'update':900,
        'registry_hash':'synthetic-method', 'source_tasks':[task], 'case_ids':[template],
        'cases':[case], 'case_revisions':[revision], 'decision':'keep', 'status':'no_change'})
    context = bank.retrieve_context(task, parent[task], token_budget=budget, latest_required=True)
    cfg = config()
    cfg['agent_runtime'] = {'memory':{'id':'agent_memory_v1', 'token_budget':budget},
        'context_policy':{'id':'agent_bounded_context_v1', 'text_token_budget':64000,
            'image_token_reserve':24000, 'output_token_reserve':8192}}
    cfg['_agent_context'] = {'profile':hf.PROFILE, 'synthetic_test':True,
        'context_hash':'synthetic-context', 'rules':{}}
    cfg['_agent_memory_context'] = {task:context}
    cfg['_agent_feedback_dir'] = str(root/'feedback')
    return cfg, task, context, case, revision


class MemoryContextTests(unittest.TestCase):
    def test_keep_cases_are_in_first_diagnosis_preview_with_independent_budget(self):
        parent = load('initial_descriptors.json')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg, task, context, case, revision = memory_fixture(root, parent)
            trajectories = fixture(parent)
            first = trajectories['synthetic_fixture'][0]
            trajectories['synthetic_fixture'] = [{**copy.deepcopy(first), 'control_step':step,
                'evidence_ref':'synthetic:'+str(step)} for step in range(21)]
            before, episodes = replay(parent, load('reward_config.json'), trajectories, diagnostics_mode='preserve_v1')
            histories = [{'report':{'update':1000, 'tasks':[{'task_id':task, 'native_success_rate':0.}]},
                'manifest':{'videos':[{'task_id':task, 'trajectory':'synthetic_fixture',
                    'path':'synthetic.mp4', 'frames':20}]}}]
            with patch.object(temporal, 'contact_sheet', return_value={'image_path':'synthetic.png'}), \
                    patch.object(temporal.subprocess, 'run') as provider:
                preview = hf.prepare_reviews(cfg, root/'feedback', parent, trajectories,
                    before, episodes, histories, [], preview_only=True)
                provider.assert_not_called()
            folder = root/'feedback/temporal_reviews/task_000'
            packet = json.loads((folder/'preview_packet.json').read_text())
            self.assertEqual(packet['prior_feedback'], {task:context})
            self.assertEqual([issue['case_id'] for issue in packet['prior_issues']], [case['case_id']])
            self.assertEqual(packet['prior_issues'][0]['prior_kind'], 'completed_feedback')
            self.assertNotIn('selected_at_update', packet['prior_issues'][0])
            self.assertNotIn('trial_id', packet['prior_issues'][0])
            self.assertEqual(packet['coverage']['memory_delivery']['status'], 'supplied_in_request')
            archive = json.loads((folder/'archive_index.json').read_text())
            self.assertEqual(archive['prior_feedback'], packet['prior_feedback'])
            text = json.dumps(context)
            for field in ('physical_observation', 'hypothesis', 'alternative_causes'):
                self.assertIn(case[field], text)
            self.assertIn(revision['falsification'], text)
            self.assertIn('keep', text)
            validate_context(context, token_budget=4096)
            self.assertLessEqual(context['budget']['tokens'], 4096)
            self.assertLessEqual(preview[0]['text_tokens'], 64000)
            prompt, delivered = hf.prompt_context(cfg, 'Synthetic diagnosis', packet)
            self.assertIn('keep/no-change', prompt)
            self.assertEqual(delivered['prior_feedback'], packet['prior_feedback'])
            restored = json.loads(temporal.table_transport(delivered))
            if restored.get('encoding') == 'shared_values.v1':
                restored = temporal.unpack_shared_values(restored)
            self.assertEqual(temporal.unpack_tables(restored['packet'])['prior_feedback'], {task:context})

    def test_revision_uses_same_bounded_memory_and_declares_archived_history(self):
        parent = load('initial_descriptors.json')
        with tempfile.TemporaryDirectory() as temporary:
            cfg, task, context, _, _ = memory_fixture(Path(temporary), parent)
            raw = {'case_memory':[{'unbounded_old_history':'Raw history stays archived'}],
                'prior_trial_review':{'status':'observed', 'trial_id':'test-trial',
                    'prior_parent_programs':{'large':'old program'}, 'prior_cases':[{'full':'old case'}],
                    'case_outcomes':[{'resolution':'insufficient_evidence'}],
                    'outcome':'no_improvement', 'physical_prediction_outcome':'inconclusive',
                    'observable_trial_assessment':{'qualified':True, 'outcome':'no_improvement'}}}
            original = copy.deepcopy(raw)
            _, delivered = hf.prompt_context(cfg, 'Synthetic revision', raw)
            self.assertEqual(raw, original)
            self.assertEqual(delivered['prior_feedback'], {task:context})
            self.assertFalse(delivered['case_memory']['raw_history_supplied'])
            self.assertNotIn('prior_parent_programs', delivered['prior_trial_review'])
            self.assertEqual(delivered['prior_trial_review']['case_outcomes'], raw['prior_trial_review']['case_outcomes'])
            self.assertEqual(delivered['prior_trial_review']['observable_trial_assessment'],
                raw['prior_trial_review']['observable_trial_assessment'])
            self.assertEqual(delivered['prior_trial_review']['physical_prediction_outcome'], 'inconclusive')

    def test_missing_changed_and_overbudget_memory_fail_before_provider(self):
        parent = load('initial_descriptors.json')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg, task, context, _, _ = memory_fixture(root, parent)
            variants = []
            missing = copy.deepcopy(cfg); missing['_agent_memory_context'] = {}; variants.append(missing)
            changed = copy.deepcopy(cfg); changed['_agent_memory_context'][task]['entries'] = []; variants.append(changed)
            small = copy.deepcopy(cfg); small['agent_runtime']['memory']['token_budget'] = 1; variants.append(small)
            for index, invalid in enumerate(variants):
                with self.subTest(index=index), patch.object(temporal.subprocess, 'run') as provider:
                    with self.assertRaises(ValueError):
                        temporal.call_agent(invalid, root/str(index), 'Synthetic request',
                            {'task_id':task}, {'type':'object'}, [], lambda response:None)
                    provider.assert_not_called()

    def test_additional_memory_reads_share_the_independent_budget(self):
        parent = load('initial_descriptors.json')
        with tempfile.TemporaryDirectory() as temporary:
            cfg, task, context, _, _ = memory_fixture(Path(temporary), parent)
            packet = {'task_id':task, 'prior_feedback':{task:context}, 'expanded_sections':[
                {'source':'memory', 'id':'case_memory', 'pointer':'',
                    'value':' '.join('unique-history-'+str(i) for i in range(5000))}]}
            with self.assertRaises(hf.MemoryContextBudgetError):
                hf.prompt_context(cfg, 'Synthetic request', packet)

    def test_multi_task_contexts_cannot_multiply_the_request_memory_budget(self):
        parent = load('initial_descriptors.json'); first_task = next(iter(parent))
        second_parent = copy.deepcopy(parent)
        second_parent['synthetic_other_task'] = second_parent.pop(first_task)
        second_parent['synthetic_other_task']['task_id'] = 'synthetic_other_task'
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, _, a, _, _ = memory_fixture(root/'measure_a', parent)
            _, _, b, _, _ = memory_fixture(root/'measure_b', second_parent)
            budget = max(a['budget']['tokens'], b['budget']['tokens']) + 200
            cfg, first_task, a, _, _ = memory_fixture(root/'a', parent, budget=budget)
            _, second_task, b, _, _ = memory_fixture(root/'b', second_parent, budget=budget)
            cfg['tasks'] = [first_task, second_task]
            cfg['_agent_memory_context'] = {first_task:a, second_task:b}
            for context in (a, b):
                validate_context(context, token_budget=budget)
            with patch.object(temporal.subprocess, 'run') as provider:
                with self.assertRaises(hf.MemoryContextBudgetError):
                    temporal.call_agent(cfg, root/'request', 'Synthetic revision', {},
                        {'type':'object'}, [], lambda response:None)
                provider.assert_not_called()

    def test_keep_issue_cannot_be_omitted_from_current_diagnosis(self):
        parent = load('initial_descriptors.json')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg, task, context, old_case, _ = memory_fixture(root, parent)
            trajectories = fixture(parent)
            before, episodes = replay(parent, load('reward_config.json'), trajectories, diagnostics_mode='preserve_v1')
            histories = [{'report':{'update':1000, 'tasks':[{'task_id':task, 'native_success_rate':0.}]},
                'manifest':{'videos':[{'task_id':task, 'trajectory':'synthetic_fixture',
                    'path':'synthetic.mp4', 'frames':3}]}}]
            def model(cfg, folder, prompt, packet, schema, images, validate, **kwargs):
                window = packet['windows'][0]['window_id']
                diagnosis = {'summary':'Synthetic comparison', 'training_trend':{'checkpoint_updates':[1000],
                    'direction':'uncertain', 'evidence':'Synthetic fixture', 'uncertainty':'Synthetic fixture'},
                    'cases':[], 'prior_issue_reviews':[], 'physical_probes':[], 'unavailable_measurements':[]}
                for stage in parent[task]['stages']:
                    diagnosis['cases'].append({'case_id':task+'/'+stage['id']+'/synthetic',
                        'stage_id':stage['id'], 'template_id':stage['constraint']['phase_contract']['template_id'],
                        'blocked':False, 'classification':'unresolved', 'window_ids':[window],
                        'blocked_condition':{'source':'program', 'pointer':'', 'observed':'Unknown', 'expected':'Unknown'},
                        'physical_observation':'Synthetic fixture', 'hypothesis':'Unknown',
                        'alternative_causes':'Unknown', 'expected_online_effect':'Unknown'})
                response = {'decision':'finish', 'diagnosis':diagnosis, 'windows':[], 'details':[]}
                with self.assertRaisesRegex(ValueError, 'Every prior issue'):
                    validate(response)
                diagnosis['prior_issue_reviews'] = [{'case_id':old_case['case_id'],
                    'resolution':'unresolved', 'window_ids':[window],
                    'criterion_comparison':'Synthetic current fixture still has no upward movement; this does not separate the earlier policy and coordination hypotheses.'}]
                validate(response)  # Original criterion is already supplied; no fake read/trial is required.
                return response
            with patch.object(temporal, 'contact_sheet', return_value={'image_path':'synthetic.png'}), \
                    patch.object(temporal, 'call_agent', side_effect=model):
                reviews, _, _, _ = hf.prepare_reviews(cfg, root/'feedback', parent, trajectories,
                    before, episodes, histories, [])
            prior = reviews[0]['diagnosis']['prior_issue_reviews']
            self.assertEqual(prior[0]['case_id'], old_case['case_id'])
            self.assertTrue(prior[0]['evidence_refs'])

    def test_revision_rules_need_exact_active_snapshot_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); revision = root/'method_revisions/memory_context_v1'
            rules = revision/'rules'; rules.mkdir(parents=True)
            filename = rules/'AGENT_RULES.md'; filename.write_text('Synthetic frozen rules')
            snapshot = revision/'source_snapshot.json'
            snapshot.write_text(json.dumps({'initialization_sha256':{
                str(filename.relative_to(root)):hf.file_ref(filename)['sha256']}}))
            cfg = {'agent_runtime':{'run_root':str(root), 'method_revision':'memory_context_v1',
                'method_snapshot':str(snapshot)}}
            self.assertEqual(hf._rule_ref(cfg, filename), hf.file_ref(filename))
            filename.write_text('Changed rules')
            with self.assertRaisesRegex(ValueError, 'missing or changed'):
                hf._rule_ref(cfg, filename)
            other = root/'unfrozen.md'; other.write_text('Unfrozen rules')
            with self.assertRaisesRegex(ValueError, 'active method revision'):
                hf._rule_ref(cfg, other)


if __name__ == '__main__':
    unittest.main()
