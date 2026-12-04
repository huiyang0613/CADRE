"""Stage selection, immutable policy and isolated input; no GPU/provider calls."""
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(0, str(ROOT/'tools'))
from cadre.framework import stage_skills as skills, agent_feedback as hf, temporal_evidence as temporal
from cadre.framework import course_redesign
from launch_training import freeze_stage_rules


class StageSkillsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/'rules'
        self.root.mkdir()
        shutil.copyfile(ROOT/'AGENT_RULES.md', self.root/'AGENT_RULES.md')
        self.cfg = {'agent_runtime': {'rules_path':str(self.root/'AGENT_RULES.md')}}
        freeze_stage_rules(self.cfg['agent_runtime'], self.root)
        self.cfg['_agent_context'] = {'rules': {'rules_path': {'path':'unfrozen', 'sha256':'stale', 'text':'UNFROZEN_RULES_SENTINEL'}},
                                        'context_hash':'synthetic'}

    def test_diagnosis_and_reward_calls_load_only_selected_owner(self):
        for stage, other in [('rl-diagnose','reward-revise'), ('reward-revise','rl-diagnose')]:
            cfg = {**self.cfg, '_agent_stage':stage}
            _, packet = hf.prompt_context(cfg, 'TASK', {})
            docs = packet['agent_context']['rules']
            self.assertEqual(len(docs), 3)
            self.assertIn('/'+stage+'/SKILL.md', docs['stage_skill']['path'])
            self.assertNotIn('UNFROZEN_RULES_SENTINEL', json.dumps(packet))
            self.assertNotIn('/'+other+'/SKILL.md', docs['stage_skill']['path'])
            # A top-level routing link is not the contents of another skill.
            self.assertNotIn((ROOT/f'skills/{other}/SKILL.md').read_text(), json.dumps(packet))

    def test_workspace_edits_cannot_change_frozen_stage(self):
        original = skills.read_stage(self.cfg, 'memory-retrieve')
        self.assertEqual(original['documents'][2]['sha256'], skills.sha((ROOT/'skills/memory-retrieve/references/rules.md').read_bytes()))
        frozen = self.root/'skills/memory-retrieve/references/rules.md'
        frozen.write_text(frozen.read_text()+'\nUnreviewed edit\n')
        with self.assertRaisesRegex(ValueError, 'Frozen stage policy changed'):
            skills.read_stage(self.cfg, 'memory-retrieve')

    def test_manifest_tampering_and_unknown_stage_fail_closed(self):
        with self.assertRaisesRegex(ValueError, 'Unknown execution stage'):
            skills.read_stage(self.cfg, 'new-skill')
        filename = Path(self.cfg['agent_runtime']['stage_skills']['manifest_path'])
        filename.write_text(filename.read_text()+' ')
        with self.assertRaisesRegex(ValueError, 'manifest changed'):
            skills.read_stage(self.cfg, 'rl-diagnose')

    def test_l4_never_receives_general_memory_or_other_stage_rules(self):
        packet = {k:{} for k in ('task_requirements','current_course','interfaces','failure_evidence',
            'sampling','observations','prior_experience','prior_trial_outcome','fixed_metrics',
            'trial_limits','causal_objective','scope','rules')}
        packet.update(input_profile=course_redesign.PROFILE, rules={'old':'DO_NOT_DELIVER'})
        cfg = {**self.cfg, '_agent_memory_context':{'secret':'DO_NOT_DELIVER'}}
        delivered = course_redesign.transport_context(cfg, packet)
        self.assertNotIn('DO_NOT_DELIVER', json.dumps(delivered))
        self.assertIn('course-reward-redesign/SKILL.md', delivered['rules']['stage_skill']['path'])
        self.assertEqual(delivered['prior_experience'], {})
        self.assertEqual(packet['rules'], {'old':'DO_NOT_DELIVER'})

    def test_all_stage_text_is_counted_by_request_budget(self):
        prompt, packet = hf.prompt_context(self.cfg, 'TASK', {'x':1})
        with patch('cadre.framework.bounded_evidence.measure_request', return_value={'text_tokens':123}) as count:
            temporal.measure_agent_request(self.cfg, 'TASK', {'x':1}, {})
        self.assertEqual(count.call_args.args[0], prompt+'\nINPUT:\n'+temporal.table_transport(packet))
        self.assertIn('Stage Rules', count.call_args.args[0])

    def test_tool_receipts_do_not_claim_model_execution(self):
        skills.record(self.cfg, self.root.parent, 'memory-maintain')
        value = json.loads((self.root.parent/'skill_loads/memory-maintain.json').read_text())
        self.assertEqual(value['execution'], 'deterministic_tool')
        self.assertEqual(len(value['documents']), 3)
        self.assertNotIn('text', value['documents'][0])
        skills.record(self.cfg, self.root.parent, 'memory-maintain')

    def test_method_without_stage_skills_does_not_adopt_workspace_skills(self):
        cfg = copy.deepcopy(self.cfg); cfg['agent_runtime'].pop('stage_skills')
        self.assertIsNone(skills.read_stage(cfg, 'rl-diagnose'))
        _, packet = hf.prompt_context(cfg, 'TASK', {})
        self.assertIn('UNFROZEN_RULES_SENTINEL', json.dumps(packet))

    def test_freeze_requires_matching_top_level(self):
        (self.root/'AGENT_RULES.md').write_text('Different rules')
        with self.assertRaisesRegex(ValueError, 'differ'):
            freeze_stage_rules(self.cfg['agent_runtime'], self.root)

    def test_partial_executor_cannot_claim_stage_support(self):
        partial_source = self.root.parent/'partial_source'
        partial_source.mkdir()
        cfg = copy.deepcopy(self.cfg)
        cfg['agent_runtime']['source_root'] = str(partial_source)
        with self.assertRaisesRegex(ValueError, 'complete stage-aware runtime'):
            freeze_stage_rules(cfg['agent_runtime'], self.root)

    def test_stage_overflow_stops_before_provider_without_omitting_rules(self):
        target = self.root/'skills/rl-diagnose/SKILL.md'
        target.write_text(target.read_text()+'\n'+' '.join('unique_rule_'+str(i) for i in range(16000)))
        manifest = self.root/'skills/rule_distribution.json'
        manifest.write_text(json.dumps(skills.build_manifest(self.root)))
        self.cfg['agent_runtime']['stage_skills']['manifest_sha256'] = skills.sha(manifest.read_bytes())
        self.cfg['agent_runtime']['context_budget'] = {'text_tokens':16000}
        folder = self.root.parent/'model'
        with patch.object(temporal.subprocess, 'run') as provider:
            with self.assertRaisesRegex(ValueError, 'declared text budget'):
                temporal.call_agent(self.cfg, folder, 'TASK', {}, {}, [], lambda value:None)
            provider.assert_not_called()
        metrics = json.loads((folder/'input_metrics.json').read_text())
        self.assertGreater(metrics['text_tokens'], metrics['text_token_budget'])
        self.assertTrue((folder/'skill_loads/rl-diagnose.json').exists())

    def test_repair_provider_receives_only_repair_stage_policy(self):
        import auto_repair
        cfg = copy.deepcopy(self.cfg)
        cfg['agent_runtime']['source_root'] = str(ROOT/'runtime/source')
        cfg['feedback'] = {'cli_path':'unused', 'model':'synthetic'}
        policy = {'text_token_budget':64000, 'agent_timeout_seconds':1}
        folder = self.root.parent/'repair'
        with patch.object(auto_repair.subprocess, 'run', return_value=SimpleNamespace(returncode=1)):
            with self.assertRaisesRegex(RuntimeError, 'did not return a response'):
                auto_repair.model_call(cfg, folder, {'incident':'synthetic'}, policy)
        packet = json.loads((folder/'packet.json').read_text())
        self.assertIn('/runtime-repair/SKILL.md', packet['rules']['stage_skill']['path'])
        self.assertEqual(len(packet['rules']), 3)
        self.assertTrue((folder/'skill_loads/runtime-repair.json').exists())


if __name__ == '__main__':
    unittest.main()
