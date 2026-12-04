"""Executable escalation design; synthetic evidence, no provider or simulator."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre.framework import feedback_escalation as policy, constraint_search as search
from cadre.framework.config import digest

TASK = 'suite/task'
CASE = TASK + '/stage_01/issue'


def course():
    from cadre.framework.curriculum_spec import DATA_ADAPTER
    return {'course_adapter': DATA_ADAPTER, 'course': 'approach', 'course_index': 0, 'target': 'approach',
        'full_task': False, 'course_count': 2, 'prior_targets': [], 'course_started_update': 0,
        'course_potentials': {'approach': [{'source': 'diagnostic', 'stage': 'stage_01', 'name': 'approach_credit', 'weight': 1.}],
                              'full_task': []},
        'reference_descriptor_hash': 'fixed-reference', 'evaluation_protocol_hash': 'fixed-evaluation',
        'allowed_stage_ids': ['stage_01'], 'training_objective': {'weights': [1, 0, 0, 0]},
        'reset': {'id': 'near', 'bank_hash': 'bank', 'level_index': 0, 'started_update': 0,
            'distance_m': [.05,.1], 'training_original_fraction': .3, 'distribution': {'profile_hash': 'reset'}}}


def config():
    return {'agent_runtime': {'escalation': {'enabled': True, 'policy_id': policy.POLICY_ID,
        'keep_threshold': 2, 'min_post_evaluations': 3}},
        '_agent_diagnosis': {'reason': 'curriculum_stall', 'allow_activation': True,
            'review_only': False, 'final_budget': False, 'pending_trial': None},
        'feedback': {'trial_updates': 300}, 'curriculum': {'min_effect_delta': .1}}


def metrics(rate=0., episodes=10):
    return {**course(), 'tasks': [{'task_id': TASK, 'episode_count': episodes,
        'success_rates': {'approach': rate}}]}


def trial_spec():
    return {'activation_update': 100, 'review_after_update': 400, 'max_updates': 300,
        'fixed_target': 'approach', 'minimum_effect_delta': .1, 'minimum_evaluation_episodes': 10,
        'baseline_fixed_metrics': metrics()}


def histories(rate=0.):
    return [{'report': {'update': update, 'descriptor_hash': 'R1', 'curriculum': metrics(rate)}}
        for update in (200,300,400)]


def descriptors():
    program = {'version': 'synthetic', 'definitions': {'signal': {'op': 'mul', 'args': [
        {'input': 'distance'}, {'const': .5}]}}, 'outputs': {'score': {'ref': 'signal'}, 'complete': {'const': False}},
        'diagnostics': {name: {'ref': 'signal'} for name in
            ('approach_credit','closing_credit','stability_credit','lifting_credit')}}
    return {TASK: {'stages': [{'id':'stage_01', 'constraint': {'phase_contract': {'template_id':'template'}, 'program': program}}]}}


def structural_candidate(parent):
    value = copy.deepcopy(parent)
    value[TASK]['stages'][0]['constraint']['program']['definitions']['signal'] = {
        'op':'min', 'args':[{'input':'distance'}, {'input':'alignment'}]}
    return value


class EscalationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)
        self.cfg = config()

    def write(self, filename, value):
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_text(json.dumps(value))

    def report(self, update, *, current=None, status='no_change', method='method', **extra):
        folder = self.run/'feedback'/f'update_{update:06d}'
        value = {'update':update, 'status':status, 'decision':'keep', 'diagnosis_completed':True,
            'method_hash':method, 'diagnosis_request_id':str(update), 'parent_descriptor_hash':'R0',
            'descriptor_hash':'R0', 'trial_id':None, **extra}
        self.write(folder/'report.json',value)
        self.write(folder/'agent_context.json', {'current_course': current or course(),
            'diagnosis_request': {'request_id':str(update), 'reason':'curriculum_stall', 'review_only':False}})
        return value

    def active(self):
        self.report(100); self.report(200,method='new-method')
        return policy.build_context(self.cfg,self.run,300,course())

    def test_two_keeps_same_context_escalate_across_method_versions(self):
        context = self.active()
        self.assertTrue(context['active']); self.assertEqual(context['level'],1)
        self.assertEqual(context['consecutive_keep_count'],2)
        self.assertEqual([r['update'] for r in context['history']],[200,100])
        self.assertTrue(all(r['report']['sha256'] and r['context']['sha256'] for r in context['history']))
        # Metric progress below promotion does not cancel the two-keep trigger.
        self.cfg['_curriculum_feedback'] = {'recent_metric_delta':.5}
        self.assertTrue(policy.build_context(self.cfg,self.run,300,course())['active'])

    def test_new_escalation_rejects_evidence_and_profile_actions(self):
        import jsonschema
        context=self.active()
        self.assertEqual(context['action_policy'],'reward_trials_only_v1')
        self.assertEqual(context['allowed_actions'],['propose_bounded_trial'])
        schema=policy.escalation_schema(context,[CASE],['episode:1'])
        self.assertEqual(schema['properties']['evidence_request'],{'type':'null'})
        self.assertEqual(schema['properties']['profile_revision'],{'type':'null'})
        for action in ('request_specific_evidence','request_profile_revision'):
            with self.subTest(action=action), self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(self.plan(action),schema)

    def test_empty_comparison_pointers_do_not_hide_completed_keeps(self):
        for update in (100, 200):
            self.report(update, comparison_result=str(self.run/'feedback'/f'update_{update:06d}'/'comparison_result.json'),
                admitted_candidates=[], reward_code_changed=False,
                candidates=[{'level': level, 'status': 'not_applicable'} for level in (1, 2, 3, 4)])
        context = policy.build_context(self.cfg, self.run, 300, course())
        self.assertTrue(context['active'])
        self.assertEqual(context['consecutive_keep_count'], 2)
        self.assertEqual(context['trigger'], 'consecutive_keeps')
        self.assertEqual(context['trial_assessments'], [])

    def test_missing_real_comparison_still_blocks_keep_counting(self):
        self.report(100)
        for fields in ({'status': 'comparison_ready', 'decision': 'compare_reward_candidates'},
                       {'admitted_candidates': [{'level': 1}, {'level': 3}]},
                       {'trial_id': 'actual-trial'}, {'trial_spec': trial_spec()},
                       {'activation_status': 'activated'}, {'reward_code_changed': True}):
            with self.subTest(fields=fields):
                self.report(200, comparison_result=str(self.run/'feedback/update_000200/comparison_result.json'), **fields)
                context = policy.build_context(self.cfg, self.run, 300, course())
                self.assertFalse(context['active'])
                self.assertEqual(context['consecutive_keep_count'], 0)
                self.assertEqual(context['trial_assessments'][0]['reasons'], ['Matched candidate trials are not complete'])

    def test_empty_pointer_still_reviews_a_real_previous_trial(self):
        self.report(100, status='accepted_for_trial', decision='propose_reward_patch',
                    trial_id='actual-trial', trial_spec=trial_spec(), descriptor_hash='R1')
        self.report(200, comparison_result=str(self.run/'feedback/update_000200/comparison_result.json'),
                    admitted_candidates=[], prior_trial_review={'trial_id': 'actual-trial', 'update': 200})
        context = policy.build_context(self.cfg, self.run, 300, course())
        self.assertFalse(context['active'])
        self.assertEqual(context['consecutive_keep_count'], 0)
        self.assertIn('budget', context['trial_assessments'][0]['reasons'][0])

    def test_empty_comparison_pointer_does_not_bypass_history_path_checks(self):
        self.report(100, comparison_result=str(self.run.parent/'outside-comparison.json'), admitted_candidates=[])
        with self.assertRaisesRegex(ValueError, 'same run'):
            policy.build_context(self.cfg, self.run, 200, course())

    def test_completed_real_comparison_preserves_failed_trial_escalation(self):
        filename = self.run/'feedback/update_000200/comparison_result.json'
        self.report(200, status='comparison_ready', decision='compare_reward_candidates',
                    admitted_candidates=[{'level': 1}, {'level': 3}], comparison_result=str(filename))
        self.write(filename, {'update': 200, 'parent_descriptor_hash': 'R0',
            'qualified': True, 'outcome': 'no_improvement', 'previous_escalation_level': 1})
        context = policy.build_context(self.cfg, self.run, 300, course())
        self.assertTrue(context['active'])
        self.assertEqual(context['level'], 2)
        self.assertEqual(context['consecutive_keep_count'], 0)
        self.assertEqual(context['trigger'], 'qualified_trial_missed_criterion')

    def test_context_change_or_incomplete_feedback_does_not_count(self):
        self.report(100); other=course(); other['reset']['bank_hash']='changed'
        self.report(200,current=other)
        self.assertFalse(policy.build_context(self.cfg,self.run,300,course())['active'])
        self.report(200,diagnosis_completed=False)
        self.assertEqual(policy.build_context(self.cfg,self.run,300,course())['consecutive_keep_count'],1)

    def test_reward_revision_and_review_only_do_not_count_as_keep(self):
        self.report(100); self.report(200,descriptor_hash='R1')
        self.assertFalse(policy.build_context(self.cfg,self.run,300,course())['active'])
        self.report(200); self.cfg['_agent_diagnosis']['review_only']=True
        self.assertFalse(policy.build_context(self.cfg,self.run,300,course())['active'])

    def test_qualified_trial_uses_fixed_metric_not_return_or_physical_claim(self):
        review={'trial_spec':trial_spec(),'update':400,'outcome':'inconclusive'}
        result=policy.classify_trial_review(self.cfg,review,histories(),candidate_descriptor_hash='R1')
        self.assertTrue(result['qualified']); self.assertEqual(result['outcome'],'no_improvement')
        self.assertEqual(result['post_evaluation_updates'],[200,300,400])
        self.assertEqual(review['outcome'],'inconclusive')
        improved=policy.classify_trial_review(self.cfg,review,histories(.2),candidate_descriptor_hash='R1')
        self.assertEqual(improved['outcome'],'improved')

    def test_incomplete_or_incomparable_trial_is_not_ineffective(self):
        review={'trial_spec':trial_spec(),'update':400}
        variants=[histories()[:2], histories()]
        variants[1][1]['report']['curriculum']['evaluation_protocol_hash']='different'
        for rows in variants:
            result=policy.classify_trial_review(self.cfg,review,rows,candidate_descriptor_hash='R1')
            self.assertFalse(result['qualified']); self.assertEqual(result['outcome'],'insufficient_evidence')
        for change in ({'update':350},{'early_stop':True}):
            self.assertFalse(policy.classify_trial_review(self.cfg,{**review,**change},histories(),candidate_descriptor_hash='R1')['qualified'])
        rows=histories(); rows[-1]['report']['curriculum']['tasks'][0]['episode_count']=9
        self.assertFalse(policy.classify_trial_review(self.cfg,review,rows,candidate_descriptor_hash='R1')['qualified'])
        rows=histories(); rows[-1]['report']['curriculum']['tasks'][0]['success_rates']['approach']=float('nan')
        self.assertFalse(policy.classify_trial_review(self.cfg,review,rows,candidate_descriptor_hash='R1')['qualified'])
        self.assertFalse(policy.classify_trial_review(self.cfg,review,histories(),candidate_descriptor_hash='wrong')['qualified'])

    def test_declared_primary_criterion_cannot_change_after_trial(self):
        spec=trial_spec(); spec['declared_primary_criterion']=self.plan()['trial']
        result=policy.classify_trial_review(self.cfg,{'trial_spec':spec,'update':400},histories(),candidate_descriptor_hash='R1')
        self.assertTrue(result['qualified'])
        spec['declared_primary_criterion']['minimum_effect_delta']=.001
        result=policy.classify_trial_review(self.cfg,{'trial_spec':spec,'update':400},histories(),candidate_descriptor_hash='R1')
        self.assertFalse(result['qualified']); self.assertIn('conflicts',result['reasons'][0])

    def test_due_failed_level_one_trial_escalates_immediately_to_two(self):
        self.report(100,status='accepted_for_trial',trial_id='trial',trial_spec=trial_spec(),
            descriptor_hash='R1',decision='propose_reward_patch',escalation_level=1)
        for history in histories():
            report=history['report']; self.write(self.run/'evaluations'/f"update_{report['update']:06d}"/'report.json',report)
        self.cfg['_agent_diagnosis']['pending_trial']={'trial_id':'trial','review_after_update':400}
        context=policy.build_context(self.cfg,self.run,400,course())
        self.assertTrue(context['active']); self.assertEqual(context['level'],2)
        self.assertEqual(context['trigger'],'qualified_trial_missed_criterion')

    def test_queued_request_preserves_level_until_resolved_or_context_changes(self):
        self.active()
        self.report(300,status='evidence_requested',escalation_status='pending_evidence',
            escalation_level=1,escalation_plan={'action':'request_specific_evidence'})
        context=policy.build_context(self.cfg,self.run,400,course())
        self.assertTrue(context['active']); self.assertEqual(context['level'],1)
        self.assertEqual(context['pending_actions'][0]['plan']['action'],'request_specific_evidence')

    def test_structural_check_only_follows_learner_effective_roots(self):
        context=self.active(); parent=descriptors()
        number=copy.deepcopy(parent); prog=number[TASK]['stages'][0]['constraint']['program']
        prog['definitions']['signal']['args'][1]['const']=.9
        self.assertEqual(policy.structural_changes(parent,number,context),[])
        prog['definitions']['unused']={'op':'max','args':[{'input':'new_input'},{'const':1}]}
        prog['outputs']['score']={'op':'min','args':[{'input':'new_input'},{'const':1}]}
        self.assertEqual(policy.structural_changes(parent,number,context),[])
        self.assertEqual(policy.structural_changes(parent,structural_candidate(parent),context),['template'])
        context['learner_objective'].update(course='full_task', course_index=1, full_task=True)
        self.assertEqual(policy.structural_changes(parent,number,context),['template'])

    def test_zero_effect_branch_and_helper_rename_are_not_structural(self):
        context=self.active(); parent=descriptors(); same=copy.deepcopy(parent)
        prog=same[TASK]['stages'][0]['constraint']['program']; prog['definitions']['alias']=prog['definitions'].pop('signal')
        for name in prog['diagnostics']: prog['diagnostics'][name]={'ref':'alias'}
        self.assertEqual(policy.structural_changes(parent,same,context),[])
        prog['diagnostics']['approach_credit']={'op':'add','args':[{'ref':'alias'},
            {'op':'mul','args':[{'input':'unused'},{'const':0}]}]}
        self.assertEqual(policy.structural_changes(parent,same,context),[])

    def plan(self,action='propose_bounded_trial'):
        return {'action':action,'case_ids':[CASE],'evidence_refs':['episode:1'],
            'observation':'Repeated inability to progress is observed.', 'rationale':'Test a different continuous guidance mechanism.',
            'trial':{'structural_strategy':'Couple distance with alignment continuously.',
                'causal_objective':'Improve the prerequisite action coordination.', 'changed_paths':['/definitions/signal'],
                'predicted_transition':'More coordinated prerequisite attempts occur.',
                'competing_explanation':'Controller limits may prevent execution.', 'primary_metric':'approach',
                'primary_aggregation':'each_task','minimum_effect_delta':.1,'max_updates':300,'minimum_post_evaluations':3,
                'falsification':'The fixed target fails to improve by the declared delta.', 'stop_criteria':['Existing finite and context gates remain active.']},
            'evidence_request':None,'profile_revision':None}

    def value(self,plan):
        revise=plan['action']=='propose_bounded_trial'
        return {'escalation_plan':plan,'case_revisions':[{'case_id':CASE,'decision':'revise' if revise else 'keep'}],
            'response':{'decision':'revise' if revise else 'keep','edits': [{'template_id':'template',
                'operations':[{'path':'/definitions/signal'}]}] if revise else []}}

    def test_trial_does_not_require_a_proven_reward_bug_and_scalar_cheat_fails(self):
        context=self.active(); parent=descriptors(); plan=self.plan()
        cases={CASE:{'task_id':TASK,'template_id':'template','classification':'policy_learning'}}
        evidence={'episode:1':{'task_id':TASK}}
        receipt=policy.validate_escalation(self.value(plan),context,cases,evidence,parent,structural_candidate(parent),[{}])
        self.assertFalse(receipt['executed']); self.assertFalse(receipt['admission_checks_bypassed'])
        scalar=copy.deepcopy(parent); scalar[TASK]['stages'][0]['constraint']['program']['definitions']['signal']['args'][1]['const']=.9
        with self.assertRaisesRegex(ValueError,'coefficients'):
            policy.validate_escalation(self.value(plan),context,cases,evidence,parent,scalar,[{}])

    def test_generic_keep_rejected_specific_bounded_evidence_request_accepted(self):
        context=self.active(); parent=descriptors(); cases={CASE:{'task_id':TASK,'template_id':'template'}}; evidence={'episode:1':{'task_id':TASK}}
        context['allowed_actions']=['propose_bounded_trial','request_specific_evidence','request_profile_revision']
        with self.assertRaises(Exception):
            policy.validate_escalation({'response':{'decision':'keep'}},context,cases,evidence,parent,parent,[])
        plan=self.plan('request_specific_evidence'); plan['trial']=None
        plan['evidence_request']={'blocking_condition':'unobserved_required_input',
            'missing_measurement':'A prerequisite motion interval is not observed.',
            'why_required_for_structural_trial':'It distinguishes missing attempts from control limits.',
            'tool':'bounded_evidence_reader','task_id':TASK,'measurement_path':'/state/body/velocity',
            'checkpoint_update':200,'start_step':10,'end_step':20,'max_calls':1,'max_control_steps':11,
            'hypothesis_a_prediction':'Motion changes before the contact is lost.',
            'hypothesis_b_prediction':'Contact loss occurs without intended motion.',
            'decision_after_measurement':'Choose guidance strategy using observed ordering.'}
        receipt=policy.validate_escalation(self.value(plan),context,cases,evidence,parent,parent,[])
        self.assertEqual(receipt['action'],'request_specific_evidence')
        plan['evidence_request']['max_control_steps']=5
        with self.assertRaisesRegex(ValueError,'budget'):
            policy.validate_escalation(self.value(plan),context,cases,evidence,parent,parent,[])
        plan['evidence_request']['max_control_steps']=11
        plan['evidence_request']['tool']='physical_probe'
        with self.assertRaisesRegex(ValueError,'disabled'):
            policy.validate_escalation(self.value(plan),context,cases,evidence,parent,parent,[])

    def test_direct_submission_requires_plan_and_records_pending_not_executed(self):
        context=self.active()
        context['allowed_actions']=['propose_bounded_trial','request_specific_evidence','request_profile_revision']
        parent=json.loads((ROOT/'tests/fixtures/salad_r0/initial_descriptors.json').read_text())
        task=next(iter(parent)); stage=parent[task]['stages'][0]
        case_id=task+'/'+stage['id']+'/synthetic'
        case={'case_id':case_id,'stage_id':stage['id'],
            'template_id':stage['constraint']['phase_contract']['template_id']}
        packet={'temporal_reviews':[{'task_id':task,'diagnosis':{'cases':[case]}}],
            'learning_history':[{'update':300}], 'descriptors':parent}
        cfg=copy.deepcopy(self.cfg); cfg['_feedback_escalation']=context
        case_revision={'case_id':case_id,'decision':'keep','observation':'Synthetic observation.',
            'hypothesis':'Synthetic hypothesis.','edit_paths':[],'reason':'Missing required input.',
            'phase_expectation':'Uncertain pending observation.','native_expectation':'No result claimed.',
            'falsification':'Measured input contradicts the stated hypothesis.'}
        submitted={'summary':'A bounded measurement is required.','case_revisions':[case_revision],
            'response':{'summary':'Keep pending evidence.','decision':'keep','edits':[],'unavailable_measurements':[]}}
        evidence={'episode:1':{'task_id':task,'evidence_ref':'episode:1','control_step':1,'update':300}}
        with patch.object(search,'call_agent',return_value=submitted), self.assertRaises(Exception):
            search.run_direct_submission(cfg,self.run/'missing_plan',parent,{},packet,evidence)
        plan=self.plan('request_profile_revision'); plan.update(case_ids=[case_id],trial=None)
        plan['profile_revision']={'blocking_condition':'required_change_outside_shaping_scope',
            'requested_paths':['/task_graph/subtasks'],'proposed_change':'Repartition the measured prerequisite hierarchy.',
            'why_shaping_cannot_address_it':'The observed transition belongs to a different prerequisite.',
            'required_validation':['Independently validate the graph and preserve native task goals.'],
            'permission_owner':'framework_profile_validator','activate_under_current_profile':False,'preserve_native_task_goal':True}
        submitted['escalation_plan']=plan
        with patch.object(search,'call_agent',return_value=submitted):
            report=search.run_direct_submission(cfg,self.run/'pending',parent,{},packet,evidence)
        self.assertEqual(report['status'],'profile_revision_requested')
        self.assertEqual(report['escalation_status'],'blocked_profile_validation')
        self.assertFalse(report['escalation_validation']['executed'])
        self.assertIsNone(report['trial_id'])

    def test_profile_request_cannot_change_native_goal_or_activate(self):
        context=self.active(); parent=descriptors(); plan=self.plan('request_profile_revision'); plan['trial']=None
        context['allowed_actions']=['propose_bounded_trial','request_specific_evidence','request_profile_revision']
        plan['profile_revision']={'blocking_condition':'required_change_outside_shaping_scope',
            'requested_paths':['/task_graph/subtasks'],'proposed_change':'Repartition the proposed prerequisite hierarchy.',
            'why_shaping_cannot_address_it':'The measured prerequisite belongs to another transition.',
            'required_validation':['Preserve native goals and independently validate task semantics.'],
            'permission_owner':'framework_profile_validator','activate_under_current_profile':False,'preserve_native_task_goal':True}
        cases={CASE:{'task_id':TASK,'template_id':'template'}}; evidence={'episode:1':{'task_id':TASK}}
        self.assertFalse(policy.validate_escalation(self.value(plan),context,cases,evidence,parent,parent,[])['executed'])
        plan['profile_revision']['requested_paths']=['/tasks/task/final_goal']
        with self.assertRaisesRegex(ValueError,'native success'):
            policy.validate_escalation(self.value(plan),context,cases,evidence,parent,parent,[])


if __name__=='__main__':
    unittest.main()
