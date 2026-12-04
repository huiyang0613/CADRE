"""Promotion transitions: critic warm-up, previous-course rehearsal and evaluation population statistics."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(0, str(ROOT/'tests'))
from cadre.framework import curriculum_spec as spec
from cadre.framework.curriculum import Coordinator, RewardSession
from cadre.framework.rsl_ppo import RslTaskPPO
from cadre.models.actor_critic import ActorCritic
from test_curriculum_scheduler import configuration, evaluation
from test_data_defined_courses import data_config


def batched(value, n):
    if isinstance(value, dict):
        return {k: batched(v, n) for k, v in value.items()}
    return value.repeat(n, *([1] * (value.dim() - 1)))


class SessionFixture:
    def session(self, *, rehearsal=0., mode='training', course=1):
        from test_agent_feedback import config, fixture, load
        from cadre.feedback.program import tensor_state
        from cadre.framework.config import reward_config
        from cadre.rewards.program import ProgramConstraintScoreSession
        cfg = data_config(config())
        cfg['curriculum']['rehearsal_fraction'] = rehearsal
        cfg['runtime_mode'] = mode
        descriptors = load('initial_descriptors.json')
        descriptor = descriptors[next(iter(descriptors))]
        row = next(iter(fixture(descriptors).values()))[0]['state']
        reward = reward_config(cfg)
        base = ProgramConstraintScoreSession(descriptor, reward, device='cpu', diagnostics_mode='preserve_v1')
        session = RewardSession(base, descriptor, cfg, reward, 'cpu')
        session.course_index = course
        self.state = lambda apertures: {**batched(tensor_state(row), len(apertures)),
            'gripper': {**batched(tensor_state(row)['gripper'], len(apertures)), 'aperture_fraction': torch.tensor(apertures)}}
        return session


class RehearsalTests(SessionFixture, unittest.TestCase):
    def test_rehearsing_worlds_keep_the_previous_course_target(self):
        session = self.session(rehearsal=.5)
        torch.manual_seed(0)
        session.reset(self.state([.6] * 16))
        rehearsing = session.rehearsing()
        self.assertTrue(rehearsing.any() and (~rehearsing).any())
        session.step(self.state([.6] * 16))
        result = session.step(self.state([.6] * 16))
        # 'approach' (aperture >= .5, two-step hold) is reached; 'engage' (>= .9) is not.
        self.assertTrue(torch.equal(result['curriculum_terminated'], rehearsing))
        self.assertTrue(torch.equal(result['curriculum_rehearsal'], rehearsing))
        approach = session.course_potential(0)
        engage = session.course_potential(1)
        self.assertTrue(torch.equal(result['curriculum_potential'], torch.where(rehearsing, approach, engage)))

    def test_no_rehearsal_keeps_the_single_course_path(self):
        session = self.session(rehearsal=0.)
        session.reset(self.state([.6] * 4))
        self.assertIsNone(session.rehearsing())
        self.assertNotIn('curriculum_rehearsal', session.step(self.state([.6] * 4)))
        for mode, course in (('evaluation', 1), ('training', 0)):
            other = self.session(rehearsal=.5, mode=mode, course=course)
            other.reset(self.state([.6] * 4))
            self.assertIsNone(other.rehearsing())

    def test_settings_are_validated_and_excluded_from_the_evaluation_identity(self):
        cfg = data_config(configuration())
        cfg['training_backend'] = 'rsl_rl'
        before = Coordinator(cfg)
        cfg['curriculum'].update(rehearsal_fraction=.25, critic_warmup_updates=30)
        spec.validate_training_transitions(cfg)
        self.assertEqual(Coordinator(cfg).identity, before.identity)
        for change, message in (({'rehearsal_fraction': .6}, 'rehearsal_fraction'),
                                ({'critic_warmup_updates': 1.5}, 'critic_warmup_updates')):
            bad = copy.deepcopy(cfg); bad['curriculum'].update(change)
            with self.assertRaisesRegex(ValueError, message):
                spec.validate_training_transitions(bad)


class PopulationStatisticsTests(SessionFixture, unittest.TestCase):
    def test_evaluation_reports_per_episode_maxima_across_episodes(self):
        session = self.session(mode='evaluation')
        session.reset(self.state([.1, .1, .1, .1]))
        for apertures in ([.2, .4, .6, .8], [.3, .3, .3, .3]):
            session.step(self.state(apertures))
            session.record(torch.zeros(4, 7), torch.zeros(4, dtype=torch.bool))
        row = session.report()['population_statistics']['signals']['course/approach']
        self.assertEqual((row['episodes'], row['min'], row['max'], row['fraction_at_least_0_5']), (4, .3, .8, .5))


class CriticWarmupTests(unittest.TestCase):
    def test_coordinator_freezes_the_actor_right_after_promotion_only(self):
        cfg = configuration(); cfg['curriculum']['critic_warmup_updates'] = 30
        c = Coordinator(cfg)
        self.assertFalse(c.critic_warmup_due(101))
        for update in (100, 200):
            c.review(evaluation(c, update, True), update)
        self.assertEqual(c.state['learner_entry_update'], 200)
        self.assertEqual([c.critic_warmup_due(u) for u in (200, 201, 230, 231)], [False, True, True, False])
        c.state['learner_entry_update'] = 500  # a restored learner re-enters the course on the global clock
        self.assertTrue(c.critic_warmup_due(520))

    def test_frozen_update_moves_only_the_critic_and_keeps_the_learning_rate(self):
        agent = ActorCritic(5, 0, 3, (8,), device='cpu')
        agent.popart = SimpleNamespace(enabled=False, updates=0)
        optimizer = torch.optim.Adam(agent.parameters(), lr=1e-3)
        def upstream_update():
            # Stand-in for rsl_rl PPO.update: one joint backward/step and an adaptive-LR change.
            obs = torch.randn(16, 5)
            loss = agent.actor(obs).pow(2).mean() + agent.critic(obs).pow(2).mean() - agent.log_std.sum()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            algorithm.learning_rate *= 1.5
            for group in optimizer.param_groups: group['lr'] = algorithm.learning_rate
            return {'surrogate': 0., 'value_function': 0., 'entropy': 0.}
        algorithm = SimpleNamespace(update=upstream_update, learning_rate=1e-3, num_learning_epochs=1, num_mini_batches=1)
        ppo = RslTaskPPO.__new__(RslTaskPPO)
        ppo.agent, ppo.algorithm, ppo.optimizer, ppo.prepare = agent, algorithm, optimizer, lambda *a: None
        buffer = SimpleNamespace(num_envs=4, num_steps=4)
        actor = [p.detach().clone() for p in (*agent.actor.parameters(), agent.log_std)]
        critic = [p.detach().clone() for p in agent.critic.parameters()]
        metrics = ppo.update(buffer, None, freeze_actor=True)
        self.assertTrue(metrics['actor_frozen'])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(actor, (*agent.actor.parameters(), agent.log_std))))
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(critic, agent.critic.parameters())))
        self.assertEqual((algorithm.learning_rate, optimizer.param_groups[0]['lr']), (1e-3, 1e-3))
        self.assertTrue(all(p.requires_grad for p in agent.parameters()))
        self.assertFalse(any(agent.log_std in group['params'] and optimizer.state.get(agent.log_std) for group in optimizer.param_groups))
        ppo.update(buffer, None)
        self.assertFalse(torch.equal(actor[-1], agent.log_std))


if __name__ == '__main__':
    unittest.main()
