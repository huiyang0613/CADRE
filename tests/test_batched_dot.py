import ast
import copy
import math
import re
import unittest
from pathlib import Path

import torch


class BatchedDotRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (Path(__file__).resolve().parents[1] / 'runtime/source'
                  / 'cadre/rewards/program.py')
        tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
        constants = {
            'VERSION', 'ARITY', 'ROOTS', 'VALIDATION_VERSION',
            'MAX_EXPRESSION_NODES', 'MAX_EXPRESSION_DEPTH', 'MAX_REGISTERS', 'PAIR_GROUPS', 'DIV_EPSILON', 'EXP_LIMIT',
        }
        definitions = {'validate_program', 'program_validation_metrics', 'Program', 'is_pair_key'}
        nodes = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in constants
                for target in node.targets
            ):
                nodes.append(node)
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in definitions:
                nodes.append(node)
        namespace = {
            '__name__': 'batched_dot_regression_source',
            'copy': copy, 'math': math, 're': re, 'torch': torch,
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
        cls.Program = namespace['Program']
        cls.version = namespace['VERSION']

    def evaluate(self, n, fields, definitions, diagnostics):
        specification = {
            'version': self.version,
            'definitions': definitions,
            'memory': {},
            'outputs': {
                'score': {'read': ['base', 'score']},
                'complete': {'read': ['base', 'complete']},
            },
            'diagnostics': diagnostics,
        }
        context = {
            'state': {
                'gripper': {'aperture_fraction': torch.zeros(n)},
                'probe': fields,
            },
            'base': {
                'score': torch.zeros(n),
                'complete': torch.zeros(n, dtype=torch.bool),
            },
        }
        program = self.Program(specification, {'subject': 'object'})
        outputs, measured = program.evaluate(context, torch.ones(n, dtype=torch.bool))
        torch.testing.assert_close(outputs['score'], context['base']['score'])
        self.assertTrue(torch.equal(outputs['complete'], context['base']['complete']))
        return measured

    def test_candidate_corner_projection(self):
        # Reward-program expressions of the form amin/amax(dot(corners, constant_direction)).
        for n in (1, 8, 2048):
            corners = torch.arange(n * 8 * 3, dtype=torch.float32).reshape(n, 8, 3)
            corners = corners / float(n * 8 * 3)
            for reverse in (False, True):
                with self.subTest(environments=n, reverse=reverse):
                    args = [
                        {'read': ['state', 'probe', 'corners']},
                        {'const': [0.0, 0.0, 1.0]},
                    ]
                    if reverse:
                        args.reverse()
                    measured = self.evaluate(
                        n, {'corners': corners},
                        {'projected': {'op': 'dot', 'args': args}},
                        {
                            'bottom': {'op': 'amin', 'args': [{'ref': 'projected'}]},
                            'top': {'op': 'amax', 'args': [{'ref': 'projected'}]},
                        },
                    )
                    torch.testing.assert_close(measured['bottom'], corners[:, :, 2].amin(-1))
                    torch.testing.assert_close(measured['top'], corners[:, :, 2].amax(-1))

    def test_environment_specific_vectors_do_not_cross_environments(self):
        # Equal environment/point counts would otherwise silently misbroadcast.
        n = 5
        points = torch.arange(n * n * 3, dtype=torch.float32).reshape(n, n, 3) + 1
        directions = torch.arange(n * 3, dtype=torch.float32).reshape(n, 3) + 1
        expected = torch.einsum('nkd,nd->nk', points, directions).sum(-1)
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                args = [
                    {'read': ['state', 'probe', 'points']},
                    {'read': ['state', 'probe', 'directions']},
                ]
                if reverse:
                    args.reverse()
                measured = self.evaluate(
                    n, {'points': points, 'directions': directions}, {},
                    {'total': {'op': 'sum', 'args': [{'op': 'dot', 'args': args}]}},
                )
                torch.testing.assert_close(measured['total'], expected)

    def test_multiple_non_batch_dimensions(self):
        n = 3
        points = torch.arange(n * 2 * 4 * 3, dtype=torch.float32).reshape(n, 2, 4, 3)
        directions = torch.arange(n * 4 * 3, dtype=torch.float32).reshape(n, 4, 3)
        dot = {'op': 'dot', 'args': [
            {'read': ['state', 'probe', 'points']},
            {'read': ['state', 'probe', 'directions']},
        ]}
        measured = self.evaluate(
            n, {'points': points, 'directions': directions}, {},
            {'total': {'op': 'sum', 'args': [{'op': 'sum', 'args': [dot]}]}},
        )
        expected = torch.einsum('npkd,nkd->npk', points, directions).sum((-1, -2))
        torch.testing.assert_close(measured['total'], expected)

    def test_existing_vector_dot(self):
        n = 7
        left = torch.arange(n * 3, dtype=torch.float32).reshape(n, 3)
        right = left + 2
        measured = self.evaluate(
            n, {'left': left, 'right': right}, {},
            {'dot': {'op': 'dot', 'args': [
                {'read': ['state', 'probe', 'left']},
                {'read': ['state', 'probe', 'right']},
            ]}},
        )
        expected = sum(left[:, i] * right[:, i] for i in range(3))
        torch.testing.assert_close(measured['dot'], expected)

    def test_dot_requires_a_non_batch_axis_on_both_operands(self):
        n = 3
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                args = [
                    {'read': ['state', 'probe', 'vector']},
                    {'read': ['state', 'probe', 'scalar']},
                ]
                if reverse:
                    args.reverse()
                with self.assertRaisesRegex(ValueError, 'environment axis'):
                    self.evaluate(
                        n, {'vector': torch.ones(n, 3), 'scalar': torch.ones(n)}, {},
                        {'dot': {'op': 'dot', 'args': args}},
                    )


if __name__ == '__main__':
    unittest.main()
