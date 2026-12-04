"""A final test may split its pool into contiguous batches that together cover every state once."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(0, str(ROOT/'tools'))
from cadre.framework.backends.isaac import evaluation_rows
import final_test


class BatchTests(unittest.TestCase):
    def test_batches_cover_the_pool_once_in_order(self):
        self.assertEqual(final_test.batches(4096, None), [[0, 4096]])
        self.assertEqual(final_test.batches(4096, 2048), [[0, 2048], [2048, 4096]])
        self.assertEqual(final_test.batches(5, 2), [[0, 2], [2, 4], [4, 5]])
        for size in (0, -1):
            with self.subTest(size=size), self.assertRaises(ValueError):
                final_test.batches(10, size)

    def test_evaluation_rows_default_to_the_whole_pool(self):
        self.assertEqual(evaluation_rows({'evaluation_pool': 'validation'}, 50), (0, 50))
        self.assertEqual(evaluation_rows({'evaluation_pool': 'test', 'evaluation_rows': [2048, 4096]}, 4096),
                         (2048, 4096))

    def test_evaluation_rows_are_test_only_and_inside_the_pool(self):
        with self.assertRaisesRegex(ValueError, 'final test'):
            evaluation_rows({'evaluation_pool': 'validation', 'evaluation_rows': [0, 10]}, 50)
        for rows in ([0, 0], [10, 5], [0, 4097], [-1, 4], [0.0, 4], [0]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluation_rows({'evaluation_pool': 'test', 'evaluation_rows': rows}, 4096)


if __name__ == '__main__':
    unittest.main()
