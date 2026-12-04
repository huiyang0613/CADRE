"""Saved curriculum statistics resume only into the course structure that wrote them."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.framework.curriculum_telemetry import CurriculumStatistics


def statistics(courses, saved=None):
    runtime = SimpleNamespace(cfg={'device': 'cpu'}, groups=[object()])
    with patch('cadre.framework.curriculum_spec.metric_names', return_value=(*courses[:-1], 'native_success')):
        return CurriculumStatistics(runtime, saved)


class StatisticsResumeTests(unittest.TestCase):
    def test_counts_resume_into_the_same_courses(self):
        first = statistics(['a', 'b', 'full_task'])
        first.total += 3
        first.identity, first.coverage_start_update = 'id', 100
        resumed = statistics(['a', 'b', 'full_task'], first.state_dict())
        self.assertEqual((resumed.identity, float(resumed.total.sum())), ('id', float(first.total.sum())))

    def test_a_changed_course_count_starts_new_counts(self):
        first = statistics(['a', 'b', 'c', 'full_task'])
        first.total += 3
        first.identity, first.coverage_start_update = 'id', 100
        resumed = statistics(['a', 'c', 'full_task'], first.state_dict())
        self.assertIsNone(resumed.identity)
        self.assertEqual(float(resumed.total.sum()), 0.)


if __name__ == '__main__':
    unittest.main()
