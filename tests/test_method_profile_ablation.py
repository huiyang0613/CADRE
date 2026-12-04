"""The method profile admits only the named component ablations."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.framework import method_profile

METHOD = Path(__file__).resolve().parents[1]/'configs/method/cadre_v1.json'


class AblationProfileTests(unittest.TestCase):
    def config(self, **extra):
        cfg = json.loads(METHOD.read_text())
        cfg.pop('_comment', None)
        cfg.update(extra)
        return cfg

    def test_full_method_and_named_ablation_pass(self):
        self.assertEqual(method_profile.check(self.config()), method_profile.PROFILE)
        self.assertEqual(method_profile.check(self.config(ablation='no_recovery')), method_profile.PROFILE)

    def test_unknown_ablation_is_rejected(self):
        with self.assertRaises(ValueError):
            method_profile.check(self.config(ablation='no_curriculum'))

    def test_an_ablation_does_not_relax_other_settings(self):
        cfg = self.config(ablation='no_recovery')
        cfg['curriculum']['promotion_rate'] = 0.5
        with self.assertRaises(ValueError):
            method_profile.check(cfg)


if __name__ == '__main__':
    unittest.main()
