"""Agent request budgets are rejected when a configuration loads, before any training."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('CADRE_ROOT', str(ROOT))
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre.framework import config

SHIPPED = ROOT/'configs/tasks/insert_drawer/config.json'


class ConfigBudgetTests(unittest.TestCase):
    def load(self, change):
        value = json.loads(SHIPPED.read_text())
        change(value['agent_runtime']['context_policy'])
        with tempfile.NamedTemporaryFile('w', suffix='.json', dir=SHIPPED.parent, delete=False) as f:
            json.dump(value, f)
        try:
            return config.load(f.name)
        finally:
            os.unlink(f.name)

    def test_shipped_budget_loads(self):
        self.load(lambda policy: None)

    def test_out_of_range_budgets_are_rejected_at_load(self):
        for change in (lambda p: p.update(text_token_budget=160000),
                       lambda p: p.update(initial_text_token_budget=8000)):
            with self.subTest(), self.assertRaisesRegex(ValueError, 'text budget'):
                self.load(change)


if __name__ == '__main__':
    unittest.main()
