"""Policy ownership and drift checks on isolated packages."""
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('distribute_rules', ROOT / 'scripts/distribute_rules.py')
rules = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rules)


class RuleDistributionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.parent = Path(self.tmp.name)
        self.root = self.parent / 'skills'
        shutil.copytree(ROOT, self.root, ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy2(ROOT.parent / 'AGENT_RULES.md', self.parent / 'AGENT_RULES.md')

    def test_each_rule_has_one_owner_and_every_rule_id_is_present(self):
        self.assertTrue(rules.check(self.root)['unique_rule_owners'])
        owners = rules.build(self.root)['rule_owners']
        # The rule IDs of cadre-1.0.
        expected = ({f'H{i:02}' for i in range(1,5)} | {f'C{i:02}' for i in range(1,11)} |
                    {f'F{i:02}' for i in range(1,25) if i not in (13,17,19)} |
                    {f'M{i:02}' for i in range(1,9)} | {f'V{i:02}' for i in range(1,5)} |
                    {f'E{i:03}' for i in range(1,6)})
        self.assertEqual(set(owners), expected)
        self.assertEqual(owners['M07']['path'], 'skills/memory-retrieve/references/rules.md')
        self.assertEqual(owners['C10']['path'], 'AGENT_RULES.md')

    def test_index_build_does_not_overwrite_stage_sources(self):
        path = self.root / 'rl-diagnose/references/rules.md'
        path.write_text(path.read_text()+'\nReviewed stage-specific guidance.\n')
        before = path.read_bytes()
        rules.build(self.root)
        self.assertEqual(path.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, 'Policy index changed'):
            rules.check(self.root)

    def test_top_level_and_procedure_drift_require_review(self):
        for relative in ('AGENT_RULES.md', 'skills/reward-revise/SKILL.md'):
            path = self.parent / relative
            before = path.read_bytes()
            path.write_bytes(before+b'\nUnreviewed change.\n')
            with self.assertRaisesRegex(ValueError, 'Policy index changed'):
                rules.check(self.root)
            path.write_bytes(before)

    def test_duplicate_rule_owners_rejected(self):
        path = self.root / 'memory-maintain/references/rules.md'
        path.write_text(path.read_text()+'\n| M07 | Conflicting budget. |\n')
        with self.assertRaisesRegex(ValueError, 'Multiple owners'):
            rules.build(self.root)

    def test_unapproved_stage_or_missing_reference_rejected(self):
        path = self.root / 'trial-review/SKILL.md'
        before = path.read_text()
        path.write_text(before.replace('](references/rules.md)', '](missing.md)'))
        with self.assertRaisesRegex(ValueError, 'missing required reference'):
            rules.build(self.root)
        path.write_text(before)
        extra = self.root / 'new-stage/SKILL.md'
        extra.parent.mkdir(); extra.write_text('Unapproved stage')
        with self.assertRaisesRegex(ValueError, 'Review stage allocation'):
            rules.build(self.root)

    def test_missing_owner_file_rejected(self):
        (self.root / 'memory-retrieve/references/rules.md').unlink()
        with self.assertRaisesRegex(ValueError, 'Missing policy file'):
            rules.build(self.root)

    def test_policy_symlink_rejected(self):
        target = self.root / 'trial-review/references/rules.md'
        copy = self.parent / 'external.md'; copy.write_bytes(target.read_bytes())
        target.unlink(); target.symlink_to(copy)
        with self.assertRaisesRegex(ValueError, 'symlinks'):
            rules.build(self.root)


if __name__ == '__main__':
    unittest.main()
