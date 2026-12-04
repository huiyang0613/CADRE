"""Initialization prompts carry the versioned skill references, recorded by hash."""
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(0, str(ROOT/'tools'))
import generate_initialization as generator


class SkillReferenceTests(unittest.TestCase):
    def test_references_are_copied_hashed_and_marked_as_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            text, receipt = generator.skill_references(SimpleNamespace(no_skill_references=False), Path(temp))
            copied = Path(temp)/'skill_references.md'
            self.assertEqual(copied.read_text(), generator.SKILL_REFERENCES.read_text())
            self.assertEqual(receipt['skill_references']['sha256'], generator.sha(copied))
            self.assertIn('reference only', text)
            for entry in ('G01', 'P1', 'P2', 'P3', 'P4', 'P5', 'I01'):
                self.assertIn(f'## {entry}', text)

    def test_references_name_no_task_or_object_type(self):
        text = generator.SKILL_REFERENCES.read_text().lower()
        advice = [line.split('|')[2] for line in text.splitlines() if line.startswith('| advice |')]
        for word in ('drawer', 'door', 'bottle', 'cube', 'basket', 'salad', 'stack'):
            self.assertFalse(any(word in a for a in advice), word)

    def test_references_can_be_omitted_explicitly(self):
        with tempfile.TemporaryDirectory() as temp:
            text, receipt = generator.skill_references(SimpleNamespace(no_skill_references=True), Path(temp))
            self.assertEqual((text, receipt), ('', {'skill_references': None}))
            self.assertFalse((Path(temp)/'skill_references.md').exists())

    def test_agent_rules_index_the_references(self):
        self.assertIn('skills/references/skill_references.md', (ROOT/'AGENT_RULES.md').read_text())


if __name__ == '__main__':
    unittest.main()
