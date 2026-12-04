#!/usr/bin/env python3
"""Validate stage ownership; --write refreshes only the reviewed hash index."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('stage_skills', ROOT / 'runtime/source/cadre/framework/stage_skills.py')
policy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(policy)


def build(root):
    return policy.build_manifest(Path(root).parent)


def check(root):
    expected = build(root)
    if json.loads((Path(root) / 'rule_distribution.json').read_text()) != expected:
        raise ValueError('Policy index changed; review owners/content before --write')
    return {'ok': True, 'rules_version': expected['rules_version'],
            'numbered_rules': len(expected['rule_owners']), 'stages': len(expected['stages']),
            'unique_rule_owners': True, 'runtime_integration': 'new_frozen_methods'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Refresh hashes after policy review; never overwrite owner files')
    args = parser.parse_args()
    root = ROOT / 'skills'
    try:
        if args.write:
            (root / 'rule_distribution.json').write_text(json.dumps(build(root), indent=2) + '\n')
        print(json.dumps(check(root), indent=2))
    except (OSError, KeyError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
